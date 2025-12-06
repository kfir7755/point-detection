import os
import glob
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, Subset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, AttentionalAggregation as GlobalAttention, LayerNorm
import torch_geometric as pyg
from stl import mesh
from sklearn.neighbors import KNeighborsClassifier
import itertools
import pandas as pd
import time
import json
import shutil
import trimesh
import scipy.sparse as sp
import scipy.sparse.linalg as sla
import argparse

# ------------------------ Seed -----------------------------
seed = 42
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
np.random.seed(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
pyg.seed_everything(seed)

# ------------------------ Utilities ------------------------

def build_edge_index_from_faces(faces: np.ndarray) -> torch.LongTensor:
    edges = []
    for a, b, c in faces:
        edges.extend([(a, b), (b, a), (a, c), (c, a), (b, c), (c, b)])
    edges = np.array(edges, dtype=np.int64)
    edges = np.unique(edges, axis=0)
    return torch.from_numpy(edges.T).contiguous()

def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    V = vertices.shape[0]
    normals = np.zeros((V, 3), dtype=np.float32)
    v0, v1, v2 = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for i, f in enumerate(faces):
        normals[f[0]] += fn[i]
        normals[f[1]] += fn[i]
        normals[f[2]] += fn[i]
    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    return normals / norms

def compute_curvature(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Compute discrete mean curvature using Trimesh."""
    try:
        mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        curvature = trimesh.curvature.discrete_mean_curvature_measure(mesh_obj, vertices, 1.0)
        curvature = (curvature - np.mean(curvature)) / np.std(curvature)
        curvature = np.tanh(curvature) 
        return curvature.reshape(-1, 1).astype(np.float32)
    except Exception:
        return np.zeros((vertices.shape[0], 1), dtype=np.float32)

def compute_hks_autoscale(vertices: np.ndarray, faces: np.ndarray, k: int = 16, t_list=[0.1, 0.01, 0.001]) -> np.ndarray:
    V = vertices.shape[0]
    edge_index = build_edge_index_from_faces(faces)
    
    L = pyg.utils.get_laplacian(edge_index, normalization='sym', num_nodes=V)
    L_sparse = sp.coo_matrix((L[1].numpy().astype(np.float32), 
                              (L[0][0].numpy(), L[0][1].numpy())), shape=(V, V))

    try:
        evals, evecs = sla.eigsh(L_sparse, k=k, which='LM', sigma=1e-6, tol=1e-3)
    except:
        return np.zeros((V, len(t_list)), dtype=np.float32)
        
    idx = evals.argsort()
    evals = evals[idx]
    evecs = evecs[:, idx]
    
    hks_features = []
    for t in t_list:
        exp_e = np.exp(-np.abs(evals) * t)
        hks_t = np.sum((evecs ** 2) * exp_e[None, :], axis=1)
        hks_features.append(hks_t)
        
    hks = np.stack(hks_features, axis=1)
    hks_values = np.log(np.array(hks) + 1e-9)
    hks_values = (hks_values - np.min(hks_values)) / (np.max(hks_values) - np.min(hks_values))
    # if hks.max() > 1e-9:
    #     hks = hks / hks.max()
        
    return hks_values.astype(np.float32)

# ------------------------ Dataset ------------------------

class FiveSegmentMeshDataset(Dataset):
    def __init__(self, root: str, normalize: bool = True, 
                 cache_knn: bool = True, norm_mean: np.ndarray = None,
                 norm_std: np.ndarray = None, 
                 use_hks: bool = False, use_curvature: bool = False):
        super().__init__()
        self.root = root
        self.samples = sorted([d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d) and
                               os.path.exists(os.path.join(d, 'F.mrk.json'))])
        self.normalize = normalize
        self.cache_knn = cache_knn
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        
        self.use_hks = use_hks
        self.use_curvature = use_curvature
        
        self.cache = {}
        self.use_global_norm = (norm_mean is not None) and (norm_std is not None)

    def __len__(self):
        return len(self.samples)

    def _get_knn_model(self, sample_dir: str):
        cache_path = os.path.join(sample_dir, 'knn_model_cache.pkl')
        if self.cache_knn and os.path.exists(cache_path):
            with open(cache_path, 'rb') as f: return pickle.load(f)
        
        X, y = [], []
        for i in range(1, 6):
            seg_path = os.path.join(sample_dir, 'auto_segmentation_registered-models', f'Segment_{i}.stl')
            if not os.path.exists(seg_path): continue
            segment_mesh = mesh.Mesh.from_file(seg_path)
            unique_vertices = np.unique(segment_mesh.vectors.reshape(-1, 3), axis=0)
            X.extend(unique_vertices)
            y.extend([i] * len(unique_vertices))
        
        model = KNeighborsClassifier(n_neighbors=1).fit(np.array(X), np.array(y))
        if self.cache_knn:
            with open(cache_path, 'wb') as f: pickle.dump(model, f)
        return model

    def _load_binary_mesh(self, mesh_path: str):
        my_mesh = mesh.Mesh.from_file(mesh_path)
        all_vertices = my_mesh.vectors.reshape(-1, 3)
        unique_vertices, indices = np.unique(all_vertices, axis=0, return_inverse=True)
        return unique_vertices.astype(np.float32), indices.reshape(-1, 3).astype(np.int64)

    def __getitem__(self, idx: int):
        if idx in self.cache: return self.cache[idx]
        
        sample_dir = self.samples[idx]
        verts, faces = self._load_binary_mesh(os.path.join(sample_dir, 'binary_segmentation.stl'))
        vertex_labels = self._get_knn_model(sample_dir).predict(verts)
        landmarks = np.load(os.path.join(sample_dir, 'landmarks.npy')).astype(np.float32)

        # 1. Compute Geometric Features (Raw scale)
        curv = None
        if self.use_curvature:
            curv = compute_curvature(verts, faces)
            
        hks = None
        if self.use_hks:
            hks = compute_hks_autoscale(verts, faces, k=16)

        # 2. Normalization
        if self.normalize:
            if self.use_global_norm:
                verts = (verts - self.norm_mean) / self.norm_std
                landmarks = (landmarks - self.norm_mean) / self.norm_std
                scale, centroid = self.norm_std, self.norm_mean
            else:
                centroid = verts.mean(axis=0, keepdims=True)
                scale = np.max(np.linalg.norm(verts - centroid, axis=1)) + 1e-9
                verts = (verts - centroid) / scale
                landmarks = (landmarks - centroid) / scale
        else:
            scale, centroid = np.ones(3, dtype=np.float32), np.zeros((1, 3), dtype=np.float32)

        # 3. Build Node Features
        feats_list = [verts, compute_vertex_normals(verts, faces)] 
        
        if self.use_curvature and curv is not None:
            feats_list.append(curv)
            
        if self.use_hks and hks is not None:
            feats_list.append(hks)
            
        node_features = np.concatenate(feats_list, axis=1).astype(np.float32)
        edge_index = build_edge_index_from_faces(faces)
        
        data = Data(x=torch.from_numpy(node_features), edge_index=edge_index,
                    seg_ptr=torch.from_numpy((vertex_labels - 1).astype(np.int64)),
                    y=torch.from_numpy(landmarks).view(-1))

        # 4. Edge Attributes
        row, col = data.edge_index
        cartesian = torch.from_numpy(verts)[row] - torch.from_numpy(verts)[col]
        dist = torch.norm(cartesian, p=2, dim=-1).view(-1, 1)
        data.edge_attr = torch.cat([cartesian, dist], dim=-1)

        data.scale = torch.from_numpy(scale.astype(np.float32)).view(1, 3) if isinstance(scale, np.ndarray) else torch.tensor([scale]*3, dtype=torch.float32).view(1, 3)
        data.centroid = torch.from_numpy(centroid.astype(np.float32)).view(1, 3)
        
        if idx not in self.cache: self.cache[idx] = data
        return data

# ------------------------ Model ------------------------

class ImprovedSpatialSoftmaxRegressor(nn.Module):
    def __init__(self, in_channels, seg_emb_dim=8, 
                 hidden_dim=192, num_landmarks=17, num_segments=5, top_k=50,
                 use_edge_attr=True, use_refinement=True):
        super().__init__()
        self.top_k = top_k
        self.use_edge_attr = use_edge_attr
        self.use_refinement = use_refinement
        self.num_landmarks = num_landmarks
        
        self.seg_embedding = nn.Embedding(num_segments, seg_emb_dim)
        
        total_in_dim = in_channels + seg_emb_dim
        
        self.input_proj = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        edge_dim = 4 if self.use_edge_attr else None

        self.conv_blocks = nn.ModuleList([
            self._make_conv_block(hidden_dim, hidden_dim, heads=4, edge_dim=edge_dim),
            self._make_conv_block(hidden_dim, hidden_dim, heads=4, edge_dim=edge_dim),
            self._make_conv_block(hidden_dim, hidden_dim, heads=4, edge_dim=edge_dim),
            self._make_conv_block(hidden_dim, hidden_dim, heads=4, edge_dim=edge_dim),
        ])
        
        self.global_pool = GlobalAttention(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2), 
            nn.GELU(), 
            nn.Linear(hidden_dim // 2, 1)
        ))
        
        self.heatmap_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_landmarks)
        )
        
        self.temperature_to_softplus = nn.Parameter(torch.ones(1) * 0)

        if self.use_refinement:
            self.landmark_queries = nn.Parameter(torch.randn(num_landmarks, hidden_dim))
            self.landmark_attention = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=4, batch_first=True)
            self.coord_refine = nn.Sequential(
                nn.Linear(3 + hidden_dim, hidden_dim), nn.GELU(),
                nn.Linear(hidden_dim, 3), nn.Tanh()
            )
        
    def _make_conv_block(self, in_dim, out_dim, heads=4, edge_dim=None):
        return nn.ModuleDict({
            'conv': GATv2Conv(in_dim, out_dim // heads, heads=heads, 
                              concat=True, edge_dim=edge_dim, dropout=0.1),
            'norm': LayerNorm(out_dim),
            'skip': nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        })
    
    def forward(self, data: Data):
        x, edge_index = data.x, data.edge_index
        edge_attr = data.edge_attr if (self.use_edge_attr and hasattr(data, 'edge_attr')) else None
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # 1. Feature Engineering
        seg_emb = self.seg_embedding(data.seg_ptr.long())
        x_in = torch.cat([x, seg_emb], dim=1)
        x = self.input_proj(x_in)
        
        # 2. Backbone
        for block in self.conv_blocks:
            x_res = x
            x = block['conv'](x, edge_index, edge_attr=edge_attr)
            x = block['norm'](x, batch)
            x = F.gelu(x)
            x = x + block['skip'](x_res)
        
        global_context = self.global_pool(x, batch)
        x_enriched = torch.cat([x, global_context[batch]], dim=1)
        
        logits_all = self.heatmap_head(x_enriched) # [Total_V, K]
        
        # 3. Spatial Softmax & Optional Refinement
        ptr = data.ptr 
        batch_size = ptr.numel() - 1
        
        final_coords_list = []
        temperature = F.softplus(self.temperature_to_softplus)
        
        if self.use_refinement:
            landmark_queries = self.landmark_queries.unsqueeze(0) 

        for i in range(batch_size):
            start, end = ptr[i], ptr[i+1]
            sample_logits = logits_all[start:end] 
            sample_x_feats = x[start:end]         
            sample_coords = data.x[start:end, :3] 

            weights = F.softmax(sample_logits / temperature, dim=0) 
            pred_coords = torch.matmul(weights.t(), sample_coords) # [K, 3]
            
            if self.use_refinement:
                k_refined_coords = []
                current_top_k = min(self.top_k, sample_x_feats.size(0))
                
                for k in range(self.num_landmarks):
                    _, top_indices = torch.topk(weights[:, k], current_top_k)
                    top_features = sample_x_feats[top_indices] 
                    
                    query = landmark_queries[:, k:k+1, :]
                    attn_out, _ = self.landmark_attention(
                        query, top_features.unsqueeze(0), top_features.unsqueeze(0)
                    )
                    
                    raw_coord = pred_coords[k:k+1]
                    coord_input = torch.cat([raw_coord, attn_out.squeeze(0)], dim=1)
                    offset = self.coord_refine(coord_input) * 0.1
                    k_refined_coords.append(raw_coord + offset)
                
                final_coords_list.append(torch.cat(k_refined_coords, dim=0))
            else:
                final_coords_list.append(pred_coords)
            
        return torch.cat(final_coords_list, dim=0)

# ------------------------ Loss & Metrics ------------------------

class WingLoss(nn.Module):
    def __init__(self, omega=1, epsilon=2):
        super(WingLoss, self).__init__()
        self.omega = omega
        self.epsilon = epsilon
        self.C = self.omega - self.omega * np.log(1 + self.omega / self.epsilon)

    def forward(self, pred, target):
        delta_y = (target - pred).abs()
        mask_small = delta_y < self.omega
        loss_small = self.omega * torch.log(1 + delta_y[mask_small] / self.epsilon)
        loss_large = delta_y[~mask_small] - self.C
        return (loss_small.sum() + loss_large.sum()) / len(pred)

def mean_euclidean_distance(pred, gt):
    return torch.norm(pred - gt, dim=-1).mean().item()

# ------------------------ Training loop ------------------------

def train_one_epoch(model, loader, optim, device):
    model.train()
    running_loss = 0.0
    criterion = WingLoss()
    for data in loader:
        data = data.to(device)
        # Ensure gt matches the shape [Num_Landmarks, 3]
        gt = data.y.view(-1, 3).to(device)
        
        optim.zero_grad()
        
        # pred_flat (B*K, 3) or (K, 3) depending on batch size. 
        pred_flat = model(data)
        
        # Denormalize for loss calculation (Practical approach for real-world units)
        scale = data.scale.repeat_interleave(17, dim=0).to(device)
        centroid = data.centroid.repeat_interleave(17, dim=0).to(device)
        
        pred = pred_flat * scale + centroid
        gt_real = gt * scale + centroid
        
        loss = criterion(pred, gt_real)
        loss.backward()
        optim.step()
        running_loss += loss.item()
    return running_loss / len(loader)

def evaluate(model, loader, device, print_per_landmark=False):
    model.eval()
    total_med = 0.0
    total_med_per_landmark = torch.zeros(17)
    count = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            gt_normalized = data.y.view(-1, 3).to(device)
            pred_normalized = model(data)
            
            # Denormalize predictions and ground truth
            scale = data.scale.repeat_interleave(17, dim=0).to(device)
            centroid = data.centroid.repeat_interleave(17, dim=0).to(device)
            
            pred_true = pred_normalized * scale + centroid
            gt_true = gt_normalized * scale + centroid
            
            # Compute MED in true coordinates
            med = mean_euclidean_distance(pred_true, gt_true)
            total_med += med
            
            # Compute per-landmark distances
            if print_per_landmark:
                per_lm_dist = torch.norm(pred_true - gt_true, dim=-1).cpu()  # (17,)
                total_med_per_landmark += per_lm_dist
            
            count += 1
    
    avg_med = total_med / count if count > 0 else 0.0
    
    if print_per_landmark and count > 0:
        avg_per_lm = total_med_per_landmark / count
        print("\n--- Per-Landmark MED (averaged across samples) ---")
        for i, dist in enumerate(avg_per_lm):
            print(f"Landmark {i+1:2d}: {dist:.6f}")
        print(f"Overall MED: {avg_med:.6f}\n")
    
    return avg_med

# ------------------------ Main ------------------------

if __name__ == '__main__':
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=r'D:\Kfir\data_for_point_detection_larger')
    parser.add_argument('--epochs', type=int, default=250)
    parser.add_argument('--batch', type=int, default=1) 
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    
    # Single Parameters (formerly HPT Grid)
    parser.add_argument('--use_refinement', action='store_true', default=False, help='Use attention refinement')
    parser.add_argument('--use_hks', action='store_true', default=True, help='Use HKS features')
    parser.add_argument('--use_curvature', action='store_true', default=True, help='Use Curvature features')
    parser.add_argument('--weighted_graph', action='store_true', default=True, help='Use edge attributes in GAT')
    parser.add_argument('--seg_emb_dim', type=int, default=8)
    parser.add_argument('--hidden_dim', type=int, default=192)
    parser.add_argument('--top_k', type=int, default=50)
    
    args = parser.parse_args()
    print(args)

    # 1. Dataset Setup
    # Initialize without normalization first to get counts
    ds_temp = FiveSegmentMeshDataset(args.data, normalize=False)
    n = len(ds_temp)
    print(f'Loaded {n} samples')

    # Compute splits
    n_test = max(1, n // 5)
    n_val = max(1, (n - n_test) // 6)
    n_train = n - n_val - n_test
    
    print(f'Data split: {n_train} train, {n_val} validation, {n_test} test')
    
    train_indices = list(range(0, n_train))
    val_indices = list(range(n_train, n_train + n_val))
    test_indices = list(range(n_train + n_val, n))
    
    # Create datasets with specified features
    ds_full = FiveSegmentMeshDataset(
        args.data, 
        normalize=True, 
        use_hks=args.use_hks, 
        use_curvature=args.use_curvature
    )
    
    train_ds = Subset(ds_full, train_indices)
    val_ds = Subset(ds_full, val_indices)
    test_ds = Subset(ds_full, test_indices)

    print("\n--- Training Set Folders ---")
    train_folders = [os.path.basename(ds_full.samples[i]) for i in train_indices]
    print(', '.join(train_folders))

    print("\n--- Validation Set Folders ---")
    val_folders = [os.path.basename(ds_full.samples[i]) for i in val_indices]
    print(', '.join(val_folders))

    print("\n--- Test Set Folders ---")
    test_folders = [os.path.basename(ds_full.samples[i]) for i in test_indices]
    print(', '.join(test_folders))
    
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    device = torch.device(args.device)
    print(f'\nUsing device: {device}')

    # 2. Calculate In-Channels based on args
    in_channels = 6 # pos(3) + norm(3)
    if args.use_curvature: in_channels += 1
    if args.use_hks: in_channels += 3
    
    print(f"Input Channels: {in_channels} (HKS={args.use_hks}, Curv={args.use_curvature})")

    # 3. Model Init
    model = ImprovedSpatialSoftmaxRegressor(
        in_channels=in_channels,
        seg_emb_dim=args.seg_emb_dim,
        hidden_dim=args.hidden_dim,
        num_landmarks=17,
        top_k=args.top_k,
        use_edge_attr=args.weighted_graph,
        use_refinement=args.use_refinement
    ).to(device)
    
    print(sum(p.numel() for p in model.parameters()), 'total parameters')
    
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # 4. Training
    save_dir = 'models_saves'
    os.makedirs(save_dir, exist_ok=True)
    best_model_path = os.path.join(save_dir, f'best_ImprovedReg_single_{n}.pth')
    
    best_val = 1e9
    
    # for epoch in range(1, args.epochs + 1):
    #     train_loss = train_one_epoch(model, train_loader, optim, device)
    #     val_med = evaluate(model, val_loader, device)
        
    #     print(f'Epoch {epoch:03d}: train_loss={train_loss:.6f} val_MED={val_med:.6f}')
        
    #     if val_med < best_val:
    #         best_val = val_med
    #         torch.save({
    #             'model_state_dict': model.state_dict(),
    #             'args': args
    #         }, best_model_path)

    # print('Training finished. Best val MED:', best_val)  # Best val MED: 2.072536826133728

    # 5. Testing
    checkpoint = torch.load(best_model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print("\nRunning evaluation on Test Set...")
    test_med = evaluate(model, test_loader, device, print_per_landmark=True)
    print(f'Test MED: {test_med:.6f}')