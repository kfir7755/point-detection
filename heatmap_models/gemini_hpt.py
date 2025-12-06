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
        # Create trimesh object
        mesh_obj = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        # discrete_mean_curvature_measure returns (V,)
        curvature = trimesh.curvature.discrete_mean_curvature_measure(mesh_obj, vertices, 1.0)
        # Normalize roughly using tanh to avoid extreme values
        curvature = np.tanh(curvature) 
        return curvature.reshape(-1, 1).astype(np.float32)
    except Exception:
        # Fallback
        return np.zeros((vertices.shape[0], 1), dtype=np.float32)

def compute_hks_autoscale(vertices: np.ndarray, faces: np.ndarray, k: int = 16, t_list=[0.1, 0.01, 0.001]) -> np.ndarray:
    """Compute HKS using Shift-Invert solver for stability on disconnected/small meshes."""
    V = vertices.shape[0]
    edge_index = build_edge_index_from_faces(faces)
    
    # 1. Laplacian
    L = pyg.utils.get_laplacian(edge_index, normalization='sym', num_nodes=V)
    L_sparse = sp.coo_matrix((L[1].numpy().astype(np.float32), 
                              (L[0][0].numpy(), L[0][1].numpy())), shape=(V, V))

    # 2. Eigen Decomposition (Shift-Invert to find smallest magnitude)
    try:
        # sigma=1e-6 focus search near 0. which='LM' on inverse finds values near sigma.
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
        
    hks = np.stack(hks_features, axis=1) # (V, len(t_list))
    
    if hks.max() > 1e-9:
        hks = hks / hks.max()
        
    return hks.astype(np.float32)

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
        
        # Feature flags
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

        # 1. Compute Geometric Features (Before Normalization often better for curvature/HKS, 
        # but here we compute them on raw mesh)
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
        # Base: Pos (3) + Normal (3) = 6
        feats_list = [verts, compute_vertex_normals(verts, faces)] 
        
        if self.use_curvature and curv is not None:
            feats_list.append(curv) # +1
            
        if self.use_hks and hks is not None:
            feats_list.append(hks) # +3
            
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

        # Store scalers
        data.scale = torch.from_numpy(scale.astype(np.float32)).view(1, 3) if isinstance(scale, np.ndarray) else torch.tensor([scale]*3, dtype=torch.float32).view(1, 3)
        data.centroid = torch.from_numpy(centroid.astype(np.float32)).view(1, 3)
        
        # Cache only if memory permits (N=33 is fine)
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
        
        # In dimensions: geometric features + seg embedding (removed Laplacian PE)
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
        
        # Global context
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

        # Refinement Modules (Only initialized if needed, but safe to keep)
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
        x_in = torch.cat([x, seg_emb], dim=1) # No LPE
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
            
            # --- Refinement Block ---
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
                # No refinement, just return expectation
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

def train_one_epoch(model, loader, optim, device, criterion):
    model.train()
    running_loss = 0.0
    for data in loader:
        data = data.to(device)
        optim.zero_grad()
        
        scale_expanded = data.scale.repeat_interleave(17, dim=0).to(device)
        centroid_expanded = data.centroid.repeat_interleave(17, dim=0).to(device)
        
        gt = data.y.view(-1, 3).to(device)
        gt_real_world = gt * scale_expanded + centroid_expanded
        
        pred_normalized = model(data) 
        pred_real_world = pred_normalized * scale_expanded + centroid_expanded
        
        loss = criterion(pred_real_world, gt_real_world)
        loss.backward()
        optim.step()
        running_loss += loss.item()
    return running_loss / len(loader)

def evaluate(model, loader, device):
    model.eval()
    total_med = 0.0
    count = 0
    with torch.no_grad():
        for data in loader:
            data = data.to(device)
            scale_expanded = data.scale.repeat_interleave(17, dim=0).to(device)
            centroid_expanded = data.centroid.repeat_interleave(17, dim=0).to(device)
            
            gt = data.y.view(-1, 3).to(device)
            gt_real_world = gt * scale_expanded + centroid_expanded
            
            pred = model(data)
            pred_real_world = pred * scale_expanded + centroid_expanded
            
            total_med += mean_euclidean_distance(pred_real_world, gt_real_world)
            count += 1
    return total_med / count if count > 0 else 0.0

# ------------------------ Hyperparameter Tuning ------------------------

class HyperParameterTuner:
    def __init__(self, data_root, output_dir, device, num_epochs=250):
        self.data_root = data_root
        self.output_dir = output_dir
        self.device = device
        self.num_epochs = num_epochs
        
        if os.path.exists(output_dir):
            print(f"Warning: {output_dir} exists. Remove it manually to run")
            # shutil.rmtree(output_dir)
        os.makedirs(output_dir, exist_ok=True)
        
        self.summary_file = os.path.join(output_dir, 'hpt_summary.csv')
        self.summary_data = []

    def get_consistent_splits(self):
        ds = FiveSegmentMeshDataset(self.data_root, normalize=False) 
        n = len(ds)
        indices = np.random.permutation(n)
        
        n_test = max(1, n // 5)
        n_val_old = max(1, (n - n_test) // 6)
        n_train = n - n_val_old - n_test
        
        train_idx = indices[:n_train]
        val_idx = indices[n_train:] 
        return train_idx, val_idx

    def run_grid_search(self, param_grid):
        train_idx, val_idx = self.get_consistent_splits()
        print(f"Splits fixed: Train={len(train_idx)}, Val (Combined)={len(val_idx)}")
        
        keys, values = zip(*param_grid.items())
        experiments = [dict(zip(keys, v)) for v in itertools.product(*values)]
        
        print(f"Total experiments to run: {len(experiments)}")
        
        for i, params in enumerate(experiments):
            exp_name = f"exp_{i+64:03d}"
            print(f"\n--- Starting {exp_name} ---")
            print(params)
            self.run_single_experiment(exp_name, params, train_idx, val_idx)
            
        df = pd.DataFrame(self.summary_data)
        df.sort_values(by='best_val_med', inplace=True)
        df.to_csv(self.summary_file, index=False)
        print(f"\nGrid Search Complete. Best configuration:\n{df.iloc[0]}")

    def run_single_experiment(self, exp_name, params, train_idx, val_idx):
        # 1. Init Dataset (Dataset determines input features)
        ds = FiveSegmentMeshDataset(self.data_root, normalize=True, 
                                    use_hks=params['use_hks'],
                                    use_curvature=params['use_curvature'])
        
        # Calculate In-Channels based on flags
        in_channels = 6 # pos(3) + norm(3)
        if params['use_curvature']: in_channels += 1
        if params['use_hks']: in_channels += 3
        
        train_ds = Subset(ds, train_idx)
        print('--- Training Set Folders ---')
        print([ds.samples[i] for i in train_idx])
        print
        val_ds = Subset(ds, val_idx)
        print('--- Validation Set Folders ---')
        print([ds.samples[i] for i in val_idx])
        
        train_loader = DataLoader(train_ds, batch_size=params['batch_size'], shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
        
        # 2. Init Model
        model = ImprovedSpatialSoftmaxRegressor(
            in_channels=in_channels,
            seg_emb_dim=params['seg_emb_dim'],
            hidden_dim=params['hidden_dim'],
            top_k=params['top_k'],
            use_edge_attr=params['weighted_graph'],
            use_refinement=params['use_refinement']
        ).to(self.device)
        
        optim = torch.optim.AdamW(model.parameters(), lr=params['lr'], weight_decay=1e-4)
        criterion = WingLoss()
        
        # 3. Training Loop
        exp_dir = os.path.join(self.output_dir, exp_name)
        os.makedirs(exp_dir, exist_ok=True)
        
        log_file = os.path.join(exp_dir, 'training_log.csv')
        params_file = os.path.join(exp_dir, 'params.json')
        with open(params_file, 'w') as f:
            json.dump(params, f, indent=4)
        best_model_path = os.path.join(exp_dir, 'best_model.pth')
        
        best_val_med = float('inf')
        epoch_logs = []
        
        start_time = time.time()
        
        for epoch in range(1, self.num_epochs + 1):
            ep_start = time.time()
            train_loss = train_one_epoch(model, train_loader, optim, self.device, criterion)
            val_med = evaluate(model, val_loader, self.device)
            ep_duration = time.time() - ep_start
            
            epoch_logs.append({
                'epoch': epoch,
                'train_loss': train_loss,
                'val_med': val_med,
                'time_sec': ep_duration
            })
            
            if val_med < best_val_med:
                best_val_med = val_med
                torch.save(model.state_dict(), best_model_path)
            
            if epoch % 10 == 0 or epoch == 1:
                print(f"\rEpoch {epoch}/{self.num_epochs} | Loss: {train_loss:.4f} | Val MED: {val_med:.4f}", end="")
        
        total_time = time.time() - start_time
        print(f"\nFinished {exp_name}. Best Val MED: {best_val_med:.4f}. Time: {total_time/60:.1f} min")
        
        pd.DataFrame(epoch_logs).to_csv(log_file, index=False)
        
        result = params.copy()
        result.update({
            'exp_name': exp_name,
            'best_val_med': best_val_med,
            'total_time_sec': total_time
        })
        self.summary_data.append(result)

# ------------------------ Main ------------------------

if __name__ == '__main__':
    
    # Grid Search Configuration
    # PARAM_GRID = {
    #     'batch_size': [4, 1],
    #     'use_refinement': [True, False],
    #     'use_hks': [True, False],
    #     'use_curvature': [True, False],
    #     'top_k': [20, 50],
    #     # 'lr': [5e-4, 1e-4],
    #     'lr': [1e-4],
    #     'weighted_graph': [True, False],
    #     'seg_emb_dim': [8], # [8, 16]
    #     'hidden_dim': [192]
    # }

    PARAM_GRID =  {
    "batch_size": [1],
    "use_refinement": [False],
    "use_hks": [True],
    "use_curvature": [True],
    "top_k": [50],
    "lr": [0.0001],
    "weighted_graph": [True],
    "seg_emb_dim": [8],
    "hidden_dim": [192]
}

    # NOTE: Total experiments = product of lengths. 
    # 2*2*2*2*2*2*1*2*1*1 = 64 experiments.
    
    DATA_PATH = r'D:\Kfir\data_for_point_detection_larger'
    SAVE_DIR = 'hpt_experiments'
    EPOCHS = 300 
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Starting Hyperparameter Tuning on {device}")
    
    tuner = HyperParameterTuner(DATA_PATH, SAVE_DIR, device, num_epochs=EPOCHS)
    tuner.run_grid_search(PARAM_GRID)