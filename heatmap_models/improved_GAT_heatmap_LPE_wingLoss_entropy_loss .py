import os
import glob
import pickle
import numpy as np
from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GATv2Conv, MLP, AttentionalAggregation as GlobalAttention, LayerNorm
import torch_geometric as pyg
from tqdm import tqdm
import trimesh
from stl import mesh
from sklearn.neighbors import KNeighborsClassifier
from torch_geometric.transforms import AddLaplacianEigenvectorPE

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
    """Create undirected edge_index (2, E) from faces (F,3)"""
    edges = []
    for a, b, c in faces:
        edges.append((a, b))
        edges.append((b, a))
        edges.append((a, c))
        edges.append((c, a))
        edges.append((b, c))
        edges.append((c, b))
    edges = np.array(edges, dtype=np.int64)
    edges = np.unique(edges, axis=0)
    edge_index = torch.from_numpy(edges.T).contiguous()
    return edge_index


def compute_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    V = vertices.shape[0]
    normals = np.zeros((V, 3), dtype=np.float32)
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    for i, f in enumerate(faces):
        normals[f[0]] += fn[i]
        normals[f[1]] += fn[i]
        normals[f[2]] += fn[i]
    norms = np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
    normals = normals / norms
    return normals

# ------------------------ Dataset ------------------------

class FiveSegmentMeshDataset(Dataset):
    """
    Dataset with optional global normalization statistics.
    If norm_mean and norm_std are provided, uses those for normalization.
    Otherwise, normalizes each sample individually (old behavior).
    """

    def __init__(self, root: str, transform=None, normalize: bool = True, 
                 cache_knn: bool = True, norm_mean: Optional[np.ndarray] = None,
                 norm_std: Optional[np.ndarray] = None, laplacian_pe_k: int = 10):
        super().__init__()
        self.root = root
        self.samples = sorted([d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d) and
                               os.path.exists(os.path.join(d, 'F.mrk.json'))])
        self.transform = transform
        self.normalize = normalize
        self.cache_knn = cache_knn
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.laplacian_pe_k = laplacian_pe_k
        self.cache = {}
        
        # Flag to indicate if using global normalization
        self.use_global_norm = (norm_mean is not None) and (norm_std is not None)

    def __len__(self):
        return len(self.samples)

    def _get_knn_model(self, sample_dir: str):
        """Load or create KNN model for segment labeling"""
        cache_path = os.path.join(sample_dir, 'knn_model_cache.pkl')
        
        if self.cache_knn and os.path.exists(cache_path):
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        
        X = []
        y = []
        for i in range(1, 6):
            seg_path = os.path.join(sample_dir, 'auto_segmentation_registered-models', f'Segment_{i}.stl')
            if not os.path.exists(seg_path):
                raise FileNotFoundError(f'{seg_path} not found')
            
            segment_mesh = mesh.Mesh.from_file(seg_path)
            segment_vertices = segment_mesh.vectors.reshape(-1, 3)
            unique_vertices = np.unique(segment_vertices, axis=0)
            X.extend(unique_vertices)
            y.extend([i] * len(unique_vertices))
        
        X = np.array(X)
        y = np.array(y)
        
        model = KNeighborsClassifier(n_neighbors=1)
        model.fit(X, y)
        
        if self.cache_knn:
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            with open(cache_path, 'wb') as f:
                pickle.dump(model, f)
        
        return model

    def _load_binary_mesh(self, mesh_path: str):
        """Load the binary segmentation mesh"""
        my_mesh = mesh.Mesh.from_file(mesh_path)
        all_vertices = my_mesh.vectors.reshape(-1, 3)
        unique_vertices, indices = np.unique(all_vertices, axis=0, return_inverse=True)
        faces = indices.reshape(-1, 3)
        return unique_vertices.astype(np.float32), faces.astype(np.int64)

    def __getitem__(self, idx: int):

        if idx in self.cache:
            return self.cache[idx]

        sample_dir = self.samples[idx]
        
        binary_mesh_path = os.path.join(sample_dir, 'binary_segmentation.stl')
        if not os.path.exists(binary_mesh_path):
            raise FileNotFoundError(f'{binary_mesh_path} not found')
        
        verts, faces = self._load_binary_mesh(binary_mesh_path)
        
        knn_model = self._get_knn_model(sample_dir)
        vertex_labels = knn_model.predict(verts)
        
        lm_p = os.path.join(sample_dir, 'landmarks.npy')
        if not os.path.exists(lm_p):
            raise FileNotFoundError(f'{lm_p} not found')
        landmarks = np.load(lm_p).astype(np.float32)

        # Normalization
        if self.normalize:
            if self.use_global_norm:
                # Use global statistics
                verts = (verts - self.norm_mean) / self.norm_std
                landmarks = (landmarks - self.norm_mean) / self.norm_std
                # Store normalization params for potential denormalization
                scale = self.norm_std
                centroid = self.norm_mean
            else:
                # Use per-sample normalization (original behavior)
                centroid = verts.mean(axis=0, keepdims=True)
                scale = np.max(np.linalg.norm(verts - centroid, axis=1))
                if scale < 1e-9:
                    scale = 1.0
                verts = (verts - centroid) / scale
                landmarks = (landmarks - centroid) / scale
        else:
            scale = np.ones(3, dtype=np.float32)
            centroid = np.zeros((1, 3), dtype=np.float32)

        # Compute vertex normals
        normals = compute_vertex_normals(verts, faces)
        
        # Build node features: [x, y, z, nx, ny, nz]
        node_features = np.concatenate([verts, normals], axis=1).astype(np.float32)
        
        # Build edge index from faces
        edge_index = build_edge_index_from_faces(faces)
        
        # Segment pointer
        seg_ptr = vertex_labels - 1
        
        data = Data(
            x=torch.from_numpy(node_features),
            edge_index=edge_index,
            seg_ptr=torch.from_numpy(seg_ptr.astype(np.int64)),
            y=torch.from_numpy(landmarks).view(-1)
        )

        transform = AddLaplacianEigenvectorPE(k=self.laplacian_pe_k, attr_name='laplacian_pe')
        data = transform(data)

        data.scale = torch.from_numpy(scale.astype(np.float32)) if isinstance(scale, np.ndarray) else torch.tensor([scale] * 3, dtype=torch.float32)
        data.centroid = torch.from_numpy(centroid.astype(np.float32)).view(3)
        data.num_vertices = verts.shape[0]

        if idx not in self.cache:
            self.cache[idx] = data
        
        return data


# ------------------------ Model ------------------------

class ImprovedSpatialSoftmaxRegressor(nn.Module):
    def __init__(self, in_channels=6, laplacian_pe_k=10, seg_emb_dim=16, 
                 hidden_dim=192, num_landmarks=17, num_segments=5, top_k=50):
        super().__init__()
        
        # Richer segment embeddings
        self.seg_embedding = nn.Embedding(num_segments, seg_emb_dim)
        self.top_k = top_k
        self.reg_loss = None
        
        # Input projection with better capacity
        total_in_dim = in_channels + seg_emb_dim + laplacian_pe_k
        self.input_proj = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # Multi-scale graph processing with residual connections
        self.conv_blocks = nn.ModuleList([
            self._make_conv_block(hidden_dim, hidden_dim, heads=4),
            self._make_conv_block(hidden_dim, hidden_dim, heads=4),
            self._make_conv_block(hidden_dim, hidden_dim, heads=4),
            self._make_conv_block(hidden_dim, hidden_dim, heads=4),
        ])
        
        # Global context aggregation
        gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.global_pool = GlobalAttention(gate_nn)
        
        # Landmark-specific processing
        # Each landmark gets its own attention head
        self.landmark_queries = nn.Parameter(torch.randn(num_landmarks, hidden_dim))
        self.landmark_attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            batch_first=True
        )
        
        # Heatmap generation with better capacity
        self.heatmap_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 for concat with global
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, num_landmarks)
        )
        
        # Learnable temperature (constrained to positive)
        self.temperature_to_softplus = nn.Parameter(torch.ones(1) * 0)
        
        # Coordinate refinement network
        self.coord_refine = nn.Sequential(
            nn.Linear(3 + hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
            nn.Tanh()  # Bounded offset
        )
        
    def _make_conv_block(self, in_dim, out_dim, heads=4):
        return nn.ModuleDict({
            'conv': GATv2Conv(in_dim, out_dim // heads, heads=heads, 
                             concat=True, edge_dim=1, dropout=0.1),
            'norm': LayerNorm(out_dim),
            'skip': nn.Linear(in_dim, out_dim) if in_dim != out_dim else nn.Identity()
        })
    
    def forward(self, data: Data):
        x = data.x  # [V, 6]
        edge_index = data.edge_index
        edge_attr = data.edge_attr if hasattr(data, 'edge_attr') else None
        seg_ptr = data.seg_ptr.long()
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        # --- Feature Engineering ---
        seg_emb = self.seg_embedding(seg_ptr)
        x_in = torch.cat([x, seg_emb, data.laplacian_pe], dim=1)
        x = self.input_proj(x_in)
        
        # --- Multi-scale Graph Processing ---
        for block in self.conv_blocks:
            x_res = x
            x = block['conv'](x, edge_index, edge_attr=edge_attr)
            x = block['norm'](x, batch)
            x = F.gelu(x)
            x = x + block['skip'](x_res)
        
        # --- Global Context ---
        global_context = self.global_pool(x, batch)  # [B, hidden_dim]
        
        # Broadcast global context to all vertices
        global_broadcast = global_context[batch]  # [V, hidden_dim]
        x_enriched = torch.cat([x, global_broadcast], dim=1)
        
        # --- Heatmap Generation ---
        logits = self.heatmap_head(x_enriched)  # [V, K]
        
        # Temperature-controlled softmax
        temperature = F.softplus(self.temperature_to_softplus)
        weights = F.softmax(logits / temperature, dim=0)  # [V, K]
        self.reg_loss = -torch.mean(torch.sum(weights * torch.log(weights + 1e-9), dim=0))
        
        # --- Spatial Soft-argmax ---
        coords_xyz = data.x[:, :3]  # [V, 3]
        pred_coords = torch.matmul(weights.t(), coords_xyz)  # [K, 3]
        
        # --- Coordinate Refinement ---
        # Query-based refinement for each landmark
        landmark_queries = self.landmark_queries.unsqueeze(0)  # [1, K, D]
        
        # Use top-weighted vertices as keys/values for each landmark
        top_k = min(self.top_k, x.size(0))
        refined_coords = []
        
        for k in range(pred_coords.size(0)):
            # Get top vertices for this landmark
            top_weights, top_indices = torch.topk(weights[:, k], top_k)
            top_features = x[top_indices]  # [top_k, D]
            
            # Attention between landmark query and top features
            query = landmark_queries[:, k:k+1, :]  # [1, 1, D]
            attn_out, _ = self.landmark_attention(
                query, 
                top_features.unsqueeze(0), 
                top_features.unsqueeze(0)
            )  # [1, 1, D]
            
            # Refine coordinate
            coord_input = torch.cat([pred_coords[k:k+1], attn_out.squeeze(0)], dim=1)
            offset = self.coord_refine(coord_input) * 0.1  # Small bounded offset
            refined_coords.append(pred_coords[k:k+1] + offset)
        
        refined_coords = torch.cat(refined_coords, dim=0)  # [K, 3]
        
        return refined_coords

# ------------------------ Losses & metrics ------------------------

# def coord_loss(pred: torch.Tensor, gt: torch.Tensor):
#     return F.smooth_l1_loss(pred, gt, reduction='mean')


# def projection_penalty(pred: torch.Tensor, vertex_union: torch.Tensor):
#     if pred.dim() == 3:
#         B = pred.size(0)
#         penalties = []
#         for b in range(B):
#             d = torch.cdist(pred[b], vertex_union)
#             min_d2, _ = d.min(dim=1)
#             penalties.append((min_d2 ** 2).mean())
#         return torch.stack(penalties).mean()
#     else:
#         d = torch.cdist(pred, vertex_union)
#         min_d2, _ = d.min(dim=1)
#         return (min_d2 ** 2).mean()

class WingLoss(nn.Module):
    def __init__(self, omega=1, epsilon=2):
        super(WingLoss, self).__init__()
        self.omega = omega
        self.epsilon = epsilon
        # Precompute constant C to ensure continuity
        self.C = self.omega - self.omega * np.log(1 + self.omega / self.epsilon)

    def forward(self, pred, target):
        y = target
        y_hat = pred
        delta_y = (y - y_hat).abs()

        # Case 1: Small errors (Non-linear log section)
        # Used when error < omega
        mask_small = delta_y < self.omega
        loss_small = self.omega * torch.log(1 + delta_y[mask_small] / self.epsilon)

        # Case 2: Large errors (Linear L1-like section)
        # Used when error >= omega
        mask_large = ~mask_small
        loss_large = delta_y[mask_large] - self.C

        return (loss_small.sum() + loss_large.sum()) / len(pred)


def mean_euclidean_distance(pred: torch.Tensor, gt: torch.Tensor):
    d = torch.norm(pred - gt, dim=-1)
    return d.mean().item()

# ------------------------ Training loop ------------------------

def train_one_epoch(model, loader, optim, device): #, proj_lambda=0.5):
    model.train()
    running_loss = 0.0
    criterion = WingLoss()
    for data in loader:
        data = data.to(device)
        # Ensure gt matches the shape [Num_Landmarks, 3]
        gt = data.y.view(-1, 3).to(device)
        
        optim.zero_grad()
        
        # We need the intermediate logits/weights for auxiliary loss (optional but recommended)
        # For now, using just the output is robust enough:
        pred_flat = model(data)
        pred = pred_flat.view(-1, 3) * data.scale.to(device) + data.centroid.to(device)
        gt = gt * data.scale.to(device) + data.centroid.to(device)
        
        # 1. Coordinate Loss (MSE/L1)
        loss_c = criterion(pred, gt)
        
        # 2. (Optional) Surface Penalties are barely needed now because
        # the prediction is literally a weighted sum of mesh vertices.
        # It physically cannot be far from the surface.
        if epoch % 25 == 0 and epoch > 0:
            print(f"Reg Loss: {model.reg_loss.item():.6f}")
            print(f"Coord Loss: {loss_c.item():.6f}")
        loss = loss_c + 0.05 * model.reg_loss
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
            scale = data.scale.to(device)  # (3,)
            centroid = data.centroid.to(device)  # (3,)
            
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
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, help='root folder containing sample_* folders',
                        default=r'D:\Kfir\data_for_point_detection_larger')
    parser.add_argument('--epochs', type=int, default=250)
    parser.add_argument('--batch', type=int, default=1)
    parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--laplacian_pe_k', type=int, default=20)
    args = parser.parse_args()

    # First, create dataset without normalization to get sample count
    ds_temp = FiveSegmentMeshDataset(args.data, normalize=False, laplacian_pe_k=args.laplacian_pe_k)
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
    
    # # Compute global normalization statistics from training set
    # print("\nComputing global normalization statistics from training set...")
    # norm_mean, norm_std = compute_global_normalization_stats(args.data, train_indices)
    # print(f"Normalization mean: {norm_mean}")
    # print(f"Normalization std: {norm_std}")
    
    # Create datasets with global normalization
    train_ds = FiveSegmentMeshDataset(args.data, normalize=True, laplacian_pe_k=args.laplacian_pe_k)
    val_ds = FiveSegmentMeshDataset(args.data, normalize=True, laplacian_pe_k=args.laplacian_pe_k)
    test_ds = FiveSegmentMeshDataset(args.data, normalize=True, laplacian_pe_k=args.laplacian_pe_k)
    
    # Create subsets
    train_ds = torch.utils.data.Subset(train_ds, train_indices)
    val_ds = torch.utils.data.Subset(val_ds, val_indices)
    test_ds = torch.utils.data.Subset(test_ds, test_indices)

    print("\n--- Training Set Folders ---")
    train_folders = [os.path.basename(train_ds.dataset.samples[i]) for i in train_ds.indices]
    print(', '.join(train_folders))

    print("\n--- Validation Set Folders ---")
    val_folders = [os.path.basename(val_ds.dataset.samples[i]) for i in val_ds.indices]
    print(', '.join(val_folders))

    print("\n--- Test Set Folders ---")
    test_folders = [os.path.basename(test_ds.dataset.samples[i]) for i in test_ds.indices]
    print(', '.join(test_folders))
    
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    device = torch.device(args.device)
    print(f'\nUsing device: {device}')

    model = ImprovedSpatialSoftmaxRegressor(in_channels=6, laplacian_pe_k=args.laplacian_pe_k, seg_emb_dim=16, hidden_dim=192, num_landmarks=17)
    model = model.to(device)
    print(sum(p.numel() for p in model.parameters()), 'total parameters')
    
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    best_val = 1e9
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optim, device)
        val_med = evaluate(model, val_loader, device)
        print(f'Epoch {epoch:03d}: train_loss={train_loss:.6f} val_MED={val_med:.6f}')
        if val_med < best_val:
            best_val = val_med
            torch.save({
                'model_state_dict': model.state_dict(),
                # 'norm_mean': norm_mean,
                # 'norm_std': norm_std
            }, f'models_saves/best_impGAT_heatmap_LPE_wingLoss_entropy_loss_regressor_{n}.pth')

    print('Training finished. Best val MED:', best_val)  # Best val MED: 2.3039448857307434

    checkpoint = torch.load(f'models_saves/best_impGAT_heatmap_LPE_wingLoss_entropy_loss_regressor_{n}.pth', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_med = evaluate(model, test_loader, device, print_per_landmark=True)
    print(f'Test MED: {test_med:.6f}')


# --- Per-Landmark MED (averaged across samples) ---
# Landmark  1: 2.055510
# Landmark  2: 2.022248
# Landmark  3: 3.143656
# Landmark  4: 1.806217
# Landmark  5: 4.053306
# Landmark  6: 6.785998
# Landmark  7: 3.604908
# Landmark  8: 3.375145
# Landmark  9: 1.597090
# Landmark 10: 2.882077
# Landmark 11: 3.540488
# Landmark 12: 3.975725
# Landmark 13: 2.570523
# Landmark 14: 1.086728
# Landmark 15: 1.868095
# Landmark 16: 1.459122
# Landmark 17: 0.230288
# Overall MED: 2.709243

# Test MED: 2.709243