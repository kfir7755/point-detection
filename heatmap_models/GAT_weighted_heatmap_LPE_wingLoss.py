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
from torch_geometric.nn import GATv2Conv, MLP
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
        self.cache_laplacian = {}
        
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
        if idx in self.cache_laplacian:
            data.laplacian_pe = self.cache_laplacian[idx]
        else:
            transform = AddLaplacianEigenvectorPE(k=self.laplacian_pe_k, attr_name='laplacian_pe')
            data = transform(data)
            self.cache_laplacian[idx] = data.laplacian_pe

        verts = torch.from_numpy(verts)
        row, col = data.edge_index

        # 1. Calculate Relative Cartesian Coordinates (Direction)
        # Shape: [num_edges, 3]
        cartesian = verts[row] - verts[col]

        # 2. Calculate Euclidean Distance (Magnitude)
        # Shape: [num_edges, 1]
        dist = torch.norm(cartesian, p=2, dim=-1).view(-1, 1)

        # 3. Concatenate to form Edge Attributes
        # Shape: [num_edges, 4]
        data.edge_attr = torch.cat([cartesian, dist], dim=-1)

        data.scale = torch.from_numpy(scale.astype(np.float32)) if isinstance(scale, np.ndarray) else torch.tensor([scale] * 3, dtype=torch.float32)
        data.centroid = torch.from_numpy(centroid.astype(np.float32)).view(3)
        data.num_vertices = verts.shape[0]


        
        return data


# ------------------------ Model ------------------------

class SpatialSoftmaxRegressor(nn.Module):
    def __init__(self, in_channels=6, laplacian_pe_k=10, seg_emb_dim=8, hidden_dim=128, num_landmarks=17):
        super().__init__()
        
        # 1. Feature Expansion
        total_in_dim = in_channels + seg_emb_dim + laplacian_pe_k
        self.seg_embedding = nn.Embedding(5, seg_emb_dim)
        
        self.pre_mlp = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )

        # 2. Backbone: GATv2 is generally superior to GCN for specific node attention
        # We keep the graph structure to diffuse info, but we don't pool yet.
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True, edge_dim=4)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True, edge_dim=4)
        self.conv3 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True, edge_dim=4)
        
        # Residual connection helper
        self.skip = nn.Linear(hidden_dim, hidden_dim)

        # 3. The Heatmap Head
        # Output: [Num_Vertices, Num_Landmarks]
        # Essentially: "What is the probability that Landmark K is at Vertex V?"
        self.heatmap_head = MLP(
            channel_list=[hidden_dim, hidden_dim, num_landmarks],
            dropout=0.1
        )
        
        # Learnable temperature for softmax (optional, but helps sharpen/smooth peaks)
        self.temperature = nn.Parameter(torch.ones(1) * 0.5)

    def forward(self, data: Data):
        x = data.x
        edge_index = data.edge_index
        edge_attr = data.edge_attr
        seg_ptr = data.seg_ptr.to(torch.long)
        
        # --- Feature Eng ---
        seg_emb = self.seg_embedding(seg_ptr)
        x = torch.cat([x, seg_emb, data.laplacian_pe], dim=1)
        x = self.pre_mlp(x)
        
        # --- Backbone (Graph Processing) ---
        # Standard ResNet-style graph blocks
        x_in = x
        x = self.conv1(x, edge_index, edge_attr=edge_attr)
        x = F.elu(x)
        x = self.conv2(x, edge_index, edge_attr=edge_attr)
        x = F.elu(x)
        x = self.conv3(x, edge_index, edge_attr=edge_attr) 
        x = x + self.skip(x_in) # Residual
        
        # --- Dense Heatmap Prediction ---
        # logits shape: [Num_Vertices, Num_Landmarks]
        logits = self.heatmap_head(x)
        
        # --- Spatial Softmax Aggregation ---
        # We want to softmax over the vertices (dim 0) for each landmark (dim 1)
        # However, data.batch is likely needed if batch_size > 1 to mask correctly.
        # Since your code sets batch_size=1 in the snippet, we assume single mesh per forward.
        
        # 1. Compute probabilities
        weights = F.softmax(logits / self.temperature, dim=0)  # [V, K]
        
        # 2. Extract coordinates via weighted average
        # coords: [V, 3]
        # weights: [V, K]
        # Result: [K, 3] -> Transpose weights to [K, V] then matmul
        pred_coords = torch.matmul(weights.t(), data.x[:, :3])
        
        # Flatten for compatibility with your loss [K*3]
        return pred_coords.view(-1,3)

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
        
        loss = loss_c 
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

    model = SpatialSoftmaxRegressor(in_channels=6, laplacian_pe_k=args.laplacian_pe_k, seg_emb_dim=12, hidden_dim=128, num_landmarks=17)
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
            }, f'models_saves/best_GAT_weighted_heatmap_LPE_wingLoss_regressor_{n}.pth')

    print('Training finished. Best val MED:', best_val)  # Best val MED: 2.474236011505127

    checkpoint = torch.load(f'models_saves/best_GAT_weighted_heatmap_LPE_wingLoss_regressor_{n}.pth', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_med = evaluate(model, test_loader, device, print_per_landmark=True)
    print(f'Test MED: {test_med:.6f}')

# --- Per-Landmark MED (averaged across samples) ---
# Landmark  1: 1.015794
# Landmark  2: 3.724813
# Landmark  3: 3.597364
# Landmark  4: 1.880695
# Landmark  5: 5.792949
# Landmark  6: 8.279756
# Landmark  7: 3.682238
# Landmark  8: 2.285925
# Landmark  9: 0.705709
# Landmark 10: 1.533889
# Landmark 11: 2.157026
# Landmark 12: 1.520981
# Landmark 13: 1.132444
# Landmark 14: 1.112347
# Landmark 15: 0.701080
# Landmark 16: 0.551280
# Landmark 17: 0.431969
# Overall MED: 2.359192

# Test MED: 2.359192