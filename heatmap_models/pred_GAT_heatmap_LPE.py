import os
import glob
import pickle
import numpy as np
from typing import List, Tuple, Optional
import json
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

    def __init__(self, root: str, files: List[str] = None, transform=None, normalize: bool = True, 
                 cache_knn: bool = True, norm_mean: Optional[np.ndarray] = None,
                 norm_std: Optional[np.ndarray] = None, laplacian_pe_k: int = 10):
        super().__init__()
        self.root = root
        if files is None:
                self.samples = sorted([d for d in glob.glob(os.path.join(root, '*'))])
                self.samples = [s for s in self.samples if os.path.exists(os.path.join(s, 'binary_segmentation.stl')) and 
                                                           os.path.exists(os.path.join(s, 'auto_segmentation_registered-models')) and 
                                                           all(os.path.exists(os.path.join(s, 'auto_segmentation_registered-models', f'Segment_{i}.stl')) for i in range(1,6)) and
                                                           not os.path.exists(os.path.join(r"\\MaromA-Nas\ComputersBackup\Marom - Shared\Kfir & Omer\data for omer", os.path.basename(s))) and
                                                           not os.path.exists(os.path.join(r"\\MaromA-Nas\ComputersBackup\Marom - Shared\Kfir & Omer\marked_by_omer_final", os.path.basename(s)))]
        else:
            self.samples = sorted([os.path.join(root, f) for f in files])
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
        
        # lm_p = os.path.join(sample_dir, 'landmarks.npy')
        # if not os.path.exists(lm_p):
        #     raise FileNotFoundError(f'{lm_p} not found')
        # landmarks = np.load(lm_p).astype(np.float32)

        # Normalization
        if self.normalize:
            if self.use_global_norm:
                # Use global statistics
                verts = (verts - self.norm_mean) / self.norm_std
                # landmarks = (landmarks - self.norm_mean) / self.norm_std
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
                # landmarks = (landmarks - centroid) / scale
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
            # y=torch.from_numpy(landmarks).view(-1)
        )
        if idx in self.cache_laplacian:
            data.laplacian_pe = self.cache_laplacian[idx]
        else:
            transform = AddLaplacianEigenvectorPE(k=self.laplacian_pe_k, attr_name='laplacian_pe')
            data = transform(data)
            self.cache_laplacian[idx] = data.laplacian_pe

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
        self.conv1 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True)
        self.conv2 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True)
        self.conv3 = GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, concat=True)
        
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
        seg_ptr = data.seg_ptr.to(torch.long)
        
        # --- Feature Eng ---
        seg_emb = self.seg_embedding(seg_ptr)
        x = torch.cat([x, seg_emb, data.laplacian_pe], dim=1)
        x = self.pre_mlp(x)
        
        # --- Backbone (Graph Processing) ---
        # Standard ResNet-style graph blocks
        x_in = x
        x = self.conv1(x, edge_index)
        x = F.elu(x)
        x = self.conv2(x, edge_index)
        x = F.elu(x)
        x = self.conv3(x, edge_index) 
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

# ------------------------ Save to JSON ------------------------

def save_points_to_json(points_array, file_path):
    """
    Saves a NumPy array of 3D points to a JSON file in the specified format.

    Args:
        points_array (np.ndarray): A NumPy array with shape (17, 3) containing the xyz coordinates.
        file_path (str): The path where the JSON file will be saved.
    """
    if points_array.shape != (17, 3):
        raise ValueError("Input array must have shape (17, 3)")

    # The main structure of the JSON file
    data = {
        "@schema": "https://raw.githubusercontent.com/slicer/slicer/master/Modules/Loadable/Markups/Resources/Schema/markups-schema-v1.0.3.json#",
        "markups": [
            {
                "type": "Fiducial",
                "coordinateSystem": "LPS",
                "coordinateUnits": "mm",
                "locked": False,
                "fixedNumberOfControlPoints": False,
                "labelFormat": "%N-%d",
                "lastUsedControlPointNumber": 17,
                "controlPoints": [],
                "measurements": [],
                "display": {
                    "visibility": True,
                    "opacity": 1.0,
                    "color": [0.4, 1.0, 1.0],
                    "selectedColor": [1.0, 0.5000076295109483, 0.5000076295109483],
                    "activeColor": [0.4, 1.0, 0.0],
                    "propertiesLabelVisibility": False,
                    "pointLabelsVisibility": True,
                    "textScale": 3.0,
                    "glyphType": "Sphere3D",
                    "glyphScale": 1.0,
                    "glyphSize": 5.0,
                    "useGlyphScale": True,
                    "sliceProjection": False,
                    "sliceProjectionUseFiducialColor": True,
                    "sliceProjectionOutlinedBehindSlicePlane": False,
                    "sliceProjectionColor": [1.0, 1.0, 1.0],
                    "sliceProjectionOpacity": 0.6,
                    "lineThickness": 0.2,
                    "lineColorFadingStart": 1.0,
                    "lineColorFadingEnd": 10.0,
                    "lineColorFadingSaturation": 1.0,
                    "lineColorFadingHueOffset": 0.0,
                    "handlesInteractive": False,
                    "translationHandleVisibility": True,
                    "rotationHandleVisibility": True,
                    "scaleHandleVisibility": True,
                    "interactionHandleScale": 3.0,
                    "snapMode": "toVisibleSurface"
                }
            }
        ]
    }

    # Populate the controlPoints list
    for i in range(17):
        point_data = {
            "id": str(i + 1),
            "label": f"F-{i + 1}",
            "description": "",
            "associatedNodeID": "",
            "position": points_array[i].tolist(),
            "orientation": [-1.0, -0.0, -0.0, -0.0, -1.0, -0.0, 0.0, 0.0, 1.0],
            "selected": True,
            "locked": False,
            "visibility": True,
            "positionStatus": "defined"
        }
        data["markups"][0]["controlPoints"].append(point_data)

    # Save the data to a JSON file
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=4)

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

    # test_set = ['__vs-84_MR_412-3_2022_03_02',
    #             '__vs-87_MR_631-7_2022_07_17',
    #             '__vs-91_MR_484-7_2022_09_08',
    #             '__vs-94_MR_547-4_2022_09_21', 
    #             '__vs-97_MR_805-4_2022_11_25', 
    #             '__vs-98_MR_935-2_2022_04_07']
    
    # test_ds = FiveSegmentMeshDataset(args.data, files=test_set, normalize=True, laplacian_pe_k=args.laplacian_pe_k)
    # test_ds = FiveSegmentMeshDataset(r"\\MaromA-Nas\ComputersBackup\Marom - Shared\Kfir & Omer\data for omer", normalize=True, laplacian_pe_k=args.laplacian_pe_k)
    test_ds = FiveSegmentMeshDataset(r"D:\Kfir\automatic_samples", normalize=True, laplacian_pe_k=args.laplacian_pe_k)

    device = torch.device(args.device)
    print(f'\nUsing device: {device}')

    model = SpatialSoftmaxRegressor(in_channels=6, laplacian_pe_k=args.laplacian_pe_k, seg_emb_dim=12, hidden_dim=128, num_landmarks=17)
    checkpoint = torch.load(f'models_saves/best_GAT_heatmap_LPE_regressor_33.pth', map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    for i in tqdm(range(len(test_ds))):
        data = test_ds[i]
        with torch.no_grad():
            pred = model(data.to(device))
        pred = pred.detach().cpu().numpy()
        
        # Undo normalization using the stored scale and centroid
        pred = pred * data.scale.detach().cpu().numpy() + data.centroid.detach().cpu().numpy()
        
        sample_dir = test_ds.samples[i]
        save_path = os.path.join(sample_dir, 'pred.mrk.json')
        save_points_to_json(pred, save_path)
    
    print(f"\nPredictions complete! Saved to pred.mrk.json files in each sample directory.")