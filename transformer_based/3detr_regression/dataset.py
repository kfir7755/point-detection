## transformer_based/dataset.py
import torch
import os
import glob
import pickle
import numpy as np
import trimesh  # Added dependency
from typing import Optional
from torch.utils.data import Dataset
from torch_geometric.data import Data
from sklearn.neighbors import KNeighborsClassifier
from stl import mesh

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
    Dataset with optional global normalization statistics and Curvature features.
    """

    def __init__(self, root: str, transform=None, normalize: bool = True, 
                 cache_knn: bool = True, norm_mean: Optional[np.ndarray] = None,
                 norm_std: Optional[np.ndarray] = None, curvature_type: str = 'mean'):
        super().__init__()
        self.root = root
        self.samples = sorted([d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d) and
                               os.path.exists(os.path.join(d, 'F.mrk.json'))])
        self.transform = transform
        self.normalize = normalize
        self.cache_knn = cache_knn
        self.norm_mean = norm_mean
        self.norm_std = norm_std
        self.curvature_type = curvature_type # Store user preference
        self.cache = {}
        
        # Flag to indicate if using global normalization
        self.use_global_norm = (norm_mean is not None) and (norm_std is not None)

    def __len__(self):
        return len(self.samples)

    def _get_knn_model(self, sample_dir: str):
        """Load or create KNN model for segment labeling"""
        cache_path = os.path.join(sample_dir, 'global_norm_knn_model_cache.pkl')
        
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

    def _compute_curvature(self, vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
        """
        Computes discrete curvature using trimesh based on user-provided logic.
        Returns array of shape (N, 1).
        """
        # Create Trimesh object
        t_mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)

        # 3. Determine Radius
        # Heuristic: Use 5 times the average edge length
        edges = t_mesh.edges_unique_length
        avg_edge = np.mean(edges)
        radius = avg_edge * 5.0
        # Optional: Debug print, usually commented out for Dataloader efficiency
        # print(f"Auto-calculated radius: {radius:.4f} (based on avg edge len {avg_edge:.4f})")

        # 4. Compute Curvature
        if self.curvature_type == 'mean':
            curvature_values = trimesh.curvature.discrete_mean_curvature_measure(
                t_mesh, t_mesh.vertices, radius
            )
        elif self.curvature_type == 'gaussian':
            curvature_values = trimesh.curvature.discrete_gaussian_curvature_measure(
                t_mesh, t_mesh.vertices, radius
            )
        else:
            raise ValueError("curvature_type must be 'mean' or 'gaussian'")

        # 5. Normalize and Tanh
        curvature_values = np.array(curvature_values)
        
        # Handle potential NaNs (Safety measure for practical DL)
        curvature_values = np.nan_to_num(curvature_values, nan=0.0)

        std_val = np.std(curvature_values)
        if std_val < 1e-9: 
            std_val = 1.0 # Avoid division by zero on flat planes
            
        curvature_values = (curvature_values - np.mean(curvature_values)) / std_val
        curvature_values = np.tanh(curvature_values)
        
        return curvature_values.reshape(-1, 1).astype(np.float32)

    def __getitem__(self, idx: int):

        if idx in self.cache:
            return self.cache[idx]

        sample_dir = self.samples[idx]
        
        binary_mesh_path = os.path.join(sample_dir, 'simplified_mesh.stl')
        if not os.path.exists(binary_mesh_path):
            raise FileNotFoundError(f'{binary_mesh_path} not found')
        
        verts, faces = self._load_binary_mesh(binary_mesh_path)
        
        curvature_feat = self._compute_curvature(verts, faces)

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
        
        # Build node features: [x, y, z, nx, ny, nz, curvature]
        node_features = np.concatenate([verts, normals, curvature_feat], axis=1).astype(np.float32)
        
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


        data.scale = torch.from_numpy(scale.astype(np.float32)) if isinstance(scale, np.ndarray) else torch.tensor([scale] * 3, dtype=torch.float32)
        data.centroid = torch.from_numpy(centroid.astype(np.float32)).view(3)
        data.num_vertices = verts.shape[0]

        if idx not in self.cache:
            self.cache[idx] = data
        
        return data
    
    @staticmethod
    def compute_global_normalization(subset: torch.utils.data.Subset):
        """Compute global mean and std from a subset of the dataset"""
        all_verts = []
        for data in subset:
            verts = data.x[:, :3].numpy()
            all_verts.append(verts)
        all_verts = np.vstack(all_verts)
        norm_mean = all_verts.mean(axis=0)
        norm_std = all_verts.std(axis=0)
        return norm_mean.astype(np.float32), norm_std.astype(np.float32)