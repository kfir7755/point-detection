import os
import trimesh
import glob
import numpy as np
import pickle
from torch.utils.data import Dataset
from sklearn.neighbors import KNeighborsClassifier
import torch
from stl import mesh


# In dataset.py or train.py

def calculate_mean_landmarks(dataset):
    """
    Iterates through the dataset to calculate the mean position 
    of each of the 17 landmarks.
    """
    print("Calculating mean landmarks from training data...")
    num_samples = len(dataset)
    # shape: [17, 3]
    cumulative_sum = torch.zeros(17, 3)
    
    # We iterate nicely to avoid loading everything into RAM at once
    for i in range(num_samples):
        # Unpack the tuple: (data, landmarks, vertices_mean, max_l2)
        _, lm, _, _ = dataset[i]
        cumulative_sum += lm
        
    mean_landmarks = cumulative_sum / num_samples
    print("Mean landmarks calculated.")
    return mean_landmarks # Shape [17, 3]


class FiveSegmentMeshDataset(Dataset):
    """
    Expects each sample directory to contain Segment_1.stl ... Segment_5.stl and landmarks.npy
    """

    def __init__(self, root: str, normalize: bool = True, cache_knn: bool = True):
        super().__init__()
        self.root = root
        self.samples = sorted([d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d) and
                               os.path.exists(os.path.join(d, 'F.mrk.json'))])
        self.normalize = normalize
        self.cache_knn = cache_knn
        self.cache = {}


    def __len__(self):
        return len(self.samples)

    # def _load_segment(self, seg_path: str):
    #     mesh = trimesh.load(seg_path, force='mesh')
    #     verts = np.asarray(mesh.vertices, dtype=np.float32)
    #     faces = np.asarray(mesh.faces, dtype=np.int64)
    #     return verts, faces

    def _get_knn_model(self, sample_dir: str, mean = 0, max_l2: float = 1.0):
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
            unique_vertices = (np.unique(segment_vertices, axis=0) - mean) / max_l2
            X.extend(unique_vertices)
            y.extend([i] * len(unique_vertices))
        
        X = np.array(X)
        y = np.array(y)
        
        model = KNeighborsClassifier(n_neighbors=1)
        model.fit(X, y)
        
        # if self.cache_knn:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(model, f)
        
        return model

    def __getitem__(self, idx: int):
        if idx in self.cache:
            return self.cache[idx]
        sample_dir = self.samples[idx]
        mesh = trimesh.load(os.path.join(sample_dir, "simplified_mesh_2048.stl"), force='mesh')
        assert mesh.vertices.shape[0] == 2048, f"Mesh has {mesh.vertices.shape[0]} vertices instead of 2048 vertices"
        if self.normalize:
            vertices_mean = np.mean(mesh.vertices, axis=0)
            mesh.vertices -= vertices_mean
            max_l2 = np.max(np.linalg.norm(mesh.vertices, axis=1))
            mesh.vertices /= max_l2
            knn_model = self._get_knn_model(sample_dir, vertices_mean, max_l2)
        else:
            knn_model = self._get_knn_model(sample_dir)
            max_l2 = 1.0
            vertices_mean = np.ones((3,))  # dummy value for unnormalized data
        vertex_labels = np.array(knn_model.predict(mesh.vertices)) - 1
        b = np.zeros((2_048, 5))
        b[np.arange(vertex_labels.size), vertex_labels] = 1

        data = np.zeros((2048, 11), dtype=np.float32)
        data[:mesh.vertices.shape[0], :3] = mesh.vertices
        data[:mesh.vertex_normals.shape[0], 3:6] = mesh.vertex_normals
        data[:, 6:] = b
        lm_path = os.path.join(sample_dir, 'landmarks.npy')
        landmarks = np.load(lm_path).astype(np.float32)
        if self.normalize:
            landmarks -= vertices_mean
            landmarks /= max_l2
        
        self.cache[idx] = (torch.from_numpy(data), torch.from_numpy(landmarks), torch.from_numpy(vertices_mean), max_l2)
        return self.cache[idx]