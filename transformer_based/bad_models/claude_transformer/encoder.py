import torch
import torch.nn as nn
import numpy as np

class PositionalEncoding3D(nn.Module):
    """
    Adds learnable or fixed positional encoding based on 3D coordinates.
    This helps the model understand spatial relationships.
    """
    def __init__(self, embed_dim: int, learnable: bool = True):
        super().__init__()
        self.learnable = learnable
        if learnable:
            # Learnable projection from 3D coords to positional features
            self.pos_encoder = nn.Sequential(
                nn.Linear(3, embed_dim // 2),
                nn.ReLU(),
                nn.Linear(embed_dim // 2, embed_dim)
            )
        else:
            # Fixed sinusoidal encoding (adapted for 3D)
            self.embed_dim = embed_dim
    
    def forward(self, xyz: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        Args:
            xyz: [B, N, 3] - original 3D coordinates
            features: [B, N, embed_dim] - embedded features
        Returns:
            [B, N, embed_dim] - features with positional encoding added
        """
        if self.learnable:
            pos_embed = self.pos_encoder(xyz)
            return features + pos_embed
        else:
            # Use sinusoidal encoding
            pos_embed = self._fixed_positional_encoding(xyz)
            return features + pos_embed
    
    def _fixed_positional_encoding(self, xyz: torch.Tensor) -> torch.Tensor:
        """Create fixed sinusoidal positional encoding from xyz coordinates"""
        B, N, _ = xyz.shape
        pe = torch.zeros(B, N, self.embed_dim, device=xyz.device)
        
        # Frequency bands
        div_term = torch.exp(torch.arange(0, self.embed_dim // 3, 2, device=xyz.device) * 
                            -(np.log(10000.0) / (self.embed_dim // 3)))
        
        # Apply sin/cos to each coordinate dimension
        for i in range(3):
            pe[:, :, i*(self.embed_dim//3):(i+1)*(self.embed_dim//3):2] = \
                torch.sin(xyz[:, :, i:i+1] * div_term)
            pe[:, :, i*(self.embed_dim//3)+1:(i+1)*(self.embed_dim//3):2] = \
                torch.cos(xyz[:, :, i:i+1] * div_term)
        
        return pe


class LandmarkTransformerEncoder(nn.Module):
    def __init__(
        self, 
        input_dim: int = 11,  # xyz + normals + segment labels
        embed_dim: int = 128, 
        num_layers: int = 3, 
        nhead: int = 4, 
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        use_positional_encoding: bool = True
    ):
        super().__init__()
        
        self.use_positional_encoding = use_positional_encoding
        
        # Separate embedding for geometric features vs semantic features
        self.geom_embedding = nn.Sequential(
            nn.Linear(6, embed_dim // 2),  # xyz + normals
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim // 2)
        )
        
        self.semantic_embedding = nn.Sequential(
            nn.Linear(5, embed_dim // 2),  # segment labels
            nn.ReLU(),
            nn.Linear(embed_dim // 2, embed_dim // 2)
        )
        
        # Combine both embeddings
        self.feature_fusion = nn.Linear(embed_dim, embed_dim)
        
        # Positional encoding
        if use_positional_encoding:
            self.pos_encoding = PositionalEncoding3D(embed_dim, learnable=True)
        
        # Transformer encoder with pre-norm (more stable training)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True  # Pre-norm for better gradient flow
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, N, 11] - xyz(3) + normals(3) + segment_labels(5)
        Returns:
            [B, N, embed_dim]
        """
        # Split input features
        xyz = x[:, :, :3]
        geom_features = x[:, :, :6]  # xyz + normals
        semantic_features = x[:, :, 6:]  # segment labels
        
        # Embed separately
        geom_embed = self.geom_embedding(geom_features)
        semantic_embed = self.semantic_embedding(semantic_features)
        
        # Concatenate and fuse
        combined = torch.cat([geom_embed, semantic_embed], dim=-1)
        features = self.feature_fusion(combined)
        
        # Add positional encoding based on actual xyz coordinates
        if self.use_positional_encoding:
            features = self.pos_encoding(xyz, features)
        
        # Transformer encoding
        features = self.transformer_encoder(features)
        features = self.norm(features)
        
        return features

# --- Practical Example ---
if __name__ == "__main__":
    path1 = r"D:\\Kfir\\data_for_point_detection_larger\\__vs-91_MR_484-7_2022_09_08\\simplified_mesh_2048.stl"
    path2 = r"D:\\Kfir\\data_for_point_detection_larger\\__vs-114_MR_240-8_2022_04_11\\simplified_mesh_2048.stl"
    mesh1 = trimesh.load(path1)
    mesh2 = trimesh.load(path2)
    input_data = torch.stack([
        torch.tensor(mesh1.vertices, dtype=torch.float32),
        torch.tensor(mesh2.vertices, dtype=torch.float32)
    ])  # Shape: [2, 2048, 3]

    # Initialize model with L=3 (default)
    model = LandmarkTransformerEncoder(num_layers=3)
    
    # Check for CUDA
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    input_data = input_data.to(device)

    print(f"Input shape: {input_data.shape}")
    
    try:
        output = model(input_data)
        print(f"Output shape: {output.shape}") # Should be (2, 2048, 128)
        print("Forward pass successful.")
    except RuntimeError as e:
        print(f"Runtime Error (likely OOM): {e}")