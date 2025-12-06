import torch
import torch.nn as nn
import trimesh

class LandmarkTransformerEncoder(nn.Module):
    def __init__(
        self, 
        input_dim: int = 3, 
        embed_dim: int = 128, 
        num_layers: int = 3, 
        nhead: int = 4, 
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        """
        Args:
            input_dim: Dimension of input points (usually 3 for xyz).
            embed_dim: Internal dimension of the transformer (d_model).
            num_layers: Number of transformer encoder layers (L).
            nhead: Number of attention heads.
            dim_feedforward: Dimension of the feedforward network model.
            dropout: Dropout value.
        """
        super().__init__()
        
        # 1. Input Projection
        # We project the 3D coordinates into a higher conceptual feature space.
        self.embedding = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )
        
        # 2. Transformer Encoder
        # batch_first=True is essential because your input is [Batch, N, Dim]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True,
            activation="gelu" # GeLU is often preferred in modern Transformers
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        # Optional: Output normalization
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (Batch_Size, Num_Points, 3)
        Returns:
            Output tensor of shape (Batch_Size, Num_Points, embed_dim)
        """
        # x shape: [B, 2048, 3]
        
        # Project coordinates to embedding dimension
        # x shape becomes: [B, 2048, embed_dim]
        x = self.embedding(x)
        
        # Pass through Transformer Encoder
        # Attention is calculated over the 2048 dimension (Global Context)
        x = self.transformer_encoder(x)
        
        x = self.norm(x)
        
        return x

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