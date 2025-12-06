import torch
import torch.nn as nn

class LearnablePositionalEncoding3D(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        # Map raw 3D coords (x,y,z) -> High dim feature space
        # A 2-layer MLP allows the model to learn non-linear spatial relationships
        self.net = nn.Sequential(
            nn.Linear(3, d_model // 2),
            nn.BatchNorm1d(d_model // 2), # BatchNorm helps with scale invariance
            nn.GELU(),
            nn.Linear(d_model // 2, d_model)
        )

    def forward(self, xyz):
        # xyz: [Batch, N, 3]
        B, N, _ = xyz.shape
        
        # Flatten for Linear layer: [B*N, 3]
        x_flat = xyz.view(-1, 3)
        
        # Pass through MLP
        pe = self.net(x_flat)
        
        # Reshape back: [Batch, N, d_model]
        return pe.view(B, N, -1)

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
        super().__init__()
        
        # We assume first 3 dims are XYZ, rest are features (Normals, etc.)
        self.feature_dim = input_dim - 3 
        
        # 1. Feature Embedding (for Normals + Seg)
        # If feature_dim is > 0, we project it. If 0, we just use a dummy parameter or zeros.
        if self.feature_dim > 0:
            self.feat_embedding = nn.Sequential(
                nn.Linear(self.feature_dim, embed_dim),
                nn.ReLU(),
                nn.Linear(embed_dim, embed_dim)
            )
        else:
            self.feat_embedding = None

        # 2. Positional Encoding (CHANGED to Learnable MLP)
        self.pos_encoder = LearnablePositionalEncoding3D(embed_dim)
        
        # 3. Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, 
            num_layers=num_layers
        )
        
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor):
        # x: [Batch, N, 11] (or 3 if only points)
        xyz = x[:, :, :3]      # Geometry
        
        # Get Position Embeddings [Batch, N, embed_dim]
        # These now contain RICH geometric info learned by the MLP
        pos_embeddings = self.pos_encoder(xyz)

        # Prepare input features
        if self.feature_dim > 0 and hasattr(self, 'feat_embedding'):
            feats = x[:, :, 3:]
            token_features = self.feat_embedding(feats)
            # Combine: Features + Geometry
            x_in = token_features + pos_embeddings
        else:
            # If no extra features, the input IS the geometry embedding
            x_in = pos_embeddings
        
        x_out = self.transformer_encoder(x_in)
        x_out = self.norm(x_out)
        
        # Return x_out AND pos_embeddings (decoder needs the geometry explicit)
        return x_out, pos_embeddings