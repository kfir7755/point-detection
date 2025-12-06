import torch
import torch.nn as nn
import numpy as np

# In encoder.py

class SinePositionalEncoding3D(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        # Calculate dimension for each axis (x, y, z)
        dim = d_model // 3
        
        # FIX IS HERE: Changed 'dim * 2' to 'dim' in the arange
        # We need dim/2 frequencies because each frequency is used for both sin and cos.
        self.div_term = torch.exp(torch.arange(0, dim, 2).float() * (-np.log(10000.0) / dim))

    def forward(self, xyz):
        # xyz: [Batch, N, 3]
        B, N, _ = xyz.shape
        div_term = self.div_term.to(xyz.device)
        
        # Create empty placeholders
        # Note: We use the length of div_term * 2 to determine the axis size cleanly
        dim_axis = len(div_term) * 2 
        
        pe_x = torch.zeros(B, N, dim_axis, device=xyz.device)
        pe_y = torch.zeros(B, N, dim_axis, device=xyz.device)
        pe_z = torch.zeros(B, N, dim_axis, device=xyz.device)

        # Calculate Sine/Cosine
        # Term shape: [Batch, N, 1] * [dim/2] -> [Batch, N, dim/2]
        term_x = xyz[:, :, 0].unsqueeze(-1) * div_term
        term_y = xyz[:, :, 1].unsqueeze(-1) * div_term
        term_z = xyz[:, :, 2].unsqueeze(-1) * div_term

        # Assign to alternating indices
        pe_x[:, :, 0::2] = torch.sin(term_x)
        pe_x[:, :, 1::2] = torch.cos(term_x)
        
        pe_y[:, :, 0::2] = torch.sin(term_y)
        pe_y[:, :, 1::2] = torch.cos(term_y)

        pe_z[:, :, 0::2] = torch.sin(term_z)
        pe_z[:, :, 1::2] = torch.cos(term_z)

        # Concatenate
        pe = torch.cat([pe_x, pe_y, pe_z], dim=2)
        
        # Pad remainder if d_model is not perfectly divisible by 3 (e.g., 128 vs 126)
        if pe.shape[-1] < self.d_model:
            gap = self.d_model - pe.shape[-1]
            pe = torch.cat([pe, torch.zeros(B, N, gap, device=xyz.device)], dim=2)
            
        return pe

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
        
        # Separate geometry (xyz) from features (normals/segmentation)
        # Input dim is 11 (3 xyz + 8 others). 
        # We assume first 3 are XYZ.
        self.feature_dim = input_dim - 3 
        
        # 1. Feature Embedding (for Normals + Seg)
        self.feat_embedding = nn.Sequential(
            nn.Linear(self.feature_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, embed_dim)
        )

        # 2. Positional Encoding
        self.pos_encoder = SinePositionalEncoding3D(embed_dim)
        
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [Batch, N, 11]
        xyz = x[:, :, :3]      # Geometry
        feats = x[:, :, 3:]    # Features (Normals, Segs)

        # Embed features
        # [Batch, N, embed_dim]
        token_features = self.feat_embedding(feats)
        
        # Get Positional Embeddings based on XYZ
        # [Batch, N, embed_dim]
        pos_embeddings = self.pos_encoder(xyz)

        # Add PE to features BEFORE the transformer
        # This is crucial: Now the tokens know "where" they are.
        x_in = token_features + pos_embeddings
        
        x = self.transformer_encoder(x_in)
        x = self.norm(x)
        
        # Return both the features and the pos_embeddings 
        # (Decoder needs pos_embeddings for cross-attention)
        return x, pos_embeddings