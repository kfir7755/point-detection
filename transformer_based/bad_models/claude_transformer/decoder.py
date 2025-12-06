import torch
import torch.nn as nn
import trimesh

class LandmarkTransformerDecoder(nn.Module):
    def __init__(
        self,
        num_landmarks: int = 17,
        embed_dim: int = 128,
        num_layers: int = 3,
        nhead: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.num_landmarks = num_landmarks
        self.embed_dim = embed_dim

        # --- 1. Parametric Queries ---
        # These are the 17 "seeds" the model will evolve into landmark coordinates.
        # Since your meshes are registered, these will learn to represent the 
        # "average" feature expectations of your 17 landmarks.
        self.query_embeddings = nn.Parameter(torch.randn(1, num_landmarks, embed_dim))

        # --- 2. Transformer Decoder ---
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )
        self.transformer_decoder = nn.TransformerDecoder(
            decoder_layer,
            num_layers=num_layers
        )

        # --- 3. Output Head ---
        # Projects the 128-dim feature back to 3D coordinates (x, y, z)
        self.output_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 3) 
        )

    def forward(self, memory: torch.Tensor) -> torch.Tensor:
        """
        Args:
            memory: Output from the Encoder [Batch, Num_Points, embed_dim]
        Returns:
            landmarks: Predicted coords [Batch, Num_Landmarks, 3]
        """
        batch_size = memory.shape[0]

        # Expand the learnable queries to match the batch size
        # Shape: [Batch, 17, embed_dim]
        queries = self.query_embeddings.expand(batch_size, -1, -1)

        # Pass through Decoder
        # tgt = queries (what we want to refine)
        # memory = encoder output (the map we look at)
        # Output Shape: [Batch, 17, embed_dim]
        dec_output = self.transformer_decoder(tgt=queries, memory=memory)

        # Project to XYZ
        # Output Shape: [Batch, 17, 3]
        predicted_landmarks = self.output_head(dec_output)

        return predicted_landmarks