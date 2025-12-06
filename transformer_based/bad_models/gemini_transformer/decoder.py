import torch
import torch.nn as nn

class LandmarkTransformerDecoder(nn.Module):
    def __init__(
        self,
        initial_mean_landmarks: torch.Tensor, # <--- NEW ARGUMENT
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

        # --- 1. Queries ---
        self.query_content = nn.Parameter(torch.randn(1, num_landmarks, embed_dim))
        self.query_pos = nn.Parameter(torch.randn(1, num_landmarks, embed_dim))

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
        # We initialize the last layer with small weights so the initial "delta" is near zero
        self.output_head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 3) 
        )
        
        # Initialize output head to output very small numbers initially
        # This ensures the model starts by predicting exactly the "Mean Landmarks"
        with torch.no_grad():
            self.output_head[-1].weight.data.mul_(0.01)
            self.output_head[-1].bias.data.zero_()

        # --- 4. The Anchor (Mean Landmarks) ---
        # We register this as a buffer (saved with model state, but not updated by optimizer)
        # OR as a Parameter if you want the model to be able to fine-tune the "global mean".
        # Let's keep it fixed (buffer) or trainable (Parameter). 
        # Making it a Parameter is usually safer as it allows the model to adjust the bias.
        self.base_landmarks = nn.Parameter(initial_mean_landmarks.clone().detach().unsqueeze(0)) 
        # Shape: [1, 17, 3]

    def forward(self, memory: torch.Tensor, memory_pos: torch.Tensor) -> torch.Tensor:
        batch_size = memory.shape[0]

        query_content = self.query_content.expand(batch_size, -1, -1)
        query_pos = self.query_pos.expand(batch_size, -1, -1)
        
        tgt = query_content + query_pos
        mem = memory + memory_pos 
        
        dec_output = self.transformer_decoder(tgt=tgt, memory=mem)

        # PREDICTION = DELTA + BASE
        # The network predicts the offset from the average patient
        delta = self.output_head(dec_output) # [Batch, 17, 3]
        
        predicted_landmarks = delta + self.base_landmarks

        return predicted_landmarks