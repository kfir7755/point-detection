## transformer_based/model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, LayerNorm
from models.model_3detr import build_decoder
# from models.helpers import GenericMLP
from models.position_embedding import PositionEmbeddingCoordsSine

# ------------------------ GNN Encoder ------------------------

class GNNEncoder(nn.Module):
    """
    Adapted from ImprovedSpatialSoftmaxRegressor.
    Acts as a feature extractor: Input Graph -> Node Features
    """
    def __init__(self, in_channels=7, seg_emb_dim=16, 
                 hidden_dim=256, num_segments=5, num_layers=4, heads=4):
        super().__init__()
        
        # Segment embeddings
        self.seg_embedding = nn.Embedding(num_segments, seg_emb_dim)
        
        # Input projection
        total_in_dim = in_channels + seg_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
        # Multi-scale graph processing
        self.conv_blocks = nn.ModuleList()
        for _ in range(num_layers):
            self.conv_blocks.append(nn.ModuleDict({
                'conv': GATv2Conv(hidden_dim, hidden_dim // heads, heads=heads, 
                                  concat=True, edge_dim=1, dropout=0.1),
                'norm': LayerNorm(hidden_dim),
            }))
            
    def forward(self, data):
        """
        Returns:
            x_dense: (B, Max_N, C) - Dense node features
            pos_dense: (B, Max_N, 3) - Dense node coordinates
            mask: (B, Max_N) - Boolean mask (True = Real Node, False = Padding)
        """
        x = data.x  # [Total_V, 6] (xyz + normals)
        edge_index = data.edge_index
        seg_ptr = data.seg_ptr.long()
        batch = data.batch if hasattr(data, 'batch') else None
        
        # --- Feature Engineering ---
        seg_emb = self.seg_embedding(seg_ptr)

        x_in = torch.cat([x, seg_emb], dim=1)
        x = self.input_proj(x_in)
        
        # --- Graph Processing ---
        for block in self.conv_blocks:
            x_res = x
            x = block['conv'](x, edge_index)
            x = block['norm'](x, batch)
            x = F.gelu(x)
            x = x + x_res  # Skip Connection
        
        B = batch[-1].item() + 1 if batch is not None else 1
        C = x.shape[1]
        
        return x.view(B, -1, C), data.x[:, :3].view(B, -1, 3)

# ------------------------ Main 3DETR Wrapper ------------------------

class Landmark3DETR(nn.Module):
    def __init__(self, encoder, decoder, num_landmarks=17, embed_dim=256):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.embed_dim = embed_dim
        self.num_landmarks = num_landmarks

        # Learnable embeddings for the 17 distinct landmarks (Queries)
        self.query_embed = nn.Embedding(num_landmarks, embed_dim)

        # Positional embedding for the points (Fourier)
        self.pos_embedding = PositionEmbeddingCoordsSine(
            d_pos=embed_dim, pos_type="fourier", normalize=True
        )

        # Regression Head: Features -> XYZ
        # Predicts absolute coordinate (or offset)
        self.landmark_head = nn.Sequential(
            nn.Linear(embed_dim, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 32),
            nn.LayerNorm(32),
            nn.ReLU(),
            nn.Linear(32, 3)
        )
        # self.landmark_head = GenericMLP(
        #     input_dim=embed_dim,
        #     hidden_dims=[embed_dim, 128, 64],
        #     output_dim=3,
        #     norm_fn_name="bn1d",
        #     activation="relu",
        #     use_conv=True,
        #     output_use_activation=False,
        #     output_use_norm=False,
        #     output_use_bias=True
        # )

    def forward(self, data):
        """
        Args:
            data: PyG Batch object containing the graph data
        """
        # 1. GNN Encoder
        # memory: (B, N, C), xyz: (B, N, 3)
        memory, xyz = self.encoder(data)
        
        batch_size = memory.shape[0]

        # 2. Positional Embeddings
        point_cloud_dims = [torch.tensor([[-1, -1, -1]] * batch_size, device=memory.device), torch.tensor([[1, 1, 1]] * batch_size, device=memory.device)]  # Initialize
        
        # Generate PE: (B, C, N)
        pos_embed = self.pos_embedding(xyz, input_range=point_cloud_dims)
        
        # 3. Prepare Transformer Inputs
        # Transformer expects: (Sequence_Len, Batch, Dim)
        
        # Memory: (N, B, C)
        memory = memory.permute(1, 0, 2)
        
        # Pos Encodings: (N, B, C)
        pos = pos_embed.permute(2, 0, 1)
        
        # Queries: (17, B, C)
        query_pos = self.query_embed.weight.unsqueeze(1).repeat(1, batch_size, 1)
        tgt = torch.zeros_like(query_pos)

        # 4. Transformer Decoder
        # decoder_output: (n_layers, 17, B, C)
        decoder_output = self.decoder(
            tgt, 
            memory, 
            query_pos=query_pos, 
            pos=pos,
        )[0]

        if not self.training: #
            decoder_output = decoder_output[-1:]  # Use only last layer during inference
        n_layers_use = decoder_output.shape[0]
        # 5. Regression Head
        decoder_output = decoder_output.permute(2, 0, 1, 3)  # (B, n_layers, 17, C)
        decoder_output = decoder_output.reshape(batch_size * n_layers_use, self.num_landmarks, -1) # (B * n_layers, 17, C)
        coords = self.landmark_head(decoder_output)# (B * n_layers, 17, 3)
        coords = coords.view(batch_size, n_layers_use, self.num_landmarks, 3)  # (B, n_layers, 17, 3)

        if n_layers_use == 1:
            coords = coords.squeeze(1)  # (B, 17, 3)
        return coords


def build_landmark_3detr(args):
    # 1. Build GNN Encoder
    # Using parameters from your SOTA model
    encoder = GNNEncoder(
        in_channels=7, # xyz + normals + curvature
        seg_emb_dim=16,
        hidden_dim=args.enc_dim, # Match 3DETR dimension (e.g. 256)
        num_segments=5,
        num_layers=4,
        heads=4
    )

    # 2. Build Decoder (Standard 3DETR Decoder)
    decoder = build_decoder(args)

    # 3. Assemble Model
    model = Landmark3DETR(
        encoder=encoder,
        decoder=decoder,
        num_landmarks=17,
        embed_dim=args.enc_dim
    )

    return model