import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, LayerNorm
from torch_geometric.utils import to_dense_batch

# Reuse your existing Position Embedding
from models.position_embedding import PositionEmbeddingCoordsSine

class HybridGNNTransformer(nn.Module):
    def __init__(self, 
                 in_channels=7, 
                 seg_emb_dim=16, 
                 hidden_dim=192,  # Kept close to your successful GNN dim
                 num_landmarks=17, 
                 num_segments=5, 
                 num_gnn_layers=4, 
                 transformer_heads=4,
                 transformer_layers=2): # We don't need deep decoders for this
        super().__init__()
        
        self.num_landmarks = num_landmarks
        self.hidden_dim = hidden_dim

        # ---------------------------------------------------------
        # 1. GNN Encoder (Feature Extractor)
        # ---------------------------------------------------------
        self.seg_embedding = nn.Embedding(num_segments, seg_emb_dim)
        
        # Input Projection
        total_in_dim = in_channels + seg_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )

        # GAT Layers (Local Geometry)
        self.conv_blocks = nn.ModuleList()
        for _ in range(num_gnn_layers):
            self.conv_blocks.append(nn.ModuleDict({
                'conv': GATv2Conv(hidden_dim, hidden_dim // 4, heads=4, 
                                  concat=True, edge_dim=1, dropout=0.1),
                'norm': LayerNorm(hidden_dim),
            }))

        # ---------------------------------------------------------
        # 2. Transformer Decoder (Semantic Refinement)
        # ---------------------------------------------------------
        # Learnable Queries for the 17 Landmarks
        self.landmark_queries = nn.Embedding(num_landmarks, hidden_dim)
        
        # Positional Embedding for the Transformer (Fourier)
        self.pos_embedding = PositionEmbeddingCoordsSine(
            d_pos=hidden_dim, pos_type="fourier", normalize=True
        )

        # Standard PyTorch Transformer Decoder
        # This allows the queries to:
        # A) Talk to each other (Self-Attn): "If eye is here, nose must be there"
        # B) Look at the graph (Cross-Attn): "Find the nose-like geometry"
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim, 
            nhead=transformer_heads, 
            dim_feedforward=hidden_dim*2, 
            dropout=0.1, 
            activation='gelu',
            batch_first=True,
            norm_first=True # Usually stabilizes convergence
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=transformer_layers)

        # ---------------------------------------------------------
        # 3. Heatmap Head (The "Pointer")
        # ---------------------------------------------------------
        # Projects decoder output to match encoder feature space for dot product
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Temperature for Softmax
        self.temperature = nn.Parameter(torch.ones(1) * 0.0) # Init at 0 (softplus -> log(2) ~ 0.69)

    def forward(self, data):
        # Unpack Data
        x = data.x
        edge_index = data.edge_index
        seg_ptr = data.seg_ptr.long()
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), device=x.device, dtype=torch.long)
        
        # --- 1. GNN Encoder ---
        seg_emb = self.seg_embedding(seg_ptr)
        x = torch.cat([x, seg_emb], dim=1)
        x = self.input_proj(x)

        for block in self.conv_blocks:
            x_res = x
            x = block['conv'](x, edge_index)
            x = block['norm'](x, batch)
            x = F.gelu(x)
            x = x + x_res
        
        # x is now [Total_Nodes, Hidden_Dim]
        
        # --- 2. Prepare for Transformer (Batching) ---
        # We need to convert the stacked PyG graph into (Batch, Max_Nodes, Dim)
        # to use standard Transformer layers.
        # mask is [Batch, Max_Nodes] (True where real nodes exist)
        x_dense, mask = to_dense_batch(x, batch) 
        xyz_dense, _ = to_dense_batch(data.x[:, :3], batch)
        
        B, N, C = x_dense.shape
        
        # Generate Positional Embeddings for the point cloud
        # Input range assumed [-1, 1] due to your normalization
        pc_dims = [
            torch.tensor([[-1, -1, -1]] * B, device=x.device), 
            torch.tensor([[1, 1, 1]] * B, device=x.device)
        ]
        pos_enc = self.pos_embedding(xyz_dense, input_range=pc_dims) # [B, C, N]
        pos_enc = pos_enc.permute(0, 2, 1) # [B, N, C]

        # Prepare Queries
        # [17, C] -> [B, 17, C]
        queries = self.landmark_queries.weight.unsqueeze(0).repeat(B, 1, 1)
        
        # --- 3. Transformer Decoder ---
        # memory: [B, N, C] (Node features + Pos Enc)
        # tgt: [B, 17, C] (Queries)
        
        # Note: We add pos_enc to the memory (keys/values) so transformer knows geometry
        memory = x_dense + pos_enc
        
        # Masking: We must tell Transformer to ignore padded nodes
        # Transformer mask expects True for IGNORED positions (padding)
        padding_mask = ~mask # [B, N]
        
        refined_queries = self.transformer_decoder(
            tgt=queries, 
            memory=memory,
            memory_key_padding_mask=padding_mask
        )
        
        # --- 4. Heatmap Computation (Dot Product) ---
        # Project queries for matching
        q_proj = self.query_proj(refined_queries) # [B, 17, C]
        k_proj = x_dense # [B, N, C] - We match against the pure GNN features
        
        # Dot Product Attention: [B, 17, C] @ [B, C, N] -> [B, 17, N]
        logits = torch.bmm(q_proj, k_proj.transpose(1, 2))
        
        # Handle Padding in Heatmap: set padded positions to -infinity
        logits = logits.masked_fill(padding_mask.unsqueeze(1), float('-inf'))
        
        # Softmax Temperature
        temp = F.softplus(self.temperature)
        heatmap = F.softmax(logits / temp, dim=-1) # [B, 17, N]
        
        # --- 5. Spatial Soft-Argmax ---
        # Weighted sum of coordinates
        # [B, 17, N] @ [B, N, 3] -> [B, 17, 3]
        pred_coords = torch.bmm(heatmap, xyz_dense)
        
        return pred_coords