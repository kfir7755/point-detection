## transformer_based/model.py (REVISED WITH IMPROVEMENTS)
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, LayerNorm, AttentionalAggregation as GlobalAttention

# ------------------------ GNN Encoder ------------------------

class GNNEncoder(nn.Module):
    """Feature extractor: Input Graph -> Node Features"""
    def __init__(self, in_channels=7, seg_emb_dim=16, 
                 hidden_dim=192, num_segments=5, num_layers=4, heads=4):
        super().__init__()
        
        self.seg_embedding = nn.Embedding(num_segments, seg_emb_dim)
        
        total_in_dim = in_channels + seg_emb_dim
        self.input_proj = nn.Sequential(
            nn.Linear(total_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1)
        )
        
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
            x: (Total_V, C) - Node features  
            xyz: (Total_V, 3) - Node coordinates
            batch: (Total_V,) - Batch assignment
        """
        x = data.x
        edge_index = data.edge_index
        seg_ptr = data.seg_ptr.long()
        batch = data.batch if hasattr(data, 'batch') else torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        seg_emb = self.seg_embedding(seg_ptr)
        x_in = torch.cat([x, seg_emb], dim=1)
        x = self.input_proj(x_in)
        
        for block in self.conv_blocks:
            x_res = x
            x = block['conv'](x, edge_index)
            x = block['norm'](x, batch)
            x = F.gelu(x)
            x = x + x_res
        
        xyz = data.x[:, :3]
        return x, xyz, batch


# ------------------------ Cross-Attention Heatmap Decoder ------------------------

class CrossAttentionHeatmapDecoder(nn.Module):
    """
    Uses learnable landmark queries that cross-attend to node features
    to generate per-node heatmaps for each landmark.
    """
    def __init__(self, hidden_dim=192, num_landmarks=17, num_heads=4, num_layers=2):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_landmarks = num_landmarks
        self.num_layers = num_layers
        
        # Learnable queries for each landmark
        self.landmark_queries = nn.Parameter(torch.randn(num_landmarks, hidden_dim))
        nn.init.xavier_uniform_(self.landmark_queries)
        
        # Cross-attention layers (decoder layers)
        self.cross_attn_layers = nn.ModuleList()
        self.self_attn_layers = nn.ModuleList()
        self.query_norms1 = nn.ModuleList()
        self.query_norms2 = nn.ModuleList()
        self.query_norms3 = nn.ModuleList()
        self.ffn_layers = nn.ModuleList()
        
        for _ in range(num_layers):
            # Self-attention on queries
            self.self_attn_layers.append(
                nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1, batch_first=True)
            )
            # Cross-attention: queries attend to node features
            self.cross_attn_layers.append(
                nn.MultiheadAttention(hidden_dim, num_heads, dropout=0.1, batch_first=True)
            )
            # FFN
            self.ffn_layers.append(
                nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim * 2),
                    nn.GELU(),
                    nn.Dropout(0.1),
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.Dropout(0.1)
                )
            )
            self.query_norms1.append(nn.LayerNorm(hidden_dim))
            self.query_norms2.append(nn.LayerNorm(hidden_dim))
            self.query_norms3.append(nn.LayerNorm(hidden_dim))
        
        # Global context aggregation
        gate_nn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.global_pool = GlobalAttention(gate_nn)
        
        # Heatmap generation head (per layer for auxiliary loss)
        self.heatmap_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),  # *2 for concat with global
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.GELU(),
                nn.Linear(hidden_dim // 2, num_landmarks)
            ) for _ in range(num_layers)
        ])
        
        # Learnable temperature (per layer)
        self.temperature_params = nn.ParameterList([
            nn.Parameter(torch.ones(1) * 0.0) for _ in range(num_layers)
        ])
        
        # Coordinate refinement (using query features)
        self.coord_refine = nn.Sequential(
            nn.Linear(3 + hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 3),
            nn.Tanh()
        )
        
    def forward(self, node_features, xyz, batch, return_intermediate=False):
        """
        Args:
            node_features: (Total_V, C) - Features from GNN encoder
            xyz: (Total_V, 3) - Node coordinates
            batch: (Total_V,) - Batch assignment
            return_intermediate: bool - Return predictions from all layers (for training)
            
        Returns:
            pred_coords: (B, num_landmarks, 3) or List[(B, num_landmarks, 3)] if return_intermediate
        """
        batch_size = batch.max().item() + 1
        device = node_features.device
        
        # Add global context to node features
        global_context = self.global_pool(node_features, batch)  # (B, C)
        global_broadcast = global_context[batch]  # (Total_V, C)
        node_features_enriched = torch.cat([node_features, global_broadcast], dim=1)  # (Total_V, 2C)
        
        # Initialize queries for each batch
        queries = self.landmark_queries.unsqueeze(0).expand(batch_size, -1, -1)  # (B, num_landmarks, C)
        
        intermediate_preds = []
        
        # Process through decoder layers
        for layer_idx in range(self.num_layers):
            # Self-attention on queries
            queries_norm = self.query_norms1[layer_idx](queries)
            queries2, _ = self.self_attn_layers[layer_idx](queries_norm, queries_norm, queries_norm)
            queries = queries + queries2
            
            # Cross-attention: queries attend to node features
            # Need to organize node features by batch
            queries_norm = self.query_norms2[layer_idx](queries)
            
            # For cross-attention, we need to handle variable-length sequences per batch
            # Simplified: use all nodes as keys/values (with masking handled internally)
            # Create a dense representation for this batch
            max_nodes = max([(batch == b).sum() for b in range(batch_size)])
            node_feat_dense = torch.zeros(batch_size, max_nodes, self.hidden_dim, device=device)
            node_mask = torch.ones(batch_size, max_nodes, dtype=torch.bool, device=device)
            
            for b in range(batch_size):
                mask = (batch == b)
                node_feat_b = node_features[mask]
                num_nodes = node_feat_b.size(0)
                node_feat_dense[b, :num_nodes] = node_feat_b
                node_mask[b, :num_nodes] = False  # False means valid
            
            queries2, _ = self.cross_attn_layers[layer_idx](
                queries_norm,
                node_feat_dense,
                node_feat_dense,
                key_padding_mask=node_mask
            )
            queries = queries + queries2
            
            # FFN
            queries_norm = self.query_norms3[layer_idx](queries)
            queries2 = self.ffn_layers[layer_idx](queries_norm)
            queries = queries + queries2
            
            # Generate heatmaps and predict coordinates for this layer
            logits = self.heatmap_heads[layer_idx](node_features_enriched)  # (Total_V, num_landmarks)
            temperature = F.softplus(self.temperature_params[layer_idx])
            
            # Process each batch separately
            pred_coords_list = []
            
            for b in range(batch_size):
                mask = (batch == b)
                node_xyz_b = xyz[mask]  # (V_b, 3)
                logits_b = logits[mask]  # (V_b, num_landmarks)
                query_b = queries[b]  # (num_landmarks, C)
                
                # Softmax over vertices for each landmark
                weights_b = F.softmax(logits_b / temperature, dim=0)  # (V_b, num_landmarks)
                
                # Spatial soft-argmax: weighted sum of coordinates
                pred_coords_b = torch.matmul(weights_b.t(), node_xyz_b)  # (num_landmarks, 3)
                
                # Refine using query features
                coord_input = torch.cat([pred_coords_b, query_b], dim=1)  # (num_landmarks, 3+C)
                offset = self.coord_refine(coord_input) * 0.05  # Small bounded offset
                refined_coords_b = pred_coords_b + offset
                
                pred_coords_list.append(refined_coords_b)
            
            pred_coords = torch.stack(pred_coords_list, dim=0)  # (B, num_landmarks, 3)
            intermediate_preds.append(pred_coords)
        
        if return_intermediate:
            return intermediate_preds  # List of (B, num_landmarks, 3)
        else:
            return pred_coords  # (B, num_landmarks, 3) - last layer only


# ------------------------ Main Model ------------------------

class HybridLandmarkModel(nn.Module):
    """
    GNN Encoder + Cross-Attention Heatmap Decoder
    """
    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        
    def forward(self, data):
        """
        Args:
            data: PyG Batch object
            
        Returns:
            If training: List[(B, num_landmarks, 3)] from all decoder layers
            If eval: (B, num_landmarks, 3) from last layer only
        """
        # Encode
        node_features, xyz, batch = self.encoder(data)
        
        # Decode with heatmaps
        if self.training:
            pred_coords = self.decoder(node_features, xyz, batch, return_intermediate=True)
        else:
            pred_coords = self.decoder(node_features, xyz, batch, return_intermediate=False)
        
        return pred_coords


def build_landmark_model(args):
    """Build the hybrid model"""
    encoder = GNNEncoder(
        in_channels=7,
        seg_emb_dim=16,
        hidden_dim=192,  # Increased to match successful GNN
        num_segments=5,
        num_layers=4,
        heads=4
    )
    
    decoder = CrossAttentionHeatmapDecoder(
        hidden_dim=192,  # Match encoder
        num_landmarks=17,
        num_heads=4,
        num_layers=2,  # Simplified: fewer layers
    )
    
    model = HybridLandmarkModel(encoder, decoder)
    return model