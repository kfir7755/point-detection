import torch
import torch.nn as nn
from encoder import LandmarkTransformerEncoder
from decoder import LandmarkTransformerDecoder

class PointToLandmarkModel(nn.Module):
    def __init__(self, initial_landmarks, input_dim, embed_dim, encoder_layers, decoder_layers):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.encoder = LandmarkTransformerEncoder(
            input_dim=input_dim, 
            embed_dim=embed_dim, 
            num_layers=encoder_layers
        )
        
        self.decoder = LandmarkTransformerDecoder(
            initial_mean_landmarks=initial_landmarks, # <--- Pass it here
            num_landmarks=17, 
            embed_dim=embed_dim, 
            num_layers=decoder_layers
        )
    
    def forward(self, x):
        memory, memory_pos = self.encoder(x)          
        landmarks = self.decoder(memory, memory_pos)  
        return landmarks