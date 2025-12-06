from encoder import *
from decoder import *


class PointToLandmarkModel(nn.Module):
    def __init__(self, input_dim, embed_dim, encoder_layers, decoder_layers):
        super().__init__()
        self.embed_dim = embed_dim
        self.encoder = LandmarkTransformerEncoder(
            input_dim=input_dim, 
            embed_dim=embed_dim, 
            num_layers=encoder_layers
        )
        self.decoder = LandmarkTransformerDecoder(
            num_landmarks=17, 
            embed_dim=embed_dim, 
            num_layers=decoder_layers
        )
    
    def forward(self, x):
        # x: [Batch, N, 3]
        memory = self.encoder(x)          # [Batch, N, 128]
        landmarks = self.decoder(memory)  # [Batch, 17, 3]
        return landmarks

# --- Practical Execution ---
if __name__ == "__main__":
    # Assuming the Encoder class from your previous message is available as PointCloudTransformerEncoder
    
    # 1. Setup Data (Using your specific paths logic)
    # Note: I'm using dummy data here to make it runnable without your local files
    batch_size = 2
    num_points = 2048
    # Simulating the trimesh.vertices loading you did
    path1 = r"D:\\Kfir\\data_for_point_detection_larger\\__vs-91_MR_484-7_2022_09_08\\simplified_mesh_2048.stl"
    path2 = r"D:\\Kfir\\data_for_point_detection_larger\\__vs-114_MR_240-8_2022_04_11\\simplified_mesh_2048.stl"
    mesh1 = trimesh.load(path1)
    mesh2 = trimesh.load(path2)
    input_data = torch.stack([
        torch.tensor(mesh1.vertices, dtype=torch.float32),
        torch.tensor(mesh2.vertices, dtype=torch.float32)
    ])  # Shape: [2, 2048, 3]

    # 2. Initialize Models

    
    full_model = PointToLandmarkModel(3, 128, 3, 8)

    # 3. Move to GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    full_model.to(device)
    input_data = input_data.to(device)

    print(f"Device: {device}")
    print(f"Input shape: {input_data.shape}")

    # 4. Forward Pass
    try:
        output = full_model(input_data)
        print(f"Predicted Landmarks shape: {output.shape}") # Should be (2, 17, 3)
        print("Forward pass successful.")
        
        # Check first landmark of first sample
        print(f"Sample 1, Landmark 1 coords: {output[0, 0, :].detach().cpu().numpy()}")
        
    except RuntimeError as e:
        print(f"Runtime Error: {e}")