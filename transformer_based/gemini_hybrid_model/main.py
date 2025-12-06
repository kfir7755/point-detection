import os
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import json
import numpy as np
from tqdm import tqdm

# PyG Imports
from torch_geometric.loader import DataLoader
import torch_geometric as pyg

# Project Imports
from dataset import FiveSegmentMeshDataset 
from model_hybrid import HybridGNNTransformer 

# --- Loss Function ---
class WingLoss(nn.Module):
    def __init__(self, omega=1, epsilon=2):
        super(WingLoss, self).__init__()
        self.omega = omega
        self.epsilon = epsilon
        # Precompute constant C to ensure continuity
        self.C = self.omega - self.omega * np.log(1 + self.omega / self.epsilon)

    def forward(self, pred, target):
        y = target
        y_hat = pred
        delta_y = (y - y_hat).abs()

        # Case 1: Small errors (Non-linear log section)
        mask_small = delta_y < self.omega
        loss_small = self.omega * torch.log(1 + delta_y[mask_small] / self.epsilon)

        # Case 2: Large errors (Linear L1-like section)
        mask_large = ~mask_small
        loss_large = delta_y[mask_large] - self.C

        return (loss_small.sum() + loss_large.sum()) / (pred.numel() // 3)

# --- Training Engine ---

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Forward Pass
        # New Model returns: (B, 17, 3) directly derived from Heatmap
        preds_norm = model(batch)  
        batch_size = preds_norm.shape[0]

        # Prepare Targets
        # Dataset y is (B * 17 * 3) flattened, reshape to (B, 17, 3)
        targets_norm = batch.y.view(batch_size, 17, 3)

        # Denormalize for Loss Calculation
        # PyG stacks scalar attributes. view as (B, 1, 3) to broadcast over the 17 landmarks
        scales = batch.scale.view(batch_size, 1, 3)      
        centroids = batch.centroid.view(batch_size, 1, 3) 

        preds_real = preds_norm * scales + centroids
        targets_real = targets_norm * scales + centroids

        loss = criterion(preds_real, targets_real)
        
        loss.backward()
        # Clip grad is still good practice for Transformers
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / len(loader)

# --- Evaluation Function ---

def evaluate(model, loader, device, print_per_landmark=False):
    model.eval()
    
    total_dist_sum = 0.0
    total_samples = 0
    
    # Accumulator for per-landmark stats
    sum_dist_per_landmark = torch.zeros(17, device=device)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            batch = batch.to(device)
            
            preds_norm = model(batch) # (B, 17, 3)
            batch_size = preds_norm.shape[0]
            
            targets_norm = batch.y.view(batch_size, 17, 3)

            # Denormalize
            scales = batch.scale.view(batch_size, 1, 3)
            centroids = batch.centroid.view(batch_size, 1, 3)

            preds_real = preds_norm * scales + centroids
            targets_real = targets_norm * scales + centroids

            # Calculate Euclidean Distance: (B, 17)
            dists = torch.norm(preds_real - targets_real, dim=2)

            sum_dist_per_landmark += dists.sum(dim=0)
            total_dist_sum += dists.sum().item()
            total_samples += batch_size

    # Average MED (Mean Euclidean Distance)
    avg_med = total_dist_sum / (total_samples * 17)

    if print_per_landmark and total_samples > 0:
        avg_per_lm = sum_dist_per_landmark / total_samples
        print("\n--- Per-Landmark MED (averaged across samples) ---")
        for i, dist in enumerate(avg_per_lm):
            print(f"Landmark {i + 1:2d}: {dist.item():.4f}")
        print(f"Overall MED: {avg_med:.4f}\n")

    return avg_med

# --- Main ---

def main():
    parser = argparse.ArgumentParser("Hybrid GNN-Transformer Heatmap Regression")
    
    # Data params
    parser.add_argument('--data', type=str, help='root folder containing sample_* folders',
                        default=r'D:\Kfir\data_for_point_detection_larger')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    
    # Training params
    parser.add_argument('--epochs', type=int, default=250)
    # Hybrid models often need slightly lower LR than pure GNNs due to the Transformer component
    parser.add_argument('--lr', type=float, default=1e-4) 
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument("--save_dir_root", type=str, default="model_saves")
    parser.add_argument("--model_name", type=str, default="gnn_transformer_heatmap")

    # Model Params 
    parser.add_argument("--enc_dim", type=int, default=192, help="Hidden dimension (matches GNN capacity)")
    
    args = parser.parse_args()
    
    print(f"Using device: {args.device}")

    # --- Setup Data ---
    print("Loading Dataset...")
    # First load without normalization to get counts
    ds_temp = FiveSegmentMeshDataset(args.data, normalize=False, cache_knn=False)
    n = len(ds_temp)
    
    n_test = max(1, n // 5)
    n_val = max(1, (n - n_test) // 6)
    n_train = n - n_val - n_test
    print(f'Total: {n} | Train: {n_train} | Val: {n_val} | Test: {n_test}')

    train_indices = list(range(0, n_train))
    train_ds_subset = torch.utils.data.Subset(ds_temp, train_indices)

    # Compute Global Stats from Training Set
    norm_mean, norm_std = ds_temp.compute_global_normalization(train_ds_subset)
    print(f"Global Mean: {norm_mean}, Global Std: {norm_std}")

    # Reload Dataset with Normalization
    ds = FiveSegmentMeshDataset(
        args.data,
        normalize=True,
        norm_mean=norm_mean,
        norm_std=norm_std,
        cache_knn=False
    )
    val_indices = list(range(n_train, n_train + n_val))
    test_indices = list(range(n_train + n_val, n))

    train_ds = torch.utils.data.Subset(ds, train_indices)
    val_ds = torch.utils.data.Subset(ds, val_indices)
    test_ds = torch.utils.data.Subset(ds, test_indices)

    # Loaders
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=args.workers)

    # --- Setup Model ---
    # Instantiate the Hybrid Model
    model = HybridGNNTransformer(
        in_channels=7,           # xyz + normals + curvature
        seg_emb_dim=16,
        hidden_dim=args.enc_dim, # e.g. 192 or 256
        num_landmarks=17,
        num_segments=5,
        num_gnn_layers=4,
        transformer_heads=4,
        transformer_layers=2     # Shallow decoder for refinement
    ).to(args.device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):_}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = WingLoss(omega=1, epsilon=2).to(args.device)

    # Save Config
    save_dir = os.path.join(args.save_dir_root, args.model_name)
    os.makedirs(save_dir, exist_ok=True)
    with open(os.path.join(save_dir, "args.json"), 'w') as f:
        json.dump(vars(args), f, indent=4)

    # --- Training Loop ---
    best_val_med = float("inf")

    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, args.device)
        val_med = evaluate(model, val_loader, args.device)
        
        scheduler.step()

        print(f"Train Loss: {train_loss:.5f} | Val MED: {val_med:.5f} mm")

        if val_med < best_val_med:
            best_val_med = val_med
            save_path = os.path.join(save_dir, "best_model.pth")
            torch.save(model.state_dict(), save_path)
            print(f"-> Saved New Best Model (MED: {best_val_med:.4f})")

    # --- Final Evaluation ---
    print("\n\nTraining Complete. Loading best model for Test evaluation...")
    model.load_state_dict(torch.load(os.path.join(save_dir, "best_model.pth")))
    test_med = evaluate(model, test_loader, args.device, print_per_landmark=True)
    print(f"Final Test MED: {test_med:.5f}")

if __name__ == "__main__":
    main()