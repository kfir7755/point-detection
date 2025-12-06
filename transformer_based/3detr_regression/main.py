## transformer_based/main.py
import os
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import json
import numpy as np
import math
from tqdm import tqdm

# PyG Imports
from torch_geometric.loader import DataLoader
import torch_geometric as pyg

# Project Imports
# Assumes you placed the GNN Dataset class in point_prediction/dataset.py
from dataset import FiveSegmentMeshDataset 
from model import build_landmark_3detr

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
        # Used when error < omega
        mask_small = delta_y < self.omega
        loss_small = self.omega * torch.log(1 + delta_y[mask_small] / self.epsilon)

        # Case 2: Large errors (Linear L1-like section)
        # Used when error >= omega
        mask_large = ~mask_small
        loss_large = delta_y[mask_large] - self.C

        return (loss_small.sum() + loss_large.sum()) / (pred.numel()//3)

# --- Training Engine ---

def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Forward Pass
        # Model returns normalized coordinates: (B, n_decoder_layers, 17, 3)
        preds_norm = model(batch)  # (B, n_decoder_layers, 17, 3)
        batch_size = preds_norm.shape[0]

        # Prepare Targets
        # PyG flattens 'y' into (B * 17 * 3) or (B * 17) depending on construction
        # Your dataset does data.y.view(-1), so we reshape back
        targets_norm = batch.y.view(batch_size, 1, 17, 3)

        # Denormalize for Loss Calculation (matching your SOTA logic)
        # PyG stacks scalar attributes like scale (3,) into (3*B,). We view as (B, 3).
        scales = batch.scale.view(batch_size, 1, 1, 3)      # (B, 1, 1, 3)
        centroids = batch.centroid.view(batch_size, 1, 1, 3) # (B, 1, 1, 3)

        preds_real = preds_norm * scales + centroids
        targets_real = (targets_norm * scales + centroids).repeat(1, preds_real.shape[1], 1, 1)

        loss = criterion(preds_real, targets_real)
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / len(loader)

# --- Evaluation Function ---

def evaluate(model, loader, device, print_per_landmark=False):
    model.eval()
    
    total_dist_sum = 0.0
    total_samples = 0
    
    # Accumulator for per-landmark stats (on device to avoid frequent CPU transfers)
    sum_dist_per_landmark = torch.zeros(17, device=device)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            batch = batch.to(device)
            
            preds_norm = model(batch) # (B, 17, 3)
            batch_size = preds_norm.shape[0]
            
            targets_norm = batch.y.view(batch_size, 17, 3)

            # Denormalize
            scales = batch.scale.view(batch_size, 3).unsqueeze(1)
            centroids = batch.centroid.view(batch_size, 3).unsqueeze(1)

            preds_real = preds_norm * scales + centroids
            targets_real = targets_norm * scales + centroids

            # Calculate Euclidean Distance: (B, 17)
            dists = torch.norm(preds_real - targets_real, dim=2)

            sum_dist_per_landmark += dists.sum(dim=0)
            total_dist_sum += dists.sum().item()
            total_samples += batch_size

    # Average MED (Mean Euclidean Distance)
    # Average over all landmarks and all samples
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
    parser = argparse.ArgumentParser("3D Landmark Detection with GNN Encoder + Transformer Decoder")
    
    # Data params
    parser.add_argument('--data', type=str, help='root folder containing sample_* folders',
                        default=r'D:\Kfir\data_for_point_detection_larger')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    
    # Training params
    parser.add_argument('--epochs', type=int, default=250)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument("--save_dir_root", type=str, default="model_saves")
    parser.add_argument("--model_name", type=str, default="gnn_3detr_hybrid")

    # Model Params (Encoder + Decoder)
    parser.add_argument("--enc_dim", type=int, default=256, help="Dimension for both GNN and Transformer")
    # parser.add_argument('--laplacian_pe_k', type=int, default=20, help="Number of Laplacian Eigenvectors")
    
    # Decoder specific (Standard 3DETR args)
    parser.add_argument("--dec_nlayers", type=int, default=6)
    parser.add_argument("--dec_dim", default=256, type=int)
    parser.add_argument("--dec_ffn_dim", default=512, type=int)
    parser.add_argument("--dec_dropout", default=0.1, type=float)
    parser.add_argument("--dec_nhead", default=4, type=int)

    args = parser.parse_args()
    
    # Force consistency
    args.dec_dim = args.enc_dim 

    print(f"Using device: {args.device}")

    # --- Setup Data ---
    # We use normalize=True to get the scale/centroid for denormalization later
    print("Loading Dataset...")
    ds_temp = FiveSegmentMeshDataset(args.data, normalize=False, cache_knn=False)
    n = len(ds_temp)
    
    n_test = max(1, n // 5)
    n_val = max(1, (n - n_test) // 6)
    n_train = n - n_val - n_test
    print(f'Total: {n} | Train: {n_train} | Val: {n_val} | Test: {n_test}')

    train_indices = list(range(0, n_train))
    train_ds = torch.utils.data.Subset(ds_temp, train_indices)

    norm_mean, norm_std = ds_temp.compute_global_normalization(train_ds)
    # norm_mean, norm_std = None, None

    ds = FiveSegmentMeshDataset(
        args.data,
        normalize=True,
        norm_mean=norm_mean,
        norm_std=norm_std,
        cache_knn=False
    )
    val_indices = list(range(n_train, n_train + n_val))
    test_indices = list(range(n_train + n_val, n))

    # Re-instantiate datasets to ensure clean subsets (optional but safe)
    train_ds = torch.utils.data.Subset(ds, train_indices)
    val_ds = torch.utils.data.Subset(ds, val_indices)
    test_ds = torch.utils.data.Subset(ds, test_indices)

    # Use PyG DataLoaders
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=args.workers)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=args.workers)

    # --- Setup Model ---
    model = build_landmark_3detr(args).to(args.device)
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

# --- Per-Landmark MED (averaged across samples) ---
# Landmark  1: 3.6306
# Landmark  2: 2.9308
# Landmark  3: 3.7943
# Landmark  4: 2.7044
# Landmark  5: 5.1515
# Landmark  6: 6.6720
# Landmark  7: 5.0680
# Landmark  8: 4.8130
# Landmark  9: 2.1115
# Landmark 10: 3.1270
# Landmark 11: 3.7812
# Landmark 12: 2.3958
# Landmark 13: 1.9998
# Landmark 14: 1.9090
# Landmark 15: 2.2296
# Landmark 16: 3.4458
# Landmark 17: 3.9029
# Overall MED: 3.5098

# Final Test MED: 3.50983