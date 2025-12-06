## transformer_based/main.py (COMPLETE WITH IMPROVEMENTS)
import os
import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import json
import numpy as np
from tqdm import tqdm

from torch_geometric.loader import DataLoader
import torch_geometric as pyg

from dataset import FiveSegmentMeshDataset 
from model import build_landmark_model

# ------------------------ Loss Function ------------------------

class WingLoss(nn.Module):
    def __init__(self, omega=1, epsilon=2):
        super(WingLoss, self).__init__()
        self.omega = omega
        self.epsilon = epsilon
        self.C = self.omega - self.omega * np.log(1 + self.omega / self.epsilon)

    def forward(self, pred, target):
        """
        pred, target: (B, 17, 3) or (B*17, 3)
        """
        delta_y = (target - pred).abs()

        mask_small = delta_y < self.omega
        loss_small = self.omega * torch.log(1 + delta_y[mask_small] / self.epsilon)

        mask_large = ~mask_small
        loss_large = delta_y[mask_large] - self.C

        return (loss_small.sum() + loss_large.sum()) / (pred.numel() // 3)


# ------------------------ Training Engine ------------------------

def train_one_epoch(model, loader, optimizer, criterion, device, aux_weight=0.3):
    """
    Train for one epoch with auxiliary losses on intermediate decoder layers
    
    Args:
        aux_weight: Weight for auxiliary losses from intermediate layers
    """
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(loader, desc="Training", leave=False)
    for batch in pbar:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Forward Pass - Returns list of predictions from all decoder layers
        preds_norm_list = model(batch)  # List[(B, 17, 3)]
        batch_size = preds_norm_list[0].shape[0]

        # Prepare Targets
        targets_norm = batch.y.view(batch_size, 17, 3)

        # Denormalization parameters
        scales = batch.scale.view(batch_size, 1, 3)
        centroids = batch.centroid.view(batch_size, 1, 3)

        # Denormalize targets once
        targets_real = targets_norm * scales + centroids

        # Compute loss for all layers (auxiliary losses)
        total_loss_batch = 0.0
        num_layers = len(preds_norm_list)
        
        for layer_idx, preds_norm in enumerate(preds_norm_list):
            preds_real = preds_norm * scales + centroids
            loss = criterion(preds_real, targets_real)
            
            # Weight: last layer gets full weight, earlier layers get aux_weight
            if layer_idx == num_layers - 1:
                weight = 1.0
            else:
                weight = aux_weight
            
            total_loss_batch += weight * loss
        
        total_loss_batch.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
        optimizer.step()

        total_loss += total_loss_batch.item()
        pbar.set_postfix({"loss": f"{total_loss_batch.item():.4f}"})

    return total_loss / len(loader)


# ------------------------ Evaluation Function ------------------------

def evaluate(model, loader, device, print_per_landmark=False):
    """Evaluate model on validation/test set"""
    model.eval()
    
    total_dist_sum = 0.0
    total_samples = 0
    
    sum_dist_per_landmark = torch.zeros(17, device=device)

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):
            batch = batch.to(device)
            
            # Inference returns only final prediction
            preds_norm = model(batch)  # (B, 17, 3)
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

    avg_med = total_dist_sum / (total_samples * 17)

    if print_per_landmark and total_samples > 0:
        avg_per_lm = sum_dist_per_landmark / total_samples
        print("\n--- Per-Landmark MED (averaged across samples) ---")
        for i, dist in enumerate(avg_per_lm):
            print(f"Landmark {i + 1:2d}: {dist.item():.4f}")
        print(f"Overall MED: {avg_med:.4f}\n")

    return avg_med


# ------------------------ Main ------------------------

def main():
    parser = argparse.ArgumentParser("Hybrid GNN-Heatmap Landmark Detection")
    
    # Data params
    parser.add_argument('--data', type=str, 
                       default=r'D:\Kfir\data_for_point_detection_larger',
                       help='root folder containing sample_* folders')
    parser.add_argument('--batch', type=int, default=2)
    parser.add_argument('--workers', type=int, default=4)
    
    # Training params
    parser.add_argument('--epochs', type=int, default=250)
    parser.add_argument('--lr', type=float, default=5e-4)  # Lowered to match successful GNN
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--aux_weight', type=float, default=0.3,
                       help='Weight for auxiliary losses from intermediate decoder layers')
    parser.add_argument('--device', type=str, 
                       default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument("--save_dir_root", type=str, default="model_saves")
    parser.add_argument("--model_name", type=str, default="hybrid_gnn_heatmap_v3")

    # Model Params
    parser.add_argument("--enc_dim", type=int, default=192, 
                       help="Hidden dimension (matched to successful GNN)")
    parser.add_argument("--dec_nlayers", type=int, default=2,
                       help="Number of decoder layers (simplified)")
    parser.add_argument("--dec_nhead", default=4, type=int,
                       help="Number of attention heads")

    args = parser.parse_args()

    print(f"Using device: {args.device}")
    print(f"Configuration:")
    print(f"  Hidden dim: {args.enc_dim}")
    print(f"  Decoder layers: {args.dec_nlayers}")
    print(f"  Learning rate: {args.lr}")
    print(f"  Auxiliary loss weight: {args.aux_weight}")

    # ------------------------ Setup Data ------------------------
    
    print("\nLoading Dataset...")
    ds_temp = FiveSegmentMeshDataset(args.data, normalize=False, cache_knn=False)
    n = len(ds_temp)
    
    n_test = max(1, n // 5)
    n_val = max(1, (n - n_test) // 6)
    n_train = n - n_val - n_test
    print(f'Total: {n} | Train: {n_train} | Val: {n_val} | Test: {n_test}')

    # Compute global normalization from training set
    train_indices = list(range(0, n_train))
    train_ds_temp = torch.utils.data.Subset(ds_temp, train_indices)

    print("Computing global normalization statistics from training set...")
    norm_mean, norm_std = ds_temp.compute_global_normalization(train_ds_temp)
    print(f"Normalization mean: {norm_mean}")
    print(f"Normalization std: {norm_std}")

    # Create normalized dataset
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

    # Print dataset splits
    print("\n--- Training Set Folders ---")
    train_folders = [os.path.basename(ds.samples[i]) for i in train_indices]
    print(', '.join(train_folders))

    print("\n--- Validation Set Folders ---")
    val_folders = [os.path.basename(ds.samples[i]) for i in val_indices]
    print(', '.join(val_folders))

    print("\n--- Test Set Folders ---")
    test_folders = [os.path.basename(ds.samples[i]) for i in test_indices]
    print(', '.join(test_folders))

    # Create data loaders
    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, 
                              num_workers=args.workers)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, 
                           num_workers=args.workers)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, 
                            num_workers=args.workers)

    # ------------------------ Setup Model ------------------------
    
    model = build_landmark_model(args).to(args.device)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\nModel parameters: {total_params:,} (trainable: {trainable_params:,})")

    # Setup optimizer and scheduler
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # Loss function
    criterion = WingLoss(omega=1, epsilon=2).to(args.device)

    # Save configuration
    save_dir = os.path.join(args.save_dir_root, args.model_name)
    os.makedirs(save_dir, exist_ok=True)
    
    config = vars(args).copy()
    config['norm_mean'] = norm_mean.tolist()
    config['norm_std'] = norm_std.tolist()
    config['total_params'] = total_params
    config['trainable_params'] = trainable_params
    
    with open(os.path.join(save_dir, "args.json"), 'w') as f:
        json.dump(config, f, indent=4)

    # # ------------------------ Training Loop ------------------------
    
    # print("\n" + "="*60)
    # print("Starting Training")
    # print("="*60)
    
    # best_val_med = float("inf")
    # patience = 50
    # patience_counter = 0

    # for epoch in range(args.epochs):
    #     print(f"\nEpoch {epoch + 1}/{args.epochs}")
        
    #     train_loss = train_one_epoch(model, train_loader, optimizer, criterion, 
    #                                  args.device, aux_weight=args.aux_weight)
    #     val_med = evaluate(model, val_loader, args.device)
        
    #     scheduler.step()
    #     current_lr = optimizer.param_groups[0]['lr']

    #     print(f"Train Loss: {train_loss:.5f} | Val MED: {val_med:.5f} mm | LR: {current_lr:.6f}")

    #     if val_med < best_val_med:
    #         best_val_med = val_med
    #         patience_counter = 0
    #         save_path = os.path.join(save_dir, "best_model.pth")
    #         torch.save({
    #             'epoch': epoch,
    #             'model_state_dict': model.state_dict(),
    #             'optimizer_state_dict': optimizer.state_dict(),
    #             'val_med': val_med,
    #             'norm_mean': norm_mean,
    #             'norm_std': norm_std,
    #         }, save_path)
    #         print(f"-> ✓ Saved New Best Model (MED: {best_val_med:.4f})")
    #     else:
    #         patience_counter += 1
    #         if patience_counter >= patience:
    #             print(f"\nEarly stopping after {patience} epochs without improvement")
    #             break

    # # ------------------------ Final Evaluation ------------------------
    
    # print("\n" + "="*60)
    # print("Training Complete!")
    # print("="*60)
    # print(f"Best Validation MED: {best_val_med:.5f}") # Best Validation MED: 1.83663
    
    # print("\nLoading best model for Test evaluation...")
    checkpoint = torch.load(os.path.join(save_dir, "best_model.pth"), 
                           map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    best_val_med = checkpoint['val_med']
    test_med = evaluate(model, test_loader, args.device, print_per_landmark=True)
    print(f"\n{'='*60}")
    print(f"Final Test MED: {test_med:.5f} mm")
    print(f"{'='*60}")
    
    # Save final results
    results = {
        'best_val_med': best_val_med,
        'test_med': test_med,
        'best_epoch': checkpoint['epoch'],
    }
    with open(os.path.join(save_dir, "results.json"), 'w') as f:
        json.dump(results, f, indent=4)


if __name__ == "__main__":
    main()

# --- Per-Landmark MED (averaged across samples) ---
# Landmark  1: 2.2334
# Landmark  2: 2.5826
# Landmark  3: 2.5335
# Landmark  4: 3.5755
# Landmark  5: 3.8277
# Landmark  6: 5.7077
# Landmark  7: 2.5675
# Landmark  8: 1.4609
# Landmark  9: 1.6872
# Landmark 10: 2.8118
# Landmark 11: 3.4686
# Landmark 12: 3.4136
# Landmark 13: 1.8819
# Landmark 14: 1.1899
# Landmark 15: 0.8316
# Landmark 16: 1.2546
# Landmark 17: 0.4765
# Overall MED: 2.4414