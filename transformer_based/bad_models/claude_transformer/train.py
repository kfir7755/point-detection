import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# Improved loss functions

class AdaptiveLandmarkLoss(nn.Module):
    """
    Combines multiple loss terms for better landmark prediction:
    1. MSE on coordinates
    2. Smooth L1 for robustness to outliers
    3. Optional per-landmark weighting
    """
    def __init__(self, num_landmarks=17, use_smooth_l1=True, landmark_weights=None, device='cuda'):
        super().__init__()
        self.use_smooth_l1 = use_smooth_l1
        self.device = device
        
        if landmark_weights is not None:
            self.register_buffer('weights', torch.tensor(landmark_weights).to(device))
        else:
            self.register_buffer('weights', torch.ones(num_landmarks).to(device))
    
    def forward(self, pred, target):
        """
        Args:
            pred: [B, num_landmarks, 3]
            target: [B, num_landmarks, 3]
        """
        # Per-landmark euclidean distance
        distances = torch.norm(pred - target, dim=-1)  # [B, num_landmarks]
        
        # Apply landmark weights
        weighted_distances = distances * self.weights.unsqueeze(0)
        
        if self.use_smooth_l1:
            # Smooth L1 is less sensitive to outliers
            loss = nn.functional.smooth_l1_loss(
                weighted_distances, 
                torch.zeros_like(weighted_distances)
            )
        else:
            loss = weighted_distances.mean()
        
        return loss


class CharbonnierLoss(nn.Module):
    """
    Charbonnier loss (pseudo-Huber) - robust to outliers
    More stable than L1, smoother than L2
    """
    def __init__(self, epsilon=1e-3):
        super().__init__()
        self.epsilon = epsilon
    
    def forward(self, pred, target):
        diff = pred - target
        loss = torch.sqrt(diff ** 2 + self.epsilon ** 2)
        return loss.mean()


def train_one_epoch(model, loader, optimizer, criterion, device, use_gradient_clipping=True):
    model.train()
    running_loss = 0.0
    total = 0
    
    for data, lm, _, _ in loader:
        data = data.to(device)
        lm = lm.to(device)
        
        optimizer.zero_grad()
        pred = model(data)
        
        # Compute loss
        loss = criterion(pred, lm)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping for stability
        if use_gradient_clipping:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        running_loss += loss.item() * data.shape[0]
        total += data.shape[0]
    
    return running_loss / total


def evaluate(model, loader, device, print_per_landmark=False):
    model.eval()
    total_med = 0.0
    total_med_per_landmark = torch.zeros(17)
    count = 0
    
    with torch.no_grad():
        for data, lm, vertices_mean, max_l2 in loader:
            data = data.to(device)
            lm_normalized = lm.to(device)
            pred_normalized = model(data)
            
            # Denormalize predictions and ground truth
            vertices_mean = vertices_mean.to(device)
            max_l2 = max_l2.to(device)
            pred_true = max_l2.unsqueeze(-1).unsqueeze(-1) * pred_normalized + vertices_mean.unsqueeze(1)
            gt_true = max_l2.unsqueeze(-1).unsqueeze(-1) * lm_normalized + vertices_mean.unsqueeze(1)
            
            # Compute MED in true coordinates
            distances = torch.norm(pred_true - gt_true, dim=-1)  # [B, 17]
            med = distances.mean().item()
            total_med += med
            
            # Per-landmark distances
            if print_per_landmark:
                per_lm_dist = distances.mean(0).cpu()
                total_med_per_landmark += per_lm_dist
            
            count += 1
    
    avg_med = total_med / count if count > 0 else 0.0
    
    if print_per_landmark and count > 0:
        avg_per_lm = total_med_per_landmark / count
        print("\n--- Per-Landmark MED (averaged across samples) ---")
        for i, dist in enumerate(avg_per_lm):
            print(f"Landmark {i+1:2d}: {dist:.6f}")
        print(f"Overall MED: {avg_med:.6f}\n")
    
    return avg_med


# Weight initialization
def initialize_weights(model):
    """Better weight initialization for transformers"""
    for name, param in model.named_parameters():
        if 'weight' in name and param.dim() > 1:
            nn.init.xavier_uniform_(param)
        elif 'bias' in name:
            nn.init.constant_(param, 0.0)
        elif 'query_embeddings' in name:
            # Small initialization for query embeddings
            nn.init.normal_(param, mean=0.0, std=0.01)


# Warmup scheduler
class WarmupCosineScheduler:
    """Learning rate scheduler with warmup and cosine decay"""
    def __init__(self, optimizer, warmup_epochs, total_epochs, base_lr, min_lr=1e-6):
        self.optimizer = optimizer
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.current_epoch = 0
    
    def step(self):
        if self.current_epoch < self.warmup_epochs:
            # Linear warmup
            lr = self.base_lr * (self.current_epoch + 1) / self.warmup_epochs
        else:
            # Cosine decay
            progress = (self.current_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            lr = self.min_lr + (self.base_lr - self.min_lr) * 0.5 * (1 + np.cos(np.pi * progress))
        
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = lr
        
        self.current_epoch += 1
        return lr


# Main training script improvements
def main():
    import argparse
    from dataset import FiveSegmentMeshDataset
    from model import PointToLandmarkModel
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default=r'D:\Kfir\data_for_point_detection_larger')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--encoder_layers', type=int, default=4)
    parser.add_argument('--decoder_layers', type=int, default=6)
    parser.add_argument('--embed_dim', type=int, default=256)
    parser.add_argument('--input_dim', type=int, default=11)
    parser.add_argument('--base_lr', type=float, default=1e-4)
    parser.add_argument('--warmup_epochs', type=int, default=20)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--loss_type', type=str, default='adaptive', choices=['mse', 'adaptive', 'charbonnier'])
    args = parser.parse_args()

    # Set seeds
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Dataset
    dataset = FiveSegmentMeshDataset(args.data, cache_knn=True)
    n = len(dataset)
    n_test = max(1, n // 5)
    n_val = max(1, (n - n_test) // 6)
    n_train = n - n_val - n_test
    
    print(f'Data split: {n_train} train, {n_val} validation, {n_test} test')
    
    train_indices = list(range(0, n_train))
    val_indices = list(range(n_train, n_train + n_val))
    test_indices = list(range(n_train + n_val, n))
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)

    train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True, 
                             num_workers=4, drop_last=True, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch, shuffle=False, 
                           num_workers=4, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=args.batch, shuffle=False, 
                            num_workers=4, pin_memory=True)

    # Model
    model = PointToLandmarkModel(
        args.input_dim, 
        args.embed_dim, 
        args.encoder_layers, 
        args.decoder_layers
    ).to(args.device)
    
    # Initialize weights
    initialize_weights(model)
    
    print(f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad):_} trainable parameters")

    # Loss function
    if args.loss_type == 'adaptive':
        criterion = AdaptiveLandmarkLoss(num_landmarks=17, use_smooth_l1=True)
    elif args.loss_type == 'charbonnier':
        criterion = CharbonnierLoss()
    else:
        criterion = nn.MSELoss()

    # Optimizer with weight decay
    optimizer = torch.optim.AdamW(
        model.parameters(), 
        lr=args.base_lr,
        weight_decay=1e-4,
        betas=(0.9, 0.999)
    )
    
    # Scheduler with warmup
    scheduler = WarmupCosineScheduler(
        optimizer, 
        warmup_epochs=args.warmup_epochs,
        total_epochs=args.epochs,
        base_lr=args.base_lr,
        min_lr=1e-6
    )

    best_val = float('inf')
    patience_counter = 0
    patience = 50

    for epoch in range(1, args.epochs + 1):
        # Update learning rate
        current_lr = scheduler.step()
        
        # Train
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, args.device)
        
        # Validate
        val_med = evaluate(model, val_loader, args.device)
        
        print(f'Epoch {epoch:03d}: lr={current_lr:.6f} train_loss={train_loss:.6f} val_MED={val_med:.6f}')
        
        # Save best model
        if val_med < best_val:
            best_val = val_med
            patience_counter = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_med': val_med,
            }, f'models_saves/best_model_{n}.pth')
            print(f'✓ New best model saved (val_MED: {val_med:.6f})')
        else:
            patience_counter += 1
        
        # Early stopping
        if patience_counter >= patience:
            print(f'Early stopping at epoch {epoch}')
            break

    print(f'\nTraining finished. Best val MED: {best_val:.6f}')

    # Load best model and evaluate on test set
    checkpoint = torch.load(f'models_saves/best_model_{n}.pth', map_location=args.device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_med = evaluate(model, test_loader, args.device, print_per_landmark=True)
    print(f'Test MED: {test_med:.6f}')


if __name__ == "__main__":
    main()