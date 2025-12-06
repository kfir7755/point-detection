import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import FiveSegmentMeshDataset, calculate_mean_landmarks
from model import PointToLandmarkModel

def train_one_epoch(model, loader, optim):
    model.train()
    running_loss = 0.0
    total = 0
    for data, lm, _, _ in loader:
        data = data.to(args.device) # torch.Size([4, 2048, 11])
        lm = lm.to(args.device) # torch.Size([4, 17, 3])
        optim.zero_grad()
        pred = model(data)
        loss = nn.MSELoss()(pred, lm) * data.shape[0] / args.batch # scale loss to batch size
        loss.backward()
        optim.step()
        running_loss += loss.item() * args.batch # scale back to original loss after optimizer step
        total += data.shape[0]
    return running_loss / total


def evaluate(model, loader, print_per_landmark=False):
    model.eval()
    total_med = 0.0
    total_med_per_landmark = torch.zeros(17)
    count = 0
    with torch.no_grad():
        for data, lm, vertices_mean, max_l2 in loader:
            data = data.to(args.device)
            lm_normalized = lm.to(args.device)
            pred_normalized = model(data)
            
            # Denormalize predictions and ground truth
            vertices_mean, max_l2 = vertices_mean.to(args.device), max_l2.to(args.device)
            pred_true = max_l2.unsqueeze(-1).unsqueeze(-1) * pred_normalized + vertices_mean.unsqueeze(1)
            gt_true = max_l2.unsqueeze(-1).unsqueeze(-1) * lm_normalized + vertices_mean.unsqueeze(1)
            # Compute MED in true coordinates
            med = mean_euclidean_distance(pred_true, gt_true)
            total_med += med
            
            # Compute per-landmark distances
            if print_per_landmark:
                per_lm_dist = torch.norm(pred_true - gt_true, dim=-1).mean(0).cpu()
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

def mean_euclidean_distance(pred: torch.Tensor, gt: torch.Tensor):
    d = torch.norm(pred - gt, dim=-1)
    return d.mean().item()


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, help='root folder containing sample_* folders',
                        default=r'D:\Kfir\data_for_point_detection_larger')
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch', type=int, default=3)
    parser.add_argument('--encoder_layers', type=int, default=3)
    parser.add_argument('--decoder_layers', type=int, default=8)
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--input_dim', type=int, default=11)
    # parser.add_argument('--lr', type=float, default=5e-4)
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # Set random seeds for reproducibility
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    dataset = FiveSegmentMeshDataset(args.data, cache_knn=True)
    n = len(dataset)
    # Compute splits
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

    train_loader = DataLoader(train_dataset, batch_size=args.batch, shuffle=True, num_workers=4, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=n_val, shuffle=False, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=n_test, shuffle=False, num_workers=4)
    # Calculate mean from training data
    # Note: access the underlying dataset if needed, or iterate the subset
    mean_landmarks = calculate_mean_landmarks(train_dataset)
    
    # Move to device for the model init
    mean_landmarks = mean_landmarks.to(args.device)

    # Initialize Model with the calculated means
    model = PointToLandmarkModel(
            initial_landmarks=mean_landmarks,
            input_dim=args.input_dim,
            embed_dim=args.embed_dim,
            encoder_layers=args.encoder_layers,
            decoder_layers=args.decoder_layers
        ).to(args.device)
    
    print(f"Model has {sum(p.numel() for p in model.parameters() if p.requires_grad):_} trainable parameters")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10)
    criterion = nn.MSELoss()
    best_val = float('inf')

    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer)
        val_med = evaluate(model, val_loader)
        scheduler.step(val_med)
        print(f'Epoch {epoch:03d}: train_loss={train_loss:.6f} val_MED={val_med:.6f}')
        if val_med < best_val:
            best_val = val_med
            torch.save(model.state_dict(), f'models_saves/best_gemini_transformer_regressor_{n}.pth')

    print('Training finished. Best val MED:', best_val)

    checkpoint = torch.load(f'models_saves/best_gemini_transformer_regressor_{n}.pth', map_location=args.device, weights_only=True)
    model.load_state_dict(checkpoint)
    test_med = evaluate(model, test_loader, print_per_landmark=True)
    print(f'Test MED: {test_med:.6f}')