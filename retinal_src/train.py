import os
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import warnings

# Filter warnings for classes with no positive cases during initial epochs
warnings.filterwarnings('ignore')

from retinal_src.dataset import RFMiDDataset
from retinal_src.model import MultiLabelEfficientNet
from retinal_src.preprocessing import get_train_transforms, get_val_transforms

class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps

    def forward(self, inputs, targets):
        probs = torch.sigmoid(inputs)
        
        # Positive loss term (gamma_pos = 0 means full penalty for missing positive cases)
        loss_pos = targets * torch.log(probs.clamp(min=self.eps))
        if self.gamma_pos > 0:
            loss_pos *= (1 - probs) ** self.gamma_pos
            
        # Negative loss term with clipping (gamma_neg = 4 suppresses easy negatives)
        probs_neg = 1.0 - probs
        if self.clip is not None and self.clip > 0:
            probs_neg = (probs_neg + self.clip).clamp(max=1.0)
        loss_neg = (1.0 - targets) * torch.log(probs_neg.clamp(min=self.eps))
        if self.gamma_neg > 0:
            loss_neg *= probs ** self.gamma_neg
            
        loss = - (loss_pos + loss_neg)
        return loss.mean()

def train_one_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    total_batches = len(dataloader)
    for i, (images, labels, _) in enumerate(dataloader):
        images = images.to(device)
        labels = labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item() * images.size(0)
        
        if (i + 1) % 10 == 0 or (i + 1) == total_batches:
            print(f"  Batch {i+1}/{total_batches} - Loss: {loss.item():.4f}", flush=True)
            
    return running_loss / len(dataloader.dataset)

def evaluate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_labels = []
    all_preds = []
    
    with torch.no_grad():
        for images, labels, _ in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            
            # Sigmoid activation to get probabilities
            probs = torch.sigmoid(outputs)
            
            all_labels.append(labels.cpu().numpy())
            all_preds.append(probs.cpu().numpy())
            
    val_loss = running_loss / len(dataloader.dataset)
    all_labels = np.vstack(all_labels)
    all_preds = np.vstack(all_preds)
    
    # Binarize predictions at threshold 0.5
    all_preds_bin = (all_preds >= 0.5).astype(int)
    
    # Calculate macro evaluation metrics
    metrics = {
        "val_loss": val_loss,
        "accuracy": accuracy_score(all_labels, all_preds_bin),
        "precision_macro": precision_score(all_labels, all_preds_bin, average='macro', zero_division=0),
        "recall_macro": recall_score(all_labels, all_preds_bin, average='macro', zero_division=0),
        "f1_macro": f1_score(all_labels, all_preds_bin, average='macro', zero_division=0),
    }
    
    # ROC-AUC calculation (handling classes with single label value if present)
    try:
        metrics["roc_auc_macro"] = roc_auc_score(all_labels, all_preds, average='macro', multi_class='ovr')
    except ValueError:
        metrics["roc_auc_macro"] = 0.0
        
    return metrics, all_labels, all_preds

def main(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Ensure checkpoints directory exists
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    # Create datasets
    train_dataset = RFMiDDataset(
        csv_file=args.train_csv,
        img_dir=args.train_img_dir,
        transform=get_train_transforms(),
        use_clahe=args.use_clahe
    )
    
    val_dataset = RFMiDDataset(
        csv_file=args.val_csv,
        img_dir=args.val_img_dir,
        transform=get_val_transforms(),
        use_clahe=args.use_clahe
    )
    
    num_classes = len(train_dataset.classes)
    print(f"Number of classes to classify: {num_classes}")
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
    
    # Calculate class-weighted loss (pos_weight) to handle high multi-label imbalance
    labels_df = train_dataset.labels_df
    classes = train_dataset.classes
    pos_weights = []
    for cls in classes:
        positives = labels_df[cls].sum()
        negatives = len(labels_df) - positives
        weight = negatives / max(positives, 1.0)
        weight = min(weight, 50.0)  # Cap the weight at 50.0 to prevent gradient explosion
        pos_weights.append(weight)
    
    pos_weight_tensor = torch.tensor(pos_weights, dtype=torch.float32).to(device)
    print(f"Calculated class-weights (capped at 50.0). Sample weights (first 5): {pos_weights[:5]}")
    
    # Initialize model
    model = MultiLabelEfficientNet(num_classes=num_classes).to(device)
    
    # Use Asymmetric Loss to handle class imbalance and suppress background false positives
    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0)
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=2, factor=0.5)
    
    best_val_loss = float('inf')
    
    print("Starting training...")
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, _, _ = evaluate(model, val_loader, criterion, device)
        
        val_loss = val_metrics["val_loss"]
        scheduler.step(val_loss)
        
        print(f"Epoch {epoch}/{args.epochs} - "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Acc: {val_metrics['accuracy']:.4f} | "
              f"F1 Macro: {val_metrics['f1_macro']:.4f} | "
              f"AUC: {val_metrics['roc_auc_macro']:.4f}")
              
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            checkpoint_path = os.path.join(args.checkpoint_dir, "best_model.pth")
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'classes': train_dataset.classes,
                'val_loss': val_loss
            }, checkpoint_path)
            print(f"--> Saved best checkpoint to {checkpoint_path}")
            
    print("Training completed!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Multi-Disease Retinal Fundus Classifier")
    parser.add_argument("--train_csv", type=str, default="archive (4)/Training_set/RFMiD_Training_Labels.csv")
    parser.add_argument("--train_img_dir", type=str, default="archive (4)/Training_set")
    parser.add_argument("--val_csv", type=str, default="archive (4)/Validation_set/RFMiD_Validation_Labels.csv")
    parser.add_argument("--val_img_dir", type=str, default="archive (4)/Validation_set")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-3)
    parser.add_argument("--use_clahe", type=bool, default=True)
    
    args = parser.parse_args()
    main(args)
