# src/train.py
"""
train.py — Train emotion detection model (Happy/Sad or multi-class)
Author: ChatGPT (Your AI Developer)

This script trains a CNN (ResNet18 backbone) on the FER2013 dataset.
It supports binary (happy/sad) or full multi-class emotion detection.
"""

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from torchvision import transforms
from model import EmotionModel
from dataset import FER2013Dataset, ImageFolderDataset
from utils import save_checkpoint, accuracy, get_device, print_model_summary
import yaml
import os
from tqdm import tqdm


# -------------------------------------------------------------
# Image transformations (data augmentation for training)
# -------------------------------------------------------------
def get_transforms(img_size=224):
    train_t = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    val_t = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return train_t, val_t


# -------------------------------------------------------------
# Main training function
# -------------------------------------------------------------
def train(config_path='configs.yaml'):
    # Load configuration file
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
        print("DEBUG: Learning rate value =", cfg.get('learning_rate'), type(cfg.get('learning_rate')))


    # Device setup (GPU if available)
    device = get_device()
    print(f"🧠 Using device: {device}")

    # Get transformations
    train_t, val_t = get_transforms(cfg.get('img_size', 224))

    # Choose dataset type
    train_csv = 'data/fer2013_happy_sad_train.csv'
    val_csv = 'data/fer2013_happy_sad_val.csv'

    if os.path.exists(train_csv) and os.path.exists(val_csv):
        print("📁 Using FER2013 CSV dataset (Happy/Sad)...")
        train_ds = FER2013Dataset(train_csv, transform=train_t)
        val_ds = FER2013Dataset(val_csv, transform=val_t)
    else:
        print("📁 Using ImageFolder dataset (custom images)...")
        train_ds = ImageFolderDataset('data/train', transform=train_t)
        val_ds = ImageFolderDataset('data/val', transform=val_t)

    # Data loaders
    train_loader = DataLoader(train_ds, batch_size=cfg.get('batch_size', 64),
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=cfg.get('batch_size', 64),
                            shuffle=False, num_workers=0)

    # Initialize model
    num_classes = cfg.get('num_classes', 2)
    model = EmotionModel(num_classes=num_classes, pretrained=True).to(device)
    print_model_summary(model)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.get('learning_rate', 1e-4))
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=8, gamma=0.5)

    # Training loop
    epochs = cfg.get('epochs', 30)
    best_val_acc = 0.0

    print("🚀 Starting training...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        total_batches = len(train_loader)

        pbar = tqdm(train_loader, desc=f"Epoch [{epoch+1}/{epochs}]")
        for i, (imgs, labels) in enumerate(pbar):
            imgs, labels = imgs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(imgs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            # Metrics
            batch_acc = accuracy(outputs, labels)
            running_loss += loss.item()
            running_acc += batch_acc

            pbar.set_postfix({
                "loss": f"{running_loss / (i+1):.4f}",
                "acc": f"{running_acc / (i+1):.4f}"
            })

        # Adjust learning rate
        scheduler.step()

        # Validation
        model.eval()
        val_acc = 0.0
        total_val = 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                out = model(imgs)
                preds = out.argmax(1)
                val_acc += (preds == labels).sum().item()
                total_val += labels.size(0)

        val_acc /= total_val
        print(f"\n🎯 Epoch {epoch+1}/{epochs} | Validation Accuracy: {val_acc:.4f}\n")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_checkpoint({
                'model': model.state_dict(),
                'opt': optimizer.state_dict(),
                'epoch': epoch + 1
            }, 'checkpoints/best.pth')

    print(f"✅ Training complete. Best validation accuracy: {best_val_acc:.4f}")


# -------------------------------------------------------------
# Entry point
# -------------------------------------------------------------
if __name__ == '__main__':
    train()
