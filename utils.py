# src/utils.py
import torch
import os
from sklearn.metrics import f1_score

def save_checkpoint(state, filename):
    """
    Save model checkpoint (weights + optimizer + epoch).
    Automatically creates directories if needed.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    torch.save(state, filename)
    print(f"✅ Checkpoint saved to: {filename}")


def load_checkpoint(model, optimizer, path, device='cpu'):
    """
    Load model weights and optimizer state from checkpoint.
    Returns the checkpoint dictionary (can include epoch, metrics, etc.)
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found at {path}")
    
    checkpoint = torch.load(path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['opt'])
    print(f"✅ Loaded checkpoint from: {path}")
    return checkpoint


def accuracy(output, target):
    """
    Compute classification accuracy.
    output: model predictions (logits)
    target: true labels
    """
    preds = output.argmax(dim=1)
    correct = (preds == target).sum().item()
    return correct / target.size(0)


def f1_score_macro(output, target):
    """
    Compute macro F1 score (for balanced evaluation).
    Converts predictions and targets to CPU numpy arrays.
    """
    preds = output.argmax(dim=1).detach().cpu().numpy()
    target = target.detach().cpu().numpy()
    return f1_score(target, preds, average='macro')


def get_device():
    """
    Return best available device (GPU if available else CPU).
    """
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_model_summary(model):
    """
    Print model summary: total parameters and trainable parameters.
    """
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model Summary:")
    print(f"  Total parameters: {total:,}")
    print(f"  Trainable parameters: {trainable:,}")
