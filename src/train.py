"""
This file allows us to train our model.
"""

import torch
from tqdm import tqdm

# Define scaler
scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())

def train(model, loader, optimizer, criterion, device):
    """
    Model training function.
    """
    # Take device
    device = "cuda" if torch.cuda.is_available() else "cpu"

    model.train()
    running_loss, running_correct, n = 0.0, 0, 0
    
    for X, y in tqdm(loader, leave=False):
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=torch.cuda.is_available()):
            out = model(X)
            loss = criterion(out, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * X.size(0)
        running_correct += (out.argmax(1) == y).sum().item()
        n += X.size(0)

    return running_loss / n, running_correct / n
