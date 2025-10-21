"""
This file allows us to evaluate our model.
"""

import torch

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """
    Function that allows us to evaluate our model.
    """
    model.eval()
    running_loss, running_correct, n = 0.0, 0, 0

    for batch in loader:
        # 2'li veya 3'lü gelmesine göre ayır
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            X, y, _ = batch
        else:
            X, y = batch

        X, y = X.to(device), y.to(device)

        out = model(X)
        loss = criterion(out, y)

        running_loss += loss.item() * X.size(0)
        running_correct += (out.argmax(1) == y).sum().item()
        n += X.size(0)

    return running_loss / n, running_correct / n
