"""
This file allows us to use our model to predict the class.
"""

import torch
import numpy as np
import torch.nn.functional as F

@torch.no_grad()
def predict(model, loader, device):
    """
    Model predict function.
    """
    model.eval()
    y_true, y_pred, y_prob, paths = [], [], [], []

    for batch in loader:
        # Unpack 2-tuple or 3-tuple
        if isinstance(batch, (list, tuple)) and len(batch) == 3:
            X, y, batch_paths = batch
        else:
            X, y = batch
            batch_paths = [None] * len(y)

        X = X.to(device)
        logits = model(X)
        probs  = F.softmax(logits, dim=1)
        conf, pred = probs.max(dim=1)

        y_true.extend(y.cpu().numpy().tolist())
        y_pred.extend(pred.cpu().numpy().tolist())
        y_prob.extend(conf.cpu().numpy().tolist())
        paths.extend(batch_paths)

    return np.array(y_true), np.array(y_pred), np.array(y_prob), paths
