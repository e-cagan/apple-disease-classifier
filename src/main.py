"""
Our main function to try out our model.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import itertools
import csv
from sklearn.metrics import confusion_matrix, classification_report
from PIL import ImageFile
from pathlib import Path
from eval import evaluate
from train import train
from predict import predict
from datasets import load_data, train_dataset, val_dataset, test_dataset
from model import CNNModel

# Preventing possible image truncated error
ImageFile.LOAD_TRUNCATED_IMAGES = True

def main():
    # Config
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    EPOCHS = 10
    model = CNNModel(num_classes=3).to(DEVICE)
    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    best_val_acc = 0.0
    ckpt_dir = Path("runs/ckpt"); ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Load the data
    train_loader, val_loader, test_loader = load_data(train_dataset, val_dataset, test_dataset)

    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = train(model, train_loader, optimizer, criterion, DEVICE)
        va_loss, va_acc = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        print(f"[{epoch:02d}/{EPOCHS}] train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f}")

        if va_acc > best_val_acc:
            best_val_acc = va_acc
            torch.save({'model': model.state_dict(),
                        'epoch': epoch,
                        'val_acc': va_acc}, ckpt_dir / "best.pt")

    # Predict the outcomes on test set
    # Load best weights
    best = torch.load(ckpt_dir / "best.pt", map_location=DEVICE)
    model.load_state_dict(best['model'])

    # Loss/Accuracy (with eval)
    te_loss, te_acc = evaluate(model, test_loader, criterion, DEVICE)
    print(f"TEST  loss {te_loss:.4f} acc {te_acc:.4f}")

    # 4.2: Prediction/report (with predict)
    y_true, y_pred, y_prob, paths = predict(model, test_loader, DEVICE)

    # Dirs
    vis_dir = Path("runs/vis"); vis_dir.mkdir(parents=True, exist_ok=True)

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(3)))
    classes = ["black_rot", "cedar_rust", "scab"]

    # Plotting subplots
    fig, ax = plt.subplots(figsize=(5, 5), dpi=150)
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=classes, yticklabels=classes,
        ylabel='True', xlabel='Pred')

    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    thresh = cm.max() / 2.0
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):
        ax.text(j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(vis_dir / "confusion_matrix.png", bbox_inches='tight')
    plt.close(fig)

    # Classification report (txt)
    report = classification_report(y_true, y_pred, target_names=classes, digits=4)
    with open(vis_dir / "classification_report.txt", "w") as f:
        f.write(f"Test loss: {te_loss:.4f}, Test acc: {te_acc:.4f}\n\n")
        f.write(report)

    # Save misclassified instances (Most confident misclassifications)
    mis_idx = np.where(y_true != y_pred)[0]
    order = np.argsort(-y_prob[mis_idx])  # descending
    topk = mis_idx[order][:24]  # ilk 24 görsel

    # Grid plot
    cols, rows = 6, 4
    fig, axes = plt.subplots(rows, cols, figsize=(cols*2.0, rows*2.0), dpi=150)
    axes = axes.flatten()

    for ax_i, idx in enumerate(topk):
        ax = axes[ax_i]
        try:
            img = plt.imread(paths[idx])
            ax.imshow(img)
            ax.set_title(f"T:{classes[y_true[idx]]}\nP:{classes[y_pred[idx]]}\nconf:{y_prob[idx]:.2f}",
                        fontsize=8)
            ax.axis('off')
        except Exception as e:
            ax.axis('off')
            ax.set_title("read_err", fontsize=8)

    # Fill the empty cells
    for j in range(len(topk), rows*cols):
        axes[j].axis('off')

    fig.tight_layout()
    fig.savefig(vis_dir / "misclassified_topconf.png", bbox_inches='tight')
    plt.close(fig)

    # Save results also as a csv file
    with open(vis_dir / "predictions.csv", "w", newline='') as f:
        writer = csv.writer(f)
        writer.writerow(["path", "true", "pred", "conf"])
        for p, t, pr, cf in zip(paths, y_true, y_pred, y_prob):
            writer.writerow([p, classes[t], classes[pr], f"{cf:.4f}"])

if __name__ == '__main__':
    main()