# Apple Leaf Disease Classifier (PyTorch, from scratch)

A compact, from-scratch CNN for classifying apple leaf diseases (**black_rot**, **cedar_rust**, **scab**) without transfer learning. Includes a robust data loader, evaluation utilities, and automatic reporting (confusion matrix, classification report, top misclassifications, predictions CSV).

## Highlights
- Scratch CNN (no pretrained backbones)
- Deterministic splits + reproducible runs
- Visual + textual reports saved under `runs/`
- Works locally or on Kaggle/Colab

---

## Dataset

Expected layout (folder-per-class under `data/archive`):

```
data/archive/
  Apple_black_rot/
    Black_rot (1).JPG ...
  Apple_cedar_rust/
    Cedar_rust (1).JPG ...
  Apple_scab/
    Scab (1).JPG ...
```

Class names used in code:
- `black_rot`
- `cedar_rust`
- `scab`

An adapter normalizes common folder name variants (e.g., `Apple___Apple_scab` → `scab`).

Split ratios (stratified by class):
- train: 80%
- val: 10%
- test: 10%

---

## Repo Structure

```
apple-leaf-disease/
  data/
    archive/                 # put images here
  src/
    datasets.py              # dataset build + splits + DataLoaders
    transforms.py            # train/val/test transforms
    train.py                 # train loop (AMP supported)
    eval.py                  # eval loop
    predict.py               # inference + confidences + paths
    main.py                  # entrypoint
    models.py                # CNN model definition
  runs/
    ckpt/                    # checkpoints (best.pt)
    vis/                     # reports (auto-generated)
  .gitignore
  README.md
  requirements.txt
```

---

## Setup

```bash
# create & activate venv
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scriptsctivate

pip install -r requirements.txt
```

```bash
cd apple-leaf-disease
```

Minimal `requirements.txt`:
```
torch
torchvision
matplotlib
numpy
tqdm
scikit-learn
```

---

## How to Run

```bash
python src/main.py
```

If you see a CUDA init warning and want to force CPU:
```bash
CUDA_VISIBLE_DEVICES= python3 src/main.py
```

---

## Model

A lightweight CNN with three conv blocks + global average pooling and a small MLP head:

- Input: 224×224 RGB
- Conv(3→32) + ReLU + MaxPool
- Conv(32→64) + ReLU + MaxPool
- Conv(64→128) + ReLU + MaxPool
- AdaptiveAvgPool2d(1×1)
- Linear(128→128) + ReLU + Dropout(0.2)
- Linear(128→3)

Optimizer & loss:
- `AdamW(lr=3e-4, weight_decay=1e-4)`
- `CosineAnnealingLR(T_max=epochs)`
- `CrossEntropyLoss(label_smoothing=0.05)`
- Mixed precision (AMP) enabled if CUDA is available

Transforms:
- Train: `Resize(224)`, `RandomHorizontalFlip(0.5)`, `ToTensor`, `Normalize(ImageNet)`
- Val/Test: `Resize(224)`, `ToTensor`, `Normalize(ImageNet)`

---

## Reproducibility

Global seeds are set for `numpy`, `torch`, and `random`. Directory listings are sorted; only valid image extensions are loaded (`.jpg/.jpeg/.png/.bmp`).

---

## Results (Current Baseline)

**Test loss:** `0.4522`  
**Test accuracy:** `0.9167` (48 images)

Per-class (precision / recall / f1 / support):

- **black_rot**: 0.8095 / 1.0000 / 0.8947 / 17  
- **cedar_rust**: 1.0000 / 1.0000 / 1.0000 / 16  
- **scab**: 1.0000 / 0.7333 / 0.8462 / 15  

Macro avg: precision 0.9365 / recall 0.9111 / f1 0.9136

Artifacts auto-saved to `runs/vis/`:
- `confusion_matrix.png`
- `classification_report.txt`
- `misclassified_topconf.png` (top 24 most confident mistakes)
- `predictions.csv` (path, true, pred, confidence)

Best weights:
- `runs/ckpt/best.pt`

Confusion Matrix:
![Confusion Matrix](runs/vis/confusion_matrix.png)

Misclassified Top Confidences:
![Misclassified Top Confidences](runs/vis/misclassified_topconf.png)

---

## Usage Notes

- **Paths in reports:** `predictions.csv` retains absolute/relative paths for traceability.
- **Speed tips:** `DataLoader(pin_memory=True, num_workers=4)` is enabled when CUDA is available.

---

## Extending

Roadmap ideas:
- Add **macro-F1** tracking for early stopping/checkpointing.
- Data augmentations: `ColorJitter`, `RandomErasing`, `MixUp/CutMix`.
- Lightweight attention: SE/CBAM blocks.
- Leaf ROI crop (HSV green mask) pre-processing.
- TTA at inference (flip/resize averages).
- Export to TorchScript or ONNX for deployment.
- Class-balanced sampling / Focal Loss if imbalance grows.

---

## License

MIT License. See `LICENSE` for details.

---

## Acknowledgments

Thanks to open datasets of apple leaf diseases on Kaggle and the PyTorch community.

![Dataset Link](https://www.kaggle.com/datasets/mhantor/apple-leaf-diseases)