"""
File for defining and loading datasets. File will return dataloaders
"""

import torch
import numpy as np
import os
import random
from transforms import train_transform, val_transform, test_transform
from PIL import Image
from torch.utils.data import Dataset, DataLoader

# Set the random state
np.random.seed(123)
torch.manual_seed(123)
random.seed(123)

# Constants for config
CLASS_NAMES = ["black_rot", "cedar_rust", "scab"]
ROOT_DIR = []
DATA_PATH = "data/archive"
LABEL_DICT = {name: [] for name in CLASS_NAMES}

TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 1 - (TRAIN_RATIO + VAL_RATIO)

# Append the image paths and separate through labels (robust)
EXTS = {".jpg", ".jpeg", ".png", ".bmp"}

# (Real dir name -> shortened label) - Keys are lowercase
ADAPTER = {
    "apple_black_rot": "black_rot",
    "apple_cedar_rust": "cedar_rust",
    "apple_scab": "scab",

    # Possible variations
    "apple___black_rot": "black_rot",
    "apple___cedar_apple_rust": "cedar_rust",
    "apple___apple_scab": "scab",

    # Safe shortenings
    "black_rot": "black_rot",
    "cedar_rust": "cedar_rust",
    "cedar_apple_rust": "cedar_rust",
    "apple_cedar_rust": "cedar_rust",
    "apple_apple_scab": "scab",
}

ROOT_DIR.clear()
for lab in sorted(os.listdir(DATA_PATH)):
    label_path = os.path.join(DATA_PATH, lab)
    if not os.path.isdir(label_path):
        continue

    # ---- normalize dir name ----
    lab_key = lab.lower().replace(" ", "_")
    lab_norm = ADAPTER.get(lab_key)

    # Heuristik: "apple_" önekini at, kalan CLASS_NAMES'te ise kabul et
    if lab_norm is None and lab_key.startswith("apple_"):
        cand = lab_key.split("apple_", 1)[1]
        if cand in CLASS_NAMES:
            lab_norm = cand

    if lab_norm is None or lab_norm not in CLASS_NAMES:
        # eşleşmeyen klasörleri atla (istersen print ile uyar)
        continue

    for img in sorted(os.listdir(label_path)):
        img_lower = img.lower()
        _, ext = os.path.splitext(img_lower)
        if ext in EXTS:
            img_path = os.path.join(label_path, img)
            ROOT_DIR.append(img_path)
            LABEL_DICT[lab_norm].append(img_path)

# Kısa kontrol çıktıları
print(f"Total images: {len(ROOT_DIR)}")
for k, v in LABEL_DICT.items():
    print(f"{k}: {len(v)}")
print()

train_data = []
val_data = []
test_data = []

label_to_index = {name: i for i, name in enumerate(CLASS_NAMES)}
index_to_label = {i: name for i, name in enumerate(CLASS_NAMES)}

for label, paths in LABEL_DICT.items():
    # Shuffle the paths
    random.shuffle(paths)

    n_total = len(paths)
    n_train = int(n_total * TRAIN_RATIO)
    n_val = int(n_total * VAL_RATIO)
    # n_test -> rest of them

    # Convert labels to indexes
    label_idx = label_to_index[label]

    # Seperate the paths
    train_paths = paths[:n_train]
    val_paths   = paths[n_train:n_train+n_val]
    test_paths  = paths[n_train+n_val:]

    # save as tuple (path, label_idx)
    train_data.extend([(p, label_idx) for p in train_paths])
    val_data.extend([(p, label_idx) for p in val_paths])
    test_data.extend([(p, label_idx) for p in test_paths])

print(f"Train set: {len(train_data)} images")
print(f"Val set  : {len(val_data)} images")
print(f"Test set : {len(test_data)} images")

# Define dataset class
class AppleDataset(Dataset):
    """
    Custom dataset class for pytorch
    """
    def __init__(self, root, transform=None, return_path: bool = False):
        super().__init__()
        self.root = root
        self.transform = transform
        self.return_path = return_path

    def __len__(self):
        return len(self.root)
    
    def __getitem__(self, index):
        img_path, label = self.root[index]
        img = Image.open(img_path).convert("RGB")

        if self.transform:
            img = self.transform(img)

        if self.return_path:
            return img, label, img_path
        else:
            return img, label

# Datasets
train_dataset = AppleDataset(root=train_data, transform=train_transform, return_path=False)
val_dataset = AppleDataset(root=val_data, transform=val_transform, return_path=False)
test_dataset = AppleDataset(root=test_data, transform=test_transform, return_path=True)

# Define a function to load data
def load_data(train_ds, val_ds, test_ds):
    """
    Function for loading data.
    Returns train, val, test dataloaders respectively.
    """
    # Config
    BATCH_SIZE = 16
    NUM_WORKERS = 4
    PIN = torch.cuda.is_available()

    # Load the data
    train_dataloader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                                  num_workers=NUM_WORKERS, pin_memory=PIN, persistent_workers=NUM_WORKERS>0)
    val_dataloader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS, pin_memory=PIN, persistent_workers=NUM_WORKERS>0)
    test_dataloader  = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False,
                                  num_workers=NUM_WORKERS, pin_memory=PIN, persistent_workers=NUM_WORKERS>0)

    return train_dataloader, val_dataloader, test_dataloader

if __name__ == '__main__':
    load_data(train_dataset, val_dataset, test_dataset)