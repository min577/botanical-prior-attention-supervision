"""
Dataset, transforms, data splitting, and class imbalance handling.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from PIL import Image
from sklearn.model_selection import StratifiedKFold, train_test_split
from pathlib import Path

import albumentations as A
from albumentations.pytorch import ToTensorV2

from config import (
    DATA_PREPROCESSED, SPLITS_DIR, CLASS_MAP, CLASS_NAMES,
    IMG_SIZE, BATCH_SIZE, K_FOLDS, TEST_RATIO, SEED, NUM_WORKERS
)


def build_file_list():
    """Scan preprocessed directory and build (path, label) list."""
    samples = []
    for class_dir_name, label in CLASS_MAP.items():
        class_dir = DATA_PREPROCESSED / class_dir_name
        if not class_dir.exists():
            raise FileNotFoundError(f"Preprocessed directory not found: {class_dir}")
        for img_path in sorted(class_dir.glob("*.jpg")) + sorted(class_dir.glob("*.png")):
            samples.append((str(img_path), label))
    return samples


def create_splits():
    """
    Split data: 15% test holdout, remaining into 5-fold stratified CV.
    Saves CSV files.
    """
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)
    samples = build_file_list()
    paths, labels = zip(*samples)
    paths, labels = np.array(paths), np.array(labels)

    # Stratified test split
    train_val_idx, test_idx = train_test_split(
        np.arange(len(labels)), test_size=TEST_RATIO,
        stratify=labels, random_state=SEED
    )

    # Save test set
    test_df = pd.DataFrame({"path": paths[test_idx], "label": labels[test_idx]})
    test_df.to_csv(SPLITS_DIR / "test.csv", index=False)
    print(f"Test set: {len(test_df)} samples")
    print(f"  Distribution: {dict(zip(*np.unique(labels[test_idx], return_counts=True)))}")

    # K-fold on train+val
    tv_paths = paths[train_val_idx]
    tv_labels = labels[train_val_idx]

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train_idx, val_idx) in enumerate(skf.split(tv_paths, tv_labels)):
        train_df = pd.DataFrame({"path": tv_paths[train_idx], "label": tv_labels[train_idx]})
        val_df = pd.DataFrame({"path": tv_paths[val_idx], "label": tv_labels[val_idx]})
        train_df.to_csv(SPLITS_DIR / f"train_fold{fold}.csv", index=False)
        val_df.to_csv(SPLITS_DIR / f"val_fold{fold}.csv", index=False)
        print(f"Fold {fold}: train={len(train_df)}, val={len(val_df)}")

    print(f"\nSplit files saved to {SPLITS_DIR}")


def get_train_transforms():
    return A.Compose([
        A.RandomResizedCrop(size=(IMG_SIZE, IMG_SIZE), scale=(0.7, 1.0), ratio=(0.8, 1.2)),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.RandomRotate90(p=0.5),
        A.Affine(rotate=(-180, 180), p=0.3),
        A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05, p=0.5),
        A.GaussianBlur(blur_limit=(3, 7), p=0.2),
        A.CoarseDropout(num_holes_range=(1, 3), hole_height_range=(20, 60),
                        hole_width_range=(20, 60), fill=0, p=0.3),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms():
    return A.Compose([
        A.Resize(IMG_SIZE, IMG_SIZE),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


class HerbDataset(Dataset):
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        img = np.array(img)
        label = int(row["label"])

        if self.transform:
            augmented = self.transform(image=img)
            img = augmented["image"]

        return img, label


def get_weighted_sampler(dataset):
    """Create WeightedRandomSampler for class imbalance."""
    labels = dataset.df["label"].values
    class_counts = np.bincount(labels, minlength=4)
    class_weights = 1.0 / (class_counts + 1e-6)
    sample_weights = class_weights[labels]
    sampler = WeightedRandomSampler(
        weights=torch.DoubleTensor(sample_weights),
        num_samples=len(sample_weights),
        replacement=True
    )
    return sampler


def get_dataloaders(fold):
    """Get train/val dataloaders for a given fold."""
    train_dataset = HerbDataset(
        SPLITS_DIR / f"train_fold{fold}.csv",
        transform=get_train_transforms()
    )
    val_dataset = HerbDataset(
        SPLITS_DIR / f"val_fold{fold}.csv",
        transform=get_val_transforms()
    )
    test_dataset = HerbDataset(
        SPLITS_DIR / "test.csv",
        transform=get_val_transforms()
    )

    sampler = get_weighted_sampler(train_dataset)

    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, sampler=sampler,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    return train_loader, val_loader, test_loader


# ── MixUp / CutMix ──

def mixup_data(x, y, alpha=0.4):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def cutmix_data(x, y, alpha=1.0):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)

    _, _, H, W = x.shape
    cut_ratio = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_ratio)
    cut_h = int(H * cut_ratio)
    cx = np.random.randint(W)
    cy = np.random.randint(H)
    x1 = np.clip(cx - cut_w // 2, 0, W)
    y1 = np.clip(cy - cut_h // 2, 0, H)
    x2 = np.clip(cx + cut_w // 2, 0, W)
    y2 = np.clip(cy + cut_h // 2, 0, H)

    x[:, :, y1:y2, x1:x2] = x[index, :, y1:y2, x1:x2]
    lam = 1 - ((x2 - x1) * (y2 - y1) / (W * H))
    y_a, y_b = y, y[index]
    return x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


if __name__ == "__main__":
    create_splits()
    # Quick check
    train_loader, val_loader, test_loader = get_dataloaders(fold=0)
    batch = next(iter(train_loader))
    print(f"Batch shape: {batch[0].shape}, Labels: {batch[1]}")
    print(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}, Test batches: {len(test_loader)}")
