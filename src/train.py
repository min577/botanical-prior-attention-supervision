"""
Training loop: 2-phase fine-tuning with K-fold CV.
Phase 1: Freeze backbone, train head only (5 epochs)
Phase 2: Unfreeze all, discriminative LR with cosine annealing
"""

import os
import sys
import json
import time
import argparse
import warnings
import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import f1_score
from tqdm import tqdm

from config import (
    MODEL_CONFIGS, CHECKPOINT_DIR, LOG_DIR, RESULTS_DIR,
    MAX_EPOCHS, BASE_LR, WARMUP_EPOCHS, FREEZE_EPOCHS,
    EARLY_STOP_PATIENCE, WEIGHT_DECAY, FOCAL_GAMMA,
    MIXUP_ALPHA, CUTMIX_ALPHA, K_FOLDS, NUM_CLASSES, SEED
)
from dataset import get_dataloaders, mixup_data, cutmix_data, mixup_criterion
from models import create_model, freeze_backbone, unfreeze_all, get_parameter_groups
from losses import get_focal_loss

warnings.filterwarnings("ignore")


def set_seed(seed=SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps):
    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, scaler, device, epoch):
    model.train()
    running_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc=f"  Train Epoch {epoch}", leave=False)
    for batch_idx, (images, labels) in enumerate(pbar):
        images, labels = images.to(device), labels.to(device)

        # Apply MixUp or CutMix randomly
        use_mix = np.random.random()
        if use_mix < 0.3:
            images, labels_a, labels_b, lam = mixup_data(images, labels, MIXUP_ALPHA)
            mixed = True
        elif use_mix < 0.6:
            images, labels_a, labels_b, lam = cutmix_data(images, labels, CUTMIX_ALPHA)
            mixed = True
        else:
            mixed = False

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(images)
            if mixed:
                loss = mixup_criterion(criterion, outputs, labels_a, labels_b, lam)
            else:
                loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item()
        preds = outputs.argmax(dim=1)
        if mixed:
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels_a.cpu().numpy())
        else:
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        pbar.set_postfix(loss=f"{loss.item():.4f}")

    avg_loss = running_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return avg_loss, f1


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(images)
            loss = criterion(outputs, labels)
        running_loss += loss.item()
        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    avg_loss = running_loss / len(loader)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return avg_loss, f1, acc


def train_fold(model_name, fold, device):
    """Train a single model on a single fold."""
    print(f"\n{'='*60}")
    print(f"Model: {model_name} | Fold: {fold}")
    print(f"{'='*60}")

    # Setup
    train_loader, val_loader, _ = get_dataloaders(fold)

    # Class counts from training set for focal loss
    train_labels = train_loader.dataset.df["label"].values
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    print(f"Train class distribution: {dict(enumerate(class_counts))}")

    criterion = get_focal_loss(class_counts, gamma=FOCAL_GAMMA)
    model = create_model(model_name).to(device)

    # TensorBoard
    log_path = LOG_DIR / f"{model_name}_fold{fold}"
    writer = SummaryWriter(str(log_path))

    # ── Phase 1: Frozen backbone ──
    print("\n--- Phase 1: Frozen backbone ---")
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=BASE_LR * 10, weight_decay=WEIGHT_DECAY
    )
    scaler = GradScaler()

    for epoch in range(FREEZE_EPOCHS):
        train_loss, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, None, scaler, device, epoch
        )
        val_loss, val_f1, val_acc = validate(model, val_loader, criterion, device)
        print(f"  Phase1 Epoch {epoch}: train_loss={train_loss:.4f} train_f1={train_f1:.4f} "
              f"| val_loss={val_loss:.4f} val_f1={val_f1:.4f} val_acc={val_acc:.4f}")
        writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("f1", {"train": train_f1, "val": val_f1}, epoch)

    # ── Phase 2: Full fine-tuning ──
    print("\n--- Phase 2: Full fine-tuning ---")
    unfreeze_all(model)
    param_groups = get_parameter_groups(model, BASE_LR)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

    total_steps = (MAX_EPOCHS - FREEZE_EPOCHS) * len(train_loader)
    warmup_steps = WARMUP_EPOCHS * len(train_loader)
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_f1 = 0.0
    patience_counter = 0
    best_epoch = 0

    ckpt_dir = CHECKPOINT_DIR / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(FREEZE_EPOCHS, MAX_EPOCHS):
        train_loss, train_f1 = train_one_epoch(
            model, train_loader, criterion, optimizer, scheduler, scaler, device, epoch
        )
        val_loss, val_f1, val_acc = validate(model, val_loader, criterion, device)

        print(f"  Epoch {epoch}: train_loss={train_loss:.4f} train_f1={train_f1:.4f} "
              f"| val_loss={val_loss:.4f} val_f1={val_f1:.4f} val_acc={val_acc:.4f}")

        writer.add_scalars("loss", {"train": train_loss, "val": val_loss}, epoch)
        writer.add_scalars("f1", {"train": train_f1, "val": val_f1}, epoch)
        writer.add_scalar("val_acc", val_acc, epoch)
        writer.add_scalar("lr", optimizer.param_groups[-1]["lr"], epoch)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            patience_counter = 0
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_f1": val_f1,
                "val_acc": val_acc,
            }, ckpt_dir / f"best_fold{fold}.pt")
            print(f"  ** New best val F1: {val_f1:.4f} (epoch {epoch}) **")
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"  Early stopping at epoch {epoch} (best epoch: {best_epoch})")
            break

    writer.close()
    print(f"\nFold {fold} complete. Best val F1: {best_val_f1:.4f} at epoch {best_epoch}")
    return best_val_f1, best_epoch


def train_model(model_name, device):
    """Train a model across all K folds."""
    set_seed()
    fold_results = []

    for fold in range(K_FOLDS):
        best_f1, best_epoch = train_fold(model_name, fold, device)
        fold_results.append({
            "fold": fold,
            "best_val_f1": best_f1,
            "best_epoch": best_epoch
        })
        torch.cuda.empty_cache()

    # Summary
    f1_scores = [r["best_val_f1"] for r in fold_results]
    summary = {
        "model": model_name,
        "family": MODEL_CONFIGS[model_name]["family"],
        "fold_results": fold_results,
        "mean_val_f1": float(np.mean(f1_scores)),
        "std_val_f1": float(np.std(f1_scores)),
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / f"{model_name}_cv_results.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'='*60}")
    print(f"{model_name} CV Results: F1 = {np.mean(f1_scores):.4f} +/- {np.std(f1_scores):.4f}")
    print(f"{'='*60}")
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True, choices=list(MODEL_CONFIGS.keys()))
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} ({torch.cuda.get_device_name(args.gpu)})")

    train_model(args.model, device)


if __name__ == "__main__":
    main()
