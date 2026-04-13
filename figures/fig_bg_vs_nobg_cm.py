"""
Generate Fig. 7: BG vs NoBG confusion matrix comparison (6 models × 2 columns).
BG: from test_results JSON (predictions/labels).
NoBG: from checkpoint inference on test set.
"""
import sys
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
FIG_DIR = OUT_BASE / "paper_figures"
FIG_DIR.mkdir(exist_ok=True)

# BG paths
BG_RESULTS_DIR = OUT_BASE / "results"
BG_SPLITS_DIR = OUT_BASE / "splits"

# NoBG paths
NOBG_DIR = OUT_BASE / "preprocessed_nobg"
NOBG_SPLITS_DIR = OUT_BASE / "splits_nobg"
NOBG_CKPT_DIR = OUT_BASE / "checkpoints_nobg"

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "deit3_base", "swin_base", "vit_base"]
MODEL_LABELS = {
    "densenet121": "DenseNet-121",
    "efficientnetv2_m": "EfficientNetV2-M",
    "convnext_base": "ConvNeXt-B",
    "deit3_base": "DeiT-III-B",
    "swin_base": "Swin-B",
    "vit_base": "ViT-B",
}
CLASS_NAMES = ["RHRA", "RHRI", "YAJE", "RHEI"]

# Best folds (BG: from test_results, NoBG: from fig_confusion_matrix.py)
BG_BEST_FOLDS = {
    "densenet121": 0,
    "efficientnetv2_m": 2,
    "convnext_base": 0,
    "deit3_base": 2,
    "swin_base": 0,
    "vit_base": 2,
}
NOBG_BEST_FOLDS = {
    "densenet121": 3,
    "efficientnetv2_m": 3,
    "convnext_base": 4,
    "deit3_base": 1,
    "swin_base": 3,
    "vit_base": 3,
}


class SimpleDataset(Dataset):
    def __init__(self, df, transform):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row['path']).convert('RGB')
        img = self.transform(img)
        return img, row['label']


def get_bg_cm(model_name):
    """Get confusion matrix from BG test_results JSON."""
    path = BG_RESULTS_DIR / f"{model_name}_test_results.json"
    with open(path) as f:
        data = json.load(f)

    best_fold = BG_BEST_FOLDS[model_name]
    fr = data['fold_results'][best_fold]
    preds = np.array(fr['predictions'])
    labels = np.array(fr['labels'])
    f1 = f1_score(labels, preds, average='macro')
    cm = confusion_matrix(labels, preds, labels=range(4))
    return cm, f1


def get_nobg_cm(model_name, transform):
    """Get confusion matrix by running NoBG checkpoint on test set."""
    from config import IMG_SIZE
    from models import create_model

    # Load test set
    test_path = NOBG_SPLITS_DIR / "test.csv"
    if not test_path.exists():
        test_path = NOBG_SPLITS_DIR / "val_fold0.csv"
    test_df = pd.read_csv(test_path)
    test_ds = SimpleDataset(test_df, transform)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4)

    best_fold = NOBG_BEST_FOLDS[model_name]
    ckpt_path = NOBG_CKPT_DIR / model_name / f"best_fold{best_fold}.pt"
    if not ckpt_path.exists():
        print(f"  WARNING: {ckpt_path} not found")
        return None, None

    model = create_model(model_name)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model = model.to(DEVICE).eval()

    all_preds, all_labels = [], []
    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            outputs = model(imgs)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    f1 = f1_score(all_labels, all_preds, average='macro')
    cm = confusion_matrix(all_labels, all_preds, labels=range(4))

    del model
    torch.cuda.empty_cache()
    return cm, f1


def plot_cm(ax, cm, f1, title, show_ylabel=True):
    """Plot a single confusion matrix on the given axes."""
    cm_norm = cm.astype(float) / (cm.sum(axis=1, keepdims=True) + 1e-8)

    im = ax.imshow(cm_norm, cmap='Blues', vmin=0, vmax=1, aspect='equal')

    for i in range(4):
        for j in range(4):
            val = cm_norm[i, j]
            count = cm[i, j]
            color = 'white' if val > 0.5 else 'black'
            ax.text(j, i, f'{val:.2f}\n({count})', ha='center', va='center',
                    fontsize=13, fontweight='bold', color=color)

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(CLASS_NAMES, fontsize=14)
    ax.set_yticklabels(CLASS_NAMES, fontsize=14)
    ax.set_xlabel('Predicted', fontsize=15)
    if show_ylabel:
        ax.set_ylabel('True', fontsize=15)
    ax.set_title(title, fontsize=16, fontweight='bold')


def main():
    from config import IMG_SIZE

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    # --- Main figure: 2 rows × 3 cols (top: BG, bottom: NoBG) ---
    MAIN_MODELS = ["swin_base", "convnext_base", "vit_base"]
    n_main = len(MAIN_MODELS)
    fig, axes = plt.subplots(2, n_main, figsize=(n_main * 3.8, 8))

    for col, model_name in enumerate(MAIN_MODELS):
        print(f"[Main] Processing {model_name}...")
        label = MODEL_LABELS[model_name]

        bg_cm, bg_f1 = get_bg_cm(model_name)
        plot_cm(axes[0, col], bg_cm, bg_f1,
                f'{label}\n(F1={bg_f1:.3f})', show_ylabel=(col == 0))

        nobg_cm, nobg_f1 = get_nobg_cm(model_name, transform)
        if nobg_cm is not None:
            plot_cm(axes[1, col], nobg_cm, nobg_f1,
                    f'{label}\n(F1={nobg_f1:.3f})', show_ylabel=(col == 0))

        print(f"  BG F1={bg_f1:.3f}, NoBG F1={nobg_f1:.3f}")

    fig.text(0.02, 0.75, 'With\nBackground', ha='center', va='center',
             fontsize=17, fontweight='bold', rotation=90)
    fig.text(0.02, 0.28, 'Without\nBackground', ha='center', va='center',
             fontsize=17, fontweight='bold', rotation=90)
    plt.tight_layout(rect=[0.04, 0, 1, 1])

    out_path = FIG_DIR / "fig_bg_vs_nobg_cm.png"
    fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved (main): {out_path}")

    # --- Supplementary figure: all 6 models ---
    n_all = len(ALL_MODELS)
    fig_s, axes_s = plt.subplots(n_all, 2, figsize=(8, n_all * 3.2))

    for idx, model_name in enumerate(ALL_MODELS):
        print(f"[Supp] Processing {model_name}...")
        label = MODEL_LABELS[model_name]

        bg_cm, bg_f1 = get_bg_cm(model_name)
        plot_cm(axes_s[idx, 0], bg_cm, bg_f1,
                f'{label} (F1={bg_f1:.3f})', show_ylabel=True)

        nobg_cm, nobg_f1 = get_nobg_cm(model_name, transform)
        if nobg_cm is not None:
            plot_cm(axes_s[idx, 1], nobg_cm, nobg_f1,
                    f'{label} (F1={nobg_f1:.3f})', show_ylabel=False)

        print(f"  BG F1={bg_f1:.3f}, NoBG F1={nobg_f1:.3f}")

    fig_s.text(0.28, 0.99, 'With Background', ha='center', fontsize=13, fontweight='bold')
    fig_s.text(0.74, 0.99, 'Without Background', ha='center', fontsize=13, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.98])

    out_supp = FIG_DIR / "fig_bg_vs_nobg_cm_supplementary.png"
    fig_s.savefig(out_supp, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved (supplementary): {out_supp}")


if __name__ == "__main__":
    main()
