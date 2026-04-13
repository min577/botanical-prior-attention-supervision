"""
Generate Fig. 9: IoU heatmap + Activation Ratio heatmap (paper style).
2-panel figure, Times New Roman, clean layout.
"""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
from pathlib import Path

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
FIG_DIR = OUT_BASE / "paper_figures"

MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
          "deit3_base", "vit_base"]
MODEL_LABELS = ["DenseNet-121", "EfficientNetV2-M", "ConvNeXt-B",
                "DeiT-III-B", "ViT-B"]
CLASSES = ["대황(뿌리)_RHRA", "대황(뿌리줄기)_RHRI", "종대황_RHEI", "양제근_YAJE"]
CLASS_LABELS = ["RHRA", "RHRI", "RHEI", "YAJE"]

with open(OUT_BASE / "nobg_baseline_eval_sigma.json") as f:
    baseline = json.load(f)


def main():
    iou_matrix = np.zeros((4, 5))
    ratio_matrix = np.zeros((4, 5))

    for j, m in enumerate(MODELS):
        for i, cls in enumerate(CLASSES):
            iou_matrix[i, j] = baseline.get(m, {}).get(cls, {}).get("iou", 0)
            ratio_matrix[i, j] = baseline.get(m, {}).get(cls, {}).get("ratio", 0)

    fig, axes = plt.subplots(1, 2, figsize=(22, 9))

    # (a) IoU heatmap
    ax = axes[0]
    im = ax.imshow(iou_matrix, cmap='Purples', aspect='auto', vmin=0, vmax=0.5)
    ax.set_xticks(range(5))
    ax.set_xticklabels(MODEL_LABELS, fontsize=22, fontweight='bold', rotation=25, ha='right')
    ax.set_yticks(range(4))
    ax.set_yticklabels(CLASS_LABELS, fontsize=22, fontweight='bold')
    for i in range(4):
        for j in range(5):
            val = iou_matrix[i, j]
            color = 'white' if val > 0.3 else 'black'
            ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                    fontsize=24, fontweight='bold', color=color)
    ax.set_title('(a) IoU', fontsize=26, fontweight='bold')
    ax.set_ylabel('Species', fontsize=26, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label('IoU', fontsize=26, fontweight='bold')
    cbar.ax.tick_params(labelsize=20)

    # (b) Activation Ratio heatmap
    ax = axes[1]
    im = ax.imshow(ratio_matrix, cmap='Oranges', aspect='auto', vmin=0, vmax=2.5)
    ax.set_xticks(range(5))
    ax.set_xticklabels(MODEL_LABELS, fontsize=22, fontweight='bold', rotation=25, ha='right')
    ax.set_yticks(range(4))
    ax.set_yticklabels(CLASS_LABELS, fontsize=22, fontweight='bold')
    for i in range(4):
        for j in range(5):
            val = ratio_matrix[i, j]
            color = 'white' if val > 1.5 else 'black'
            ax.text(j, i, f'{val:.1f}\u00d7', ha='center', va='center',
                    fontsize=24, fontweight='bold', color=color)
    ax.set_title('(b) Activation Ratio', fontsize=26, fontweight='bold')
    ax.set_ylabel('Species', fontsize=26, fontweight='bold')
    cbar = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label('Ratio (>1 = expert-aligned)', fontsize=26, fontweight='bold')
    cbar.ax.tick_params(labelsize=20)

    plt.tight_layout()
    out_path = FIG_DIR / "fig_expert_vs_gradcam_validated.png"
    fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
