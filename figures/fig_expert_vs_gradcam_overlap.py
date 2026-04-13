"""
Regenerate fig_expert_vs_gradcam_overlap.png
with σ-based expert zones and English labels.
Yellow=Expert zone only, Red=GradCAM only, Green=Overlap
"""
import sys
import json
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
ORIG_DIR = OUT_BASE / "preprocessed_nobg"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "deit3_base", "vit_base"]

MODEL_LABELS = {
    "densenet121": "DenseNet-121",
    "efficientnetv2_m": "EfficientNetV2-M",
    "convnext_base": "ConvNeXt-B",
    "deit3_base": "DeiT-III-B",
    "vit_base": "ViT-B",
}

# σ-based expert zones
EXPERT_ZONES = {
    "대황(뿌리)_RHRA": {
        "range": (0.532, 0.704),
        "label": "Rhubarb Root (RHRA)",
        "basis": r"cambium $\pm$ 1$\sigma$",
    },
    "대황(뿌리줄기)_RHRI": {
        "range": (0.0, 0.561),
        "label": "Rhubarb Rhizome (RHRI)",
        "basis": r"0 ~ cambium - 1$\sigma$",
    },
    "종대황_RHEI": {
        "range": (0.467, 0.782),
        "label": "R. undulatum (RHEI)",
        "basis": r"cambium $\pm$ 1.5$\sigma$",
    },
    "양제근_YAJE": {
        "range": (0.31, 0.833),
        "label": "R. crispus (YAJE)",
        "basis": r"cambium $\pm$ 2$\sigma$",
    },
}

# Load σ-based IoU results
with open(OUT_BASE / "nobg_baseline_eval_sigma.json") as f:
    iou_data = json.load(f)

with open(OUT_BASE / "polar_center_info_nobg.json") as f:
    center_info = json.load(f)


def create_overlap_image(img_rgb, cam, cx, cy, max_r, r_min, r_max):
    """Create 3-color overlay: Yellow=Expert only, Red=GradCAM only, Green=Overlap"""
    h, w = img_rgb.shape[:2]
    Y, X = np.mgrid[0:h, 0:w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2) / (max_r + 1e-8)

    # Expert mask (annular region)
    expert_mask = (dist >= r_min) & (dist <= r_max)

    # GradCAM binary mask (Otsu)
    cam_resized = cv2.resize(cam, (w, h))
    cam_uint8 = (cam_resized * 255).astype(np.uint8)
    _, cam_bin = cv2.threshold(cam_uint8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cam_mask = cam_bin.astype(bool)

    # Create overlay
    overlay = img_rgb.copy().astype(np.float32)

    # Yellow = Expert only (expert & ~cam)
    expert_only = expert_mask & ~cam_mask
    overlay[expert_only] = overlay[expert_only] * 0.4 + np.array([255, 255, 0]) * 0.6

    # Red = GradCAM only (cam & ~expert)
    cam_only = cam_mask & ~expert_mask
    overlay[cam_only] = overlay[cam_only] * 0.4 + np.array([255, 60, 60]) * 0.6

    # Green = Overlap (expert & cam)
    overlap = expert_mask & cam_mask
    overlay[overlap] = overlay[overlap] * 0.4 + np.array([0, 200, 0]) * 0.6

    return overlay.astype(np.uint8)


def main():
    from config import IMG_SIZE
    from models import create_model, get_grad_cam_target_layer
    from gradcam_ablation_pipeline import get_activation_map

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    classes = list(EXPERT_ZONES.keys())
    n_rows = len(classes)
    n_cols = 1 + len(ALL_MODELS)  # 1 for reference + 6 models

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 3.5, n_rows * 3.5))
    fig.suptitle('GradCAM Activation vs Expert Diagnostic Zones (σ-based)\n'
                 '(Yellow=Expert only, Red=Model only, Green=Overlap)',
                 fontsize=14, fontweight='bold', y=0.98)

    # Pick a representative sample per class
    sample_images = {}
    sample_info = {}
    for cls in classes:
        cls_dir = ORIG_DIR / cls
        for img_path in sorted(cls_dir.glob("*.jpg")):
            key = f"{cls}/{img_path.stem}"
            if key in center_info:
                img = cv2.imread(str(img_path))
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                sample_images[cls] = (img_path, img_rgb)
                sample_info[cls] = center_info[key]
                break

    # Load models and generate overlaps
    models_cache = {}
    for model_name in ALL_MODELS:
        ckpt_path = OUT_BASE / "checkpoints_nobg" / model_name / "best_fold0.pt"
        if not ckpt_path.exists():
            print(f"  {model_name}: checkpoint not found")
            continue

        model = create_model(model_name)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        model = model.to(DEVICE).eval()
        target_layer = get_grad_cam_target_layer(model, model_name)
        models_cache[model_name] = (model, target_layer)
        print(f"  Loaded {model_name}")

    for row_idx, cls in enumerate(classes):
        zone_info = EXPERT_ZONES[cls]
        r_min, r_max = zone_info["range"]
        label = zone_info["label"]
        basis = zone_info["basis"]

        img_path, img_rgb = sample_images[cls]
        info = sample_info[cls]
        cx, cy = info["center"]
        max_r = info["max_radius"]

        # Column 0: Reference image with expert zone overlay
        ax = axes[row_idx, 0]
        h, w = img_rgb.shape[:2]
        Y, X = np.mgrid[0:h, 0:w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2) / (max_r + 1e-8)
        expert_mask = (dist >= r_min) & (dist <= r_max)

        ref_img = img_rgb.copy().astype(np.float32)
        ref_img[expert_mask] = ref_img[expert_mask] * 0.4 + np.array([255, 255, 0]) * 0.6
        ax.imshow(ref_img.astype(np.uint8))
        ax.set_title(f'{label}\nExpert zone: {r_min:.1%}-{r_max:.1%}\n({basis})',
                     fontsize=9, fontweight='bold')
        ax.axis('off')

        # Columns 1-6: Model overlaps
        for col_idx, model_name in enumerate(ALL_MODELS):
            ax = axes[row_idx, col_idx + 1]

            if model_name not in models_cache:
                ax.axis('off')
                continue

            model, target_layer = models_cache[model_name]

            img_pil = Image.open(img_path).convert("RGB")
            input_t = transform(img_pil).unsqueeze(0).to(DEVICE)

            try:
                cam = get_activation_map(model, input_t, target_layer, model_name)
                overlay = create_overlap_image(img_rgb, cam, cx, cy, max_r, r_min, r_max)
                ax.imshow(overlay)

                # Get IoU and ratio from precomputed results
                cls_iou = iou_data.get(model_name, {}).get(cls, {}).get("iou", 0)
                cls_ratio = iou_data.get(model_name, {}).get(cls, {}).get("ratio", 0)
                ax.set_title(f'{MODEL_LABELS[model_name]}\nIoU={cls_iou:.2f}, Ratio={cls_ratio:.1f}x',
                             fontsize=9)
            except Exception as e:
                ax.text(0.5, 0.5, f'Error:\n{str(e)[:30]}', transform=ax.transAxes,
                       ha='center', va='center', fontsize=8)

            ax.axis('off')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#FFFF00', edgecolor='gray', label='Expert zone only'),
        mpatches.Patch(facecolor='#FF3C3C', edgecolor='gray', label='GradCAM only'),
        mpatches.Patch(facecolor='#00C800', edgecolor='gray', label='Overlap (Expert ∩ GradCAM)'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
              fontsize=11, framealpha=0.9, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])

    # Cleanup
    for model_name, (model, _) in models_cache.items():
        del model
    torch.cuda.empty_cache()

    out_path = OUT_BASE / "paper_figures" / "fig_expert_vs_gradcam_overlap.png"
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
