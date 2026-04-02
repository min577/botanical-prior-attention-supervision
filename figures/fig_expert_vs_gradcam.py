"""
Generate main-text figure: GradCAM vs Expert Zone overlap
for 2 representative models (ConvNeXt-B, ViT-B) × 2 species (RHRA, RHRI).
Full version (5 models × 4 species) saved as supplementary.
"""
import sys
import json
import numpy as np
import cv2
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['mathtext.fontset'] = 'stix'
import matplotlib.patches as mpatches
from pathlib import Path
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
ORIG_DIR = OUT_BASE / "preprocessed_nobg"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

MODEL_LABELS = {
    "densenet121": "DenseNet-121",
    "efficientnetv2_m": "EfficientNetV2-M",
    "convnext_base": "ConvNeXt-B",
    "deit3_base": "DeiT-III-B",
    "vit_base": "ViT-B",
}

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

with open(OUT_BASE / "nobg_baseline_eval_sigma.json") as f:
    iou_data = json.load(f)

with open(OUT_BASE / "polar_center_info_nobg.json") as f:
    center_info = json.load(f)


def create_overlap_image(img_rgb, cam, cx, cy, max_r, r_min, r_max):
    h, w = img_rgb.shape[:2]
    Y, X = np.mgrid[0:h, 0:w]
    dist = np.sqrt((X - cx)**2 + (Y - cy)**2) / (max_r + 1e-8)

    expert_mask = (dist >= r_min) & (dist <= r_max)

    cam_resized = cv2.resize(cam, (w, h))
    cam_uint8 = (cam_resized * 255).astype(np.uint8)
    _, cam_bin = cv2.threshold(cam_uint8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cam_mask = cam_bin.astype(bool)

    overlay = img_rgb.copy().astype(np.float32)

    expert_only = expert_mask & ~cam_mask
    overlay[expert_only] = overlay[expert_only] * 0.4 + np.array([255, 255, 0]) * 0.6

    cam_only = cam_mask & ~expert_mask
    overlay[cam_only] = overlay[cam_only] * 0.4 + np.array([255, 60, 60]) * 0.6

    overlap = expert_mask & cam_mask
    overlay[overlap] = overlay[overlap] * 0.4 + np.array([0, 200, 0]) * 0.6

    return overlay.astype(np.uint8)


def get_sample_and_info(cls):
    cls_dir = ORIG_DIR / cls
    for img_path in sorted(cls_dir.glob("*.jpg")):
        key = f"{cls}/{img_path.stem}"
        if key in center_info:
            img = cv2.imread(str(img_path))
            img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            return img_path, img_rgb, center_info[key]
    return None, None, None


def load_model(model_name):
    from models import create_model, get_grad_cam_target_layer
    ckpt_path = OUT_BASE / "checkpoints_nobg" / model_name / "best_fold0.pt"
    model = create_model(model_name)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    else:
        model.load_state_dict(ckpt)
    model = model.to(DEVICE).eval()
    target_layer = get_grad_cam_target_layer(model, model_name)
    return model, target_layer


def generate_figure(model_names, class_keys, out_path, title=None):
    from config import IMG_SIZE
    from gradcam_ablation_pipeline import get_activation_map

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    n_rows = len(class_keys)
    n_cols = 1 + len(model_names)  # reference + models

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(n_cols * 3.3, n_rows * 3.3))
    if n_rows == 1:
        axes = axes[np.newaxis, :]

    if title:
        fig.suptitle(title, fontsize=13, fontweight='bold', y=0.99)

    # Load models
    models_cache = {}
    for mn in model_names:
        models_cache[mn] = load_model(mn)
        print(f"  Loaded {mn}")

    for row_idx, cls in enumerate(class_keys):
        zone_info = EXPERT_ZONES[cls]
        r_min, r_max = zone_info["range"]
        label = zone_info["label"]

        img_path, img_rgb, info = get_sample_and_info(cls)
        cx, cy = info["center"]
        max_r = info["max_radius"]

        # Column 0: Reference with expert zone
        ax = axes[row_idx, 0]
        h, w = img_rgb.shape[:2]
        Y, X = np.mgrid[0:h, 0:w]
        dist = np.sqrt((X - cx)**2 + (Y - cy)**2) / (max_r + 1e-8)
        expert_mask = (dist >= r_min) & (dist <= r_max)
        ref_img = img_rgb.copy().astype(np.float32)
        ref_img[expert_mask] = ref_img[expert_mask] * 0.4 + np.array([255, 255, 0]) * 0.6
        ax.imshow(ref_img.astype(np.uint8))
        ax.set_title(f'{label}\nExpert zone', fontsize=10, fontweight='bold')
        ax.axis('off')

        # Model columns
        for col_idx, mn in enumerate(model_names):
            ax = axes[row_idx, col_idx + 1]
            model, target_layer = models_cache[mn]

            img_pil = Image.open(img_path).convert("RGB")
            input_t = transform(img_pil).unsqueeze(0).to(DEVICE)

            cam = get_activation_map(model, input_t, target_layer, mn)
            overlay = create_overlap_image(img_rgb, cam, cx, cy, max_r, r_min, r_max)
            ax.imshow(overlay)

            cls_iou = iou_data.get(mn, {}).get(cls, {}).get("iou", 0)
            ax.set_title(f'{MODEL_LABELS[mn]}\nIoU={cls_iou:.2f}',
                         fontsize=10, fontweight='bold')
            ax.axis('off')

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor='#FFFF00', edgecolor='gray', label='Expert zone only'),
        mpatches.Patch(facecolor='#FF3C3C', edgecolor='gray', label='Model activation only'),
        mpatches.Patch(facecolor='#00C800', edgecolor='gray', label='Overlap'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3,
               fontsize=10, framealpha=0.9, bbox_to_anchor=(0.5, 0.01))

    plt.tight_layout(rect=[0, 0.05, 1, 0.96])

    for mn, (model, _) in models_cache.items():
        del model
    torch.cuda.empty_cache()

    fig.savefig(out_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Saved: {out_path}")


def main():
    fig_dir = OUT_BASE / "paper_figures"

    # Main figure: 2 models × 2 species
    MAIN_MODELS = ["convnext_base", "vit_base"]
    MAIN_CLASSES = ["대황(뿌리)_RHRA", "대황(뿌리줄기)_RHRI"]
    generate_figure(
        MAIN_MODELS, MAIN_CLASSES,
        fig_dir / "fig_expert_vs_gradcam_main.png",
    )

    # Supplementary: 5 models × 4 species
    ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
                  "deit3_base", "vit_base"]
    ALL_CLASSES = list(EXPERT_ZONES.keys())
    generate_figure(
        ALL_MODELS, ALL_CLASSES,
        fig_dir / "fig_expert_vs_gradcam_supplementary.png",
    )


if __name__ == "__main__":
    main()
