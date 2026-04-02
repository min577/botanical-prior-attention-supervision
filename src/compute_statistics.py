"""
σ 기반 expert zone으로 per-image IoU 계산 → 통계 검증 (Wilcoxon + Cohen's d)
Original vs Attention-guided 모델 비교
"""
import sys
import json
import numpy as np
import cv2
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "swin_base", "deit3_base", "vit_base"]

EXPERT_ZONES_SIGMA = {
    "대황(뿌리)_RHRA": (0.532, 0.704),
    "대황(뿌리줄기)_RHRI": (0.0, 0.561),
    "종대황_RHEI": (0.467, 0.782),
    "양제근_YAJE": (0.31, 0.833),
}

MODEL_LABELS = {
    "densenet121": "DenseNet-121",
    "efficientnetv2_m": "EfficientNetV2-M",
    "convnext_base": "ConvNeXt-B",
    "swin_base": "Swin-B",
    "deit3_base": "DeiT-III-B",
    "vit_base": "ViT-B",
}


def get_per_image_ious(ckpt_dir, results_dir):
    """per-image IoU 계산"""
    from config import IMG_SIZE
    from models import create_model, get_grad_cam_target_layer
    from gradcam_ablation_pipeline import get_activation_map

    with open(OUT_BASE / "polar_center_info.json") as f:
        center_info = json.load(f)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    ORIG_DIR = OUT_BASE / "preprocessed"
    classes = list(EXPERT_ZONES_SIGMA.keys())
    all_per_image = {}

    for model_name in ALL_MODELS:
        ckpt_path = ckpt_dir / model_name / "best_fold0.pt"
        if not ckpt_path.exists():
            continue

        model = create_model(model_name)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        model = model.to(DEVICE).eval()
        target_layer = get_grad_cam_target_layer(model, model_name)

        per_image_ious = []
        for cls in classes:
            r_min, r_max = EXPERT_ZONES_SIGMA[cls]
            for img_path in sorted((ORIG_DIR / cls).glob("*.jpg")):
                key = f"{cls}/{img_path.stem}"
                if key not in center_info:
                    continue
                info = center_info[key]
                cx, cy = info["center"]
                max_r = info["max_radius"]

                img = Image.open(img_path).convert("RGB")
                input_t = transform(img).unsqueeze(0).to(DEVICE)

                try:
                    cam = get_activation_map(model, input_t, target_layer, model_name)
                    cam = cv2.resize(cam, (info["orig_shape"][1], info["orig_shape"][0]))
                    h, w = cam.shape[:2]
                    Y, X = np.mgrid[0:h, 0:w]
                    dist = np.sqrt((X - cx)**2 + (Y - cy)**2) / (max_r + 1e-8)

                    expert_mask = (dist >= r_min) & (dist <= r_max)
                    cam_uint8 = (cam * 255).astype(np.uint8)
                    _, cam_bin = cv2.threshold(cam_uint8, 0, 1,
                                               cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                    cam_mask = cam_bin.astype(bool)

                    inter = np.logical_and(expert_mask, cam_mask).sum()
                    union = np.logical_or(expert_mask, cam_mask).sum()
                    per_image_ious.append(inter / (union + 1e-8))
                except:
                    continue

        all_per_image[model_name] = per_image_ious
        del model
        torch.cuda.empty_cache()
        print(f"  {model_name}: {len(per_image_ious)} images")

    return all_per_image


def cohens_d(x, y):
    nx, ny = len(x), len(y)
    pooled_std = np.sqrt(((nx-1)*np.std(x, ddof=1)**2 + (ny-1)*np.std(y, ddof=1)**2) / (nx+ny-2))
    return (np.mean(y) - np.mean(x)) / (pooled_std + 1e-8)


def main():
    print("=" * 80)
    print("Statistical Validation with σ-based expert zones")
    print("=" * 80)

    print("\n[1] Original models per-image IoU...")
    orig_ious = get_per_image_ious(
        ckpt_dir=OUT_BASE / "checkpoints",
        results_dir=OUT_BASE / "results",
    )

    print("\n[2] Attention-guided models per-image IoU...")
    guided_ious = get_per_image_ious(
        ckpt_dir=OUT_BASE / "checkpoints_attn_guided",
        results_dir=OUT_BASE / "results_attn_guided",
    )

    print(f"\n{'=' * 90}")
    print("Statistical Comparison (σ-based expert zones)")
    print(f"{'=' * 90}")
    print(f"{'Model':<20} {'Orig IoU':>9} {'Guid IoU':>9} {'ΔIoU':>7} {'p-value':>12} {'Cohen d':>9} {'Effect':>12}")
    print("─" * 90)

    results = {}
    for m in ALL_MODELS:
        if m not in orig_ious or m not in guided_ious:
            continue
        o = np.array(orig_ious[m])
        g = np.array(guided_ious[m])

        # Align lengths (use min)
        n = min(len(o), len(g))
        o, g = o[:n], g[:n]

        delta = np.mean(g) - np.mean(o)
        stat, p_val = stats.wilcoxon(o, g, alternative='two-sided')
        d = cohens_d(o, g)

        if abs(d) >= 0.8:
            effect = "large"
        elif abs(d) >= 0.5:
            effect = "medium"
        elif abs(d) >= 0.2:
            effect = "small"
        else:
            effect = "negligible"

        sig = ""
        if p_val < 0.001:
            sig = "***"
        elif p_val < 0.01:
            sig = "**"
        elif p_val < 0.05:
            sig = "*"

        print(f"{MODEL_LABELS[m]:<20} {np.mean(o):.3f}     {np.mean(g):.3f}     {delta:+.3f}   "
              f"{p_val:.6f}{sig:4s} {d:+.2f}      {effect}")

        results[m] = {
            "orig_iou": float(np.mean(o)),
            "guided_iou": float(np.mean(g)),
            "delta_iou": float(delta),
            "p_value": float(p_val),
            "cohens_d": float(d),
            "effect_size": effect,
            "n_images": n,
        }

    with open(OUT_BASE / "statistical_validation_sigma.json", 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved: {OUT_BASE / 'statistical_validation_sigma.json'}")


if __name__ == "__main__":
    main()
