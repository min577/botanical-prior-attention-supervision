"""
σ 기반 expert zone으로 IoU 재계산
- Original 모델 + Attention-guided 모델 모두
"""
import sys
import json
import numpy as np
import cv2
import torch
from pathlib import Path
from PIL import Image
from torchvision import transforms

sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "swin_base", "deit3_base", "vit_base"]

# σ 기반 Expert Zones (신버전)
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


def evaluate_models(ckpt_dir, results_dir, output_filename):
    """모델 체크포인트 로드 → GradCAM → σ 기반 expert zone IoU 계산"""
    from config import CLASS_MAP, IMG_SIZE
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
    eval_results = {}

    for model_name in ALL_MODELS:
        ckpt_path = ckpt_dir / model_name / "best_fold0.pt"
        if not ckpt_path.exists():
            print(f"  {model_name}: checkpoint not found, skip")
            continue

        model = create_model(model_name)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        model = model.to(DEVICE).eval()
        target_layer = get_grad_cam_target_layer(model, model_name)

        eval_results[model_name] = {}
        all_ious = []

        for cls in classes:
            r_min, r_max = EXPERT_ZONES_SIGMA[cls]
            ious, ratios = [], []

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
                    iou = inter / (union + 1e-8)
                    ious.append(iou)

                    exp_val = cam[expert_mask].mean() if expert_mask.sum() > 0 else 0
                    non_mask = ~expert_mask & (dist <= 1.0)
                    non_val = cam[non_mask].mean() if non_mask.sum() > 0 else 1e-8
                    ratios.append(min(exp_val / (non_val + 1e-8), 100))  # cap at 100
                except:
                    continue

            mean_iou = float(np.mean(ious)) if ious else 0
            mean_ratio = float(np.mean(ratios)) if ratios else 0
            eval_results[model_name][cls] = {
                "iou": mean_iou,
                "ratio": mean_ratio,
                "n_images": len(ious),
            }
            all_ious.extend(ious)

        # F1 score
        rf = results_dir / f"{model_name}_cv_results.json"
        if rf.exists():
            eval_results[model_name]["f1"] = json.load(open(rf)).get("mean_val_f1", 0)

        avg_iou = float(np.mean(all_ious)) if all_ious else 0
        eval_results[model_name]["avg_iou"] = avg_iou

        del model
        torch.cuda.empty_cache()
        print(f"  {model_name}: done (avg IoU={avg_iou:.3f})")

    # Save
    out_path = OUT_BASE / output_filename
    with open(out_path, 'w') as f:
        json.dump({"expert_zones_sigma": {k: list(v) for k, v in EXPERT_ZONES_SIGMA.items()},
                    "results": eval_results}, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {out_path}")
    return eval_results


def main():
    print("=" * 70)
    print("Re-computing IoU with σ-based expert zones")
    print("=" * 70)

    # 1. Original models
    print("\n[1] Original models...")
    orig_results = evaluate_models(
        ckpt_dir=OUT_BASE / "checkpoints",
        results_dir=OUT_BASE / "results",
        output_filename="final_expert_vs_gradcam_sigma.json"
    )

    # 2. Attention-guided models
    print("\n[2] Attention-guided models...")
    guided_results = evaluate_models(
        ckpt_dir=OUT_BASE / "checkpoints_attn_guided",
        results_dir=OUT_BASE / "results_attn_guided",
        output_filename="attn_guided_eval_sigma.json"
    )

    # 3. Comparison
    classes = list(EXPERT_ZONES_SIGMA.keys())
    print(f"\n{'=' * 100}")
    print("Comparison: Original vs Attention-Guided (σ-based expert zones)")
    print(f"{'=' * 100}")
    print(f"{'Model':<20} {'Orig F1':>8} {'Guid F1':>8} {'Orig IoU':>9} {'Guid IoU':>9} {'ΔIoU':>7} {'Orig Ratio':>11} {'Guid Ratio':>11}")
    print("─" * 100)

    for m in ALL_MODELS:
        orig_f1 = orig_results.get(m, {}).get("f1", 0)
        guid_f1 = guided_results.get(m, {}).get("f1", 0)

        orig_ious = [orig_results.get(m, {}).get(c, {}).get("iou", 0) for c in classes]
        guid_ious = [guided_results.get(m, {}).get(c, {}).get("iou", 0) for c in classes]
        orig_ratios = [orig_results.get(m, {}).get(c, {}).get("ratio", 0) for c in classes]
        guid_ratios = [guided_results.get(m, {}).get(c, {}).get("ratio", 0) for c in classes]

        oi = np.mean(orig_ious)
        gi = np.mean(guid_ious)
        delta = gi - oi

        print(f"{MODEL_LABELS[m]:<20} {orig_f1:.4f}   {guid_f1:.4f}   "
              f"{oi:.3f}     {gi:.3f}     {delta:+.3f}   "
              f"{np.mean(orig_ratios):.2f}x       {np.mean(guid_ratios):.2f}x")

    print(f"{'=' * 100}")


if __name__ == "__main__":
    main()
