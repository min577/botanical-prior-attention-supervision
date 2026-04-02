"""
Zone-Guided Training Pipeline:
관능검사해설서 기반 해부학적 영역을 학습에 반영하여
모델이 전문가 기준 영역에 집중하도록 유도.

방법: 학습 시 expert zone 외부를 확률적으로 마스킹
→ 모델이 해설서가 지정하는 영역에서 판별 feature를 학습

사용법:
  python zone_guided_pipeline.py --step all
  python zone_guided_pipeline.py --step prepare
  python zone_guided_pipeline.py --step train
  python zone_guided_pipeline.py --step evaluate
"""
import os
import sys
import json
import argparse
import importlib
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from PIL import Image
from torchvision import transforms
import traceback
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
ORIG_DIR = OUT_BASE / "preprocessed"
ZONE_DIR = OUT_BASE / "preprocessed_zone_guided"
ORIG_SPLITS = OUT_BASE / "splits"
ZONE_SPLITS = OUT_BASE / "splits_zone_guided"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "swin_base", "deit3_base", "vit_base"]

# 해설서 + 약전 + 데이터 검증 기반 Expert Zones
EXPERT_ZONES = {
    "대황(뿌리)_RHRA": {
        "radial_range": (0.53, 0.71),
        "description": "형성층 부근 방사상 무늬 (KP: cambium near periphery)",
    },
    "대황(뿌리줄기)_RHRI": {
        "radial_range": (0.0, 0.50),
        "description": "수심부 성점 (KP: star spots in pith)",
    },
    "종대황_RHEI": {
        "radial_range": (0.50, 0.80),
        "description": "형성층 환층 + 목부 (KHP: xylem/cortex 3-4:1)",
    },
    "양제근_YAJE": {
        "radial_range": (0.15, 0.85),
        "description": "동심원 나이테 (KHP: concentric rings)",
    },
}


# ══════════════════════════════════════════════════════════
# Zone-Guided 데이터셋 생성
# ══════════════════════════════════════════════════════════

def create_zone_mask(img, cls_name, center_info_entry, mask_prob=0.7):
    """Expert zone 외부를 확률적으로 마스킹한 이미지 생성

    3가지 버전 생성:
    1. expert_only: expert zone만 보존, 나머지 마스킹
    2. soft_guide: expert zone은 100%, 외부는 50% 투명도
    3. original: 원본 (augmentation의 일부로 섞어서 사용)
    """
    h, w = img.shape[:2]
    cx, cy = center_info_entry["center"]
    max_r = center_info_entry["max_radius"]
    r_min, r_max = EXPERT_ZONES[cls_name]["radial_range"]

    Y, X = np.mgrid[0:h, 0:w]
    dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / (max_r + 1e-8)

    expert_mask = (dist >= r_min) & (dist <= r_max)

    # Expert-only version
    expert_only = img.copy()
    expert_only[~expert_mask] = [255, 255, 255]  # 비전문가 영역 → 흰색

    # Soft-guide version: 외부 영역을 밝게
    soft = img.copy().astype(np.float32)
    soft[~expert_mask] = soft[~expert_mask] * 0.3 + 255 * 0.7
    soft = soft.astype(np.uint8)

    return expert_only, soft


def step1_create_datasets():
    """Zone-guided 데이터셋 생성: expert_only + soft_guide"""
    print("\n[STEP 1] Zone-guided 데이터셋 생성...")

    with open(OUT_BASE / "polar_center_info.json") as f:
        center_info = json.load(f)

    from config import CLASS_MAP

    for version in ["expert_only", "soft_guide"]:
        total = 0
        for cls_name in CLASS_MAP.keys():
            src_dir = ORIG_DIR / cls_name
            dst_dir = ZONE_DIR / version / cls_name
            dst_dir.mkdir(parents=True, exist_ok=True)

            for img_path in sorted(src_dir.glob("*.jpg")):
                dst_path = dst_dir / img_path.name
                if dst_path.exists():
                    total += 1
                    continue

                key = f"{cls_name}/{img_path.stem}"
                if key not in center_info:
                    continue

                img = cv2.imread(str(img_path))
                expert_only, soft = create_zone_mask(img, cls_name, center_info[key])

                if version == "expert_only":
                    cv2.imwrite(str(dst_path), expert_only)
                else:
                    cv2.imwrite(str(dst_path), soft)
                total += 1

        print(f"  {version}: {total}장 생성")


def step2_create_splits():
    """Zone-guided splits 생성"""
    print("\n[STEP 2] Splits 생성...")

    for version in ["expert_only", "soft_guide"]:
        splits_dir = OUT_BASE / f"splits_zone_{version}"
        splits_dir.mkdir(parents=True, exist_ok=True)

        for csv_file in ORIG_SPLITS.glob("*.csv"):
            df = pd.read_csv(csv_file)
            df['path'] = df['path'].str.replace(
                'outputs/preprocessed/',
                f'outputs/preprocessed_zone_guided/{version}/',
                regex=False
            )
            df.to_csv(splits_dir / csv_file.name, index=False)

        print(f"  splits_zone_{version}: 완료")


# ══════════════════════════════════════════════════════════
# STEP 3: 학습
# ══════════════════════════════════════════════════════════

def step3_train_all(target_model=None, version="soft_guide"):
    """Zone-guided 학습"""
    models = ALL_MODELS if target_model is None else [target_model]
    splits_dir = OUT_BASE / f"splits_zone_{version}"
    ckpt_dir = OUT_BASE / f"checkpoints_zone_{version}"
    log_dir = OUT_BASE / f"logs_zone_{version}"
    results_dir = OUT_BASE / f"results_zone_{version}"

    for d in [ckpt_dir, log_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print(f"\n[STEP 3] Zone-guided ({version}) 학습: {len(models)}모델")

    completed = 0
    for model_name in models:
        result_file = results_dir / f"{model_name}_cv_results.json"
        if result_file.exists():
            print(f"  {model_name}: 이미 완료, 스킵")
            completed += 1
            continue

        print(f"\n  === {model_name} ({version}) ===")
        try:
            import config
            config.SPLITS_DIR = splits_dir
            config.CHECKPOINT_DIR = ckpt_dir
            config.LOG_DIR = log_dir
            config.RESULTS_DIR = results_dir

            import dataset
            dataset.SPLITS_DIR = splits_dir
            importlib.reload(dataset)

            import train as train_module
            train_module.CHECKPOINT_DIR = ckpt_dir
            train_module.RESULTS_DIR = results_dir
            train_module.LOG_DIR = log_dir

            from train import set_seed
            set_seed()
            train_module.train_model(model_name, DEVICE)
            torch.cuda.empty_cache()
            completed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            torch.cuda.empty_cache()

    print(f"\n학습 완료: {completed}/{len(models)}")


# ══════════════════════════════════════════════════════════
# STEP 4: GradCAM + Expert Zone 일치도 평가
# ══════════════════════════════════════════════════════════

def step4_evaluate(version="soft_guide"):
    """Zone-guided 모델의 GradCAM → 해설서 영역 일치도 평가"""
    print(f"\n[STEP 4] Zone-guided ({version}) 평가...")
    from config import CLASS_MAP, IMG_SIZE
    from models import create_model, get_grad_cam_target_layer
    from gradcam_ablation_pipeline import get_activation_map

    with open(OUT_BASE / "polar_center_info.json") as f:
        center_info = json.load(f)

    ckpt_dir = OUT_BASE / f"checkpoints_zone_{version}"
    results_dir = OUT_BASE / f"results_zone_{version}"

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    classes = list(EXPERT_ZONES.keys())
    eval_results = {}

    for model_name in ALL_MODELS:
        ckpt_path = ckpt_dir / model_name / "best_fold0.pt"
        if not ckpt_path.exists():
            print(f"  {model_name}: 체크포인트 없음, 스킵")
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

        for cls in classes:
            r_min, r_max = EXPERT_ZONES[cls]["radial_range"]
            ious, ratios = [], []

            # 원본 이미지로 GradCAM 생성 (zone-guided 모델이 원본을 볼 때)
            for img_path in sorted((ORIG_DIR / cls).glob("*.jpg")):
                key = f"{cls}/{img_path.stem}"
                if key not in center_info: continue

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
                    dist = np.sqrt((X-cx)**2 + (Y-cy)**2) / (max_r+1e-8)

                    expert_mask = (dist >= r_min) & (dist <= r_max)
                    cam_uint8 = (cam*255).astype(np.uint8)
                    _, cam_bin = cv2.threshold(cam_uint8, 0, 1, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
                    cam_mask = cam_bin.astype(bool)

                    inter = np.logical_and(expert_mask, cam_mask).sum()
                    union = np.logical_or(expert_mask, cam_mask).sum()
                    ious.append(inter/(union+1e-8))

                    exp = cam[expert_mask].mean() if expert_mask.sum() > 0 else 0
                    non_mask = ~expert_mask & (dist <= 1.0)
                    non = cam[non_mask].mean() if non_mask.sum() > 0 else 1e-8
                    ratios.append(exp/(non+1e-8))
                except:
                    continue

            eval_results[model_name][cls] = {
                "iou": float(np.mean(ious)) if ious else 0,
                "ratio": float(np.mean(ratios)) if ratios else 0,
            }

        # 성능
        rf = results_dir / f"{model_name}_cv_results.json"
        if rf.exists():
            with open(rf) as f:
                perf = json.load(f)
            eval_results[model_name]["f1"] = perf.get("mean_val_f1", 0)

        del model
        torch.cuda.empty_cache()
        print(f"  {model_name}: 완료")

    # 결과 저장
    with open(OUT_BASE / f"zone_guided_{version}_eval.json", 'w') as f:
        json.dump(eval_results, f, indent=2)

    return eval_results


# ══════════════════════════════════════════════════════════
# STEP 5: 비교 결과 출력
# ══════════════════════════════════════════════════════════

def step5_compare(version="soft_guide"):
    """Original vs Zone-guided 비교"""
    print(f"\n[STEP 5] 최종 비교...")

    # Original 결과 로드
    with open(OUT_BASE / "final_expert_vs_gradcam.json") as f:
        orig_data = json.load(f)
    orig_results = orig_data["results"]

    # Zone-guided 결과 로드
    eval_path = OUT_BASE / f"zone_guided_{version}_eval.json"
    if not eval_path.exists():
        print("  Zone-guided 평가 결과 없음")
        return
    with open(eval_path) as f:
        zone_results = json.load(f)

    classes = list(EXPERT_ZONES.keys())
    mlabels = {"densenet121": "DenseNet-121", "efficientnetv2_m": "EfficientNetV2-M",
               "convnext_base": "ConvNeXt-B", "swin_base": "Swin-B",
               "deit3_base": "DeiT-III-B", "vit_base": "ViT-B"}

    print(f"\n{'Model':<20} {'Orig F1':>8} {'Zone F1':>8} {'Orig IoU':>9} {'Zone IoU':>9} {'Orig Ratio':>11} {'Zone Ratio':>11}")
    print("─" * 90)

    for m in ALL_MODELS:
        orig_f1 = 0
        rf = OUT_BASE / "results" / f"{m}_cv_results.json"
        if rf.exists():
            orig_f1 = json.load(open(rf)).get("mean_val_f1", 0)
        zone_f1 = zone_results.get(m, {}).get("f1", 0)

        orig_ious = [orig_results.get(m, {}).get(c, {}).get("iou", 0) for c in classes]
        zone_ious = [zone_results.get(m, {}).get(c, {}).get("iou", 0) for c in classes]
        orig_ratios = [orig_results.get(m, {}).get(c, {}).get("ratio", 0) for c in classes]
        zone_ratios = [zone_results.get(m, {}).get(c, {}).get("ratio", 0) for c in classes]

        print(f"{mlabels[m]:<20} {orig_f1:.4f}  {zone_f1:.4f}  "
              f"{np.mean(orig_ious):.3f}     {np.mean(zone_ious):.3f}     "
              f"{np.mean(orig_ratios):.2f}x       {np.mean(zone_ratios):.2f}x")


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Zone-Guided Training Pipeline")
    parser.add_argument("--step", choices=["prepare", "train", "evaluate", "compare", "all"],
                       default="all")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--version", choices=["expert_only", "soft_guide"], default="soft_guide")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    global DEVICE
    DEVICE = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("Zone-Guided Training Pipeline")
    print(f"  Device: {DEVICE}")
    print(f"  Step: {args.step}")
    print(f"  Version: {args.version}")
    print("=" * 60)

    if args.step in ("prepare", "all"):
        step1_create_datasets()
        step2_create_splits()

    if args.step in ("train", "all"):
        step3_train_all(target_model=args.model, version=args.version)

    if args.step in ("evaluate", "all"):
        step4_evaluate(version=args.version)

    if args.step in ("compare", "all"):
        step5_compare(version=args.version)

    print("\n완료!")


if __name__ == "__main__":
    main()
