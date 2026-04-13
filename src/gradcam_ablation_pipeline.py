"""
GradCAM-Guided Ablation Pipeline:
GradCAM 활성화 영역을 기반으로 center/periphery를 정의하고,
각 영역을 제거한 후 재학습하여 GradCAM의 신뢰성을 직접 검증.

Flow:
1. 학습된 모델에서 각 이미지의 GradCAM 맵 생성
2. 활성화 높은 영역 (top-K%) = GradCAM-center, 나머지 = GradCAM-periphery
3. 각 영역을 제거한 데이터셋 생성
4. 재학습 → F1 비교
5. F1 drop 크면 → GradCAM 맞음, F1 drop 작으면 → GradCAM 틀림

사용법:
  python gradcam_ablation_pipeline.py --step all
  python gradcam_ablation_pipeline.py --step generate_maps
  python gradcam_ablation_pipeline.py --step create_datasets
  python gradcam_ablation_pipeline.py --step train
  python gradcam_ablation_pipeline.py --step collect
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
from pathlib import Path
from PIL import Image
from torchvision import transforms
import traceback

sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
DATA_DIR = OUT_BASE / "preprocessed"
CKPT_DIR = OUT_BASE / "checkpoints"
GRADCAM_MAP_DIR = OUT_BASE / "gradcam_maps"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "swin_base", "deit3_base", "vit_base"]

# GradCAM 활성화 영역을 Otsu thresholding으로 자동 결정


# ══════════════════════════════════════════════════════════
# STEP 1: GradCAM 맵 생성
# ══════════════════════════════════════════════════════════

def attention_rollout(model, input_tensor, model_name):
    """ViT/DeiT용 Attention Rollout - 공간적으로 의미있는 활성화 맵 생성"""
    attentions = []
    hooks = []

    for block in model.blocks:
        def hook_fn(module, inp, out, attn_module=block.attn):
            B, N, C = inp[0].shape
            qkv = attn_module.qkv(inp[0]).reshape(
                B, N, 3, attn_module.num_heads, C // attn_module.num_heads
            ).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            attn = (q @ k.transpose(-2, -1)) * (C // attn_module.num_heads) ** -0.5
            attn = attn.softmax(dim=-1)
            attentions.append(attn.detach().cpu())
        hooks.append(block.attn.register_forward_hook(hook_fn))

    with torch.no_grad():
        model(input_tensor)

    for h in hooks:
        h.remove()

    # Rollout: 모든 레이어의 attention을 누적 곱
    result = torch.eye(attentions[0].shape[-1]).unsqueeze(0)
    for attn in attentions:
        attn_fused = attn.mean(dim=1)  # head 평균
        I = torch.eye(attn_fused.shape[-1])
        a = (attn_fused + I) / 2
        a = a / a.sum(dim=-1, keepdim=True)
        result = a @ result

    # CLS 토큰 → 패치 attention
    mask = result[0, 0, 1:]
    h = w = int(mask.shape[0] ** 0.5)
    mask = mask.reshape(h, w).numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask


def swin_attention_map(model, input_tensor):
    """Swin용 Attention Map - 마지막 stage의 attention을 집계"""
    attentions = []
    hooks = []

    for block in model.layers[-1].blocks:
        def hook_fn(module, inp, out):
            attentions.append(out.detach().cpu())
        hooks.append(block.attn.softmax.register_forward_hook(hook_fn))

    with torch.no_grad():
        model(input_tensor)

    for h in hooks:
        h.remove()

    # 마지막 stage의 attention 평균
    avg_attn = torch.zeros_like(attentions[0][0, 0])
    for a in attentions:
        a_avg = a.mean(dim=1)  # head 평균
        avg_attn += a_avg.mean(dim=0)  # window 평균
    avg_attn /= len(attentions)

    # 각 토큰이 받는 attention 합산
    token_importance = avg_attn.sum(dim=0).numpy()
    h = w = int(token_importance.shape[0] ** 0.5)
    mask = token_importance.reshape(h, w)
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask


def get_activation_map(model, input_tensor, target_layer, model_name):
    """모델별 최적 활성화 맵 생성 (0~1 범위)
    - CNN: GradCAM
    - ViT/DeiT: Attention Rollout
    - Swin: Attention Map (마지막 stage)
    """
    if "vit" in model_name or "deit" in model_name:
        return attention_rollout(model, input_tensor, model_name)

    if "swin" in model_name:
        return swin_attention_map(model, input_tensor)

    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    cam = GradCAM(model=model, target_layers=target_layer)

    with torch.no_grad():
        pred = model(input_tensor).argmax(dim=1).item()

    grayscale_cam = cam(input_tensor=input_tensor,
                       targets=[ClassifierOutputTarget(pred)])
    return grayscale_cam[0]  # (H, W) 0~1


def step1_generate_gradcam_maps():
    """모든 모델 × 모든 이미지에 대해 GradCAM 맵 생성"""
    print("\n[STEP 1] GradCAM 맵 생성...")
    from config import CLASS_MAP, IMG_SIZE, MODEL_CONFIGS
    from models import create_model, get_grad_cam_target_layer

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    for model_name in ALL_MODELS:
        map_dir = GRADCAM_MAP_DIR / model_name
        if map_dir.exists() and len(list(map_dir.rglob("*.npy"))) > 700:
            print(f"  {model_name}: 이미 완료, 스킵")
            continue

        print(f"  {model_name} GradCAM 생성 중...")

        # 가장 좋은 fold의 체크포인트 로드 (fold 0)
        ckpt_path = CKPT_DIR / model_name / "best_fold0.pt"
        if not ckpt_path.exists():
            print(f"    체크포인트 없음: {ckpt_path}")
            continue

        model = create_model(model_name)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        if isinstance(ckpt, dict) and 'model_state_dict' in ckpt:
            model.load_state_dict(ckpt['model_state_dict'])
        else:
            model.load_state_dict(ckpt)
        model = model.to(DEVICE)
        model.eval()

        target_layer = get_grad_cam_target_layer(model, model_name)

        total = 0
        for class_dir_name in CLASS_MAP.keys():
            src_cls = DATA_DIR / class_dir_name
            dst_cls = map_dir / class_dir_name
            dst_cls.mkdir(parents=True, exist_ok=True)

            for img_path in sorted(src_cls.glob("*.jpg")):
                npy_path = dst_cls / (img_path.stem + ".npy")
                if npy_path.exists():
                    total += 1
                    continue

                img = Image.open(img_path).convert("RGB")
                input_tensor = transform(img).unsqueeze(0).to(DEVICE)

                try:
                    cam_map = get_activation_map(model, input_tensor, target_layer, model_name)
                    # 원본 이미지 크기로 리사이즈
                    orig = cv2.imread(str(img_path))
                    h, w = orig.shape[:2]
                    cam_resized = cv2.resize(cam_map, (w, h))
                    np.save(str(npy_path), cam_resized)
                    total += 1
                except Exception as e:
                    print(f"    ERROR {img_path.name}: {e}")
                    continue

        print(f"    → {total}장 완료")

        del model
        torch.cuda.empty_cache()


# ══════════════════════════════════════════════════════════
# STEP 2: GradCAM 기반 데이터셋 생성
# ══════════════════════════════════════════════════════════

def step2_create_datasets():
    """GradCAM 활성화 기반으로 center/periphery 제거 데이터셋 생성"""
    print("\n[STEP 2] GradCAM 기반 데이터셋 생성...")
    from config import CLASS_MAP

    for model_name in ALL_MODELS:
        map_dir = GRADCAM_MAP_DIR / model_name

        for ablation_type in ["remove_activated", "remove_inactivated"]:
            cond = f"gcam_{model_name}_{ablation_type}"
            out_dir = OUT_BASE / f"preprocessed_{cond}"

            if out_dir.exists() and len(list(out_dir.rglob("*.jpg"))) > 700:
                print(f"  {cond}: 이미 완료, 스킵")
                continue

            print(f"  생성 중: {cond}")
            total = 0

            for class_dir_name in CLASS_MAP.keys():
                src_cls = DATA_DIR / class_dir_name
                cam_cls = map_dir / class_dir_name
                dst_cls = out_dir / class_dir_name
                dst_cls.mkdir(parents=True, exist_ok=True)

                for img_path in sorted(src_cls.glob("*.jpg")):
                    dst_path = dst_cls / img_path.name
                    if dst_path.exists():
                        total += 1
                        continue

                    npy_path = cam_cls / (img_path.stem + ".npy")
                    if not npy_path.exists():
                        continue

                    img = cv2.imread(str(img_path))
                    cam_map = np.load(str(npy_path))  # 0~1

                    # Otsu thresholding으로 활성화/비활성화 자동 분리
                    cam_uint8 = (cam_map * 255).astype(np.uint8)
                    _, activated_mask = cv2.threshold(cam_uint8, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

                    result = img.copy()
                    if ablation_type == "remove_activated":
                        # GradCAM이 중요하다고 한 영역 제거 → 흰색으로
                        result[activated_mask > 0] = [255, 255, 255]
                    else:
                        # GradCAM이 덜 중요하다고 한 영역 제거 → 흰색으로
                        result[activated_mask == 0] = [255, 255, 255]

                    cv2.imwrite(str(dst_path), result)
                    total += 1

            print(f"    → {total}장 생성")


# ══════════════════════════════════════════════════════════
# STEP 3: Splits 생성
# ══════════════════════════════════════════════════════════

def step3_create_splits():
    """각 조건별 splits 생성"""
    print("\n[STEP 3] Splits 생성...")
    import pandas as pd

    orig_splits = OUT_BASE / "splits"

    for model_name in ALL_MODELS:
        for ablation_type in ["remove_activated", "remove_inactivated"]:
            cond = f"gcam_{model_name}_{ablation_type}"
            splits_dir = OUT_BASE / f"splits_{cond}"

            if splits_dir.exists() and len(list(splits_dir.glob("*.csv"))) >= 11:
                print(f"  splits_{cond}: 이미 존재, 스킵")
                continue

            splits_dir.mkdir(parents=True, exist_ok=True)

            for csv_file in orig_splits.glob("*.csv"):
                df = pd.read_csv(csv_file)
                df['path'] = df['path'].str.replace(
                    'outputs/preprocessed/',
                    f'outputs/preprocessed_{cond}/',
                    regex=False
                )
                df.to_csv(splits_dir / csv_file.name, index=False)

            print(f"  splits_{cond}: 생성 완료")


# ══════════════════════════════════════════════════════════
# STEP 4: 학습
# ══════════════════════════════════════════════════════════

def run_training(condition_name, model_name):
    """특정 조건 × 모델 학습"""
    splits_dir = OUT_BASE / f"splits_{condition_name}"
    ckpt_dir = OUT_BASE / f"checkpoints_{condition_name}"
    log_dir = OUT_BASE / f"logs_{condition_name}"
    results_dir = OUT_BASE / f"results_{condition_name}"

    for d in [ckpt_dir, log_dir, results_dir]:
        d.mkdir(parents=True, exist_ok=True)

    result_file = results_dir / f"{model_name}_cv_results.json"
    if result_file.exists():
        print(f"    {condition_name} × {model_name}: 이미 완료, 스킵")
        return

    print(f"    === {condition_name} × {model_name} ===")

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


def step4_train_all(target_model=None):
    """학습: 각 모델의 GradCAM으로 만든 ablation을 해당 모델로 재학습"""
    models = ALL_MODELS if target_model is None else [target_model]
    total = len(models) * 2  # remove_activated + remove_inactivated
    print(f"\n[STEP 4] 학습: {len(models)}모델 × 2조건 = {total}개")

    completed = 0
    for model_name in models:
        for ablation_type in ["remove_activated", "remove_inactivated"]:
            cond = f"gcam_{model_name}_{ablation_type}"
            print(f"\n[{completed+1}/{total}] {cond}")
            try:
                run_training(cond, model_name)
                completed += 1
            except Exception as e:
                print(f"  ERROR: {e}")
                traceback.print_exc()
                torch.cuda.empty_cache()

    print(f"\n학습 완료: {completed}/{total}")


# ══════════════════════════════════════════════════════════
# STEP 5: 결과 수집
# ══════════════════════════════════════════════════════════

def step5_collect_results():
    """결과 수집 + 비교"""
    print("\n[STEP 5] 결과 수집...")

    all_results = {}

    # Baseline (original)
    orig_dir = OUT_BASE / "results"
    if orig_dir.exists():
        all_results["original"] = {}
        for model in ALL_MODELS:
            rf = orig_dir / f"{model}_cv_results.json"
            if rf.exists():
                with open(rf) as f:
                    data = json.load(f)
                all_results["original"][model] = {
                    "mean_f1": data.get("mean_val_f1", 0),
                    "std_f1": data.get("std_val_f1", 0),
                }

    # GradCAM ablation 결과
    for model_name in ALL_MODELS:
        for ablation_type in ["remove_activated", "remove_inactivated"]:
            cond = f"gcam_{model_name}_{ablation_type}"
            results_dir = OUT_BASE / f"results_{cond}"
            rf = results_dir / f"{model_name}_cv_results.json"
            if rf.exists():
                with open(rf) as f:
                    data = json.load(f)
                if cond not in all_results:
                    all_results[cond] = {}
                all_results[cond][model_name] = {
                    "mean_f1": data.get("mean_val_f1", 0),
                    "std_f1": data.get("std_val_f1", 0),
                }

    out_path = OUT_BASE / "gradcam_ablation_results.json"
    with open(out_path, 'w') as f:
        json.dump(all_results, f, indent=2)

    # 결과 출력
    print(f"\n{'Model':<20} {'Original':<12} {'Remove CAM':<12} {'Remove Non-CAM':<14} {'CAM reliable?'}")
    print("-" * 70)

    for model in ALL_MODELS:
        orig_f1 = all_results.get("original", {}).get(model, {}).get("mean_f1", 0)
        rm_act = all_results.get(f"gcam_{model}_remove_activated", {}).get(model, {}).get("mean_f1", 0)
        rm_inact = all_results.get(f"gcam_{model}_remove_inactivated", {}).get(model, {}).get("mean_f1", 0)

        drop_act = orig_f1 - rm_act
        drop_inact = orig_f1 - rm_inact

        # GradCAM이 맞으면: remove_activated의 drop이 커야 함
        reliable = "YES" if drop_act > drop_inact else "NO"
        print(f"{model:<20} {orig_f1:.3f}       {rm_act:.3f} ({drop_act:+.3f}) {rm_inact:.3f} ({drop_inact:+.3f})  {reliable}")

    print(f"\n저장: {out_path}")
    return all_results


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="GradCAM-guided ablation pipeline")
    parser.add_argument("--step", choices=["generate_maps", "create_datasets", "train",
                                           "collect", "all"], default="all")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    global DEVICE
    DEVICE = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    print("=" * 60)
    print("GradCAM-Guided Ablation Pipeline")
    print(f"  Device: {DEVICE}")
    print(f"  Step: {args.step}")
    print(f"  Threshold: Otsu (automatic)")
    print("=" * 60)

    if args.step in ("generate_maps", "all"):
        step1_generate_gradcam_maps()

    if args.step in ("create_datasets", "all"):
        step2_create_datasets()
        step3_create_splits()

    if args.step in ("train", "all"):
        step4_train_all(target_model=args.model)

    if args.step in ("collect", "all"):
        step5_collect_results()

    print("\n완료!")


if __name__ == "__main__":
    main()
