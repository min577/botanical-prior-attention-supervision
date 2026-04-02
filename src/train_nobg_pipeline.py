"""
배경제거(nobg) 데이터로 전체 파이프라인 재실행:
1. Splits 생성 (nobg 경로)
2. Center info 재생성 (nobg 이미지 기준)
3. Baseline 6모델 학습
4. Attention-guided 6모델 학습
5. GradCAM → IoU 평가 (σ-based expert zones)
6. 통계 검증
"""
import os
import sys
import json
import numpy as np
import cv2
import torch
import pandas as pd
from pathlib import Path
import traceback
import importlib

sys.path.insert(0, str(Path(__file__).parent))

PROJECT_ROOT = Path("/data/Minwoo/한약재")
OUT_BASE = PROJECT_ROOT / "outputs"
NOBG_DIR = OUT_BASE / "preprocessed_nobg"

# nobg 전용 디렉토리
SPLITS_DIR = OUT_BASE / "splits_nobg"
CKPT_DIR = OUT_BASE / "checkpoints_nobg"
LOG_DIR = OUT_BASE / "logs_nobg"
RESULTS_DIR = OUT_BASE / "results_nobg"
CKPT_ATTN_DIR = OUT_BASE / "checkpoints_nobg_attn_guided"
RESULTS_ATTN_DIR = OUT_BASE / "results_nobg_attn_guided"
LOG_ATTN_DIR = OUT_BASE / "logs_nobg_attn_guided"
CENTER_INFO_PATH = OUT_BASE / "polar_center_info_nobg.json"

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "swin_base", "deit3_base", "vit_base"]

EXPERT_ZONES_SIGMA = {
    "대황(뿌리)_RHRA": (0.532, 0.704),
    "대황(뿌리줄기)_RHRI": (0.0, 0.561),
    "종대황_RHEI": (0.467, 0.782),
    "양제근_YAJE": (0.31, 0.833),
}

CLASS_MAP = {
    "대황(뿌리)_RHRA": 0,
    "대황(뿌리줄기)_RHRI": 1,
    "양제근_YAJE": 2,
    "종대황_RHEI": 3,
}


# ══════════════════════════════════════════════════════════
# STEP 1: Splits
# ══════════════════════════════════════════════════════════
def step1_create_splits():
    print("\n[STEP 1] nobg splits 생성...")
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    orig_splits = OUT_BASE / "splits"
    for csv_file in orig_splits.glob("*.csv"):
        df = pd.read_csv(csv_file)
        df['path'] = df['path'].str.replace(
            'outputs/preprocessed/',
            'outputs/preprocessed_nobg/',
            regex=False
        )
        df = df[df['path'].apply(lambda p: Path(p).exists())]
        df.to_csv(SPLITS_DIR / csv_file.name, index=False)
        print(f"  {csv_file.name}: {len(df)} images")


# ══════════════════════════════════════════════════════════
# STEP 2: Center info
# ══════════════════════════════════════════════════════════
def step2_center_info():
    print("\n[STEP 2] nobg 중심점 검출...")

    if CENTER_INFO_PATH.exists():
        print(f"  Already exists: {CENTER_INFO_PATH}")
        return

    center_info = {}
    for cls_name in CLASS_MAP.keys():
        cls_dir = NOBG_DIR / cls_name
        for img_path in sorted(cls_dir.glob("*.jpg")):
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            h, w = img.shape[:2]
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)

            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                cx, cy = w // 2, h // 2
                max_r = min(w, h) // 2
            else:
                largest = max(contours, key=cv2.contourArea)
                M = cv2.moments(largest)
                if M["m00"] > 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    (cx, cy), _ = cv2.minEnclosingCircle(largest)
                    cx, cy = int(cx), int(cy)
                dists = np.sqrt((largest[:, 0, 0] - cx)**2 + (largest[:, 0, 1] - cy)**2)
                max_r = int(np.percentile(dists, 95))

            key = f"{cls_name}/{img_path.stem}"
            center_info[key] = {
                "center": [cx, cy],
                "max_radius": max_r,
                "orig_shape": [h, w],
            }

        print(f"  {cls_name}: {len([k for k in center_info if cls_name in k])} images")

    with open(CENTER_INFO_PATH, 'w') as f:
        json.dump(center_info, f, indent=2, ensure_ascii=False)
    print(f"  Saved: {CENTER_INFO_PATH} ({len(center_info)} entries)")


# ══════════════════════════════════════════════════════════
# STEP 3: Baseline training
# ══════════════════════════════════════════════════════════
def step3_train_baseline():
    print("\n[STEP 3] Baseline 학습 (nobg)...")

    import config
    import dataset
    import train as train_module

    for d in [CKPT_DIR, LOG_DIR, RESULTS_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    completed = 0
    for model_name in ALL_MODELS:
        result_file = RESULTS_DIR / f"{model_name}_cv_results.json"
        if result_file.exists():
            print(f"  {model_name}: already done, skip")
            completed += 1
            continue

        print(f"\n  === {model_name} (baseline nobg) ===")
        try:
            config.DATA_PREPROCESSED = NOBG_DIR
            config.SPLITS_DIR = SPLITS_DIR
            config.CHECKPOINT_DIR = CKPT_DIR
            config.LOG_DIR = LOG_DIR
            config.RESULTS_DIR = RESULTS_DIR

            dataset.SPLITS_DIR = SPLITS_DIR
            importlib.reload(dataset)

            train_module.CHECKPOINT_DIR = CKPT_DIR
            train_module.RESULTS_DIR = RESULTS_DIR
            train_module.LOG_DIR = LOG_DIR

            from train import set_seed
            set_seed()
            train_module.train_model(model_name, DEVICE)
            torch.cuda.empty_cache()
            completed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            torch.cuda.empty_cache()

    print(f"\n  Baseline training done: {completed}/{len(ALL_MODELS)}")


# ══════════════════════════════════════════════════════════
# STEP 4: Attention-guided training
# ══════════════════════════════════════════════════════════
def step4_train_attn_guided():
    print("\n[STEP 4] Attention-guided 학습 (nobg)...")

    for d in [CKPT_ATTN_DIR, RESULTS_ATTN_DIR, LOG_ATTN_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    import config
    import dataset
    import attention_guided_pipeline as attn_module

    # Override all paths
    config.DATA_PREPROCESSED = NOBG_DIR
    config.SPLITS_DIR = SPLITS_DIR
    dataset.SPLITS_DIR = SPLITS_DIR
    importlib.reload(dataset)

    # Override expert zones to σ-based
    attn_module.EXPERT_ZONES = EXPERT_ZONES_SIGMA

    # Override hardcoded paths in attention_guided_pipeline
    attn_module.OUT_BASE = OUT_BASE

    completed = 0
    for model_name in ALL_MODELS:
        result_file = RESULTS_ATTN_DIR / f"{model_name}_cv_results.json"
        if result_file.exists():
            print(f"  {model_name}: already done, skip")
            completed += 1
            continue

        print(f"\n  === {model_name} (attn-guided nobg) ===")
        try:
            # Monkey-patch train_fold_guided to use nobg paths
            original_train_fold = attn_module.train_fold_guided

            def patched_train_fold(model_name, fold, device, lambda_att=1.0):
                from config import IMG_SIZE, NUM_CLASSES, BASE_LR, WEIGHT_DECAY, MAX_EPOCHS, \
                    FREEZE_EPOCHS, WARMUP_EPOCHS, EARLY_STOP_PATIENCE, FOCAL_GAMMA
                from models import create_model, freeze_backbone, unfreeze_all, get_parameter_groups
                from losses import get_focal_loss
                from torch.utils.data import DataLoader, WeightedRandomSampler
                from torch.cuda.amp import GradScaler
                from torchvision import transforms

                print(f"\n{'='*60}")
                print(f"Model: {model_name} | Fold: {fold} | λ_att: {lambda_att}")
                print(f"{'='*60}")

                train_transform = transforms.Compose([
                    transforms.Resize((IMG_SIZE, IMG_SIZE)),
                    transforms.RandomHorizontalFlip(),
                    transforms.RandomVerticalFlip(),
                    transforms.RandomRotation(15),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])
                val_transform = transforms.Compose([
                    transforms.Resize((IMG_SIZE, IMG_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
                ])

                # Use nobg center info
                mask_gen = attn_module.ExpertZoneMaskGenerator(CENTER_INFO_PATH, IMG_SIZE)

                train_df = pd.read_csv(SPLITS_DIR / f"train_fold{fold}.csv")
                val_df = pd.read_csv(SPLITS_DIR / f"val_fold{fold}.csv")

                train_ds = attn_module.AttentionGuidedDataset(train_df, train_transform, mask_gen)
                val_ds = attn_module.AttentionGuidedDataset(val_df, val_transform, mask_gen)

                train_labels = train_df["label"].values
                class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
                weights = 1.0 / (class_counts[train_labels] + 1e-8)
                sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

                train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
                val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

                print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

                criterion = get_focal_loss(class_counts, gamma=FOCAL_GAMMA)
                model = create_model(model_name).to(device)

                ckpt_dir = CKPT_ATTN_DIR / model_name
                ckpt_dir.mkdir(parents=True, exist_ok=True)

                # Phase 1: Frozen
                print("\n--- Phase 1: Frozen backbone ---")
                freeze_backbone(model)
                optimizer = torch.optim.AdamW(
                    filter(lambda p: p.requires_grad, model.parameters()),
                    lr=BASE_LR * 10, weight_decay=WEIGHT_DECAY)
                scaler = GradScaler()
                attn_ext = attn_module.SpatialAttentionExtractor(model, model_name)

                for epoch in range(FREEZE_EPOCHS):
                    cls_loss, att_loss, train_f1 = attn_module.train_one_epoch_guided(
                        model, train_loader, criterion, optimizer, scaler, attn_ext, device, epoch, lambda_att)
                    val_loss, val_f1, val_acc = attn_module.validate(model, val_loader, criterion, device)
                    print(f"  P1 Ep{epoch}: cls={cls_loss:.4f} att={att_loss:.4f} f1={train_f1:.3f} | val_f1={val_f1:.3f}")

                attn_ext.remove_hook()

                # Phase 2: Full fine-tuning
                print("\n--- Phase 2: Full fine-tuning ---")
                unfreeze_all(model)
                param_groups = get_parameter_groups(model, BASE_LR)
                optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)

                total_steps = (MAX_EPOCHS - FREEZE_EPOCHS) * len(train_loader)
                warmup_steps = WARMUP_EPOCHS * len(train_loader)

                def lr_lambda(step):
                    if step < warmup_steps:
                        return float(step) / float(max(1, warmup_steps))
                    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
                    return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

                attn_ext = attn_module.SpatialAttentionExtractor(model, model_name)
                best_val_f1, patience_counter, best_epoch = 0.0, 0, 0

                for epoch in range(FREEZE_EPOCHS, MAX_EPOCHS):
                    cls_loss, att_loss, train_f1 = attn_module.train_one_epoch_guided(
                        model, train_loader, criterion, optimizer, scaler, attn_ext, device, epoch, lambda_att)
                    scheduler.step()
                    val_loss, val_f1, val_acc = attn_module.validate(model, val_loader, criterion, device)

                    print(f"  Ep{epoch}: cls={cls_loss:.4f} att={att_loss:.4f} f1={train_f1:.3f} | val_f1={val_f1:.3f}")

                    if val_f1 > best_val_f1:
                        best_val_f1 = val_f1
                        best_epoch = epoch
                        patience_counter = 0
                        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(),
                                    "val_f1": val_f1, "val_acc": val_acc},
                                   ckpt_dir / f"best_fold{fold}.pt")
                    else:
                        patience_counter += 1

                    if patience_counter >= EARLY_STOP_PATIENCE:
                        print(f"  Early stop at epoch {epoch}")
                        break

                attn_ext.remove_hook()
                print(f"Fold {fold}: best F1={best_val_f1:.4f} at epoch {best_epoch}")
                return best_val_f1, best_epoch

            # Run training
            from config import K_FOLDS
            fold_results = []
            for fold in range(K_FOLDS):
                try:
                    f1, ep = patched_train_fold(model_name, fold, DEVICE)
                    fold_results.append({"fold": fold, "best_val_f1": f1, "best_epoch": ep})
                except Exception as e:
                    print(f"  ERROR fold {fold}: {e}")
                    traceback.print_exc()
                torch.cuda.empty_cache()

            f1s = [r["best_val_f1"] for r in fold_results]
            summary = {"model": model_name, "fold_results": fold_results,
                       "mean_val_f1": float(np.mean(f1s)), "std_val_f1": float(np.std(f1s))}

            with open(result_file, "w") as f:
                json.dump(summary, f, indent=2)
            print(f"{model_name}: F1 = {np.mean(f1s):.4f} ± {np.std(f1s):.4f}")
            completed += 1
        except Exception as e:
            print(f"  ERROR: {e}")
            traceback.print_exc()
            torch.cuda.empty_cache()

    print(f"\n  Attn-guided training done: {completed}/{len(ALL_MODELS)}")


# ══════════════════════════════════════════════════════════
# STEP 5: IoU Evaluation
# ══════════════════════════════════════════════════════════
def step5_evaluate():
    print("\n[STEP 5] IoU 평가 (nobg, σ-based zones)...")

    from config import IMG_SIZE
    from models import create_model, get_grad_cam_target_layer
    from gradcam_ablation_pipeline import get_activation_map
    from torchvision import transforms
    from PIL import Image

    with open(CENTER_INFO_PATH) as f:
        center_info = json.load(f)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    classes = list(EXPERT_ZONES_SIGMA.keys())

    for label, ckpt_dir, results_dir, out_name in [
        ("Baseline", CKPT_DIR, RESULTS_DIR, "nobg_baseline_eval_sigma.json"),
        ("Attn-Guided", CKPT_ATTN_DIR, RESULTS_ATTN_DIR, "nobg_attn_guided_eval_sigma.json"),
    ]:
        print(f"\n  [{label}]")
        eval_results = {}

        for model_name in ALL_MODELS:
            ckpt_path = ckpt_dir / model_name / "best_fold0.pt"
            if not ckpt_path.exists():
                print(f"    {model_name}: no checkpoint")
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

                for img_path in sorted((NOBG_DIR / cls).glob("*.jpg")):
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
                        ratios.append(min(exp_val / (non_val + 1e-8), 100))
                    except:
                        continue

                eval_results[model_name][cls] = {
                    "iou": float(np.mean(ious)) if ious else 0,
                    "ratio": float(np.mean(ratios)) if ratios else 0,
                    "n_images": len(ious),
                }
                all_ious.extend(ious)

            rf = results_dir / f"{model_name}_cv_results.json"
            if rf.exists():
                eval_results[model_name]["f1"] = json.load(open(rf)).get("mean_val_f1", 0)
            eval_results[model_name]["avg_iou"] = float(np.mean(all_ious)) if all_ious else 0

            del model
            torch.cuda.empty_cache()
            print(f"    {model_name}: avg IoU={eval_results[model_name]['avg_iou']:.3f}")

        with open(OUT_BASE / out_name, 'w') as f:
            json.dump(eval_results, f, indent=2, ensure_ascii=False)
        print(f"    Saved: {out_name}")


# ══════════════════════════════════════════════════════════
# STEP 6: Statistical validation
# ══════════════════════════════════════════════════════════
def step6_stats():
    print("\n[STEP 6] 통계 검증 (nobg)...")
    from scipy import stats
    from config import IMG_SIZE
    from models import create_model, get_grad_cam_target_layer
    from gradcam_ablation_pipeline import get_activation_map
    from torchvision import transforms
    from PIL import Image

    with open(CENTER_INFO_PATH) as f:
        center_info = json.load(f)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    classes = list(EXPERT_ZONES_SIGMA.keys())
    MODEL_LABELS = {"densenet121": "DenseNet-121", "efficientnetv2_m": "EfficientNetV2-M",
                    "convnext_base": "ConvNeXt-B", "swin_base": "Swin-B",
                    "deit3_base": "DeiT-III-B", "vit_base": "ViT-B"}

    print(f"\n{'Model':<20} {'Orig IoU':>9} {'Guid IoU':>9} {'ΔIoU':>7} {'p-value':>12} {'Cohen d':>9} {'Effect':>12}")
    print("─" * 90)

    stat_results = {}
    for model_name in ALL_MODELS:
        per_image_results = {}

        for tag, ckpt_dir in [("orig", CKPT_DIR), ("guid", CKPT_ATTN_DIR)]:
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

            ious = []
            for cls in classes:
                r_min, r_max = EXPERT_ZONES_SIGMA[cls]
                for img_path in sorted((NOBG_DIR / cls).glob("*.jpg")):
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
                        ious.append(inter / (union + 1e-8))
                    except:
                        continue

            per_image_results[tag] = ious
            del model
            torch.cuda.empty_cache()

        if "orig" not in per_image_results or "guid" not in per_image_results:
            continue

        n = min(len(per_image_results["orig"]), len(per_image_results["guid"]))
        o = np.array(per_image_results["orig"][:n])
        g = np.array(per_image_results["guid"][:n])

        delta = np.mean(g) - np.mean(o)
        stat_val, p_val = stats.wilcoxon(o, g, alternative='two-sided')
        pooled_std = np.sqrt(((n-1)*np.std(o, ddof=1)**2 + (n-1)*np.std(g, ddof=1)**2) / (2*n-2))
        d = delta / (pooled_std + 1e-8)

        effect = "large" if abs(d) >= 0.8 else "medium" if abs(d) >= 0.5 else "small" if abs(d) >= 0.2 else "negligible"
        sig = "***" if p_val < 0.001 else "**" if p_val < 0.01 else "*" if p_val < 0.05 else ""

        print(f"{MODEL_LABELS[model_name]:<20} {np.mean(o):.3f}     {np.mean(g):.3f}     {delta:+.3f}   "
              f"{p_val:.6f}{sig:4s} {d:+.2f}      {effect}")

        stat_results[model_name] = {
            "orig_iou": float(np.mean(o)),
            "guided_iou": float(np.mean(g)),
            "delta_iou": float(delta),
            "p_value": float(p_val),
            "cohens_d": float(d),
            "effect_size": effect,
            "n_images": n,
        }

    with open(OUT_BASE / "nobg_statistical_validation_sigma.json", 'w') as f:
        json.dump(stat_results, f, indent=2)
    print(f"\nSaved: nobg_statistical_validation_sigma.json")


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", type=int, default=0, help="Start from step (0=all)")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    global DEVICE
    DEVICE = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    print("=" * 70)
    print("Full Pipeline with Background-Removed (nobg) Images")
    print(f"  Device: {DEVICE}")
    print(f"  Data: {NOBG_DIR}")
    print(f"  Start from step: {args.step}")
    print("=" * 70)

    if args.step <= 1: step1_create_splits()
    if args.step <= 2: step2_center_info()
    if args.step <= 3: step3_train_baseline()
    if args.step <= 4: step4_train_attn_guided()
    if args.step <= 5: step5_evaluate()
    if args.step <= 6: step6_stats()

    print("\n" + "=" * 70)
    print("All done!")
    print("=" * 70)


if __name__ == "__main__":
    main()
