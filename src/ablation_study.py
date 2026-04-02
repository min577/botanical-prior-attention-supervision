"""
Ablation Study:
1. λ (attention loss weight): 0.1, 0.3, 0.5, 1.0
2. Loss function: MSE, Dice, BCE
3. σ multiplier for zone definition: 0.5σ, 1σ, 1.5σ, 2σ

ConvNeXt-B로 ablation (가장 큰 개선 보인 모델)
각 조건 × 5-fold CV
"""
import os, sys, json, argparse, importlib, traceback
import numpy as np, cv2, torch, torch.nn as nn, torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler
from sklearn.metrics import f1_score
from tqdm import tqdm
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).parent))
OUT_BASE = Path("/data/Minwoo/한약재/outputs")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
TARGET_MODEL = "convnext_base"

with open(OUT_BASE / "expert_zones_sigma_based.json") as f:
    sigma_data = json.load(f)
ZONE_DEFS = sigma_data["zone_definitions"]

# σ 기반 영역 생성 함수
def get_expert_zones(sigma_mult_map=None):
    """sigma_mult_map: {cls: multiplier} or default"""
    if sigma_mult_map is None:
        sigma_mult_map = {
            "대황(뿌리)_RHRA": 1.0,
            "대황(뿌리줄기)_RHRI": 1.0,  # special: 0 ~ cambium - mult*σ
            "종대황_RHEI": 1.5,
            "양제근_YAJE": 2.0,
        }
    zones = {}
    for cls, d in ZONE_DEFS.items():
        mu, sigma = d["cambium_mean"], d["cambium_std"]
        mult = sigma_mult_map.get(cls, 1.0)
        if cls == "대황(뿌리줄기)_RHRI":
            zones[cls] = (0.0, max(0.1, mu - mult * sigma))
        else:
            zones[cls] = (max(0, mu - mult * sigma), min(1, mu + mult * sigma))
    return zones


# ═══════════════════════════════════════
# Losses
# ═══════════════════════════════════════
def dice_loss(pred, target):
    smooth = 1e-6
    pred_flat = pred.view(-1)
    target_flat = target.view(-1)
    intersection = (pred_flat * target_flat).sum()
    return 1 - (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

def get_attention_loss_fn(loss_type):
    if loss_type == "mse":
        return lambda p, t: F.mse_loss(p.float(), t.float())
    elif loss_type == "dice":
        return lambda p, t: dice_loss(p.float(), t.float())
    elif loss_type == "bce":
        return lambda p, t: F.binary_cross_entropy(p.float().clamp(1e-7, 1-1e-7), t.float())
    raise ValueError(f"Unknown loss: {loss_type}")


# ═══════════════════════════════════════
# Reuse from attention_guided_pipeline
# ═══════════════════════════════════════
from attention_guided_pipeline import (
    SpatialAttentionExtractor, ExpertZoneMaskGenerator
)


class AblationDataset(Dataset):
    def __init__(self, df, transform, center_info, expert_zones, img_size=384):
        self.df = df
        self.transform = transform
        self.center_info = center_info
        self.expert_zones = expert_zones
        self.img_size = img_size
        from config import CLASS_MAP
        self.label_to_class = {v: k for k, v in CLASS_MAP.items()}

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(OUT_BASE.parent / row['path'])
        label = int(row['label'])
        cls = self.label_to_class[label]

        img = Image.open(img_path).convert("RGB")
        img_tensor = self.transform(img)

        # Expert zone mask
        stem = Path(img_path).stem
        key = f"{cls}/{stem}"
        if key in self.center_info and cls in self.expert_zones:
            info = self.center_info[key]
            cx, cy = info["center"]
            max_r = info["max_radius"]
            oh, ow = info["orig_shape"]
            r_min, r_max = self.expert_zones[cls]
            Y, X = np.mgrid[0:oh, 0:ow]
            dist = np.sqrt((X-cx)**2 + (Y-cy)**2) / (max_r+1e-8)
            mask = ((dist >= r_min) & (dist <= r_max)).astype(np.float32)
            mask = cv2.resize(mask, (self.img_size, self.img_size))
        else:
            mask = np.ones((self.img_size, self.img_size), dtype=np.float32)

        return img_tensor, label, torch.from_numpy(mask)


def run_ablation_fold(fold, lambda_att, loss_type, expert_zones, tag):
    from config import IMG_SIZE, NUM_CLASSES, BASE_LR, WEIGHT_DECAY, MAX_EPOCHS, \
        FREEZE_EPOCHS, WARMUP_EPOCHS, EARLY_STOP_PATIENCE, FOCAL_GAMMA, SPLITS_DIR
    from models import create_model, freeze_backbone, unfreeze_all, get_parameter_groups
    from losses import get_focal_loss

    with open(OUT_BASE / "polar_center_info.json") as f:
        center_info = json.load(f)

    train_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])
    val_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    train_df = pd.read_csv(SPLITS_DIR / f"train_fold{fold}.csv")
    val_df = pd.read_csv(SPLITS_DIR / f"val_fold{fold}.csv")
    train_ds = AblationDataset(train_df, train_transform, center_info, expert_zones, IMG_SIZE)
    val_ds = AblationDataset(val_df, val_transform, center_info, expert_zones, IMG_SIZE)

    train_labels = train_df["label"].values
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    weights = 1.0 / (class_counts[train_labels] + 1e-8)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    criterion = get_focal_loss(class_counts, gamma=FOCAL_GAMMA)
    att_loss_fn = get_attention_loss_fn(loss_type)
    model = create_model(TARGET_MODEL).to(DEVICE)

    ckpt_dir = OUT_BASE / f"checkpoints_ablation_{tag}" / TARGET_MODEL
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=BASE_LR*10, weight_decay=WEIGHT_DECAY)
    scaler = GradScaler()
    attn_ext = SpatialAttentionExtractor(model, TARGET_MODEL)

    for epoch in range(FREEZE_EPOCHS):
        model.train()
        for images, labels, masks in train_loader:
            images, labels, masks = images.to(DEVICE), labels.to(DEVICE), masks.to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(images)
                cls_loss = criterion(outputs, labels)
            attn_map = attn_ext.get_attention_map((images.shape[2], images.shape[3]))
            if attn_map is not None:
                att_loss = att_loss_fn(attn_map, masks)
                loss = cls_loss.float() + lambda_att * att_loss
            else:
                loss = cls_loss.float()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad()

    attn_ext.remove_hook()

    # Phase 2
    unfreeze_all(model)
    param_groups = get_parameter_groups(model, BASE_LR)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=WEIGHT_DECAY)
    total_steps = (MAX_EPOCHS - FREEZE_EPOCHS) * len(train_loader)
    warmup_steps = WARMUP_EPOCHS * len(train_loader)
    def lr_lambda(step):
        if step < warmup_steps: return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + np.cos(np.pi * progress)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    attn_ext = SpatialAttentionExtractor(model, TARGET_MODEL)

    best_val_f1, patience_counter = 0.0, 0
    for epoch in range(FREEZE_EPOCHS, MAX_EPOCHS):
        model.train()
        for images, labels, masks in train_loader:
            images, labels, masks = images.to(DEVICE), labels.to(DEVICE), masks.to(DEVICE)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = model(images)
                cls_loss = criterion(outputs, labels)
            attn_map = attn_ext.get_attention_map((images.shape[2], images.shape[3]))
            if attn_map is not None:
                att_loss = att_loss_fn(attn_map, masks)
                loss = cls_loss.float() + lambda_att * att_loss
            else:
                loss = cls_loss.float()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer); scaler.update(); optimizer.zero_grad()
        scheduler.step()

        # Validate
        model.eval()
        all_preds, all_labels = [], []
        with torch.no_grad():
            for batch in val_loader:
                imgs, labs = batch[0].to(DEVICE), batch[1].to(DEVICE)
                preds = model(imgs).argmax(dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labs.cpu().numpy())
        val_f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            patience_counter = 0
            torch.save({"model_state_dict": model.state_dict(), "val_f1": val_f1},
                       ckpt_dir / f"best_fold{fold}.pt")
        else:
            patience_counter += 1
        if patience_counter >= EARLY_STOP_PATIENCE:
            break

    attn_ext.remove_hook()
    del model; torch.cuda.empty_cache()
    return best_val_f1


def evaluate_model(ckpt_dir_name, expert_zones):
    """IoU 평가"""
    from config import IMG_SIZE
    from models import create_model, get_grad_cam_target_layer
    from gradcam_ablation_pipeline import get_activation_map

    with open(OUT_BASE / "polar_center_info.json") as f:
        center_info = json.load(f)

    ckpt_path = OUT_BASE / ckpt_dir_name / TARGET_MODEL / "best_fold0.pt"
    if not ckpt_path.exists():
        return {}

    model = create_model(TARGET_MODEL)
    ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ckpt['model_state_dict'])
    model = model.to(DEVICE).eval()
    target_layer = get_grad_cam_target_layer(model, TARGET_MODEL)

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
    ])

    classes = list(expert_zones.keys())
    DATA = OUT_BASE / "preprocessed"
    all_ious = []

    for cls in classes:
        r_min, r_max = expert_zones[cls]
        for img_path in sorted((DATA / cls).glob("*.jpg")):
            key = f"{cls}/{img_path.stem}"
            if key not in center_info: continue
            info = center_info[key]
            cx, cy = info["center"]
            max_r = info["max_radius"]

            img = Image.open(img_path).convert("RGB")
            input_t = transform(img).unsqueeze(0).to(DEVICE)
            try:
                cam = get_activation_map(model, input_t, target_layer, TARGET_MODEL)
                cam = cv2.resize(cam, (info["orig_shape"][1], info["orig_shape"][0]))
                h, w = cam.shape[:2]
                Y, X = np.mgrid[0:h, 0:w]
                dist = np.sqrt((X-cx)**2 + (Y-cy)**2) / (max_r+1e-8)
                expert_mask = (dist >= r_min) & (dist <= r_max)
                cam_uint8 = (cam*255).astype(np.uint8)
                _, cam_bin = cv2.threshold(cam_uint8, 0, 1, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
                inter = np.logical_and(expert_mask, cam_bin.astype(bool)).sum()
                union = np.logical_or(expert_mask, cam_bin.astype(bool)).sum()
                all_ious.append(inter/(union+1e-8))
            except:
                continue

    del model; torch.cuda.empty_cache()
    return float(np.mean(all_ious)) if all_ious else 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    global DEVICE
    DEVICE = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")

    from config import K_FOLDS

    expert_zones = get_expert_zones()  # σ-based default
    results = {}

    # ═══════════════════════════════════════
    # Ablation 1: λ values
    # ═══════════════════════════════════════
    print("\n" + "=" * 60)
    print("Ablation 1: λ (attention loss weight)")
    print("=" * 60)

    for lam in [0.1, 0.3, 0.5, 1.0]:
        tag = f"lambda_{lam}"
        print(f"\n--- λ = {lam} ---")
        fold_f1s = []
        for fold in range(K_FOLDS):
            f1 = run_ablation_fold(fold, lam, "mse", expert_zones, tag)
            fold_f1s.append(f1)
            print(f"  Fold {fold}: F1={f1:.4f}")

        mean_f1 = np.mean(fold_f1s)
        iou = evaluate_model(f"checkpoints_ablation_{tag}", expert_zones)
        results[f"λ={lam}"] = {"f1": mean_f1, "iou": iou, "loss": "mse"}
        print(f"  → F1={mean_f1:.4f}, IoU={iou:.3f}")

    # ═══════════════════════════════════════
    # Ablation 2: Loss functions (with best λ from above)
    # ═══════════════════════════════════════
    best_lambda = max([0.1, 0.3, 0.5, 1.0],
                      key=lambda l: results[f"λ={l}"]["iou"])
    print(f"\n{'='*60}")
    print(f"Ablation 2: Loss function (λ={best_lambda})")
    print(f"{'='*60}")

    for loss_type in ["mse", "dice", "bce"]:
        if loss_type == "mse" and f"λ={best_lambda}" in results:
            results[f"loss={loss_type}"] = results[f"λ={best_lambda}"]
            print(f"\n--- {loss_type}: reuse from λ ablation ---")
            continue

        tag = f"loss_{loss_type}"
        print(f"\n--- {loss_type} ---")
        fold_f1s = []
        for fold in range(K_FOLDS):
            f1 = run_ablation_fold(fold, best_lambda, loss_type, expert_zones, tag)
            fold_f1s.append(f1)

        mean_f1 = np.mean(fold_f1s)
        iou = evaluate_model(f"checkpoints_ablation_{tag}", expert_zones)
        results[f"loss={loss_type}"] = {"f1": mean_f1, "iou": iou, "loss": loss_type}
        print(f"  → F1={mean_f1:.4f}, IoU={iou:.3f}")

    # ═══════════════════════════════════════
    # 결과 출력
    # ═══════════════════════════════════════
    print(f"\n{'='*60}")
    print("Ablation Study Results (ConvNeXt-B)")
    print(f"{'='*60}")
    print(f"{'Condition':<20} {'F1':>8} {'IoU':>8}")
    print("─" * 40)
    for k, v in results.items():
        print(f"{k:<20} {v['f1']:.4f}  {v['iou']:.3f}")

    with open(OUT_BASE / "ablation_study_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    print("\nSaved: ablation_study_results.json")


if __name__ == "__main__":
    main()
