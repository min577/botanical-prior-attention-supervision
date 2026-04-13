"""
Attention Supervision Loss Pipeline:
"Tell Me Where to Look" (CVPR 2018) 방식 적용.

학습 중 모델의 spatial attention이 expert zone과 일치하도록
auxiliary loss를 추가. 기존 train.py의 학습 루프를 확장.

L_total = L_classification + λ * L_attention
L_attention = BCE(spatial_attention_map, expert_zone_mask)

사용법:
  python attention_guided_pipeline.py --step all --gpu 0
  python attention_guided_pipeline.py --step train --gpu 0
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
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.cuda.amp import GradScaler
from sklearn.metrics import f1_score
from tqdm import tqdm
import traceback
import pandas as pd
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).parent))

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

ALL_MODELS = ["densenet121", "efficientnetv2_m", "convnext_base",
              "swin_base", "deit3_base", "vit_base"]

EXPERT_ZONES = {
    "대황(뿌리)_RHRA": (0.53, 0.71),
    "대황(뿌리줄기)_RHRI": (0.0, 0.50),
    "종대황_RHEI": (0.50, 0.80),
    "양제근_YAJE": (0.15, 0.85),
}

LAMBDA_ATT = 0.5  # attention loss weight


# ══════════════════════════════════════════════════════════
# Expert Zone Mask 생성기
# ══════════════════════════════════════════════════════════

class ExpertZoneMaskGenerator:
    """각 이미지에 대한 expert zone mask를 생성"""

    def __init__(self, center_info_path, img_size=384):
        with open(center_info_path) as f:
            self.center_info = json.load(f)
        self.img_size = img_size

        # class name → expert zone 매핑
        from config import CLASS_MAP
        self.label_to_class = {v: k for k, v in CLASS_MAP.items()}

    def get_mask(self, img_path, label):
        """이미지 경로와 라벨로부터 expert zone mask 생성 (img_size x img_size)"""
        # 클래스 이름 추출
        cls_name = self.label_to_class[label]
        if cls_name not in EXPERT_ZONES:
            return torch.ones(self.img_size, self.img_size)

        # 이미지 키 추출
        parts = Path(img_path).parts
        stem = Path(img_path).stem
        key = f"{cls_name}/{stem}"

        if key not in self.center_info:
            return torch.ones(self.img_size, self.img_size)

        info = self.center_info[key]
        cx, cy = info["center"]
        max_r = info["max_radius"]
        orig_h, orig_w = info["orig_shape"]
        r_min, r_max = EXPERT_ZONES[cls_name]

        # 원본 좌표계에서 mask 생성 후 resize
        Y, X = np.mgrid[0:orig_h, 0:orig_w]
        dist = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2) / (max_r + 1e-8)
        mask = ((dist >= r_min) & (dist <= r_max)).astype(np.float32)

        # img_size로 resize
        mask_resized = cv2.resize(mask, (self.img_size, self.img_size))
        return torch.from_numpy(mask_resized)


# ══════════════════════════════════════════════════════════
# Attention Map 추출기
# ══════════════════════════════════════════════════════════

class SpatialAttentionExtractor:
    """학습 중 spatial attention map 추출.

    CNN: 마지막 feature map의 channel-wise mean (기존 방식).
    ViT/DeiT: 마지막 블록의 self-attention weight에서
              CLS→patch attention을 추출 (native attention mechanism).
    Swin: windowed attention이라 feature magnitude 사용.
    """

    def __init__(self, model, model_name):
        self.model_name = model_name
        self.features = None
        self.attn_weights = None  # ViT/DeiT self-attention weights
        self._hooks = []
        self._register_hooks(model)

    def _register_hooks(self, model):
        """아키텍처별 적합한 hook 등록"""
        if "deit" in self.model_name or "vit" in self.model_name:
            # ViT/DeiT: self-attention weight 직접 추출
            attn_module = model.blocks[-1].attn
            if hasattr(attn_module, 'fused_attn'):
                attn_module.fused_attn = False  # explicit attention 계산 강제
            self._hooks.append(
                attn_module.attn_drop.register_forward_hook(self._attn_weight_hook)
            )
        else:
            # CNN / Swin: feature map hook (기존 방식)
            target = self._get_target_layer(model)
            self._hooks.append(target.register_forward_hook(self._feature_hook))

    def _get_target_layer(self, model):
        if "densenet" in self.model_name:
            return model.features[-1]
        elif "efficientnet" in self.model_name:
            return model.conv_head
        elif "convnext" in self.model_name:
            return model.stages[-1]
        elif "swin" in self.model_name:
            return model.layers[-1]
        raise ValueError(f"Unknown model: {self.model_name}")

    def _feature_hook(self, module, input, output):
        self.features = output

    def _attn_weight_hook(self, module, input, output):
        """attn_drop의 input = softmax(QK^T/√d), shape (B, heads, N, N)"""
        self.attn_weights = input[0]

    def get_attention_map(self, target_size):
        if "deit" in self.model_name or "vit" in self.model_name:
            return self._get_self_attention_map(target_size)
        else:
            return self._get_feature_attention_map(target_size)

    def _get_self_attention_map(self, target_size):
        """ViT/DeiT: CLS 토큰이 각 patch를 attend하는 정도 → spatial map"""
        attn = self.attn_weights  # (B, num_heads, N, N)
        if attn is None:
            return None

        # CLS(token 0) → patch(token 1:) attention, 헤드 평균
        cls_attn = attn[:, :, 0, 1:]  # (B, num_heads, N-1)
        cls_attn = cls_attn.mean(dim=1)  # (B, N-1)

        B, N = cls_attn.shape
        h = w = int(N ** 0.5)
        if h * w != N:
            return None
        cls_attn = cls_attn.reshape(B, h, w)

        # target_size로 resize
        cls_attn = F.interpolate(cls_attn.unsqueeze(1), size=target_size,
                                 mode='bilinear', align_corners=False).squeeze(1)

        # 0~1 정규화
        flat = cls_attn.view(B, -1)
        mn = flat.min(dim=1, keepdim=True)[0].unsqueeze(-1)
        mx = flat.max(dim=1, keepdim=True)[0].unsqueeze(-1)
        cls_attn = (cls_attn - mn) / (mx - mn + 1e-8)
        return cls_attn

    def _get_feature_attention_map(self, target_size):
        """CNN/Swin: feature map channel-wise mean → spatial map"""
        feat = self.features
        if feat is None:
            return None

        if feat.dim() == 4:
            attn = feat.mean(dim=1)  # (B, H, W)
        elif feat.dim() == 3:
            B, N, C = feat.shape
            h = w = int(N ** 0.5)
            if h * w != N:
                return None
            attn = feat.mean(dim=-1).reshape(B, h, w)
        else:
            return None

        attn = F.interpolate(attn.unsqueeze(1), size=target_size,
                             mode='bilinear', align_corners=False).squeeze(1)

        B = attn.shape[0]
        flat = attn.view(B, -1)
        mn = flat.min(dim=1, keepdim=True)[0].unsqueeze(-1)
        mx = flat.max(dim=1, keepdim=True)[0].unsqueeze(-1)
        attn = (attn - mn) / (mx - mn + 1e-8)
        return attn

    def remove_hook(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()


# ══════════════════════════════════════════════════════════
# Attention-Guided Dataset
# ══════════════════════════════════════════════════════════

class AttentionGuidedDataset(Dataset):
    """Expert zone mask를 함께 반환하는 Dataset"""

    def __init__(self, df, transform, mask_gen):
        self.df = df
        self.transform = transform
        self.mask_gen = mask_gen

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = str(OUT_BASE.parent / row['path'])
        label = int(row['label'])

        img = Image.open(img_path).convert("RGB")
        img_tensor = self.transform(img)

        # Expert zone mask
        mask = self.mask_gen.get_mask(img_path, label)

        return img_tensor, label, mask


# ══════════════════════════════════════════════════════════
# Attention-Guided Training
# ══════════════════════════════════════════════════════════

def train_one_epoch_guided(model, loader, criterion, optimizer, scaler,
                           attn_extractor, device, epoch, lambda_att=LAMBDA_ATT):
    """Attention supervision loss가 추가된 학습 루프"""
    model.train()
    running_cls_loss = 0.0
    running_att_loss = 0.0
    all_preds, all_labels = [], []

    pbar = tqdm(loader, desc=f"  Train Epoch {epoch}", leave=False)
    for images, labels, masks in pbar:
        images = images.to(device)
        labels = labels.to(device)
        masks = masks.to(device)  # (B, H, W)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(images)
            cls_loss = criterion(outputs, labels)

        # Attention map 추출 + loss (autocast 밖에서 float32로)
        attn_map = attn_extractor.get_attention_map(
            target_size=(images.shape[2], images.shape[3]))

        if attn_map is not None:
            att_loss = F.mse_loss(attn_map.float(), masks.float())
            loss = cls_loss.float() + lambda_att * att_loss
        else:
            att_loss = torch.tensor(0.0)
            loss = cls_loss.float()

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        running_cls_loss += cls_loss.item()
        running_att_loss += att_loss.item() if isinstance(att_loss, torch.Tensor) else att_loss
        preds = outputs.argmax(dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        pbar.set_postfix(cls=f"{cls_loss.item():.3f}", att=f"{att_loss.item():.3f}")

    n = len(loader)
    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    return running_cls_loss / n, running_att_loss / n, f1


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    all_preds, all_labels = [], []
    for batch in loader:
        images, labels = batch[0].to(device), batch[1].to(device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(images)
            loss = criterion(outputs, labels)
        running_loss += loss.item()
        all_preds.extend(outputs.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

    f1 = f1_score(all_labels, all_preds, average="macro", zero_division=0)
    acc = np.mean(np.array(all_preds) == np.array(all_labels))
    return running_loss / len(loader), f1, acc


def train_fold_guided(model_name, fold, device, lambda_att=LAMBDA_ATT):
    """Attention-guided single fold training"""
    from config import IMG_SIZE, NUM_CLASSES, BASE_LR, WEIGHT_DECAY, MAX_EPOCHS, \
        FREEZE_EPOCHS, WARMUP_EPOCHS, EARLY_STOP_PATIENCE, FOCAL_GAMMA, SPLITS_DIR
    from models import create_model, freeze_backbone, unfreeze_all, get_parameter_groups
    from losses import get_focal_loss

    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    print(f"\n{'='*60}")
    print(f"Model: {model_name} | Fold: {fold} | λ_att: {lambda_att}")
    print(f"{'='*60}")

    # Transforms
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

    # Dataset
    mask_gen = ExpertZoneMaskGenerator(OUT_BASE / "polar_center_info.json", IMG_SIZE)

    train_df = pd.read_csv(SPLITS_DIR / f"train_fold{fold}.csv")
    val_df = pd.read_csv(SPLITS_DIR / f"val_fold{fold}.csv")

    train_ds = AttentionGuidedDataset(train_df, train_transform, mask_gen)
    val_ds = AttentionGuidedDataset(val_df, val_transform, mask_gen)

    # Weighted sampler
    train_labels = train_df["label"].values
    class_counts = np.bincount(train_labels, minlength=NUM_CLASSES)
    weights = 1.0 / (class_counts[train_labels] + 1e-8)
    sampler = WeightedRandomSampler(weights, len(weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=32, sampler=sampler, num_workers=4, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)

    print(f"Train: {len(train_ds)}, Val: {len(val_ds)}")

    criterion = get_focal_loss(class_counts, gamma=FOCAL_GAMMA)
    model = create_model(model_name).to(device)

    ckpt_dir = OUT_BASE / "checkpoints_attn_guided" / model_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Phase 1: Frozen
    print("\n--- Phase 1: Frozen backbone ---")
    freeze_backbone(model)
    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=BASE_LR * 10, weight_decay=WEIGHT_DECAY)
    scaler = GradScaler()
    attn_ext = SpatialAttentionExtractor(model, model_name)

    for epoch in range(FREEZE_EPOCHS):
        cls_loss, att_loss, train_f1 = train_one_epoch_guided(
            model, train_loader, criterion, optimizer, scaler, attn_ext, device, epoch, lambda_att)
        val_loss, val_f1, val_acc = validate(model, val_loader, criterion, device)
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

    attn_ext = SpatialAttentionExtractor(model, model_name)
    best_val_f1, patience_counter, best_epoch = 0.0, 0, 0

    for epoch in range(FREEZE_EPOCHS, MAX_EPOCHS):
        cls_loss, att_loss, train_f1 = train_one_epoch_guided(
            model, train_loader, criterion, optimizer, scaler, attn_ext, device, epoch, lambda_att)
        scheduler.step()
        val_loss, val_f1, val_acc = validate(model, val_loader, criterion, device)

        print(f"  Ep{epoch}: cls={cls_loss:.4f} att={att_loss:.4f} f1={train_f1:.3f} | val_f1={val_f1:.3f} acc={val_acc:.3f}")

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


def train_all(target_model=None):
    from config import K_FOLDS, SPLITS_DIR
    models = ALL_MODELS if target_model is None else [target_model]
    results_dir = OUT_BASE / "results_attn_guided"
    results_dir.mkdir(parents=True, exist_ok=True)

    for model_name in models:
        result_file = results_dir / f"{model_name}_cv_results.json"
        if result_file.exists():
            print(f"  {model_name}: 이미 완료, 스킵")
            continue

        print(f"\n{'='*60}")
        print(f"Attention-Guided Training: {model_name}")
        print(f"{'='*60}")

        fold_results = []
        for fold in range(K_FOLDS):
            try:
                f1, ep = train_fold_guided(model_name, fold, DEVICE)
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


def evaluate_all():
    """Attention-guided 모델의 GradCAM → expert zone IoU 평가"""
    print("\n[EVALUATE] Attention-guided 모델 평가...")
    from config import CLASS_MAP, IMG_SIZE
    from models import create_model, get_grad_cam_target_layer
    from gradcam_ablation_pipeline import get_activation_map

    with open(OUT_BASE / "polar_center_info.json") as f:
        center_info = json.load(f)

    ckpt_dir = OUT_BASE / "checkpoints_attn_guided"
    classes = list(EXPERT_ZONES.keys())

    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    eval_results = {}
    ORIG_DIR = OUT_BASE / "preprocessed"

    for model_name in ALL_MODELS:
        ckpt_path = ckpt_dir / model_name / "best_fold0.pt"
        if not ckpt_path.exists():
            continue

        model = create_model(model_name)
        ckpt = torch.load(ckpt_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ckpt['model_state_dict'])
        model = model.to(DEVICE).eval()
        target_layer = get_grad_cam_target_layer(model, model_name)

        eval_results[model_name] = {}
        for cls in classes:
            r_min, r_max = EXPERT_ZONES[cls]
            ious, ratios = [], []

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
                    _, cam_bin = cv2.threshold(cam_uint8, 0, 1,
                                               cv2.THRESH_BINARY+cv2.THRESH_OTSU)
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

        rf = OUT_BASE / "results_attn_guided" / f"{model_name}_cv_results.json"
        if rf.exists():
            eval_results[model_name]["f1"] = json.load(open(rf)).get("mean_val_f1", 0)

        del model
        torch.cuda.empty_cache()
        print(f"  {model_name}: 완료")

    with open(OUT_BASE / "attn_guided_eval.json", 'w') as f:
        json.dump(eval_results, f, indent=2)
    return eval_results


def compare():
    """Original vs Attention-Guided 최종 비교"""
    with open(OUT_BASE / "final_expert_vs_gradcam.json") as f:
        orig = json.load(f)["results"]
    with open(OUT_BASE / "attn_guided_eval.json") as f:
        guided = json.load(f)

    classes = list(EXPERT_ZONES.keys())
    mlabels = {"densenet121": "DenseNet-121", "efficientnetv2_m": "EfficientNetV2-M",
               "convnext_base": "ConvNeXt-B", "swin_base": "Swin-B",
               "deit3_base": "DeiT-III-B", "vit_base": "ViT-B"}

    print(f"\n{'='*95}")
    print("최종 비교: Original vs Attention-Guided (L_cls + λ*L_attention)")
    print(f"{'='*95}")
    print(f"{'Model':<20} {'Orig F1':>8} {'Guided F1':>10} {'Orig IoU':>9} {'Guided IoU':>11} {'Orig Ratio':>11} {'Guided Ratio':>13}")
    print("─" * 95)

    for m in ALL_MODELS:
        orig_f1 = 0
        rf = OUT_BASE / "results" / f"{m}_cv_results.json"
        if rf.exists():
            orig_f1 = json.load(open(rf)).get("mean_val_f1", 0)
        guided_f1 = guided.get(m, {}).get("f1", 0)

        oi = np.mean([orig.get(m, {}).get(c, {}).get("iou", 0) for c in classes])
        gi = np.mean([guided.get(m, {}).get(c, {}).get("iou", 0) for c in classes])
        orr = np.mean([min(orig.get(m, {}).get(c, {}).get("ratio", 0), 10) for c in classes])
        gr = np.mean([min(guided.get(m, {}).get(c, {}).get("ratio", 0), 10) for c in classes])

        d_iou = gi - oi
        d_ratio = gr - orr
        print(f"{mlabels[m]:<20} {orig_f1:.4f}  {guided_f1:.4f}    {oi:.3f}     {gi:.3f} ({d_iou:+.3f})  {orr:.2f}x       {gr:.2f}x ({d_ratio:+.2f}x)")


def main():
    parser = argparse.ArgumentParser(description="Attention-Guided Training")
    parser.add_argument("--step", choices=["train", "evaluate", "compare", "all"], default="all")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--lambda_att", type=float, default=0.5)
    args = parser.parse_args()

    global DEVICE, LAMBDA_ATT
    DEVICE = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    LAMBDA_ATT = args.lambda_att

    print("=" * 60)
    print("Attention Supervision Loss Pipeline")
    print(f"  L_total = L_cls + {LAMBDA_ATT} * L_attention")
    print(f"  Device: {DEVICE}")
    print(f"  Based on: 'Tell Me Where to Look' (CVPR 2018)")
    print("=" * 60)

    if args.step in ("train", "all"):
        train_all(target_model=args.model)

    if args.step in ("evaluate", "all"):
        evaluate_all()

    if args.step in ("compare", "all"):
        compare()

    print("\n완료!")


if __name__ == "__main__":
    main()
