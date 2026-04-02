import os
from pathlib import Path

# ── Paths ──
PROJECT_ROOT = Path("/data/Minwoo/한약재")
DATA_RAW = PROJECT_ROOT / "02_1"
DATA_PREPROCESSED = PROJECT_ROOT / "outputs" / "preprocessed"
SPLITS_DIR = PROJECT_ROOT / "outputs" / "splits"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"
LOG_DIR = PROJECT_ROOT / "outputs" / "logs"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
FIGURES_DIR = PROJECT_ROOT / "outputs" / "figures"

# ── Class mapping ──
CLASS_MAP = {
    "대황(뿌리)_RHRA": 0,
    "대황(뿌리줄기)_RHRI": 1,
    "양제근_YAJE": 2,
    "종대황_RHEI": 3,
}
CLASS_NAMES = ["RHRA", "RHRI", "YAJE", "RHEI"]
CLASS_NAMES_KO = ["대황(뿌리)", "대황(뿌리줄기)", "양제근", "종대황"]
NUM_CLASSES = 4

# ── Hyperparameters ──
IMG_SIZE = 384
BATCH_SIZE = 32
MAX_EPOCHS = 100
BASE_LR = 1e-4
WARMUP_EPOCHS = 5
FREEZE_EPOCHS = 5
EARLY_STOP_PATIENCE = 15
WEIGHT_DECAY = 1e-4

FOCAL_GAMMA = 2.0
MIXUP_ALPHA = 0.4
CUTMIX_ALPHA = 1.0

K_FOLDS = 5
TEST_RATIO = 0.15

SEED = 42
NUM_WORKERS = 4

# ── Model configs ──
MODEL_CONFIGS = {
    "densenet121": {
        "timm_name": "densenet121",
        "family": "CNN",
        "pretrained": True,
    },
    "efficientnetv2_m": {
        "timm_name": "tf_efficientnetv2_m",
        "family": "CNN",
        "pretrained": True,
    },
    "convnext_base": {
        "timm_name": "convnext_base.fb_in22k_ft_in1k_384",
        "family": "CNN",
        "pretrained": True,
    },
    "swin_base": {
        "timm_name": "swin_base_patch4_window12_384",
        "family": "ViT",
        "pretrained": True,
    },
    "deit3_base": {
        "timm_name": "deit3_base_patch16_384",
        "family": "ViT",
        "pretrained": True,
    },
    "vit_base": {
        "timm_name": "vit_base_patch16_384",
        "family": "ViT",
        "pretrained": True,
    },
}
