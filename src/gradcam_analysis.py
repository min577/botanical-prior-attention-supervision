#!/usr/bin/env python3
"""GradCAM analysis: visualize model attention for each class and compare with expert criteria.

For CNN models (ResNet, DenseNet, MobileNet, EfficientNet, ConvNeXt): standard GradCAM++.
For ViT-B/16: Attention Rollout (GradCAM produces vertical artifacts on transformers).
For Swin-T: Gradient-weighted feature maps from intermediate stages.
"""

import os
import json
import glob
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from timm import create_model
from PIL import Image
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from sklearn.model_selection import StratifiedKFold

# ── Config ──
DATA_DIR = "/data/Minwoo/한약재/03_preprocessed"
TRAIN_DIR = "/data/Minwoo/한약재/outputs/training"
OUT_DIR = "/data/Minwoo/한약재/outputs/gradcam"
IMG_SIZE = 224
NUM_CLASSES = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["RHEI", "RHRA", "RHRI", "YAJE"]
K_FOLDS = 5
N_SAMPLES = 8  # samples per class

MODEL_CONFIGS = {
    "ResNet50": {"family": "torchvision", "name": "resnet50"},
    "ResNet101": {"family": "torchvision", "name": "resnet101"},
    "DenseNet121": {"family": "torchvision", "name": "densenet121"},
    "MobileNetV3": {"family": "torchvision", "name": "mobilenet_v3_large"},
    "EfficientNet-B0": {"family": "timm", "name": "efficientnet_b0"},
    "ConvNeXt-T": {"family": "timm", "name": "convnext_tiny"},
    "ViT-B/16": {"family": "timm", "name": "vit_base_patch16_224"},
    "Swin-T": {"family": "timm", "name": "swin_tiny_patch4_window7_224"},
}


def build_model(config):
    if config["family"] == "torchvision":
        name = config["name"]
        if name == "resnet50":
            model = models.resnet50(weights=None)
            model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        elif name == "resnet101":
            model = models.resnet101(weights=None)
            model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        elif name == "densenet121":
            model = models.densenet121(weights=None)
            model.classifier = nn.Linear(model.classifier.in_features, NUM_CLASSES)
        elif name == "mobilenet_v3_large":
            model = models.mobilenet_v3_large(weights=None)
            model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    elif config["family"] == "timm":
        model = create_model(config["name"], pretrained=False, num_classes=NUM_CLASSES)
    return model


def get_target_layer(model, model_name):
    """Get the appropriate target layer for GradCAM."""
    if "ResNet" in model_name:
        return [model.layer4[-1]]
    elif "DenseNet" in model_name:
        return [model.features.denseblock4.denselayer16.conv2]
    elif "MobileNet" in model_name:
        return [model.features[-1][0]]
    elif "EfficientNet" in model_name:
        return [model.conv_head]
    elif "ConvNeXt" in model_name:
        return [model.stages[-1].blocks[-1].conv_dw]
    elif "ViT" in model_name:
        return [model.blocks[-1].norm1]
    elif "Swin" in model_name:
        return [model.layers[-1].blocks[-1].norm2]
    # Note: For ViT/Swin, if GradCAM doesn't work well with norm layers,
    # try attention rollout or use the last attention block's output instead.
    return None


def get_reshape_transform(model_name):
    """ViT/Swin need reshape transform for GradCAM."""
    if "ViT" in model_name:
        def reshape(tensor):
            # Remove CLS token, reshape to spatial
            result = tensor[:, 1:, :]
            h = w = int(result.shape[1] ** 0.5)
            return result.reshape(result.shape[0], h, w, result.shape[2])
        return reshape
    elif "Swin" in model_name:
        def reshape(tensor):
            # Swin last stage: tokens = (H/32)*(W/32) for 224 input = 7*7 = 49
            B, N, C = tensor.shape
            h = w = int(N ** 0.5)
            if h * w != N:
                # fallback: try common sizes
                for s in [7, 14, 28, 56]:
                    if s * s == N:
                        h = w = s
                        break
            return tensor.reshape(B, h, w, C)
        return reshape
    return None


def load_image(img_path):
    """Load and preprocess an image."""
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(img_path).convert("RGB")
    img_np = np.array(img.resize((IMG_SIZE, IMG_SIZE))) / 255.0
    tensor = transform(img).unsqueeze(0)
    return img_np, tensor


def _is_transformer(model_name):
    """Check if the model is a transformer (ViT or Swin)."""
    return "ViT" in model_name or "Swin" in model_name


def vit_attention_rollout_cam(model, input_tensor, target_class):
    """Compute attention rollout for ViT: multiply attention matrices through all layers.

    This avoids the vertical-stripe artifacts that GradCAM produces on transformer
    architectures because it uses the native attention weights rather than
    gradients through LayerNorm.
    """
    model.eval()

    attn_weights = []

    def attn_hook(module, input, output):
        B, N, C = input[0].shape
        qkv = module.qkv(input[0])
        qkv = qkv.reshape(B, N, 3, module.num_heads, module.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = (q @ k.transpose(-2, -1)) * module.scale
        attn = attn.softmax(dim=-1)
        attn_weights.append(attn.detach())  # (B, heads, N, N)

    hooks = []
    for block in model.blocks:
        hooks.append(block.attn.register_forward_hook(attn_hook))

    with torch.no_grad():
        _ = model(input_tensor)

    for h in hooks:
        h.remove()

    # Attention rollout: chain-multiply attention matrices with residual connections
    result = torch.eye(attn_weights[0].shape[-1]).to(input_tensor.device)
    for attn in attn_weights:
        attn_avg = attn.mean(dim=1)[0]  # average over heads -> (N, N)
        attn_avg = attn_avg + torch.eye(attn_avg.shape[0]).to(input_tensor.device)
        attn_avg = attn_avg / attn_avg.sum(dim=-1, keepdim=True)
        result = attn_avg @ result

    # CLS token attention to all patch tokens
    cls_attn = result[0, 1:]  # skip CLS-to-CLS
    h = w = int(cls_attn.shape[0] ** 0.5)
    cam = cls_attn.reshape(h, w).cpu().numpy()

    cam = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam


def swin_gradient_feature_cam(model, input_tensor, target_class):
    """Gradient-weighted feature maps from Swin's intermediate stages.

    Hooks into the output of each stage's last block, then computes
    gradient-weighted activation maps (like GradCAM but operating on
    the (B, H, W, C) feature tensors that Swin produces natively).
    """
    model.eval()

    feature_maps = {}

    def make_fwd_hook(name):
        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                output.retain_grad()
                feature_maps[name] = output
        return hook

    hooks = []
    for i, layer in enumerate(model.layers):
        hooks.append(layer.blocks[-1].register_forward_hook(make_fwd_hook(f'stage{i}')))

    input_tensor = input_tensor.clone().requires_grad_(True)
    output = model(input_tensor)
    target_score = output[0, target_class]
    model.zero_grad()
    target_score.backward(retain_graph=True)

    for h in hooks:
        h.remove()

    # Combine gradient-weighted activations from all stages (later stages weighted more)
    combined = np.zeros((IMG_SIZE, IMG_SIZE))
    stage_weights = [0.1, 0.2, 0.3, 0.4]

    for i, (name, feat) in enumerate(feature_maps.items()):
        if feat.grad is not None:
            grad = feat.grad[0]        # (H, W, C)
            activation = feat[0]       # (H, W, C)

            if grad.dim() == 3 and activation.dim() == 3:
                w = grad.mean(dim=(0, 1))                   # channel weights (C,)
                cam = (activation * w).sum(dim=-1)           # (H, W)
                cam = torch.relu(cam).cpu().detach().numpy()

                if cam.max() > 0:
                    cam = cam / cam.max()
                cam_resized = cv2.resize(cam, (IMG_SIZE, IMG_SIZE))
                combined += cam_resized * stage_weights[i]

    if combined.max() > 0:
        combined = (combined - combined.min()) / (combined.max() - combined.min() + 1e-8)
    return combined


def compute_transformer_cam(model, model_name, input_tensor, target_class):
    """Dispatch to the appropriate transformer CAM method."""
    if "ViT" in model_name:
        return vit_attention_rollout_cam(model, input_tensor, target_class)
    elif "Swin" in model_name:
        return swin_gradient_feature_cam(model, input_tensor, target_class)
    return None


def generate_gradcam_grid(model, model_name, sample_images, save_path):
    """Generate GradCAM grid for all classes.

    CNN models use GradCAM++.  ViT uses attention rollout.  Swin uses
    gradient-weighted feature maps.
    """
    use_transformer = _is_transformer(model_name)

    cam_obj = None
    if not use_transformer:
        target_layers = get_target_layer(model, model_name)
        reshape_transform = get_reshape_transform(model_name)
        if target_layers is None:
            print(f"  Skipping {model_name}: no target layer defined")
            return
        cam_obj = GradCAMPlusPlus(
            model=model, target_layers=target_layers,
            reshape_transform=reshape_transform
        )

    method_label = "Attention Rollout" if "ViT" in model_name else \
                   "Gradient Feature Map" if "Swin" in model_name else "GradCAM++"

    n_classes = len(CLASS_NAMES)
    n_samples = min(N_SAMPLES, min(len(v) for v in sample_images.values()))

    fig, axes = plt.subplots(n_classes, n_samples, figsize=(n_samples * 2.5, n_classes * 2.5))
    fig.suptitle(f"{method_label} — {model_name}", fontsize=14, fontweight='bold', y=1.02)

    for i, cls_name in enumerate(CLASS_NAMES):
        for j in range(n_samples):
            img_path = sample_images[cls_name][j]
            img_np, tensor = load_image(img_path)
            tensor = tensor.to(DEVICE)

            if use_transformer:
                grayscale_cam = compute_transformer_cam(model, model_name, tensor, i)
            else:
                targets = [ClassifierOutputTarget(i)]
                grayscale_cam = cam_obj(input_tensor=tensor, targets=targets)[0]

            visualization = show_cam_on_image(img_np.astype(np.float32), grayscale_cam, use_rgb=True)

            ax = axes[i][j] if n_samples > 1 else axes[i]
            ax.imshow(visualization)
            ax.axis('off')
            if j == 0:
                ax.set_ylabel(cls_name, fontsize=12, fontweight='bold', rotation=0,
                             labelpad=50, va='center')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  Saved: {save_path}")


def generate_per_class_average_cam(model, model_name, sample_images, save_dir):
    """Generate average CAM heatmap per class (for quantitative comparison).

    Automatically selects the right method per architecture.
    """
    use_transformer = _is_transformer(model_name)

    cam_obj = None
    if not use_transformer:
        target_layers = get_target_layer(model, model_name)
        reshape_transform = get_reshape_transform(model_name)
        if target_layers is None:
            return {}
        cam_obj = GradCAMPlusPlus(
            model=model, target_layers=target_layers,
            reshape_transform=reshape_transform
        )

    avg_cams = {}
    for i, cls_name in enumerate(CLASS_NAMES):
        cam_sum = np.zeros((IMG_SIZE, IMG_SIZE))
        count = 0
        for img_path in sample_images[cls_name]:
            img_np, tensor = load_image(img_path)
            tensor = tensor.to(DEVICE)

            if use_transformer:
                grayscale_cam = compute_transformer_cam(model, model_name, tensor, i)
            else:
                targets = [ClassifierOutputTarget(i)]
                grayscale_cam = cam_obj(input_tensor=tensor, targets=targets)[0]

            cam_sum += grayscale_cam
            count += 1

        avg_cam = cam_sum / count
        avg_cams[cls_name] = avg_cam

        # Save individual average CAM
        fig, ax = plt.subplots(1, 1, figsize=(4, 4))
        ax.imshow(avg_cam, cmap='jet')
        ax.set_title(f"{model_name} — {cls_name} (avg)", fontsize=11)
        ax.axis('off')
        fig.savefig(os.path.join(save_dir, f"{model_name.replace('/', '_')}_{cls_name}_avg_cam.png"),
                    dpi=150, bbox_inches='tight', facecolor='white')
        plt.close()

    return avg_cams


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Collect sample images per class (use validation set from fold 1)
    full_dataset = datasets.ImageFolder(DATA_DIR)
    labels = np.array([s[1] for s in full_dataset.samples])
    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    _, val_idx = next(iter(skf.split(np.zeros(len(labels)), labels)))

    sample_images = {cls: [] for cls in CLASS_NAMES}
    for idx in val_idx:
        path, label = full_dataset.samples[idx]
        cls_name = CLASS_NAMES[label]
        sample_images[cls_name].append(path)

    # Limit samples
    for cls in CLASS_NAMES:
        sample_images[cls] = sample_images[cls][:N_SAMPLES]

    print(f"Sample images per class: {', '.join(f'{k}:{len(v)}' for k, v in sample_images.items())}")

    for model_name, config in MODEL_CONFIGS.items():
        print(f"\n{'='*50}")
        print(f"GradCAM: {model_name}")

        safe_name = model_name.replace("/", "_")
        model_dir = os.path.join(TRAIN_DIR, safe_name)
        weight_path = os.path.join(model_dir, f"{safe_name}_fold1_best.pt")

        if not os.path.exists(weight_path):
            print(f"  Weight not found: {weight_path}, skipping")
            continue

        model = build_model(config)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()

        # Generate GradCAM grid
        grid_path = os.path.join(OUT_DIR, f"{model_name.replace('/', '_')}_gradcam_grid.png")
        generate_gradcam_grid(model, model_name, sample_images, grid_path)

        # Generate average CAMs per class
        avg_dir = os.path.join(OUT_DIR, "avg_cams")
        os.makedirs(avg_dir, exist_ok=True)
        generate_per_class_average_cam(model, model_name, sample_images, avg_dir)

        del model
        torch.cuda.empty_cache()

    # Generate comparison figure: all models × all classes average CAM
    print("\nGenerating model comparison figure...")
    fig, axes = plt.subplots(len(MODEL_CONFIGS), len(CLASS_NAMES),
                              figsize=(len(CLASS_NAMES) * 3, len(MODEL_CONFIGS) * 3))

    avg_dir = os.path.join(OUT_DIR, "avg_cams")
    for i, model_name in enumerate(MODEL_CONFIGS.keys()):
        for j, cls_name in enumerate(CLASS_NAMES):
            cam_path = os.path.join(avg_dir, f"{model_name.replace('/', '_')}_{cls_name}_avg_cam.png")
            ax = axes[i][j]
            if os.path.exists(cam_path):
                img = Image.open(cam_path)
                ax.imshow(img)
            ax.axis('off')
            if i == 0:
                ax.set_title(cls_name, fontsize=12, fontweight='bold')
            if j == 0:
                ax.set_ylabel(model_name, fontsize=10, rotation=0, labelpad=80, va='center')

    fig.suptitle("GradCAM++ Comparison: Average Activation per Class", fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "all_models_gradcam_comparison.png"),
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"\nAll GradCAM results saved to {OUT_DIR}/")


if __name__ == "__main__":
    main()
