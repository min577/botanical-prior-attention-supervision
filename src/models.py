"""
Model factory using timm. 6 architectures: 3 CNN + 3 ViT.
All ImageNet pretrained, classifier head replaced for 4 classes.
"""

import timm
import torch
import torch.nn as nn
from config import NUM_CLASSES, MODEL_CONFIGS, IMG_SIZE


def create_model(model_name):
    """Create a timm model with 4-class head."""
    cfg = MODEL_CONFIGS[model_name]
    model = timm.create_model(
        cfg["timm_name"],
        pretrained=cfg["pretrained"],
        num_classes=NUM_CLASSES,
        img_size=IMG_SIZE if "vit" in cfg["timm_name"] or "deit" in cfg["timm_name"] else None,
    )
    return model


def freeze_backbone(model):
    """Freeze all layers except the classifier head."""
    for name, param in model.named_parameters():
        param.requires_grad = False

    # Unfreeze classifier head (timm uses different names)
    head_keywords = ["head", "classifier", "fc", "last_linear"]
    for name, param in model.named_parameters():
        if any(kw in name for kw in head_keywords):
            param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"  Frozen: {total - trainable:,} params, Trainable: {trainable:,} params")


def unfreeze_all(model):
    """Unfreeze all parameters."""
    for param in model.parameters():
        param.requires_grad = True


def get_parameter_groups(model, base_lr, backbone_lr_scale=0.01, mid_lr_scale=0.1):
    """
    Discriminative learning rates:
      - Early layers: base_lr * 0.01
      - Middle layers: base_lr * 0.1
      - Head: base_lr * 1.0
    """
    head_keywords = ["head", "classifier", "fc", "last_linear"]
    params = list(model.named_parameters())
    total_layers = len(params)
    third = total_layers // 3

    early_params = []
    mid_params = []
    head_params = []

    for i, (name, param) in enumerate(params):
        if not param.requires_grad:
            continue
        if any(kw in name for kw in head_keywords):
            head_params.append(param)
        elif i < third:
            early_params.append(param)
        elif i < 2 * third:
            mid_params.append(param)
        else:
            head_params.append(param)

    param_groups = [
        {"params": early_params, "lr": base_lr * backbone_lr_scale},
        {"params": mid_params, "lr": base_lr * mid_lr_scale},
        {"params": head_params, "lr": base_lr},
    ]
    return param_groups


def get_grad_cam_target_layer(model, model_name):
    """Get the target layer for Grad-CAM based on model architecture."""
    cfg = MODEL_CONFIGS[model_name]
    timm_name = cfg["timm_name"]

    if "densenet" in timm_name:
        return [model.features[-1]]
    elif "efficientnet" in timm_name:
        return [model.conv_head]
    elif "convnext" in timm_name:
        return [model.stages[-1]]
    elif "swin" in timm_name:
        return [model.layers[-1].blocks[-1].norm1]
    elif "deit" in timm_name or "vit" in timm_name:
        return [model.blocks[-1].norm1]
    else:
        raise ValueError(f"Unknown model: {model_name}")


if __name__ == "__main__":
    for name in MODEL_CONFIGS:
        print(f"\n{'='*50}")
        print(f"Model: {name} ({MODEL_CONFIGS[name]['family']})")
        m = create_model(name)
        total = sum(p.numel() for p in m.parameters())
        print(f"  Total params: {total:,}")
        freeze_backbone(m)
        del m
        torch.cuda.empty_cache()
