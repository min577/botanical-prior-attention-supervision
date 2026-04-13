#!/usr/bin/env python3
"""GradCAM-Concept IoU Analysis.

For each model and class, compute IoU between the model's attention region
(GradCAM/AttentionRollout/GradientFeatureMap) and the concept mask from
detect_concept_region().

This quantifies how well each model's attention aligns with the diagnostic
features defined in the sensory evaluation manual.
"""

import os
import sys
import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from timm import create_model
from PIL import Image
import cv2
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from pytorch_grad_cam import GradCAMPlusPlus
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

# Import from sibling modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from concept_ablation import detect_concept_region, CONCEPTS
from gradcam_analysis import (
    vit_attention_rollout_cam,
    swin_gradient_feature_cam,
    get_target_layer,
    get_reshape_transform,
)

# ── Config ──
DATA_DIR = "/data/Minwoo/한약재/03_preprocessed"
TRAIN_DIR = "/data/Minwoo/한약재/outputs/training"
OUT_DIR = "/data/Minwoo/한약재/outputs/ablation"
IMG_SIZE = 224
NUM_CLASSES = 4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["RHEI", "RHRA", "RHRI", "YAJE"]
K_FOLDS = 5
THRESHOLDS = [0.3, 0.5, 0.7]

# Skip RHRI (only 9 samples, unreliable)
EVAL_CLASSES = ["RHEI", "RHRA", "YAJE"]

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


def load_image(img_path):
    """Load and preprocess an image, return (img_np_uint8, img_np_float, tensor)."""
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize((IMG_SIZE, IMG_SIZE))
    img_np = np.array(img_resized)  # uint8 for concept detection
    tensor = transform(img).unsqueeze(0)
    return img_np, tensor


def compute_gradcam(model, model_name, input_tensor, target_class):
    """Compute GradCAM heatmap for any model type. Returns float array [0,1] of shape (224,224)."""
    if "ViT" in model_name:
        return vit_attention_rollout_cam(model, input_tensor, target_class)
    elif "Swin" in model_name:
        return swin_gradient_feature_cam(model, input_tensor, target_class)
    else:
        # CNN: use GradCAM++
        target_layers = get_target_layer(model, model_name)
        reshape_transform = get_reshape_transform(model_name)
        cam = GradCAMPlusPlus(
            model=model, target_layers=target_layers,
            reshape_transform=reshape_transform
        )
        targets = [ClassifierOutputTarget(target_class)]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]
        # Clean up cam object
        del cam
        return grayscale_cam


def compute_iou(mask_a, mask_b):
    """Compute IoU between two boolean masks."""
    intersection = np.logical_and(mask_a, mask_b).sum()
    union = np.logical_or(mask_a, mask_b).sum()
    if union == 0:
        return 0.0
    return float(intersection / union)


def compute_concept_coverage(gradcam_mask, concept_mask):
    """What fraction of the concept region does the model attend to."""
    concept_area = concept_mask.sum()
    if concept_area == 0:
        return 0.0
    intersection = np.logical_and(gradcam_mask, concept_mask).sum()
    return float(intersection / concept_area)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Get validation set from fold 1
    full_dataset = datasets.ImageFolder(DATA_DIR)
    all_labels = np.array([s[1] for s in full_dataset.samples])
    all_paths = [s[0] for s in full_dataset.samples]

    skf = StratifiedKFold(n_splits=K_FOLDS, shuffle=True, random_state=42)
    _, val_idx = next(iter(skf.split(np.zeros(len(all_labels)), all_labels)))

    val_paths = [all_paths[i] for i in val_idx]
    val_labels = all_labels[val_idx]

    print(f"Validation set: {len(val_idx)} images")
    for i, cls in enumerate(CLASS_NAMES):
        count = (val_labels == i).sum()
        print(f"  {cls}: {count}")

    # Organize val images by class
    class_images = {cls: [] for cls in CLASS_NAMES}
    for path, label in zip(val_paths, val_labels):
        cls_name = CLASS_NAMES[label]
        class_images[cls_name].append(path)

    # Results structure
    all_results = {}

    for model_name, config in MODEL_CONFIGS.items():
        print(f"\n{'='*60}")
        print(f"GradCAM-Concept IoU: {model_name}")
        print(f"{'='*60}")

        safe_name = model_name.replace("/", "_")
        weight_path = os.path.join(TRAIN_DIR, safe_name, f"{safe_name}_fold1_best.pt")

        if not os.path.exists(weight_path):
            print(f"  Weight not found: {weight_path}, skipping")
            continue

        model = build_model(config)
        model.load_state_dict(torch.load(weight_path, map_location=DEVICE, weights_only=True))
        model.to(DEVICE)
        model.eval()

        model_results = {}

        for cls_name in EVAL_CLASSES:
            concept_info = CONCEPTS[cls_name]
            cls_idx = CLASS_NAMES.index(cls_name)
            images = class_images[cls_name]

            if not images:
                print(f"  {cls_name}: no images, skipping")
                continue

            print(f"\n  {cls_name} ({concept_info['name']}): {len(images)} images")

            # Per-threshold results
            threshold_results = {str(t): {"ious": [], "coverages": []} for t in THRESHOLDS}

            for img_path in images:
                img_np, tensor = load_image(img_path)
                tensor = tensor.to(DEVICE)

                # Compute concept mask
                concept_mask = detect_concept_region(img_np, cls_name, concept_info)

                # Compute GradCAM heatmap
                heatmap = compute_gradcam(model, model_name, tensor, cls_idx)

                # For each threshold, compute IoU and coverage
                for t in THRESHOLDS:
                    gradcam_mask = heatmap >= t
                    iou = compute_iou(gradcam_mask, concept_mask)
                    coverage = compute_concept_coverage(gradcam_mask, concept_mask)
                    threshold_results[str(t)]["ious"].append(iou)
                    threshold_results[str(t)]["coverages"].append(coverage)

            # Aggregate
            cls_result = {}
            for t_str, data in threshold_results.items():
                ious = data["ious"]
                coverages = data["coverages"]
                cls_result[t_str] = {
                    "mean_iou": float(np.mean(ious)),
                    "std_iou": float(np.std(ious)),
                    "mean_coverage": float(np.mean(coverages)),
                    "std_coverage": float(np.std(coverages)),
                    "n_images": len(ious),
                }
                print(f"    thresh={t_str}: IoU={np.mean(ious):.4f}+-{np.std(ious):.4f}, "
                      f"Coverage={np.mean(coverages):.4f}+-{np.std(coverages):.4f}")

            model_results[cls_name] = {
                "concept": concept_info["name"],
                "thresholds": cls_result,
            }

        all_results[model_name] = model_results

        del model
        torch.cuda.empty_cache()

    # Save JSON
    json_path = os.path.join(OUT_DIR, "gradcam_concept_iou.json")
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {json_path}")

    # ── Print Summary Table ──
    print(f"\n\n{'='*100}")
    print("GRADCAM-CONCEPT IoU SUMMARY (threshold=0.5)")
    print(f"{'='*100}")
    header = f"{'Model':<18}"
    for cls_name in EVAL_CLASSES:
        header += f" {'IoU_'+cls_name:>10} {'Cov_'+cls_name:>10}"
    print(header)
    print("-" * 100)

    for model_name in MODEL_CONFIGS.keys():
        if model_name not in all_results:
            continue
        row = f"{model_name:<18}"
        for cls_name in EVAL_CLASSES:
            if cls_name in all_results[model_name]:
                data = all_results[model_name][cls_name]["thresholds"]["0.5"]
                row += f" {data['mean_iou']:>10.4f} {data['mean_coverage']:>10.4f}"
            else:
                row += f" {'N/A':>10} {'N/A':>10}"
        print(row)

    # ── Generate Heatmap Figure ──
    generate_heatmap(all_results)

    print(f"\nAll GradCAM-Concept IoU results saved to {OUT_DIR}/")


def generate_heatmap(all_results):
    """Generate heatmap: models x concepts showing IoU and coverage at threshold=0.5."""
    model_names = [m for m in MODEL_CONFIGS.keys() if m in all_results]
    n_models = len(model_names)
    n_concepts = len(EVAL_CLASSES)

    # Build IoU matrix and Coverage matrix
    iou_matrix = np.zeros((n_models, n_concepts))
    cov_matrix = np.zeros((n_models, n_concepts))

    for i, model_name in enumerate(model_names):
        for j, cls_name in enumerate(EVAL_CLASSES):
            if cls_name in all_results[model_name]:
                data = all_results[model_name][cls_name]["thresholds"]["0.5"]
                iou_matrix[i, j] = data["mean_iou"]
                cov_matrix[i, j] = data["mean_coverage"]

    concept_labels = [f"{cls}\n{CONCEPTS[cls]['name']}" for cls in EVAL_CLASSES]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 7))

    # IoU heatmap
    im1 = ax1.imshow(iou_matrix, cmap='YlOrRd', aspect='auto', vmin=0, vmax=max(0.5, iou_matrix.max()))
    ax1.set_xticks(range(n_concepts))
    ax1.set_xticklabels(concept_labels, fontsize=9)
    ax1.set_yticks(range(n_models))
    ax1.set_yticklabels(model_names, fontsize=10)
    ax1.set_title("IoU (GradCAM vs Concept Region)\nthreshold=0.5", fontsize=12, fontweight='bold')
    # Annotate cells
    for i in range(n_models):
        for j in range(n_concepts):
            val = iou_matrix[i, j]
            color = "white" if val > (iou_matrix.max() * 0.6) else "black"
            ax1.text(j, i, f"{val:.3f}", ha='center', va='center', fontsize=9, color=color)
    plt.colorbar(im1, ax=ax1, shrink=0.8)

    # Coverage heatmap
    im2 = ax2.imshow(cov_matrix, cmap='YlGnBu', aspect='auto', vmin=0, vmax=max(0.5, cov_matrix.max()))
    ax2.set_xticks(range(n_concepts))
    ax2.set_xticklabels(concept_labels, fontsize=9)
    ax2.set_yticks(range(n_models))
    ax2.set_yticklabels(model_names, fontsize=10)
    ax2.set_title("Concept Coverage\n(% of concept attended to)", fontsize=12, fontweight='bold')
    for i in range(n_models):
        for j in range(n_concepts):
            val = cov_matrix[i, j]
            color = "white" if val > (cov_matrix.max() * 0.6) else "black"
            ax2.text(j, i, f"{val:.3f}", ha='center', va='center', fontsize=9, color=color)
    plt.colorbar(im2, ax=ax2, shrink=0.8)

    fig.suptitle("GradCAM Attention vs Expert-Defined Concept Regions", fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    save_path = os.path.join(OUT_DIR, "gradcam_concept_iou_heatmap.png")
    fig.savefig(save_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"Heatmap saved to {save_path}")


if __name__ == "__main__":
    main()
