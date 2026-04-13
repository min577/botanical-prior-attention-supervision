# Botanical Prior-Guided Architecture-Aware Attention Supervision

Official implementation for **"Botanical Prior-Guided Architecture-Aware Attention Supervision for Explainable Herbal Medicine Cross-Section Classification"** (submitted to *Computers and Electronics in Agriculture*).

## Overview

Deep learning models achieve high classification accuracy on herbal medicine cross-section images, but frequently rely on features unrelated to the anatomical criteria defined in pharmacopoeia guidelines. This repository implements a framework that:

1. **Converts pharmacopoeia text** into spatial diagnostic masks via automatic cambium detection
2. **Quantifies misalignment** (IoU) between model activation maps and expert zones
3. **Corrects misalignment** through architecture-aware attention supervision

## Project Structure

```
botanical-prior-attention-supervision/
├── src/
│   ├── config.py                       # Model configs & hyperparameters
│   ├── dataset.py                      # Data loading & stratified splitting
│   ├── models.py                       # Model factory (timm-based)
│   ├── losses.py                       # Focal loss for class imbalance
│   ├── train.py                        # 2-phase training (freeze → fine-tune)
│   ├── evaluate.py                     # Metrics & confusion matrix
│   ├── preprocess_sam2.py              # SAM 2.1 background removal
│   ├── attention_guided_pipeline.py    # Architecture-aware attention supervision
│   ├── gradcam_ablation_pipeline.py    # GradCAM & Attention Rollout extraction
│   ├── gradcam_concept_iou.py          # IoU between activation maps & expert zones
│   ├── recompute_iou_sigma.py          # σ-based IoU recomputation
│   └── ablation_study.py              # λ & loss function ablation
├── figures/
│   ├── fig_cambium_detection_steps.py  # Cambium detection visualization
│   ├── fig_botanical_structure_detection.py  # Structure detection (all species)
│   ├── fig_bg_vs_nobg_cm.py           # Background removal confusion matrices
│   ├── fig_expert_vs_gradcam_overlap.py     # Expert zone vs activation overlap
│   ├── fig_iou_heatmap_paper.py       # IoU heatmap across models & species
│   └── fig_attention_supervision_arch.py    # Supervision architecture diagram
├── requirements.txt
└── README.md
```

> **Note:** Final figures in the manuscript were refined using Figma for layout and typography adjustments. The Python scripts in `figures/` generate the raw visualizations.

## Models

| Type | Model | Reference |
|------|-------|-----------|
| CNN | DenseNet-121 | Huang et al., 2017 |
| CNN | EfficientNetV2-M | Tan & Le, 2021 |
| CNN | ConvNeXt-B | Liu et al., 2022 |
| Transformer | DeiT-III-B | Touvron et al., 2022 |
| Transformer | ViT-B/16 | Dosovitskiy et al., 2021 |

## Key Results

| Model | Baseline IoU | Guided IoU | Change | p-value |
|-------|-------------|-----------|--------|---------|
| ConvNeXt-B | 0.260 | 0.503 | +93.5% | < 0.001 |
| DenseNet-121 | 0.245 | 0.370 | +51.4% | < 0.001 |
| ViT-B | 0.076 | 0.196 | +157.9% | < 0.001 |
| DeiT-III-B | 0.321 | 0.384 | +19.6% | < 0.001 |

## Requirements

```bash
pip install -r requirements.txt
```

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+

## Usage

### 1. Preprocessing (SAM 2.1 background removal)

```bash
python src/preprocess_sam2.py
```

### 2. Baseline Training (5-fold CV)

```bash
python src/train.py
```

### 3. Attention Supervision

```bash
python src/attention_guided_pipeline.py
```

### 4. IoU Evaluation

```bash
python src/gradcam_concept_iou.py
python src/recompute_iou_sigma.py
```

### 5. Ablation Study

```bash
python src/ablation_study.py
```

## Dataset

Cross-section images of four herbal medicine species (Polygonaceae) were obtained from the National Institute for Korean Medicine Development. Due to the proprietary nature of the authenticated specimens, the raw image dataset is not publicly available. Please contact the corresponding author for data access requests.

## Citation

```bibtex
@article{kim2026botanical,
  title={Botanical Prior-Guided Architecture-Aware Attention Supervision for Explainable Herbal Medicine Cross-Section Classification},
  author={Kim, Min-woo and Jeon, Yu-Jin and Park, Yea-Jin and Choi, Chi-Won and Chin, Su-min and Jang, Min-hyeok and Jung, Dae-Hyun},
  journal={Computers and Electronics in Agriculture},
  year={2026}
}
```

## License

This project is licensed under the MIT License.
