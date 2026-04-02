# Botanical Prior-Guided Attention Supervision

Official code for **"Botanical Prior-Guided Attention Supervision for Explainable Herbal Medicine Cross-Section Classification"**

## Overview

This repository provides the implementation of an architecture-aware attention supervision framework that aligns deep learning model attention with pharmacopoeia-based botanical diagnostic criteria for herbal medicine cross-section classification.

### Key Contributions

- **Pharmacopoeia-based expert zone definition** via automatic cambium detection
- **Quantitative misalignment measurement** (IoU) between model activation and expert zones
- **Architecture-aware attention supervision** for both CNN and Transformer models
- **Statistical validation** (Wilcoxon signed-rank test, Cohen's d, Bootstrap CI)

## Project Structure

```
botanical-prior-attention-supervision/
├── src/
│   ├── config.py                          # Model configs & hyperparameters
│   ├── dataset.py                         # Data loading & stratified splitting
│   ├── models.py                          # Model factory (timm-based)
│   ├── losses.py                          # Focal loss for class imbalance
│   ├── train.py                           # 2-phase training (freeze → fine-tune)
│   ├── evaluate.py                        # Metrics & confusion matrix
│   ├── preprocess_background_removal.py   # SAM 2.1 background removal
│   ├── attention_supervision_pipeline.py  # Attention supervision training
│   ├── zone_guided_pipeline.py            # Expert zone-guided training
│   ├── gradcam_analysis.py                # GradCAM / Attention Rollout
│   ├── compute_iou.py                     # IoU between activation & expert zones
│   ├── compute_statistics.py              # Wilcoxon test & Cohen's d
│   ├── train_nobg_pipeline.py             # Full pipeline on BG-removed data
│   └── ablation_study.py                  # Lambda & loss function ablation
├── figures/
│   ├── fig_cambium_detection.py           # Fig. 4: Cambium detection steps
│   ├── fig_structure_detection.py         # Fig. 5: Structure detection (all species)
│   ├── fig_confusion_matrix_comparison.py # Fig. 7: BG vs NoBG confusion matrices
│   ├── fig_expert_vs_gradcam.py           # Fig. 8: Expert zone vs GradCAM overlap
│   ├── fig_iou_heatmap.py                 # Fig. 9: IoU heatmap
│   └── fig_supervision_architecture.py    # Fig. 6: Supervision architecture diagram
├── requirements.txt
└── README.md
```

## Models

| Type | Model | Source |
|------|-------|--------|
| CNN | DenseNet-121 | Huang et al., 2017 |
| CNN | EfficientNetV2-M | Tan & Le, 2021 |
| CNN | ConvNeXt-B | Liu et al., 2022 |
| Transformer | DeiT-III-B | Touvron et al., 2022 |
| Transformer | ViT-B/16 | Dosovitskiy et al., 2021 |

## Requirements

```bash
pip install -r requirements.txt
```

- Python 3.10+
- PyTorch 2.0+
- CUDA 11.8+

## Usage

### 1. Preprocessing

```bash
python src/preprocess_background_removal.py
```

### 2. Baseline Training

```bash
python src/train.py
```

### 3. Attention Supervision

```bash
python src/attention_supervision_pipeline.py
```

### 4. Evaluation

```bash
python src/compute_iou.py
python src/compute_statistics.py
```

## Citation

If you find this code useful, please cite:

```bibtex
@article{kim2026botanical,
  title={Botanical Prior-Guided Attention Supervision for Explainable Herbal Medicine Cross-Section Classification},
  author={Kim, Minwoo and Jeon, Yu-Jin and Jung, Dae-Hyun},
  journal={Computers and Electronics in Agriculture},
  year={2026}
}
```

## License

This project is licensed under the MIT License.
