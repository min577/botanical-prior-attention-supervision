"""
Focal Loss for class imbalance handling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from config import NUM_CLASSES


class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            if isinstance(alpha, (list, np.ndarray)):
                self.alpha = torch.FloatTensor(alpha)
            else:
                self.alpha = alpha
        else:
            self.alpha = None

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction="none")
        pt = torch.exp(-ce_loss)
        focal_weight = (1 - pt) ** self.gamma

        if self.alpha is not None:
            if isinstance(self.alpha, torch.Tensor):
                self.alpha = self.alpha.to(inputs.device)
                at = self.alpha[targets]
            else:
                at = self.alpha
            focal_weight = at * focal_weight

        loss = focal_weight * ce_loss

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def get_focal_loss(class_counts, gamma=2.0):
    """Create Focal Loss with inverse-frequency alpha weights."""
    total = sum(class_counts)
    alpha = [total / (NUM_CLASSES * c) for c in class_counts]
    # Normalize so they sum to NUM_CLASSES
    alpha_sum = sum(alpha)
    alpha = [a * NUM_CLASSES / alpha_sum for a in alpha]
    print(f"Focal Loss alpha weights: {[f'{a:.3f}' for a in alpha]}")
    return FocalLoss(alpha=alpha, gamma=gamma)
