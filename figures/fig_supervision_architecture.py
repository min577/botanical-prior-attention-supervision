"""
Attention Supervision Loss Architecture diagram — paper style.
Architecture-aware attention extraction:
  CNN: feature map channel mean
  ViT/DeiT: CLS→patch self-attention weights
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['mathtext.fontset'] = 'stix'

fig, ax = plt.subplots(figsize=(12, 4.5))
ax.set_xlim(-0.3, 12.5)
ax.set_ylim(-0.8, 4.5)
ax.axis('off')

# Colors
C_INPUT = '#F0F0F0'
C_CNN = '#D8E8F0'
C_VIT = '#E8D8F0'
C_LOSS = '#F5F5F5'
C_EXPERT = '#F5F0E0'
C_LTOTAL = '#E0F0E0'
C_ATTN = '#FFF8E0'
EDGE = '#444444'
bstyle = "round,pad=0.1"

def box(ax, x, y, w, h, label, sublabel, color, fontsize=11, sub_fs=8):
    rect = FancyBboxPatch((x, y), w, h, boxstyle=bstyle,
                           facecolor=color, edgecolor=EDGE, linewidth=1.0)
    ax.add_patch(rect)
    if sublabel:
        ax.text(x + w/2, y + h*0.62, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='#1a1a1a')
        ax.text(x + w/2, y + h*0.25, sublabel, ha='center', va='center',
                fontsize=sub_fs, color='#333333')
    else:
        ax.text(x + w/2, y + h*0.5, label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='#1a1a1a')

akw = dict(arrowstyle='->', color='#444444', linewidth=1.0)

# ═══════════ Row positions ═══════════
Y_TOP = 3.2      # CNN row
Y_MID = 1.7      # L_cls row (center)
Y_BOT = 0.2      # ViT row
Y_EXPERT = -0.4

# Column positions (left edges)
X_IN = 0.0
X_MODEL = 2.2
X_ATTN = 4.6     # Feature Map / Self-Attention
X_LCLS = 4.6     # L_cls (same column, middle row)
X_LATTN = 7.5    # L_attn
X_LTOTAL = 10.0  # L_total

# ── Boxes ──
box(ax, X_IN, Y_MID, 1.3, 0.9, 'Input', 'cross-section', C_INPUT)

box(ax, X_MODEL, Y_TOP, 1.6, 0.8, 'CNN', 'DenseNet / ConvNeXt\nEfficientNet', C_CNN, fontsize=10, sub_fs=7)
box(ax, X_MODEL, Y_BOT, 1.6, 0.8, 'ViT / DeiT', 'Transformer', C_VIT, fontsize=10, sub_fs=7)

box(ax, X_ATTN, Y_TOP, 1.9, 0.7, 'Feature Map', r'channel mean $\rightarrow$ spatial', C_ATTN, fontsize=9, sub_fs=7)
box(ax, X_ATTN, Y_BOT, 1.9, 0.7, 'Self-Attention', r'CLS$\rightarrow$patch weights', C_ATTN, fontsize=9, sub_fs=7)
box(ax, X_LCLS, Y_MID, 1.6, 0.7, r'$\mathcal{L}_{cls}$', 'Focal Loss', C_LOSS, fontsize=10)

box(ax, X_LATTN, Y_MID - 0.1, 1.7, 1.0, r'$\mathcal{L}_{attn}$', 'MSE(attn, mask)', C_LOSS)
box(ax, X_LATTN, Y_EXPERT, 1.7, 0.6, 'Expert Mask', r'KP/KHP + $\sigma$', C_EXPERT, fontsize=10)

box(ax, X_LTOTAL, Y_MID - 0.2, 2.2, 1.2, r'$\mathcal{L}_{total}$',
    r'$\mathcal{L}_{cls} + \lambda \cdot \mathcal{L}_{attn}$', C_LTOTAL)

# ═══════════ Arrows ═══════════

# Input → CNN (curve up-right)
ax.annotate('', xy=(X_MODEL, Y_TOP + 0.4), xytext=(X_IN + 1.3, Y_MID + 0.65),
            arrowprops=dict(arrowstyle='->', color='#444444', linewidth=1.0,
                           connectionstyle='arc3,rad=-0.25'))

# Input → ViT (curve down-right)
ax.annotate('', xy=(X_MODEL, Y_BOT + 0.4), xytext=(X_IN + 1.3, Y_MID + 0.25),
            arrowprops=dict(arrowstyle='->', color='#444444', linewidth=1.0,
                           connectionstyle='arc3,rad=0.25'))

# CNN → Feature Map (straight)
ax.annotate('', xy=(X_ATTN, Y_TOP + 0.4), xytext=(X_MODEL + 1.6, Y_TOP + 0.4),
            arrowprops=akw)

# ViT → Self-Attention (straight)
ax.annotate('', xy=(X_ATTN, Y_BOT + 0.4), xytext=(X_MODEL + 1.6, Y_BOT + 0.4),
            arrowprops=akw)

# CNN → L_cls (logits) — gentle curve, label offset to left
ax.annotate('', xy=(X_LCLS, Y_MID + 0.5), xytext=(X_MODEL + 1.6, Y_TOP + 0.15),
            arrowprops=dict(arrowstyle='->', color='#777777', linewidth=0.8,
                           connectionstyle='arc3,rad=0.25'))
ax.text(X_MODEL + 1.5, Y_MID + 0.95, 'logits', fontsize=7, color='#999999',
        style='italic', ha='right')

# ViT → L_cls (logits) — gentle curve, label offset to left
ax.annotate('', xy=(X_LCLS, Y_MID + 0.15), xytext=(X_MODEL + 1.6, Y_BOT + 0.65),
            arrowprops=dict(arrowstyle='->', color='#777777', linewidth=0.8,
                           connectionstyle='arc3,rad=-0.25'))
ax.text(X_MODEL + 1.5, Y_MID - 0.25, 'logits', fontsize=7, color='#999999',
        style='italic', ha='right')

# Feature Map → L_attn (top down-right)
ax.annotate('', xy=(X_LATTN, Y_MID + 0.65), xytext=(X_ATTN + 1.9, Y_TOP + 0.2),
            arrowprops=dict(arrowstyle='->', color='#444444', linewidth=1.0,
                           connectionstyle='arc3,rad=0.15'))
ax.text(X_ATTN + 1.9 + 0.15, Y_TOP + 0.05, 'attn map', fontsize=7,
        color='#999999', style='italic')

# Self-Attention → L_attn (bottom up-right)
ax.annotate('', xy=(X_LATTN, Y_MID + 0.1), xytext=(X_ATTN + 1.9, Y_BOT + 0.55),
            arrowprops=dict(arrowstyle='->', color='#444444', linewidth=1.0,
                           connectionstyle='arc3,rad=-0.15'))
ax.text(X_ATTN + 1.9 + 0.15, Y_BOT + 0.6, 'attn map', fontsize=7,
        color='#999999', style='italic')

# Expert Mask → L_attn (dashed, straight up)
ax.annotate('', xy=(X_LATTN + 0.85, Y_MID - 0.1), xytext=(X_LATTN + 0.85, Y_EXPERT + 0.6),
            arrowprops=dict(arrowstyle='->', color='#888888', linewidth=0.8,
                           linestyle='--'))

# L_cls → L_total (arc well above L_attn)
ax.annotate('', xy=(X_LTOTAL, Y_MID + 0.75), xytext=(X_LCLS + 1.6, Y_MID + 0.5),
            arrowprops=dict(arrowstyle='->', color='#444444', linewidth=1.0,
                           connectionstyle='arc3,rad=-0.35'))

# L_attn → L_total (straight right, lower half)
ax.annotate('', xy=(X_LTOTAL, Y_MID + 0.05), xytext=(X_LATTN + 1.7, Y_MID + 0.25),
            arrowprops=akw)
ax.text(X_LATTN + 1.85, Y_MID + 0.35, r'$\times\lambda$', fontsize=10,
        fontweight='bold', color='#444444')

plt.tight_layout()
fig.savefig('/data/Minwoo/한약재/outputs/paper_figures/slide_attention_supervision_architecture.png',
            dpi=250, bbox_inches='tight', facecolor='white')
plt.close()
print("Saved: slide_attention_supervision_architecture.png")
