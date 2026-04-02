"""
Fig 4 (new): 3-step cambium detection procedure on a single representative species
Step 1: Center detection via contour + radial sampling visualization
Step 2: Radial intensity profile extraction
Step 3: Smoothed gradient → cambium peak detection
"""
import json
import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['mathtext.fontset'] = 'stix'
from pathlib import Path
from scipy.ndimage import gaussian_filter1d

OUT_BASE = Path("/data/Minwoo/한약재/outputs")
ORIG_DIR = OUT_BASE / "preprocessed_nobg"
OUT_PATH = OUT_BASE / "paper_figures" / "fig_cambium_detection_steps.png"

SMOOTH_SIGMA = 3

# Load center info and structure data
with open(OUT_BASE / "polar_center_info_nobg.json") as f:
    center_info = json.load(f)

with open(OUT_BASE / "botanical_structure_positions.json") as f:
    struct_data = json.load(f)

# Pick the most circular sample from RHRI (rhizome — typically round)
cls_name = "대황(뿌리줄기)_RHRI"
info = struct_data[cls_name]
cambium_stored = info["cambium_position"]
pith_stored = info["pith_boundary"]
bark_stored = info["bark_start"]

CLS_DIR = ORIG_DIR / cls_name
sample_paths = sorted(CLS_DIR.glob("*.jpg"))

# Find the most circular sample
best_file = None
best_circ = 0
best_center = None
best_max_r = None

for sp in sample_paths:
    key = f"{cls_name}/{sp.stem}"
    if key not in center_info:
        continue
    img = cv2.imread(str(sp))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        continue
    cnt = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(cnt)
    peri = cv2.arcLength(cnt, True)
    circ = 4 * np.pi * area / (peri ** 2 + 1e-6)
    if circ > best_circ:
        best_circ = circ
        best_file = sp
        ci = center_info[key]
        best_center = tuple(ci["center"])
        best_max_r = ci["max_radius"]

sample_img = cv2.imread(str(best_file))
img_rgb = cv2.cvtColor(sample_img, cv2.COLOR_BGR2RGB)
gray = cv2.cvtColor(sample_img, cv2.COLOR_BGR2GRAY)
h, w = gray.shape
cx, cy = best_center
max_r = best_max_r
print(f"Selected: {best_file.name}, circularity={best_circ:.3f}")


def get_radial_profile(img, center, max_radius, n_bins=100):
    gray_img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray_img.shape
    Y, X = np.mgrid[0:h, 0:w]
    dist = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2) / (max_radius + 1e-8)
    profile = []
    positions = np.linspace(0, 1, n_bins)
    for i in range(len(positions) - 1):
        mask = (dist >= positions[i]) & (dist < positions[i + 1])
        if mask.sum() > 0:
            profile.append(gray_img[mask].mean())
        else:
            profile.append(0)
    return positions[:-1] + (positions[1] - positions[0]) / 2, np.array(profile)


positions, profile = get_radial_profile(sample_img, best_center, max_r)
gradient = np.abs(np.gradient(profile))
gradient_smooth = gaussian_filter1d(gradient, sigma=SMOOTH_SIGMA)

# Find cambium peak
start_idx = int(len(positions) * 0.3)
end_idx = int(len(positions) * 0.85)
region = gradient_smooth[start_idx:end_idx]
cambium_idx = start_idx + np.argmax(region)
cambium_detected = positions[cambium_idx]

# --- Figure: 1 row, 3 columns ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

# ===== Step 1: Center detection + radial sampling =====
ax1 = axes[0]
ax1.imshow(img_rgb)

# Draw center point
ax1.plot(cx, cy, 'r+', markersize=18, markeredgewidth=3, zorder=10)

# Draw radial spokes (every 30°) to show 360° sampling
n_spokes = 12
for i in range(n_spokes):
    angle = np.radians(i * 360 / n_spokes)
    end_x = cx + max_r * np.cos(angle)
    end_y = cy + max_r * np.sin(angle)
    ax1.plot([cx, end_x], [cy, end_y], 'w-', linewidth=0.8, alpha=0.5)

# Draw concentric reference circles
for frac, color, label in [(pith_stored, '#2ECC71', 'Pith'),
                             (cambium_stored, '#E74C3C', 'Cambium'),
                             (bark_stored, '#F39C12', 'Bark')]:
    r = int(max_r * frac)
    circle = plt.Circle((cx, cy), r, fill=False, color=color,
                         linewidth=2, linestyle='--')
    ax1.add_patch(circle)

# One highlighted radius line with arrow
angle_main = np.radians(330)  # upper-right direction
end_x = cx + max_r * np.cos(angle_main)
end_y = cy + max_r * np.sin(angle_main)
ax1.annotate('', xy=(end_x, end_y), xytext=(cx, cy),
             arrowprops=dict(arrowstyle='->', color='yellow', lw=2.5))

# Labels
ax1.text(cx + 8, cy + 15, 'Center', fontsize=9, fontweight='bold', color='red',
         bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.6, edgecolor='none'))

# Radius label
mid_x = cx + max_r * 0.5 * np.cos(angle_main)
mid_y = cy + max_r * 0.5 * np.sin(angle_main)
ax1.text(mid_x + 8, mid_y - 8, 'r', fontsize=11, fontweight='bold', color='yellow',
         fontstyle='italic',
         bbox=dict(boxstyle='round,pad=0.15', facecolor='black', alpha=0.5, edgecolor='none'))

ax1.set_title('Step 1: Center detection\n& radial sampling (360°)',
              fontsize=12, fontweight='bold', pad=10)
ax1.set_xticks([])
ax1.set_yticks([])

# Legend for circles
from matplotlib.lines import Line2D
legend_elements = [
    Line2D([0], [0], color='#2ECC71', linewidth=2, linestyle='--', label='Pith'),
    Line2D([0], [0], color='#E74C3C', linewidth=2, linestyle='--', label='Cambium'),
    Line2D([0], [0], color='#F39C12', linewidth=2, linestyle='--', label='Bark'),
]
ax1.legend(handles=legend_elements, fontsize=8, loc='lower left',
           facecolor='black', edgecolor='gray', labelcolor='white')

# ===== Step 2: Radial intensity profile =====
ax2 = axes[1]
ax2.plot(positions, profile, 'k-', linewidth=2)

# Shade regions
ax2.axvspan(0, pith_stored, alpha=0.15, color='#2ECC71', label='Pith region')
ax2.axvspan(cambium_stored - 0.05, cambium_stored + 0.05, alpha=0.25,
            color='#E74C3C', label='Cambium region')
ax2.axvspan(bark_stored, 1.0, alpha=0.15, color='#F39C12', label='Bark region')

ax2.set_xlabel('Radial Position (0 = center, 1 = edge)', fontsize=10)
ax2.set_ylabel('Mean Intensity', fontsize=10)
ax2.set_title('Step 2: Radial intensity profile\n(360° averaged)',
              fontsize=12, fontweight='bold', pad=10)
ax2.legend(fontsize=8, loc='upper right')
ax2.set_xlim(0, 1)

# ===== Step 3: Gradient → cambium detection =====
ax3 = axes[2]
# Raw gradient faintly
ax3.plot(positions, gradient, color='#CCCCCC', linewidth=0.8, alpha=0.6, label='Raw gradient')
# Smoothed gradient
ax3.plot(positions, gradient_smooth, 'r-', linewidth=2, label='Smoothed gradient')

# Mark cambium peak
ax3.plot(cambium_detected, gradient_smooth[cambium_idx], 'rv',
         markersize=15, zorder=5, label=f'Cambium peak ({cambium_detected:.0%})')

# Highlight search range
ax3.axvspan(positions[start_idx], positions[end_idx - 1], alpha=0.08,
            color='blue', label='Search range (30–85%)')

# Vertical line at peak
ax3.axvline(cambium_detected, color='red', linestyle='--', linewidth=1.5, alpha=0.7)

ax3.set_xlabel('Radial Position', fontsize=10)
ax3.set_ylabel('|Gradient| (intensity change)', fontsize=10)
ax3.set_title('Step 3: Gradient peak detection\n(cambium = max peak in search range)',
              fontsize=12, fontweight='bold', pad=10)
ax3.legend(fontsize=8, loc='upper right')
ax3.set_xlim(0, 1)

plt.tight_layout()
fig.savefig(OUT_PATH, dpi=300, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {OUT_PATH}")
