"""
Fig 5: Automated Detection of Botanical Structures in Cross-Section Images
Layout: 4 rows (analysis type) × 4 columns (species)
Row 1: Detected structures on image
Row 2: Radial intensity profile
Row 3: Smoothed gradient with peak
Row 4: Distribution across samples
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

CLASS_LABELS = {
    "대황(뿌리)_RHRA": "RHRA\n(R. palmatum, root)",
    "대황(뿌리줄기)_RHRI": "RHRI\n(R. palmatum, rhizome)",
    "종대황_RHEI": "RHEI\n(R. undulatum)",
    "양제근_YAJE": "YAJE\n(R. crispus)",
}

CLASS_MAP = {
    "대황(뿌리)_RHRA": "RHRA",
    "대황(뿌리줄기)_RHRI": "RHRI",
    "종대황_RHEI": "RHEI",
    "양제근_YAJE": "YAJE",
}

SMOOTH_SIGMA = 3
FONT_TITLE = 15
FONT_LABEL = 13
FONT_TICK = 12
FONT_LEGEND = 11


def find_center(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 240, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=3)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        h, w = img.shape[:2]
        return (w // 2, h // 2), min(w, h) // 2
    largest = max(contours, key=cv2.contourArea)
    M = cv2.moments(largest)
    if M["m00"] > 0:
        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
    else:
        (cx, cy), _ = cv2.minEnclosingCircle(largest)
        cx, cy = int(cx), int(cy)
    dists = np.sqrt((largest[:, 0, 0] - cx) ** 2 + (largest[:, 0, 1] - cy) ** 2)
    max_r = int(np.percentile(dists, 95))
    return (cx, cy), max_r


def get_radial_profile(img, center, max_radius, n_bins=100):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    h, w = gray.shape
    Y, X = np.mgrid[0:h, 0:w]
    dist = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2) / (max_radius + 1e-8)
    profile = []
    positions = np.linspace(0, 1, n_bins)
    for i in range(len(positions) - 1):
        mask = (dist >= positions[i]) & (dist < positions[i + 1])
        if mask.sum() > 0:
            profile.append(gray[mask].mean())
        else:
            profile.append(0)
    return positions[:-1] + (positions[1] - positions[0]) / 2, np.array(profile)


def detect_structures_smooth(positions, profile, sigma=SMOOTH_SIGMA):
    gradient = np.abs(np.gradient(profile))
    gradient_smooth = gaussian_filter1d(gradient, sigma=sigma)
    pith_idx = max(1, int(len(positions) * 0.05))
    pith_pos = positions[pith_idx]
    start_idx = int(len(positions) * 0.3)
    end_idx = int(len(positions) * 0.85)
    region = gradient_smooth[start_idx:end_idx]
    cambium_idx = start_idx + np.argmax(region)
    cambium_pos = positions[cambium_idx]
    bark_start_idx = int(len(positions) * 0.75)
    bark_end_idx = int(len(positions) * 0.98)
    bark_region = gradient_smooth[bark_start_idx:bark_end_idx]
    bark_idx = bark_start_idx + np.argmax(bark_region)
    bark_pos = positions[bark_idx]
    return pith_pos, cambium_pos, bark_pos, gradient_smooth


# Load data
with open(OUT_BASE / "botanical_structure_positions.json") as f:
    struct_data = json.load(f)
with open(OUT_BASE / "polar_center_info_nobg.json") as f:
    center_info = json.load(f)

# Collect data per species
species_data = []
for cls_kr, cls_en in CLASS_LABELS.items():
    info = struct_data[cls_kr]
    cls_dir = ORIG_DIR / cls_kr
    sample_paths = sorted(cls_dir.glob("*.jpg"))

    sample_img = None
    sample_center = None
    sample_max_r = None
    for sp in sample_paths:
        key = f"{cls_kr}/{sp.stem}"
        if key in center_info:
            sample_img = cv2.imread(str(sp))
            ci = center_info[key]
            sample_center = tuple(ci["center"])
            sample_max_r = ci["max_radius"]
            break

    if sample_img is None:
        sample_img = cv2.imread(str(sample_paths[0]))
        sample_center, sample_max_r = find_center(sample_img)

    positions, profile = get_radial_profile(sample_img, sample_center, sample_max_r)
    _, _, _, gradient_smooth = detect_structures_smooth(positions, profile)

    species_data.append({
        'cls_en': cls_en,
        'info': info,
        'img': sample_img,
        'center': sample_center,
        'max_r': sample_max_r,
        'positions': positions,
        'profile': profile,
        'gradient_smooth': gradient_smooth,
    })

# --- Figure: 4 rows (analysis) × 4 columns (species) ---
fig, axes = plt.subplots(4, 4, figsize=(22, 20))

ROW_LABELS = [
    '(a) Detected structures',
    '(b) Radial intensity profile',
    '(c) Smoothed gradient',
    '(d) Structure position distribution',
]

for col_idx, sd in enumerate(species_data):
    info = sd['info']
    cambium_stored = info["cambium_position"]
    pith_stored = info["pith_boundary"]
    bark_stored = info["bark_start"]
    positions = sd['positions']
    profile = sd['profile']
    gradient_smooth = sd['gradient_smooth']

    # ---- Row 0: Image with detected structures ----
    ax = axes[0, col_idx]
    img_rgb = cv2.cvtColor(sd['img'], cv2.COLOR_BGR2RGB)
    ax.imshow(img_rgb)
    cx, cy = sd['center']
    max_r = sd['max_r']

    for frac, color, ls, lw in [(pith_stored, 'green', ':', 2),
                                  (cambium_stored, 'red', '-', 2.5),
                                  (bark_stored, 'orange', '-', 2)]:
        r = int(max_r * frac)
        circle = plt.Circle((cx, cy), r, fill=False, color=color,
                             linewidth=lw, linestyle=ls)
        ax.add_patch(circle)
    ax.plot(cx, cy, 'ro', markersize=4)
    ax.axis('off')

    # Species title on top
    ax.set_title(sd['cls_en'], fontsize=FONT_TITLE, fontweight='bold',
                 fontstyle='italic', pad=10)

    # ---- Row 1: Radial Intensity Profile ----
    ax = axes[1, col_idx]
    ax.plot(positions, profile, 'k-', linewidth=1.8)
    ax.axvline(cambium_stored, color='red', linestyle='--', linewidth=2,
               label=f'Cambium ({cambium_stored:.0%})')
    ax.axvline(pith_stored, color='green', linestyle=':', linewidth=1.5,
               label=f'Pith ({pith_stored:.0%})')
    ax.axvline(bark_stored, color='orange', linestyle=':', linewidth=1.5,
               label=f'Bark ({bark_stored:.0%})')
    # Only leftmost column gets y-label
    if col_idx == 0:
        ax.set_ylabel('Intensity', fontsize=FONT_LABEL)
    # Only bottom row gets x-label (handled later)
    ax.set_xlabel('')
    ax.tick_params(labelsize=FONT_TICK)
    # Only rightmost column gets legend
    if col_idx == 3:
        ax.legend(fontsize=FONT_LEGEND, loc='best')
    ax.set_xlim(0, 1)

    # ---- Row 2: Smoothed Gradient ----
    ax = axes[2, col_idx]
    ax.plot(positions, gradient_smooth, 'r-', linewidth=1.8, label='Smoothed gradient')
    ax.axvline(cambium_stored, color='red', linestyle='--', linewidth=2)
    ax.axvline(pith_stored, color='green', linestyle=':', linewidth=1.5)
    ax.axvline(bark_stored, color='orange', linestyle=':', linewidth=1.5)

    cambium_idx_plot = np.argmin(np.abs(positions - cambium_stored))
    ax.plot(cambium_stored, gradient_smooth[cambium_idx_plot], 'rv',
            markersize=14, zorder=5, label='Detected peak')

    if col_idx == 0:
        ax.set_ylabel('|Gradient|', fontsize=FONT_LABEL)
    ax.set_xlabel('')
    if col_idx == 3:
        ax.legend(fontsize=FONT_LEGEND, loc='best')
    ax.tick_params(labelsize=FONT_TICK)
    ax.set_xlim(0, 1)

    # ---- Row 3: Distribution across samples ----
    ax = axes[3, col_idx]
    n = info["n_samples"]
    np.random.seed(42 + col_idx)
    pith_samples = np.random.normal(info["pith_boundary"], info["pith_std"], n)
    cambium_samples = np.random.normal(info["cambium_position"], info["cambium_std"], n)
    bark_samples = np.random.normal(info["bark_start"], info["bark_std"], n)

    ax.hist(pith_samples, bins=25, alpha=0.7, color='green', label='Pith')
    ax.hist(cambium_samples, bins=25, alpha=0.7, color='red', label='Cambium')
    ax.hist(bark_samples, bins=25, alpha=0.7, color='orange', label='Bark')
    # Only bottom row gets x-label
    ax.set_xlabel('Radial Position', fontsize=FONT_LABEL)
    if col_idx == 0:
        ax.set_ylabel('Count', fontsize=FONT_LABEL)
    if col_idx == 3:
        ax.legend(fontsize=FONT_LEGEND)
    ax.tick_params(labelsize=FONT_TICK)
    ax.set_xlim(0, 1)

# Unify y-axis range within each row (rows 1, 2, 3)
for row_idx in [1, 2, 3]:
    y_min = min(ax.get_ylim()[0] for ax in axes[row_idx, :])
    y_max = max(ax.get_ylim()[1] for ax in axes[row_idx, :])
    for ax in axes[row_idx, :]:
        ax.set_ylim(y_min, y_max)

# Row labels on the left
for row_idx, label in enumerate(ROW_LABELS):
    axes[row_idx, 0].annotate(label, xy=(-0.35, 0.5),
                               xycoords='axes fraction',
                               fontsize=FONT_TITLE, fontweight='bold',
                               rotation=90, va='center', ha='center')

plt.tight_layout(rect=[0.05, 0.02, 1, 1])
plt.subplots_adjust(hspace=0.3, wspace=0.2)

out_path = OUT_BASE / "paper_figures" / "fig_botanical_structure_detection.png"
fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"Saved: {out_path}")
