#!/usr/bin/env python3
"""Preprocess herbal medicine images: SAM2 auto-mask → herb selection → crop → resize."""

import os
import glob
import numpy as np
from PIL import Image
import torch
from sam2.build_sam import build_sam2
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from sam2.sam2_image_predictor import SAM2ImagePredictor
from scipy import ndimage
from tqdm import tqdm

# ── Config ──
SRC_DIR = "/data/Minwoo/한약재/02_1"
DST_DIR = "/data/Minwoo/한약재/03_preprocessed"
CHECKPOINT = "/data/Minwoo/한약재/checkpoints/sam2.1_hiera_large.pt"
MODEL_CFG = "configs/sam2.1/sam2.1_hiera_l.yaml"
OUTPUT_SIZE = 224
PADDING_RATIO = 0.05


def is_herb_mask(mask_info, img_np, h, w):
    """Score a mask on how likely it is the herbal medicine."""
    seg = mask_info['segmentation']
    area_pct = mask_info['area'] / (h * w)

    # Size filter: herb is typically 1-15% of image
    if area_pct < 0.005 or area_pct > 0.25:
        return -1

    # Border filter: herb should not touch image edges
    rows, cols = np.where(seg)
    if rows.min() < 5 or rows.max() > h - 5 or cols.min() < 5 or cols.max() > w - 5:
        return -1

    # Color filter: herb should be brownish
    pixels = img_np[seg]
    avg_r, avg_g, avg_b = pixels.mean(axis=0)

    # Brown: R > B, not too bright (not white background), not too dark (not black)
    if avg_r < 50 or avg_r > 230:
        return -1
    if avg_b > avg_r:  # blue-ish = not herb
        return -1

    # Score: prefer brown, central, reasonably sized
    brown_score = (avg_r - avg_b) / 255  # higher = more brown
    cy, cx = rows.mean() / h, cols.mean() / w
    center_score = 1.0 - ((cx - 0.5) ** 2 + (cy - 0.5) ** 2) ** 0.5
    size_score = min(area_pct / 0.05, 1.0)  # prefer larger herbs

    return brown_score * 0.4 + center_score * 0.4 + size_score * 0.2


def get_largest_component(mask):
    """Keep only the largest connected component."""
    labeled, n_features = ndimage.label(mask)
    if n_features == 0:
        return mask
    sizes = ndimage.sum(mask, labeled, range(1, n_features + 1))
    largest = np.argmax(sizes) + 1
    return (labeled == largest).astype(bool)


def crop_and_resize(img_np, mask, output_size, padding_ratio):
    """Crop to bounding box of mask with padding, then resize to square."""
    # White background
    result = img_np.copy()
    result[~mask] = [255, 255, 255]

    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    # Add padding
    h, w = img_np.shape[:2]
    pad_h = int((rmax - rmin) * padding_ratio)
    pad_w = int((cmax - cmin) * padding_ratio)
    rmin = max(0, rmin - pad_h)
    rmax = min(h - 1, rmax + pad_h)
    cmin = max(0, cmin - pad_w)
    cmax = min(w - 1, cmax + pad_w)

    # Make square crop
    crop_h = rmax - rmin
    crop_w = cmax - cmin
    side = max(crop_h, crop_w)

    center_r = (rmin + rmax) // 2
    center_c = (cmin + cmax) // 2
    half = side // 2

    r1 = max(0, center_r - half)
    r2 = r1 + side
    if r2 > h:
        r2 = h
        r1 = max(0, r2 - side)

    c1 = max(0, center_c - half)
    c2 = c1 + side
    if c2 > w:
        c2 = w
        c1 = max(0, c2 - side)

    cropped = result[r1:r2, c1:c2]
    img_pil = Image.fromarray(cropped)
    img_pil = img_pil.resize((output_size, output_size), Image.LANCZOS)
    return img_pil


def process_with_auto_mask(mask_generator, img_np):
    """Use automatic mask generation and select the herb mask."""
    h, w = img_np.shape[:2]
    masks = mask_generator.generate(img_np)

    # Score each mask
    best_score = -1
    best_mask = None
    for m in masks:
        score = is_herb_mask(m, img_np, h, w)
        if score > best_score:
            best_score = score
            best_mask = m['segmentation']

    if best_mask is None or best_score < 0:
        return None

    return get_largest_component(best_mask.astype(bool))


def process_with_point_prompt(predictor, img_np):
    """Fallback: use center point prompt for clean images (like RHRI)."""
    h, w = img_np.shape[:2]
    predictor.set_image(img_np)
    masks, scores, _ = predictor.predict(
        point_coords=np.array([[w // 2, h // 2]]),
        point_labels=np.array([1]),
        multimask_output=True,
    )
    best_idx = int(np.argmax(scores))
    mask = masks[best_idx].astype(bool)
    return get_largest_component(mask)


def main():
    print("Loading SAM2...")
    model = build_sam2(MODEL_CFG, CHECKPOINT, device="cuda")

    mask_generator = SAM2AutomaticMaskGenerator(
        model,
        points_per_side=32,
        pred_iou_thresh=0.7,
        stability_score_thresh=0.85,
        min_mask_region_area=1000,
    )
    predictor = SAM2ImagePredictor(model)

    class_dirs = sorted(glob.glob(f"{SRC_DIR}/*"))

    for cls_dir in class_dirs:
        cls_name = os.path.basename(cls_dir)
        short_name = cls_name.split("_")[-1]

        dst_cls = os.path.join(DST_DIR, short_name)
        os.makedirs(dst_cls, exist_ok=True)

        images = sorted(glob.glob(f"{cls_dir}/*.jpg") + glob.glob(f"{cls_dir}/*.png"))
        print(f"\n[{short_name}] {len(images)} images")

        # RHRI has clean background → use simpler point prompt
        use_auto = short_name != "RHRI"

        success, fail = 0, 0
        failed_files = []

        for img_path in tqdm(images, desc=short_name):
            fname = os.path.basename(img_path)
            dst_path = os.path.join(dst_cls, fname.replace(".png", ".jpg"))

            if os.path.exists(dst_path):
                success += 1
                continue

            try:
                img = Image.open(img_path).convert("RGB")
                img_np = np.array(img)

                if use_auto:
                    mask = process_with_auto_mask(mask_generator, img_np)
                else:
                    mask = process_with_point_prompt(predictor, img_np)

                if mask is None:
                    # Fallback to point prompt
                    mask = process_with_point_prompt(predictor, img_np)

                if mask is None or mask.sum() < 100:
                    print(f"\n  SKIP: {fname} - no valid mask found")
                    fail += 1
                    failed_files.append(fname)
                    continue

                coverage = mask.sum() / mask.size
                if coverage > 0.7:
                    print(f"\n  SKIP: {fname} - mask too large ({coverage:.1%})")
                    fail += 1
                    failed_files.append(fname)
                    continue

                result = crop_and_resize(img_np, mask, OUTPUT_SIZE, PADDING_RATIO)
                result.save(dst_path, quality=95)
                success += 1

            except Exception as e:
                print(f"\n  ERROR: {fname}: {e}")
                fail += 1
                failed_files.append(fname)

        print(f"  Done: {success} OK, {fail} failed")
        if failed_files:
            print(f"  Failed: {failed_files}")

    # Summary
    print("\n" + "=" * 50)
    print("Preprocessing complete!")
    for cls in sorted(os.listdir(DST_DIR)):
        cls_path = os.path.join(DST_DIR, cls)
        if os.path.isdir(cls_path):
            n = len(glob.glob(f"{cls_path}/*.jpg"))
            print(f"  {cls}: {n} images")


if __name__ == "__main__":
    main()
