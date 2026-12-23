# Real segmentation evaluation metrics (supervised and unsupervised) and error maps.

import numpy as np
from utils.image_utils import normalize_binary_mask, to_grayscale


def compute_segmentation_metrics(pred_mask, gt_mask):
    # Compute pixel-level supervised metrics comparing predicted mask to ground truth
    pred_bin = normalize_binary_mask(pred_mask) > 0
    gt_bin = normalize_binary_mask(gt_mask) > 0

    if pred_bin.shape != gt_bin.shape:
        raise ValueError(f"Shape mismatch: pred {pred_bin.shape} vs gt {gt_bin.shape}")

    tp = int(np.sum(np.logical_and(pred_bin, gt_bin)))
    fp = int(np.sum(np.logical_and(pred_bin, np.logical_not(gt_bin))))
    fn = int(np.sum(np.logical_and(np.logical_not(pred_bin), gt_bin)))
    tn = int(np.sum(np.logical_and(np.logical_not(pred_bin), np.logical_not(gt_bin))))

    total = tp + fp + fn + tn

    # Dice Similarity Coefficient = 2*TP / (2*TP + FP + FN)
    dice_denom = (2 * tp) + fp + fn
    if dice_denom > 0:
        dice = float(2 * tp) / float(dice_denom)
    else:
        dice = 1.0

    # IoU (Jaccard Index) = TP / (TP + FP + FN)
    iou_denom = tp + fp + fn
    if iou_denom > 0:
        iou = float(tp) / float(iou_denom)
    else:
        iou = 1.0

    # Pixel Accuracy = (TP + TN) / Total
    pixel_accuracy = float(tp + tn) / float(total) if total > 0 else 0.0

    # Sensitivity / Recall = TP / (TP + FN)
    sens_denom = tp + fn
    sensitivity = float(tp) / float(sens_denom) if sens_denom > 0 else 0.0

    # Specificity = TN / (TN + FP)
    spec_denom = tn + fp
    specificity = float(tn) / float(spec_denom) if spec_denom > 0 else 0.0

    # Precision = TP / (TP + FP)
    prec_denom = tp + fp
    precision = float(tp) / float(prec_denom) if prec_denom > 0 else 0.0

    pred_area_pct = float(np.mean(pred_bin)) * 100.0
    gt_area_pct = float(np.mean(gt_bin)) * 100.0

    return {
        "dice": dice,
        "iou": iou,
        "pixel_accuracy": pixel_accuracy,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "pred_area_pct": pred_area_pct,
        "gt_area_pct": gt_area_pct,
    }


def compute_unsupervised_metrics(gray_image, pred_mask, latency_ms=0.0):
    # Compute reference-free metrics when no ground-truth mask is available
    gray = to_grayscale(gray_image).astype(np.float64)
    mask_bin = normalize_binary_mask(pred_mask) > 0
    total_pixels = mask_bin.size
    fg_count = int(np.sum(mask_bin))
    bg_count = int(total_pixels - fg_count)

    fg_area_pct = (float(fg_count) / float(total_pixels) * 100.0) if total_pixels > 0 else 0.0

    if fg_count > 0 and bg_count > 0:
        fg_mean = float(np.mean(gray[mask_bin]))
        bg_mean = float(np.mean(gray[np.logical_not(mask_bin)]))
        contrast_abs = abs(bg_mean - fg_mean)
        denom = bg_mean + fg_mean
        boundary_contrast = (contrast_abs / denom) if denom > 0 else 0.0
    else:
        fg_mean = 0.0
        bg_mean = float(np.mean(gray))
        contrast_abs = 0.0
        boundary_contrast = 0.0

    return {
        "foreground_area_pct": fg_area_pct,
        "foreground_pixels": fg_count,
        "foreground_mean_intensity": fg_mean,
        "background_mean_intensity": bg_mean,
        "intensity_separation": contrast_abs,
        "boundary_contrast": boundary_contrast,
        "latency_ms": float(latency_ms),
    }


def build_error_overlay(image_rgb, pred_mask, gt_mask, alpha=0.55):
    # Build TP (green), FP (red), FN (yellow) overlay on top of the original image
    base = image_rgb.copy().astype(np.float32)
    if base.ndim == 2:
        base = np.stack([base, base, base], axis=-1)

    pred_bin = normalize_binary_mask(pred_mask) > 0
    gt_bin = normalize_binary_mask(gt_mask) > 0

    tp = np.logical_and(pred_bin, gt_bin)
    fp = np.logical_and(pred_bin, np.logical_not(gt_bin))
    fn = np.logical_and(np.logical_not(pred_bin), gt_bin)

    overlay = base.copy()
    # True Positive: emerald green
    overlay[tp] = [16, 185, 129]
    # False Positive: coral red
    overlay[fp] = [239, 68, 68]
    # False Negative: amber yellow
    overlay[fn] = [245, 158, 11]

    blended = base.copy()
    changed = np.logical_or(tp, np.logical_or(fp, fn))
    blended[changed] = (1.0 - alpha) * base[changed] + alpha * overlay[changed]
    return np.clip(blended, 0, 255).astype(np.uint8)
