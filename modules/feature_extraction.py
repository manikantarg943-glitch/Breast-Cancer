# Quantitative lesion feature extraction: intensity, shape/geometry, and GLCM texture.

import math
import numpy as np
import pandas as pd
from scipy import stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from utils.image_utils import normalize_binary_mask, to_grayscale


def _safe_float(value, default=0.0):
    # Convert numeric values safely and avoid NaN or infinity in exported tables
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    if math.isnan(num) or math.isinf(num):
        return default
    return num


def extract_intensity_features(gray_image, binary_mask):
    # Compute intensity statistics inside segmented regions versus surrounding background tissue
    gray = to_grayscale(gray_image).astype(np.float64)
    fg = normalize_binary_mask(binary_mask) > 0
    bg = np.logical_not(fg)

    if np.any(fg):
        fg_vals = gray[fg]
        fg_mean = _safe_float(np.mean(fg_vals))
        fg_std = _safe_float(np.std(fg_vals))
        fg_median = _safe_float(np.median(fg_vals))
        fg_skew = _safe_float(stats.skew(fg_vals)) if fg_vals.size > 2 and fg_std > 1e-6 else 0.0
    else:
        fg_mean = 0.0
        fg_std = 0.0
        fg_median = 0.0
        fg_skew = 0.0

    if np.any(bg):
        bg_vals = gray[bg]
        bg_mean = _safe_float(np.mean(bg_vals))
        bg_std = _safe_float(np.std(bg_vals))
        bg_median = _safe_float(np.median(bg_vals))
        bg_skew = _safe_float(stats.skew(bg_vals)) if bg_vals.size > 2 and bg_std > 1e-6 else 0.0
    else:
        bg_mean = 0.0
        bg_std = 0.0
        bg_median = 0.0
        bg_skew = 0.0

    contrast_diff = abs(bg_mean - fg_mean)
    contrast_ratio = (fg_mean / bg_mean) if bg_mean > 1e-6 else 0.0

    return {
        "lesion_intensity_mean": round(fg_mean, 4),
        "lesion_intensity_std": round(fg_std, 4),
        "lesion_intensity_median": round(fg_median, 4),
        "lesion_intensity_skewness": round(fg_skew, 4),
        "tissue_intensity_mean": round(bg_mean, 4),
        "tissue_intensity_std": round(bg_std, 4),
        "tissue_intensity_median": round(bg_median, 4),
        "tissue_intensity_skewness": round(bg_skew, 4),
        "intensity_contrast_diff": round(contrast_diff, 4),
        "intensity_ratio_fg_bg": round(contrast_ratio, 4),
    }


def extract_shape_features(binary_mask):
    # Compute global and per-region shape descriptors from the binary lesion mask
    mask_bool = normalize_binary_mask(binary_mask) > 0
    total_pixels = int(mask_bool.size)
    area_px = int(np.sum(mask_bool))
    area_pct = (float(area_px) / float(total_pixels) * 100.0) if total_pixels > 0 else 0.0

    labeled = label(mask_bool)
    props = regionprops(labeled)

    if len(props) == 0:
        return {
            "object_count": 0,
            "total_area_px": 0,
            "area_pct": 0.0,
            "mean_object_area_px": 0.0,
            "total_perimeter_px": 0.0,
            "mean_aspect_ratio": 0.0,
            "mean_circularity": 0.0,
            "mean_compactness": 0.0,
            "mean_extent": 0.0,
            "mean_solidity": 0.0,
            "mean_eccentricity": 0.0,
            "bbox_min_row": 0,
            "bbox_min_col": 0,
            "bbox_max_row": 0,
            "bbox_max_col": 0,
        }, []

    object_rows = []
    aspect_ratios = []
    circularities = []
    compactnesses = []
    extents = []
    solidities = []
    eccentricities = []
    total_perimeter = 0.0

    for idx, reg in enumerate(props, start=1):
        reg_area = float(reg.area)
        perim = float(reg.perimeter)
        total_perimeter += perim

        min_r, min_c, max_r, max_c = reg.bbox
        bbox_h = max(1.0, float(max_r - min_r))
        bbox_w = max(1.0, float(max_c - min_c))
        aspect_ratio = bbox_w / bbox_h

        if perim > 1e-6:
            circularity = (4.0 * math.pi * reg_area) / (perim * perim)
            compactness = (perim * perim) / max(reg_area, 1.0)
        else:
            circularity = 0.0
            compactness = 0.0

        circularity = min(1.0, max(0.0, circularity))
        extent = _safe_float(reg.extent)
        solidity = _safe_float(reg.solidity)
        eccentricity = _safe_float(reg.eccentricity)

        aspect_ratios.append(aspect_ratio)
        circularities.append(circularity)
        compactnesses.append(compactness)
        extents.append(extent)
        solidities.append(solidity)
        eccentricities.append(eccentricity)

        object_rows.append({
            "object_id": idx,
            "area_px": int(reg.area),
            "perimeter_px": round(perim, 2),
            "aspect_ratio": round(aspect_ratio, 3),
            "circularity": round(circularity, 3),
            "compactness": round(compactness, 3),
            "extent": round(extent, 3),
            "solidity": round(solidity, 3),
            "eccentricity": round(eccentricity, 3),
            "bbox": f"({min_c},{min_r})-({max_c},{max_r})",
        })

    rows, cols = np.where(mask_bool)
    summary = {
        "object_count": len(props),
        "total_area_px": area_px,
        "area_pct": round(area_pct, 4),
        "mean_object_area_px": round(float(area_px) / float(len(props)), 2),
        "total_perimeter_px": round(total_perimeter, 2),
        "mean_aspect_ratio": round(float(np.mean(aspect_ratios)), 4),
        "mean_circularity": round(float(np.mean(circularities)), 4),
        "mean_compactness": round(float(np.mean(compactnesses)), 4),
        "mean_extent": round(float(np.mean(extents)), 4),
        "mean_solidity": round(float(np.mean(solidities)), 4),
        "mean_eccentricity": round(float(np.mean(eccentricities)), 4),
        "bbox_min_row": int(np.min(rows)),
        "bbox_min_col": int(np.min(cols)),
        "bbox_max_row": int(np.max(rows)),
        "bbox_max_col": int(np.max(cols)),
    }
    return summary, object_rows


def extract_glcm_features(gray_image, binary_mask=None, levels=32):
    # Compute GLCM texture features inside the bounding ROI (or full image if mask is empty)
    gray = to_grayscale(gray_image)

    if binary_mask is not None:
        mask_bool = normalize_binary_mask(binary_mask) > 0
        if np.any(mask_bool):
            rows, cols = np.where(mask_bool)
            r0 = max(0, int(np.min(rows)) - 4)
            r1 = min(gray.shape[0], int(np.max(rows)) + 5)
            c0 = max(0, int(np.min(cols)) - 4)
            c1 = min(gray.shape[1], int(np.max(cols)) + 5)
            roi = gray[r0:r1, c0:c1]
        else:
            roi = gray
    else:
        roi = gray

    if roi.shape[0] < 4 or roi.shape[1] < 4:
        roi = gray

    # Quantize to fewer gray levels so GLCM is compact, fast, and statistically stable
    step = max(1, 256 // int(levels))
    quantized = np.clip(roi // step, 0, levels - 1).astype(np.uint8)

    distances = [1, 2]
    angles = [0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0]
    glcm = graycomatrix(quantized, distances=distances, angles=angles, levels=levels, symmetric=True, normed=True)

    return {
        "glcm_contrast": round(_safe_float(np.mean(graycoprops(glcm, "contrast"))), 4),
        "glcm_homogeneity": round(_safe_float(np.mean(graycoprops(glcm, "homogeneity"))), 4),
        "glcm_energy": round(_safe_float(np.mean(graycoprops(glcm, "energy"))), 4),
        "glcm_correlation": round(_safe_float(np.mean(graycoprops(glcm, "correlation"))), 4),
    }


def extract_all_features(gray_image, binary_mask, image_name=""):
    # Combine intensity, shape, and GLCM texture features into one flat dictionary
    intensity = extract_intensity_features(gray_image, binary_mask)
    shape_summary, object_rows = extract_shape_features(binary_mask)
    texture = extract_glcm_features(gray_image, binary_mask)

    features = {}
    if image_name:
        features["image_name"] = image_name
    features.update(intensity)
    features.update(shape_summary)
    features.update(texture)

    return features, pd.DataFrame(object_rows)


def extract_features_for_manifest(manifest_df, mask_source="ground_truth", channel_mode="Red Channel", seg_method="Otsu Automatic Thresholding"):
    # Extract quantitative lesion features across every row of the dataset manifest
    from utils.image_utils import extract_analysis_channel, load_image_rgb, load_mask_binary
    from modules.segmentation import segment_image
    from modules.postprocessing_morphology import apply_morphology

    rows = []
    for _, rec in manifest_df.iterrows():
        rgb = load_image_rgb(rec["image_path"])
        gray = extract_analysis_channel(rgb, channel_mode=channel_mode)

        if mask_source == "ground_truth" and bool(rec.get("has_mask", False)):
            mask = load_mask_binary(rec["mask_path"])
        else:
            raw_mask, _ = segment_image(gray, method=seg_method, dark_objects=True)
            mask, _ = apply_morphology(
                raw_mask,
                operations=["Opening (Remove Speckles)", "Closing (Bridge Gaps)"],
                kernel_size=3,
                iterations=1,
                fill_holes=True,
                min_object_area=30,
                keep_largest_only=False,
            )

        feats, _ = extract_all_features(gray, mask, image_name=rec["image_filename"])
        feats["class_label"] = rec.get("class_label", "Unknown")
        feats["slide_id"] = rec.get("slide_id", "")
        feats["mask_source"] = mask_source
        rows.append(feats)

    return pd.DataFrame(rows)
