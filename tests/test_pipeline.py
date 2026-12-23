# Comprehensive automated test suite for validation, DIP modules, metrics, ML, exports, and Streamlit AppTest.

import glob
import io
import os
import numpy as np
import pandas as pd
import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

from modules.classification import build_classifier_candidates, train_and_compare_models
from modules.contour_overlay import draw_contour_overlay
from modules.contrast_enhancement import ENHANCE_METHODS, apply_contrast_enhancement
from modules.dataset_analysis import inspect_dataset
from modules.denoising import DENOISE_METHODS, apply_denoising
from modules.feature_extraction import extract_all_features
from modules.postprocessing_morphology import apply_morphology
from modules.reporting import dataframe_to_csv_bytes, generate_single_scan_pdf
from modules.segmentation import SEGMENTATION_METHODS, segment_image
from utils.image_utils import extract_analysis_channel, load_image_rgb, load_mask_binary
from utils.metrics import compute_segmentation_metrics, compute_unsupervised_metrics
from utils.validators import validate_binary_mask, validate_image_bytes


def _make_synthetic_scan():
    # Create a clean 128x128 synthetic RGB tissue image with two dark circular nuclei
    img = np.full((128, 128, 3), [215, 180, 220], dtype=np.uint8)
    mask = np.zeros((128, 128), dtype=np.uint8)
    yy, xx = np.ogrid[:128, :128]
    c1 = (xx - 40) ** 2 + (yy - 50) ** 2 <= 14 ** 2
    c2 = (xx - 88) ** 2 + (yy - 78) ** 2 <= 11 ** 2
    target = np.logical_or(c1, c2)
    img[target] = [95, 65, 145]
    mask[target] = 255
    return img, mask


def _encode_png_bytes(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_image_validators():
    rgb, mask = _make_synthetic_scan()
    good_bytes = _encode_png_bytes(rgb)
    res_good = validate_image_bytes(good_bytes, "scan_01.png")
    assert res_good["valid"] is True
    assert res_good["width"] == 128
    assert res_good["height"] == 128

    res_empty = validate_image_bytes(b"", "empty.png")
    assert res_empty["valid"] is False

    res_ext = validate_image_bytes(good_bytes, "malware.exe")
    assert res_ext["valid"] is False

    res_bad = validate_image_bytes(b"not a real image header", "broken.png")
    assert res_bad["valid"] is False

    ok, _ = validate_binary_mask(mask, expected_shape=(128, 128))
    assert ok is True
    bad_ok, _ = validate_binary_mask(mask, expected_shape=(64, 64))
    assert bad_ok is False


def test_denoising_and_enhancement_methods():
    rgb, _ = _make_synthetic_scan()
    gray = extract_analysis_channel(rgb, "Green Channel (H&E Nuclear Contrast)")

    for method in DENOISE_METHODS:
        out, lat = apply_denoising(gray, method=method, kernel_size=5)
        assert out.shape == gray.shape
        assert out.dtype == np.uint8
        assert lat >= 0.0

    for method in ENHANCE_METHODS:
        out, lat = apply_contrast_enhancement(gray, method=method, clip_limit=2.0, gamma=1.2)
        assert out.shape == gray.shape
        assert out.dtype == np.uint8
        assert lat >= 0.0


@pytest.mark.parametrize("method", SEGMENTATION_METHODS)
def test_all_segmentation_methods(method):
    rgb, _ = _make_synthetic_scan()
    gray = extract_analysis_channel(rgb, "Green Channel (H&E Nuclear Contrast)")
    mask, details = segment_image(gray, method=method, dark_objects=True, chan_vese_iterations=15)
    assert mask.shape == gray.shape
    assert mask.dtype == np.uint8
    unique_vals = set(np.unique(mask).tolist())
    assert unique_vals.issubset({0, 255})
    assert "latency_ms" in details


def test_morphology_and_overlay():
    rgb, mask = _make_synthetic_scan()
    noisy = mask.copy()
    noisy[5, 5] = 255  # tiny false speckle
    refined, steps = apply_morphology(
        noisy,
        operations=["Opening (Remove Speckles)", "Closing (Bridge Gaps)"],
        kernel_size=3,
        iterations=1,
        fill_holes=True,
        min_object_area=20,
        keep_largest_only=False,
    )
    assert refined.shape == mask.shape
    assert refined[5, 5] == 0
    assert len(steps) >= 2

    largest_only, _ = apply_morphology(mask, operations=[], fill_holes=False, min_object_area=0, keep_largest_only=True)
    assert int(np.sum(largest_only > 0)) < int(np.sum(mask > 0))

    overlay, count = draw_contour_overlay(rgb, refined, draw_bounding_boxes=True, draw_gt_contour=mask)
    assert overlay.shape == rgb.shape
    assert count == 2


def test_dice_iou_math_synthetic_and_real():
    # Exact analytic test: gt has 100 px, pred has 100 px, overlap = 50 px
    gt = np.zeros((20, 20), dtype=np.uint8)
    pred = np.zeros((20, 20), dtype=np.uint8)
    gt[:10, :10] = 255
    pred[:10, 5:15] = 255

    perfect = compute_segmentation_metrics(gt, gt)
    assert perfect["dice"] == pytest.approx(1.0)
    assert perfect["iou"] == pytest.approx(1.0)
    assert perfect["pixel_accuracy"] == pytest.approx(1.0)

    disjoint_gt = np.zeros((20, 20), dtype=np.uint8)
    disjoint_pred = np.zeros((20, 20), dtype=np.uint8)
    disjoint_gt[0:5, 0:5] = 255
    disjoint_pred[15:20, 15:20] = 255
    disjoint = compute_segmentation_metrics(disjoint_pred, disjoint_gt)
    assert disjoint["dice"] == pytest.approx(0.0)
    assert disjoint["iou"] == pytest.approx(0.0)

    partial = compute_segmentation_metrics(pred, gt)
    assert partial["tp"] == 50
    assert partial["fp"] == 50
    assert partial["fn"] == 50
    assert partial["dice"] == pytest.approx(100.0 / 200.0)
    assert partial["iou"] == pytest.approx(50.0 / 150.0)
    assert partial["sensitivity"] == pytest.approx(0.5)
    assert partial["specificity"] == pytest.approx(250.0 / 300.0)

    # Real image + real mask check if Dataset/ or samples/ exists
    audit = inspect_dataset("Dataset")
    if audit["exists"] and audit["has_masks"]:
        rec = audit["manifest_df"].iloc[0]
        rgb = load_image_rgb(rec["image_path"])
        gt_real = load_mask_binary(rec["mask_path"])
        gray = extract_analysis_channel(rgb, "Green Channel (H&E Nuclear Contrast)")
        pred_real, _ = segment_image(gray, method="Otsu Automatic Thresholding", dark_objects=True)
        real_metrics = compute_segmentation_metrics(pred_real, gt_real)
        assert 0.0 <= real_metrics["dice"] <= 1.0
        assert 0.0 <= real_metrics["iou"] <= 1.0
        unsup = compute_unsupervised_metrics(gray, pred_real, latency_ms=12.3)
        assert unsup["foreground_area_pct"] >= 0.0


def test_feature_extraction_and_exports():
    rgb, mask = _make_synthetic_scan()
    gray = extract_analysis_channel(rgb, "Green Channel (H&E Nuclear Contrast)")
    feats, obj_df = extract_all_features(gray, mask, image_name="synthetic.png")
    assert feats["object_count"] == 2
    assert "glcm_contrast" in feats
    assert "mean_circularity" in feats
    assert len(obj_df) == 2

    csv_bytes = dataframe_to_csv_bytes(pd.DataFrame([feats]))
    assert b"glcm_contrast" in csv_bytes

    pdf_bytes = generate_single_scan_pdf(
        image_name="synthetic.png",
        seg_method="Otsu Automatic Thresholding",
        channel_mode="Green Channel (H&E Nuclear Contrast)",
        denoise_method="None",
        enhance_method="None",
        features_dict=feats,
        seg_metrics=compute_segmentation_metrics(mask, mask),
        original_rgb=rgb,
        overlay_rgb=rgb,
        mask_array=mask,
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_leakage_free_ml_pipeline():
    candidates = build_classifier_candidates()
    for name, pipe in candidates.items():
        step_names = [s[0] for s in pipe.steps]
        assert "scaler" in step_names, f"{name} missing StandardScaler in Pipeline"

    # Build small clean synthetic feature dataset across 6 slides
    rng = np.random.default_rng(42)
    rows = []
    for slide_num in range(6):
        slide = f"slide_{slide_num}"
        for lbl, offset in [("Benign", 0.0), ("Malignant", 2.5)]:
            for rep in range(2):
                rows.append({
                    "image_name": f"{slide}_{lbl}_{rep}.png",
                    "class_label": lbl,
                    "slide_id": slide,
                    "lesion_intensity_mean": float(rng.normal(100 + offset * 10, 5)),
                    "mean_circularity": float(rng.normal(0.75 - offset * 0.08, 0.04)),
                    "glcm_contrast": float(rng.normal(2.0 + offset, 0.3)),
                    "object_count": int(rng.integers(20, 45)),
                })
    df = pd.DataFrame(rows)
    res = train_and_compare_models(df, split_mode="GroupShuffleSplit (Slide-Level)", test_size=0.33, save_dir="")
    assert len(res["results_df"]) == 4
    assert "Zero slide overlap" in res["split_note"]
    assert set(res["confusion_matrices"].keys()) == {"KNN", "SVM", "Decision Tree", "Random Forest"}


def test_streamlit_apptest_all_pages():
    targets = ["app.py"] + sorted(glob.glob(os.path.join("pages", "*.py")))
    assert len(targets) == 10
    for script_path in targets:
        at = AppTest.from_file(script_path, default_timeout=30)
        at.run()
        assert len(at.exception) == 0, f"Unhandled exception in {script_path}: {at.exception}"
