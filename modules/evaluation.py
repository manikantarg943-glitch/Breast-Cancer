# Segmentation benchmark module comparing classical algorithms against real ground-truth masks.

import pandas as pd
from modules.postprocessing_morphology import apply_morphology
from modules.segmentation import segment_image
from utils.image_utils import extract_analysis_channel, load_image_rgb, load_mask_binary
from utils.metrics import compute_segmentation_metrics, compute_unsupervised_metrics

BENCHMARK_METHODS = [
    "Otsu Automatic Thresholding",
    "Global Binary Thresholding",
    "Inverse Binary Thresholding",
    "Adaptive Mean Thresholding",
    "Adaptive Gaussian Thresholding",
    "K-Means Clustering",
    "Watershed (Distance Transform)",
    "Active Contour (Chan-Vese)",
]


def evaluate_dataset_segmentation(
    manifest_df,
    methods=None,
    channel_mode="Red Channel",
    dark_objects=True,
    apply_postproc=True,
    max_images=None,
    progress_callback=None,
):
    # Evaluate selected classical segmentation methods on real paired images and ground-truth masks
    if methods is None:
        methods = list(BENCHMARK_METHODS)

    work_df = manifest_df.copy()
    if "has_mask" in work_df.columns:
        paired_df = work_df[work_df["has_mask"] == True].copy()
    else:
        paired_df = pd.DataFrame()

    has_gt = len(paired_df) > 0
    if has_gt:
        eval_df = paired_df.reset_index(drop=True)
    else:
        eval_df = work_df.reset_index(drop=True)

    if max_images is not None and int(max_images) > 0:
        eval_df = eval_df.head(int(max_images)).reset_index(drop=True)

    detail_rows = []
    total_steps = len(eval_df) * len(methods)
    step = 0

    for _, rec in eval_df.iterrows():
        rgb = load_image_rgb(rec["image_path"])
        gray = extract_analysis_channel(rgb, channel_mode=channel_mode)
        gt_mask = load_mask_binary(rec["mask_path"]) if has_gt else None

        for method in methods:
            step += 1
            if progress_callback is not None and total_steps > 0:
                progress_callback(step / total_steps, f"{method} on {rec['image_filename']}")

            # Respect method polarity naturally for Inverse vs Global binary thresholds
            if method == "Global Binary Thresholding":
                use_dark = False
                thr_val = 127
            elif method == "Inverse Binary Thresholding":
                use_dark = True
                thr_val = 127
            else:
                use_dark = dark_objects
                thr_val = 127

            raw_mask, seg_info = segment_image(
                gray,
                method=method,
                dark_objects=use_dark,
                threshold_value=thr_val,
                adaptive_block_size=41,
                adaptive_c=10,
                kmeans_k=3,
                watershed_dist_ratio=0.35,
                chan_vese_iterations=35,
            )

            if apply_postproc:
                final_mask, _ = apply_morphology(
                    raw_mask,
                    operations=["Opening (Remove Speckles)", "Closing (Bridge Gaps)"],
                    kernel_size=3,
                    iterations=1,
                    fill_holes=True,
                    min_object_area=30,
                    keep_largest_only=False,
                )
            else:
                final_mask = raw_mask

            row = {
                "image_filename": rec["image_filename"],
                "class_label": rec.get("class_label", "Unknown"),
                "slide_id": rec.get("slide_id", ""),
                "method": method,
                "latency_ms": seg_info.get("latency_ms", 0.0),
            }

            if has_gt:
                metrics = compute_segmentation_metrics(final_mask, gt_mask)
                row["dice"] = round(metrics["dice"], 4)
                row["iou"] = round(metrics["iou"], 4)
                row["pixel_accuracy"] = round(metrics["pixel_accuracy"], 4)
                row["sensitivity"] = round(metrics["sensitivity"], 4)
                row["specificity"] = round(metrics["specificity"], 4)
                row["precision"] = round(metrics["precision"], 4)
                row["pred_area_pct"] = round(metrics["pred_area_pct"], 3)
                row["gt_area_pct"] = round(metrics["gt_area_pct"], 3)
            else:
                unsup = compute_unsupervised_metrics(gray, final_mask, latency_ms=row["latency_ms"])
                row["pred_area_pct"] = round(unsup["foreground_area_pct"], 3)
                row["boundary_contrast"] = round(unsup["boundary_contrast"], 4)

            detail_rows.append(row)

    details_df = pd.DataFrame(detail_rows)
    if len(details_df) == 0:
        return pd.DataFrame(), details_df, has_gt

    summary_rows = []
    for method in methods:
        sub = details_df[details_df["method"] == method]
        if len(sub) == 0:
            continue
        item = {
            "Method": method,
            "Images": int(len(sub)),
            "Mean Latency (ms)": round(float(sub["latency_ms"].mean()), 2),
        }
        if has_gt:
            item["Mean Dice"] = round(float(sub["dice"].mean()), 4)
            item["Median Dice"] = round(float(sub["dice"].median()), 4)
            item["Std Dice"] = round(float(sub["dice"].std()), 4) if len(sub) > 1 else 0.0
            item["Mean IoU"] = round(float(sub["iou"].mean()), 4)
            item["Pixel Accuracy"] = round(float(sub["pixel_accuracy"].mean()), 4)
            item["Sensitivity"] = round(float(sub["sensitivity"].mean()), 4)
            item["Specificity"] = round(float(sub["specificity"].mean()), 4)
            item["Mean Pred Area (%)"] = round(float(sub["pred_area_pct"].mean()), 3)
        else:
            item["Mean Pred Area (%)"] = round(float(sub["pred_area_pct"].mean()), 3)
            item["Mean Boundary Contrast"] = round(float(sub["boundary_contrast"].mean()), 4)
        summary_rows.append(item)

    summary_df = pd.DataFrame(summary_rows)
    if has_gt and len(summary_df) > 0:
        summary_df = summary_df.sort_values(by="Mean Dice", ascending=False).reset_index(drop=True)

    return summary_df, details_df, has_gt
