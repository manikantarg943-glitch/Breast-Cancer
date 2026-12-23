# Page 5: Classical Lesion Segmentation (no deep learning).

import streamlit as st
from modules.acquisition import load_manifest_record
from modules.dataset_analysis import inspect_dataset
from modules.preprocessing import CHANNEL_OPTIONS, preprocess_image
from modules.reporting import append_run_history
from modules.segmentation import SEGMENTATION_METHODS, segment_image
from utils.image_utils import encode_image_png
from utils.metrics import build_error_overlay, compute_segmentation_metrics, compute_unsupervised_metrics
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    render_hero_banner,
)

st.set_page_config(page_title="Lesion Segmentation | LesionScope DIP", page_icon="🎯", layout="wide")


def _ensure_active_scan():
    if st.session_state["active_image_rgb"] is not None:
        return True
    st.warning("No scan is loaded yet.")
    audit = inspect_dataset("Dataset")
    if len(audit["manifest_df"]) > 0:
        if st.button("Load First Sample Scan"):
            loaded = load_manifest_record(audit["manifest_df"].iloc[0])
            st.session_state["active_image_rgb"] = loaded["image_rgb"]
            st.session_state["active_image_name"] = loaded["image_name"]
            st.session_state["active_gt_mask"] = loaded["gt_mask"]
            st.session_state["active_class_label"] = loaded["class_label"]
            st.session_state["active_slide_id"] = loaded["slide_id"]
            st.rerun()
    return False


def main():
    init_session_defaults()
    apply_dark_theme("Lesion Segmentation")

    render_hero_banner(
        badge="Module 5 · Classical DIP Algorithms",
        title="Classical Lesion & Nuclear Segmentation",
        subtitle="Segment target structures using Thresholding, Otsu, Adaptive Thresholding, K-Means Clustering, Watershed, or Active Contours (Chan-Vese).",
    )

    if not _ensure_active_scan():
        return

    rgb = st.session_state["active_image_rgb"]
    gt_mask = st.session_state["active_gt_mask"]

    # Input source choice
    use_pipeline = st.radio(
        "Segmentation Input Source",
        ["Current Pipeline Output (Denoised/Enhanced if saved)", "Direct Channel from Original Scan"],
        horizontal=True,
    )

    if use_pipeline.startswith("Current") and st.session_state["active_enhanced_gray"] is not None:
        gray = st.session_state["active_enhanced_gray"]
        source_label = f"Enhanced ({st.session_state['active_enhance_method']})"
    elif use_pipeline.startswith("Current") and st.session_state["active_denoised_gray"] is not None:
        gray = st.session_state["active_denoised_gray"]
        source_label = f"Denoised ({st.session_state['active_denoise_method']})"
    else:
        channel_mode = st.selectbox(
            "Select Channel",
            CHANNEL_OPTIONS,
            index=CHANNEL_OPTIONS.index(st.session_state["active_channel_mode"])
            if st.session_state["active_channel_mode"] in CHANNEL_OPTIONS
            else 0,
        )
        st.session_state["active_channel_mode"] = channel_mode
        _, gray = preprocess_image(rgb, channel_mode=channel_mode)
        source_label = channel_mode

    st.caption(f"Input channel: **{source_label}**")

    # Controls
    c1, c2, c3 = st.columns([2, 1, 2])
    with c1:
        method = st.selectbox("Segmentation Algorithm", SEGMENTATION_METHODS, index=0)
    with c2:
        dark_objects = st.checkbox("Target is Darker", value=True, help="Keep enabled for dark H&E stained nuclei; uncheck for bright lesions.")
    with c3:
        threshold_val = 127
        adaptive_block = 41
        adaptive_c = 10
        kmeans_k = 3
        watershed_ratio = 0.35
        chan_iters = 35

        if method in ["Global Binary Thresholding", "Inverse Binary Thresholding"]:
            threshold_val = st.slider("Threshold Value", 0, 255, 127, 1)
        elif method in ["Adaptive Mean Thresholding", "Adaptive Gaussian Thresholding"]:
            adaptive_block = st.slider("Block Size (odd)", 3, 101, 41, 2)
            adaptive_c = st.slider("Constant C Offset", -15, 35, 10, 1)
        elif method == "K-Means Clustering":
            kmeans_k = st.slider("Number of Clusters (K)", 2, 4, 3, 1)
        elif method == "Watershed (Distance Transform)":
            watershed_ratio = st.slider("Foreground Seed Ratio", 0.10, 0.80, 0.35, 0.05)
        elif method == "Active Contour (Chan-Vese)":
            chan_iters = st.slider("Evolution Iterations", 10, 100, 35, 5)
        else:
            st.caption("Otsu selects optimal threshold automatically.")

    mask, details = segment_image(
        gray,
        method=method,
        dark_objects=dark_objects,
        threshold_value=threshold_val,
        adaptive_block_size=adaptive_block,
        adaptive_c=adaptive_c,
        kmeans_k=kmeans_k,
        watershed_dist_ratio=watershed_ratio,
        chan_vese_iterations=chan_iters,
    )

    st.session_state["active_raw_mask"] = mask
    st.session_state["active_seg_method"] = method
    st.session_state["active_seg_latency_ms"] = details.get("latency_ms", 0.0)
    if st.session_state["active_final_mask"] is None:
        st.session_state["active_final_mask"] = mask

    # Side-by-side results
    if gt_mask is not None:
        p1, p2, p3 = st.columns(3)
        with p1:
            st.image(gray, caption=f"Input · {source_label}", width="stretch")
        with p2:
            st.image(mask, caption=f"Predicted Mask · {method}", width="stretch")
        with p3:
            err_vis = build_error_overlay(rgb, mask, gt_mask, alpha=0.55)
            st.image(err_vis, caption="Error Map (Green=TP, Red=FP, Amber=FN)", width="stretch")

        metrics = compute_segmentation_metrics(mask, gt_mask)
        k1, k2, k3, k4, k5, k6 = st.columns(6)
        k1.metric("Dice", f"{metrics['dice']:.4f}")
        k2.metric("IoU (Jaccard)", f"{metrics['iou']:.4f}")
        k3.metric("Pixel Accuracy", f"{metrics['pixel_accuracy']:.4f}")
        k4.metric("Sensitivity", f"{metrics['sensitivity']:.4f}")
        k5.metric("Specificity", f"{metrics['specificity']:.4f}")
        k6.metric("Latency", f"{details.get('latency_ms', 0.0):.1f} ms")
    else:
        p1, p2 = st.columns(2)
        with p1:
            st.image(gray, caption=f"Input · {source_label}", width="stretch")
        with p2:
            st.image(mask, caption=f"Predicted Mask · {method}", width="stretch")

        unsup = compute_unsupervised_metrics(gray, mask, latency_ms=details.get("latency_ms", 0.0))
        st.info("No ground-truth mask loaded. Showing reference-free segmentation diagnostics.")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Foreground Area", f"{unsup['foreground_area_pct']:.2f}%")
        k2.metric("Boundary Contrast", f"{unsup['boundary_contrast']:.4f}")
        k3.metric("Intensity Separation", f"{unsup['intensity_separation']:.1f}")
        k4.metric("Latency", f"{unsup['latency_ms']:.1f} ms")

    with st.expander("Algorithm Details"):
        st.json(details)

    btn1, btn2 = st.columns(2)
    with btn1:
        if st.button("Send Raw Mask to Morphology & Log Run", type="primary"):
            st.session_state["active_final_mask"] = mask
            entry = {
                "scan": st.session_state["active_image_name"],
                "method": method,
                "channel": source_label,
                "latency_ms": details.get("latency_ms", 0.0),
            }
            if gt_mask is not None:
                m = compute_segmentation_metrics(mask, gt_mask)
                entry["dice"] = round(m["dice"], 4)
                entry["iou"] = round(m["iou"], 4)
            append_run_history(entry)
            st.success("Mask saved and run logged to history.")
    with btn2:
        st.download_button(
            label="Download Raw Binary Mask (PNG)",
            data=encode_image_png(mask),
            file_name=f"{st.session_state['active_image_name']}_raw_mask.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
