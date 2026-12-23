# Page 6: Morphological Post-Processing & Clean Contour Overlay.

import streamlit as st
from modules.acquisition import load_manifest_record
from modules.contour_overlay import draw_contour_overlay
from modules.dataset_analysis import inspect_dataset
from modules.postprocessing_morphology import apply_morphology, count_components
from modules.preprocessing import preprocess_image
from modules.segmentation import segment_image
from utils.image_utils import encode_image_png
from utils.metrics import compute_segmentation_metrics
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    render_hero_banner,
)

st.set_page_config(page_title="Morphology & Overlay | LesionScope DIP", page_icon="✨", layout="wide")


def _ensure_mask_ready():
    if st.session_state["active_image_rgb"] is None:
        st.warning("No scan is loaded yet.")
        audit = inspect_dataset("Dataset")
        if len(audit["manifest_df"]) > 0 and st.button("Load First Sample Scan & Run Otsu"):
            loaded = load_manifest_record(audit["manifest_df"].iloc[0])
            st.session_state["active_image_rgb"] = loaded["image_rgb"]
            st.session_state["active_image_name"] = loaded["image_name"]
            st.session_state["active_gt_mask"] = loaded["gt_mask"]
            st.session_state["active_class_label"] = loaded["class_label"]
            st.session_state["active_slide_id"] = loaded["slide_id"]
            _, gray = preprocess_image(loaded["image_rgb"], channel_mode=st.session_state["active_channel_mode"])
            mask, info = segment_image(gray, method="Otsu Automatic Thresholding", dark_objects=True)
            st.session_state["active_raw_mask"] = mask
            st.session_state["active_seg_method"] = "Otsu Automatic Thresholding"
            st.session_state["active_seg_latency_ms"] = info.get("latency_ms", 0.0)
            st.rerun()
        return False

    if st.session_state["active_raw_mask"] is None:
        rgb = st.session_state["active_image_rgb"]
        _, gray = preprocess_image(rgb, channel_mode=st.session_state["active_channel_mode"])
        mask, info = segment_image(gray, method="Otsu Automatic Thresholding", dark_objects=True)
        st.session_state["active_raw_mask"] = mask
        st.session_state["active_seg_method"] = "Otsu Automatic Thresholding"
        st.session_state["active_seg_latency_ms"] = info.get("latency_ms", 0.0)
    return True


def main():
    init_session_defaults()
    apply_dark_theme("Morphology & Overlay")

    render_hero_banner(
        badge="Module 6 · Mask Refinement & Visualization",
        title="Morphological Post-Processing & Contour Overlay",
        subtitle="Remove false speckles, fill internal holes, optionally isolate the largest lesion, and render clean boundary overlays on the original scan.",
    )

    if not _ensure_mask_ready():
        return

    rgb = st.session_state["active_image_rgb"]
    raw_mask = st.session_state["active_raw_mask"]
    gt_mask = st.session_state["active_gt_mask"]

    st.caption(f"Base raw mask from: **{st.session_state['active_seg_method'] or 'Otsu Automatic Thresholding'}**")

    c1, c2 = st.columns([2, 1])
    with c1:
        ops = st.multiselect(
            "Morphological Operations (applied in order)",
            [
                "Opening (Remove Speckles)",
                "Closing (Bridge Gaps)",
                "Erosion (Shrink)",
                "Dilation (Expand)",
            ],
            default=["Opening (Remove Speckles)", "Closing (Bridge Gaps)"],
        )
    with c2:
        kernel_size = st.slider("Elliptical Kernel Size", 1, 15, 3, 2)
        iterations = st.slider("Iterations", 1, 5, 1, 1)

    f1, f2, f3 = st.columns(3)
    with f1:
        fill_holes = st.checkbox("Fill Internal Holes", value=True)
    with f2:
        min_area = st.slider("Min Component Area (px)", 0, 1000, 30, 10)
    with f3:
        keep_largest = st.checkbox(
            "Keep Largest Component Only",
            value=False,
            help="Leave unchecked for multi-nuclei histopathology scans; enable for single-mass scans.",
        )

    refined_mask, steps_applied = apply_morphology(
        raw_mask,
        operations=ops,
        kernel_size=kernel_size,
        iterations=iterations,
        fill_holes=fill_holes,
        min_object_area=min_area,
        keep_largest_only=keep_largest,
    )

    o1, o2, o3, o4 = st.columns(4)
    with o1:
        thickness = st.slider("Contour Thickness", 1, 5, 2, 1)
    with o2:
        fill_alpha = st.slider("Overlay Fill Opacity", 0.0, 0.7, 0.22, 0.05)
    with o3:
        draw_boxes = st.checkbox("Show Bounding Boxes", value=False)
    with o4:
        show_gt_contour = st.checkbox("Overlay GT Contour (Amber)", value=(gt_mask is not None), disabled=(gt_mask is None))

    overlay_rgb, contour_count = draw_contour_overlay(
        rgb,
        refined_mask,
        contour_color=(34, 211, 238),
        fill_color=(16, 185, 129),
        contour_thickness=thickness,
        fill_alpha=fill_alpha,
        draw_bounding_boxes=draw_boxes,
        draw_gt_contour=gt_mask if show_gt_contour else None,
    )

    st.session_state["active_final_mask"] = refined_mask
    st.session_state["active_overlay_rgb"] = overlay_rgb
    st.session_state["active_morph_steps"] = steps_applied

    raw_count, raw_px = count_components(raw_mask)
    ref_count, ref_px = count_components(refined_mask)

    v1, v2, v3 = st.columns(3)
    with v1:
        st.image(raw_mask, caption=f"Before · {raw_count} regions ({raw_px:,} px)", width="stretch")
    with v2:
        st.image(refined_mask, caption=f"After · {ref_count} regions ({ref_px:,} px)", width="stretch")
    with v3:
        st.image(overlay_rgb, caption=f"Boundary Overlay ({contour_count} contours)", width="stretch")

    if gt_mask is not None:
        m_before = compute_segmentation_metrics(raw_mask, gt_mask)
        m_after = compute_segmentation_metrics(refined_mask, gt_mask)
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Dice (Refined)", f"{m_after['dice']:.4f}", delta=f"{(m_after['dice'] - m_before['dice']):+.4f}")
        k2.metric("IoU (Refined)", f"{m_after['iou']:.4f}", delta=f"{(m_after['iou'] - m_before['iou']):+.4f}")
        k3.metric("Sensitivity", f"{m_after['sensitivity']:.4f}", delta=f"{(m_after['sensitivity'] - m_before['sensitivity']):+.4f}")
        k4.metric("Specificity", f"{m_after['specificity']:.4f}", delta=f"{(m_after['specificity'] - m_before['specificity']):+.4f}")

    st.caption("Applied steps: " + (" → ".join(steps_applied) if steps_applied else "None"))

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            "Download Refined Mask (PNG)",
            data=encode_image_png(refined_mask),
            file_name=f"{st.session_state['active_image_name']}_refined_mask.png",
            mime="image/png",
        )
    with d2:
        st.download_button(
            "Download Contour Overlay (PNG)",
            data=encode_image_png(overlay_rgb),
            file_name=f"{st.session_state['active_image_name']}_overlay.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
