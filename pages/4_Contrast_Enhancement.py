# Page 4: Contrast Enhancement & Intensity Histograms.

import streamlit as st
from modules.acquisition import load_manifest_record
from modules.contrast_enhancement import ENHANCE_METHODS, apply_contrast_enhancement
from modules.dataset_analysis import inspect_dataset
from modules.preprocessing import preprocess_image
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    make_histogram_figure,
    render_hero_banner,
)

st.set_page_config(page_title="Contrast Enhancement | LesionScope DIP", page_icon="🌗", layout="wide")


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
    apply_dark_theme("Contrast Enhancement")

    render_hero_banner(
        badge="Module 4 · Histogram & Intensity Mapping",
        title="Contrast Enhancement & Histogram Analysis",
        subtitle="Improve separation between lesions/nuclei and surrounding tissue using CLAHE, Global Histogram Equalization, Gamma, and Inversion.",
    )

    if not _ensure_active_scan():
        return

    rgb = st.session_state["active_image_rgb"]
    channel_mode = st.session_state["active_channel_mode"]
    if st.session_state["active_denoised_gray"] is not None:
        input_gray = st.session_state["active_denoised_gray"]
        input_rgb = st.session_state["active_denoised_rgb"] if st.session_state["active_denoised_rgb"] is not None else rgb
        source_note = f"Using denoised input ({st.session_state['active_denoise_method']})"
    else:
        _, input_gray = preprocess_image(rgb, channel_mode=channel_mode)
        input_rgb = rgb
        source_note = f"Using raw channel ({channel_mode})"

    st.caption(source_note)

    c_ctrl1, c_ctrl2, c_ctrl3 = st.columns(3)
    with c_ctrl1:
        method = st.selectbox("Enhancement Method", ENHANCE_METHODS, index=1)
    with c_ctrl2:
        clip_limit = st.slider("CLAHE Clip Limit", min_value=0.5, max_value=8.0, value=2.0, step=0.5)
    with c_ctrl3:
        if method == "CLAHE (Adaptive Histogram Eq.)":
            tile_grid = st.slider("CLAHE Tile Grid Size", min_value=4, max_value=16, value=8, step=2)
            gamma = 1.0
        elif method == "Gamma Correction":
            gamma = st.slider("Gamma Value", min_value=0.3, max_value=3.0, value=1.2, step=0.1)
            tile_grid = 8
        else:
            tile_grid = 8
            gamma = 1.0
            st.caption("No extra tuning required.")

    enhanced_gray, latency_ms = apply_contrast_enhancement(
        input_gray, method=method, clip_limit=clip_limit, tile_grid=tile_grid, gamma=gamma
    )
    enhanced_rgb, _ = apply_contrast_enhancement(
        input_rgb, method=method, clip_limit=clip_limit, tile_grid=tile_grid, gamma=gamma
    )

    view_mode = st.radio("Histogram / Preview Mode", ["Analysis Channel (Grayscale)", "RGB Color Scan"], horizontal=True)

    col_left, col_right = st.columns(2)
    if view_mode == "Analysis Channel (Grayscale)":
        with col_left:
            st.image(input_gray, caption="Before Enhancement", width="stretch")
            st.plotly_chart(make_histogram_figure(input_gray, "Before · Intensity Histogram"), width="stretch")
        with col_right:
            st.image(enhanced_gray, caption=f"After · {method} ({latency_ms} ms)", width="stretch")
            st.plotly_chart(make_histogram_figure(enhanced_gray, "After · Intensity Histogram"), width="stretch")
    else:
        with col_left:
            st.image(input_rgb, caption="Before Enhancement (RGB)", width="stretch")
            st.plotly_chart(make_histogram_figure(input_rgb, "Before · RGB Histograms"), width="stretch")
        with col_right:
            st.image(enhanced_rgb, caption=f"After · {method} (RGB)", width="stretch")
            st.plotly_chart(make_histogram_figure(enhanced_rgb, "After · RGB Histograms"), width="stretch")

    if st.button("Save Enhanced Channel to Active Pipeline", type="primary"):
        st.session_state["active_enhanced_gray"] = enhanced_gray
        st.session_state["active_enhance_method"] = method
        st.success(f"Saved **{method}** output for Lesion Segmentation.")


if __name__ == "__main__":
    main()
