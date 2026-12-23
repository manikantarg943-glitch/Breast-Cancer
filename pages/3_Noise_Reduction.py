# Page 3: Speckle & Noise Reduction.

import pandas as pd
import streamlit as st
from modules.acquisition import load_manifest_record
from modules.dataset_analysis import inspect_dataset
from modules.denoising import DENOISE_METHODS, apply_denoising, compute_denoise_stats
from modules.preprocessing import preprocess_image
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    render_hero_banner,
)

st.set_page_config(page_title="Noise Reduction | LesionScope DIP", page_icon="🧹", layout="wide")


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
    apply_dark_theme("Noise Reduction")

    render_hero_banner(
        badge="Module 3 · Spatial Filtering",
        title="Speckle & Noise Reduction",
        subtitle="Suppress acquisition noise and fine texture clutter using Median, Gaussian, Bilateral, and Non-Local Means filters.",
    )

    if not _ensure_active_scan():
        return

    rgb = st.session_state["active_image_rgb"]
    channel_mode = st.session_state["active_channel_mode"]
    _, gray = preprocess_image(rgb, channel_mode=channel_mode)

    ctrl1, ctrl2, ctrl3 = st.columns(3)
    with ctrl1:
        method = st.selectbox("Filtering Method", DENOISE_METHODS, index=3)
    with ctrl2:
        kernel_size = st.slider("Kernel / Filter Diameter", min_value=3, max_value=15, value=5, step=2)
    with ctrl3:
        if method == "Bilateral Filter (Edge-Preserving)":
            sigma_color = st.slider("Sigma Color", min_value=10, max_value=150, value=45, step=5)
            sigma_space = st.slider("Sigma Space", min_value=10, max_value=150, value=45, step=5)
            nlm_h = 8
        elif method == "Non-Local Means Denoising":
            nlm_h = st.slider("Filter Strength (h)", min_value=2, max_value=25, value=8, step=1)
            sigma_color = 45
            sigma_space = 45
        else:
            sigma_color = 45
            sigma_space = 45
            nlm_h = 8
            st.caption("Uses odd kernel size for smoothing.")

    denoised_gray, latency_ms = apply_denoising(
        gray,
        method=method,
        kernel_size=kernel_size,
        sigma_color=sigma_color,
        sigma_space=sigma_space,
        nlm_h=nlm_h,
    )
    denoised_rgb, _ = apply_denoising(
        rgb,
        method=method,
        kernel_size=kernel_size,
        sigma_color=sigma_color,
        sigma_space=sigma_space,
        nlm_h=nlm_h,
    )

    stats = compute_denoise_stats(gray, denoised_gray)

    c1, c2 = st.columns(2)
    with c1:
        st.image(gray, caption=f"Before · {channel_mode}", width="stretch")
    with c2:
        st.image(denoised_gray, caption=f"After · {method} ({latency_ms} ms)", width="stretch")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Latency", f"{latency_ms} ms")
    k2.metric("Mean Abs. Diff", stats["mae"])
    k3.metric("PSNR vs Input", f"{stats['psnr_db']} dB")
    k4.metric("Std Dev Change", f"{stats['std_delta']:+.2f}")

    with st.expander("Preview Filtered RGB Image"):
        rc1, rc2 = st.columns(2)
        with rc1:
            st.image(rgb, caption="Original RGB", width="stretch")
        with rc2:
            st.image(denoised_rgb, caption=f"Filtered RGB ({method})", width="stretch")

    if st.button("Save Denoised Result to Active Pipeline", type="primary"):
        st.session_state["active_denoised_rgb"] = denoised_rgb
        st.session_state["active_denoised_gray"] = denoised_gray
        st.session_state["active_denoise_method"] = method
        st.success(f"Saved **{method}** output for downstream Contrast Enhancement & Segmentation.")

    st.dataframe(pd.DataFrame([stats]), width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
