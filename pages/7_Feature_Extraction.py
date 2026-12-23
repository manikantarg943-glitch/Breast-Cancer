# Page 7: Quantitative Lesion Feature Extraction & CSV Export.

import os
import pandas as pd
import streamlit as st
from modules.acquisition import load_manifest_record
from modules.dataset_analysis import inspect_dataset
from modules.feature_extraction import extract_all_features, extract_features_for_manifest
from modules.preprocessing import preprocess_image
from modules.reporting import dataframe_to_csv_bytes
from modules.segmentation import segment_image
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    render_hero_banner,
)

st.set_page_config(page_title="Feature Extraction | LesionScope DIP", page_icon="📐", layout="wide")


def _ensure_active_scan():
    if st.session_state["active_image_rgb"] is not None:
        return True
    st.warning("No scan is loaded yet.")
    audit = inspect_dataset("Dataset")
    if len(audit["manifest_df"]) > 0 and st.button("Load First Sample Scan"):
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
    apply_dark_theme("Feature Extraction")

    render_hero_banner(
        badge="Module 7 · Intensity, Shape & GLCM Texture",
        title="Quantitative Lesion Feature Extraction",
        subtitle="Extract intensity contrast, geometric shape descriptors, and GLCM texture signatures from segmented masks and export directly to CSV.",
    )

    tab_single, tab_batch = st.tabs(["Active Scan Features", "Dataset-Wide Feature Table"])

    with tab_single:
        if _ensure_active_scan():
            rgb = st.session_state["active_image_rgb"]
            channel_mode = st.session_state["active_channel_mode"]
            _, gray = preprocess_image(rgb, channel_mode=channel_mode)

            mask_choice = st.radio(
                "Mask to Measure",
                ["Active Refined/Predicted Mask", "Ground-Truth Mask (if available)"],
                horizontal=True,
            )

            if mask_choice.startswith("Ground-Truth") and st.session_state["active_gt_mask"] is not None:
                mask = st.session_state["active_gt_mask"]
                used_label = "Ground-Truth Mask"
            elif st.session_state["active_final_mask"] is not None:
                mask = st.session_state["active_final_mask"]
                used_label = "Refined Predicted Mask"
            elif st.session_state["active_raw_mask"] is not None:
                mask = st.session_state["active_raw_mask"]
                used_label = "Raw Predicted Mask"
            else:
                mask, _ = segment_image(gray, method="Otsu Automatic Thresholding", dark_objects=True)
                used_label = "Auto Otsu Mask"

            features, obj_df = extract_all_features(gray, mask, image_name=st.session_state["active_image_name"])
            st.session_state["active_features"] = features

            st.caption(f"Measuring **{used_label}** on `{st.session_state['active_image_name']}` ({channel_mode})")

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("Objects Found", features["object_count"])
            k2.metric("Total Area (%)", f"{features['area_pct']:.3f}%")
            k3.metric("Mean Circularity", f"{features['mean_circularity']:.3f}")
            k4.metric("GLCM Contrast", f"{features['glcm_contrast']:.3f}")
            k5.metric("GLCM Homogeneity", f"{features['glcm_homogeneity']:.3f}")

            feat_rows = [{"Feature": k, "Value": v} for k, v in features.items() if k != "image_name"]
            feat_table = pd.DataFrame(feat_rows)

            c_left, c_right = st.columns(2)
            with c_left:
                st.markdown("#### Summary Feature Vector")
                st.dataframe(feat_table, width="stretch", hide_index=True)
                st.download_button(
                    "Download Single-Scan Features (CSV)",
                    data=dataframe_to_csv_bytes(pd.DataFrame([features])),
                    file_name=f"{st.session_state['active_image_name']}_features.csv",
                    mime="text/csv",
                )
            with c_right:
                st.markdown("#### Per-Region Shape Table")
                if len(obj_df) > 0:
                    st.dataframe(obj_df, width="stretch", hide_index=True)
                    st.download_button(
                        "Download Per-Region Table (CSV)",
                        data=dataframe_to_csv_bytes(obj_df),
                        file_name=f"{st.session_state['active_image_name']}_regions.csv",
                        mime="text/csv",
                    )
                else:
                    st.info("No segmented objects detected in this mask.")

    with tab_batch:
        saved_path = os.path.join("outputs", "dataset_features.csv")
        if os.path.isfile(saved_path):
            st.success(f"Loaded pre-extracted feature table from `{saved_path}`.")
            batch_df = pd.read_csv(saved_path)
            st.dataframe(batch_df, width="stretch", hide_index=True)
            st.download_button(
                "Download Full Dataset Features (CSV)",
                data=dataframe_to_csv_bytes(batch_df),
                file_name="dataset_features.csv",
                mime="text/csv",
            )

        st.markdown("#### Recompute Features Across Dataset")
        mask_src = st.selectbox("Mask Source", ["ground_truth", "predicted"], index=0)
        if st.button("Extract Features for All Dataset Images", type="primary"):
            audit = inspect_dataset("Dataset")
            if len(audit["manifest_df"]) == 0:
                st.error("No dataset images available.")
            else:
                with st.spinner("Extracting intensity, shape, and GLCM texture features..."):
                    new_df = extract_features_for_manifest(audit["manifest_df"], mask_source=mask_src)
                    os.makedirs("outputs", exist_ok=True)
                    new_df.to_csv(saved_path, index=False)
                st.success(f"Saved {len(new_df)} feature rows to `{saved_path}`.")
                st.dataframe(new_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
