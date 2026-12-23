# Page 9: Reports & Exports (PNG masks, overlays, CSVs, ReportLab PDF reports).

import os
import pandas as pd
import streamlit as st
from modules.dataset_analysis import inspect_dataset
from modules.feature_extraction import extract_all_features
from modules.preprocessing import preprocess_image
from modules.reporting import (
    dataframe_to_csv_bytes,
    generate_single_scan_pdf,
    generate_system_benchmark_pdf,
)
from utils.image_utils import encode_image_png
from utils.metrics import compute_segmentation_metrics
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    render_hero_banner,
)

st.set_page_config(page_title="Reports & Exports | LesionScope DIP", page_icon="📄", layout="wide")


def main():
    init_session_defaults()
    apply_dark_theme("Reports & Exports")

    render_hero_banner(
        badge="Module 9 · Deliverables & PDF Generation",
        title="Reports, Visual Artifacts & Data Exports",
        subtitle="Download binary segmentation masks, contour overlays, quantitative feature CSVs, evaluation benchmarks, and ReportLab PDF reports.",
    )

    # Single-scan export section
    st.markdown("### 1. Active Scan Exports")
    if st.session_state["active_image_rgb"] is None:
        st.info("Load and process a scan in **Image Acquisition** / **Lesion Segmentation** to generate single-scan exports.")
    else:
        rgb = st.session_state["active_image_rgb"]
        name = st.session_state["active_image_name"]
        final_mask = st.session_state["active_final_mask"]
        overlay_rgb = st.session_state["active_overlay_rgb"]
        gt_mask = st.session_state["active_gt_mask"]

        d1, d2, d3 = st.columns(3)
        with d1:
            if final_mask is not None:
                st.download_button(
                    "Download Binary Mask (PNG)",
                    data=encode_image_png(final_mask),
                    file_name=f"{name}_mask.png",
                    mime="image/png",
                    width="stretch",
                )
            else:
                st.caption("Run segmentation to export binary mask.")

        with d2:
            if overlay_rgb is not None:
                st.download_button(
                    "Download Contour Overlay (PNG)",
                    data=encode_image_png(overlay_rgb),
                    file_name=f"{name}_overlay.png",
                    mime="image/png",
                    width="stretch",
                )
            else:
                st.caption("Visit Morphology & Overlay to export overlay image.")

        with d3:
            if final_mask is not None:
                _, gray = preprocess_image(rgb, channel_mode=st.session_state["active_channel_mode"])
                feats, _ = extract_all_features(gray, final_mask, image_name=name)
                st.download_button(
                    "Download Lesion Features (CSV)",
                    data=dataframe_to_csv_bytes(pd.DataFrame([feats])),
                    file_name=f"{name}_features.csv",
                    mime="text/csv",
                    width="stretch",
                )
            else:
                st.caption("Run segmentation to export features CSV.")

        if final_mask is not None:
            seg_metrics = compute_segmentation_metrics(final_mask, gt_mask) if gt_mask is not None else None
            _, gray = preprocess_image(rgb, channel_mode=st.session_state["active_channel_mode"])
            feats, _ = extract_all_features(gray, final_mask, image_name=name)
            pdf_bytes = generate_single_scan_pdf(
                image_name=name,
                seg_method=st.session_state.get("active_seg_method") or "Otsu Automatic Thresholding",
                channel_mode=st.session_state.get("active_channel_mode", "Grayscale"),
                denoise_method=st.session_state.get("active_denoise_method", "None"),
                enhance_method=st.session_state.get("active_enhance_method", "None"),
                features_dict=feats,
                seg_metrics=seg_metrics,
                original_rgb=rgb,
                overlay_rgb=overlay_rgb if overlay_rgb is not None else rgb,
                mask_array=final_mask,
            )
            st.download_button(
                "Download Single-Scan Analysis Report (PDF)",
                data=pdf_bytes,
                file_name=f"{name}_analysis_report.pdf",
                mime="application/pdf",
                type="primary",
            )

    st.markdown("---")

    # System-level benchmark PDF & CSV exports
    st.markdown("### 2. System Benchmark Report & Dataset CSVs")
    report_pdf_path = os.path.join("reports", "System_Benchmark_Report.pdf")
    seg_csv_path = os.path.join("outputs", "segmentation_benchmark.csv")
    ml_csv_path = os.path.join("outputs", "classification_benchmark.csv")
    feat_csv_path = os.path.join("outputs", "dataset_features.csv")

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if os.path.isfile(report_pdf_path):
            with open(report_pdf_path, "rb") as fp:
                st.download_button(
                    "System Benchmark PDF",
                    data=fp.read(),
                    file_name="System_Benchmark_Report.pdf",
                    mime="application/pdf",
                    type="primary",
                    width="stretch",
                )
        else:
            st.caption("Benchmark PDF not generated yet.")

    with b2:
        if os.path.isfile(seg_csv_path):
            with open(seg_csv_path, "rb") as fp:
                st.download_button("Segmentation Benchmark CSV", data=fp.read(), file_name="segmentation_benchmark.csv", mime="text/csv", width="stretch")

    with b3:
        if os.path.isfile(ml_csv_path):
            with open(ml_csv_path, "rb") as fp:
                st.download_button("Classification Benchmark CSV", data=fp.read(), file_name="classification_benchmark.csv", mime="text/csv", width="stretch")

    with b4:
        if os.path.isfile(feat_csv_path):
            with open(feat_csv_path, "rb") as fp:
                st.download_button("All Lesion Features CSV", data=fp.read(), file_name="dataset_features.csv", mime="text/csv", width="stretch")

    if st.button("Regenerate System Benchmark PDF"):
        audit = inspect_dataset("Dataset")
        seg_df = pd.read_csv(seg_csv_path) if os.path.isfile(seg_csv_path) else None
        ml_df = pd.read_csv(ml_csv_path) if os.path.isfile(ml_csv_path) else None
        shots_dir = os.path.join("assets", "screenshots")
        shots = []
        if os.path.isdir(shots_dir):
            for fname in sorted(os.listdir(shots_dir)):
                if fname.lower().endswith(".png"):
                    shots.append(os.path.join(shots_dir, fname))
        generate_system_benchmark_pdf(
            report_pdf_path,
            dataset_audit=audit,
            seg_summary_df=seg_df,
            ml_results_df=ml_df,
            screenshot_paths=shots,
        )
        st.success(f"Regenerated `{report_pdf_path}`.")


if __name__ == "__main__":
    main()
