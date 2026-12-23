# Main Streamlit Dashboard: Intelligent Breast Cancer Segmentation and Lesion Analysis System.

import os
import pandas as pd
import streamlit as st
from modules.dataset_analysis import inspect_dataset
from modules.reporting import load_run_history
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    make_bar_chart,
    render_hero_banner,
    render_kpi_card,
)

st.set_page_config(
    page_title="LesionScope DIP | Breast Cancer Analysis",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_cached_audit():
    # Cache dataset inspection for snappy dashboard navigation
    return inspect_dataset("Dataset")


def main():
    init_session_defaults()
    apply_dark_theme("Main Dashboard")

    render_hero_banner(
        badge="Classical DIP & Quantitative Analytics",
        title="Intelligent Breast Cancer Segmentation & Lesion Analysis System",
        subtitle=(
            "Standalone research and visualization platform combining classical Digital Image Processing "
            "segmentation, morphological refinement, GLCM/shape feature extraction, and leakage-free "
            "statistical classification."
        ),
    )

    audit = get_cached_audit()

    if not audit["exists"]:
        st.error(
            "Neither `Dataset/` nor `samples/` was found in the project directory. "
            "You can still upload scans directly in **Image Acquisition**."
        )
        return

    # Top KPI summary row
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_kpi_card("Valid Scan Images", str(audit["total_images"]), audit["source_label"])
    with col2:
        render_kpi_card("Ground-Truth Masks", str(audit["total_masks"]), f"{audit['matched_pairs']} matched pairs")
    with col3:
        class_text = f"{len(audit['class_counts'])} classes" if audit["has_labels"] else "Unlabeled"
        render_kpi_card("Diagnosis Labels", class_text, "Benign / Malignant" if audit["has_labels"] else "No labels found")
    with col4:
        corrupt_total = len(audit["corrupted_images"]) + len(audit["corrupted_masks"])
        dup_total = len(audit["duplicate_images"]) + len(audit["duplicate_masks"])
        render_kpi_card("Integrity Issues", f"{corrupt_total} / {dup_total}", "Corrupted / SHA-256 Dups")
    with col5:
        fg_stats = audit["mask_fg_stats"]
        fg_note = f"Range {fg_stats.get('min', 0)}% - {fg_stats.get('max', 0)}%" if fg_stats else "N/A"
        fg_val = f"{fg_stats.get('median', 0)}%" if fg_stats else "N/A"
        render_kpi_card("Median Mask Area", fg_val, fg_note)

    st.markdown("")

    # Overview charts
    chart_left, chart_right = st.columns(2)
    with chart_left:
        if len(audit["class_counts"]) > 0:
            cls_df = pd.DataFrame([
                {"Class": k, "Images": v} for k, v in sorted(audit["class_counts"].items())
            ])
            fig_cls = make_bar_chart(
                cls_df,
                "Class",
                "Images",
                "Diagnosis Class Distribution",
                color_col="Class",
                color_discrete_sequence=["#22d3ee", "#f87171", "#34d399"],
            )
            st.plotly_chart(fig_cls, width="stretch")

    with chart_right:
        if len(audit["slide_counts"]) > 0:
            slide_df = pd.DataFrame([
                {"Slide Group": k, "Images": v} for k, v in sorted(audit["slide_counts"].items())
            ])
            fig_slide = make_bar_chart(
                slide_df,
                "Slide Group",
                "Images",
                "Images per TMA Slide Group",
                color_discrete_sequence=["#38bdf8"],
            )
            fig_slide.update_layout(xaxis_tickangle=-30)
            st.plotly_chart(fig_slide, width="stretch")

    # Pre-computed benchmark snapshot if available
    bench_csv = os.path.join("outputs", "segmentation_benchmark.csv")
    ml_csv = os.path.join("outputs", "classification_benchmark.csv")

    if os.path.isfile(bench_csv) or os.path.isfile(ml_csv):
        st.markdown("### Saved Benchmark Snapshots")
        snap_left, snap_right = st.columns(2)
        with snap_left:
            if os.path.isfile(bench_csv):
                st.caption("Classical Segmentation vs. Real Ground-Truth Masks")
                bench_df = pd.read_csv(bench_csv)
                st.dataframe(bench_df, width="stretch", hide_index=True)
        with snap_right:
            if os.path.isfile(ml_csv):
                st.caption("Classical ML Classifier Comparison (Leakage-Free Pipeline)")
                ml_df = pd.read_csv(ml_csv)
                st.dataframe(ml_df, width="stretch", hide_index=True)

    # Capabilities & Workflow Roadmap
    st.markdown("### Analysis Workflow Modules")
    wf_cols = st.columns(3)
    with wf_cols[0]:
        st.markdown(
            """
            <div class="section-card">
                <strong>1. Data & Pre-Processing</strong><br/>
                • Dataset Explorer & Audit<br/>
                • Image Acquisition & Validation<br/>
                • Noise Reduction (Median, Gaussian, Bilateral, NLM)<br/>
                • Contrast Enhancement (CLAHE, HE, Gamma, Invert)
            </div>
            """,
            unsafe_allow_html=True,
        )
    with wf_cols[1]:
        st.markdown(
            """
            <div class="section-card">
                <strong>2. Segmentation & Morphology</strong><br/>
                • Global, Inverse & Otsu Thresholding<br/>
                • Adaptive Mean / Gaussian Thresholding<br/>
                • K-Means Clustering (K = 2, 3, 4)<br/>
                • Watershed & Active Contour (Chan-Vese)
            </div>
            """,
            unsafe_allow_html=True,
        )
    with wf_cols[2]:
        st.markdown(
            """
            <div class="section-card">
                <strong>3. Quantification & Reporting</strong><br/>
                • Morphological Cleanup & Contour Overlays<br/>
                • Intensity, Shape & GLCM Texture Features<br/>
                • Ground-Truth Dice/IoU & Classical ML<br/>
                • Downloadable PNG, CSV & ReportLab PDF
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Recent run history
    st.markdown("### Recent Analysis Run History")
    history = load_run_history()
    if len(history) == 0:
        st.info("No interactive runs recorded yet. Process a scan in **Lesion Segmentation** or **Reports & Exports**.")
    else:
        hist_df = pd.DataFrame(history)
        st.dataframe(hist_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
