# Page 8: Segmentation Benchmark & Leakage-Free Classical ML Classification.

import os
import pandas as pd
import plotly.express as px
import streamlit as st
from modules.classification import run_pca_kmeans_exploration, train_and_compare_models
from modules.dataset_analysis import inspect_dataset
from modules.evaluation import BENCHMARK_METHODS, evaluate_dataset_segmentation
from modules.feature_extraction import extract_features_for_manifest
from modules.reporting import dataframe_to_csv_bytes
from utils.visualizations import (
    apply_dark_theme,
    apply_plotly_dark,
    init_session_defaults,
    make_bar_chart,
    make_confusion_matrix_figure,
    render_hero_banner,
)

st.set_page_config(page_title="Evaluation & ML | LesionScope DIP", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def get_audit():
    return inspect_dataset("Dataset")


def main():
    init_session_defaults()
    apply_dark_theme("Evaluation & ML")

    render_hero_banner(
        badge="Module 8 · Real Ground-Truth Metrics & Statistical ML",
        title="Segmentation Benchmark & Classical ML Evaluation",
        subtitle="Evaluate classical segmentation against real ground-truth masks and compare leakage-free scikit-learn classifiers (KNN, SVM, Decision Tree, Random Forest).",
    )

    audit = get_audit()
    manifest_df = audit["manifest_df"]

    tab_seg, tab_ml, tab_unsup = st.tabs([
        "Segmentation Benchmark",
        "Classical ML Classification",
        "PCA & K-Means Exploration",
    ])

    with tab_seg:
        if audit["has_masks"]:
            st.success(
                f"Verified **{audit['matched_pairs']} real paired ground-truth masks** found in `{audit['root']}`. "
                "Computing exact pixel-level Dice, IoU (Jaccard), Pixel Accuracy, Sensitivity, and Specificity."
            )
        else:
            st.warning(
                "No ground-truth masks found. Showing unsupervised metrics only (foreground area %, boundary contrast, latency ms)."
            )

        seg_csv_path = os.path.join("outputs", "segmentation_benchmark.csv")
        if os.path.isfile(seg_csv_path):
            st.markdown("#### Saved Benchmark Results")
            saved_seg_df = pd.read_csv(seg_csv_path)
            st.dataframe(saved_seg_df, width="stretch", hide_index=True)

            if "Mean Dice" in saved_seg_df.columns:
                fig_dice = make_bar_chart(
                    saved_seg_df,
                    "Method",
                    "Mean Dice",
                    "Mean Dice Similarity Coefficient by Method",
                    color_discrete_sequence=["#22d3ee"],
                )
                fig_dice.update_layout(xaxis_tickangle=-25, yaxis_range=[0, 1.0])
                st.plotly_chart(fig_dice, width="stretch")

            st.download_button(
                "Download Segmentation Benchmark CSV",
                data=dataframe_to_csv_bytes(saved_seg_df),
                file_name="segmentation_benchmark.csv",
                mime="text/csv",
            )

        st.markdown("#### Run Live Segmentation Benchmark")
        col_m1, col_m2, col_m3 = st.columns(3)
        with col_m1:
            selected_methods = st.multiselect("Methods to Benchmark", BENCHMARK_METHODS, default=BENCHMARK_METHODS[:5])
        with col_m2:
            max_imgs = st.slider("Images to Evaluate", min_value=2, max_value=max(2, len(manifest_df)), value=min(12, len(manifest_df)))
        with col_m3:
            apply_morph = st.checkbox("Apply Morphological Cleanup", value=True)

        if st.button("Run Benchmark Now", type="primary"):
            if len(selected_methods) == 0:
                st.warning("Select at least one method.")
            else:
                bar = st.progress(0.0, text="Starting benchmark...")

                def on_progress(frac, msg):
                    bar.progress(min(1.0, float(frac)), text=msg)

                summary_df, details_df, _ = evaluate_dataset_segmentation(
                    manifest_df,
                    methods=selected_methods,
                    apply_postproc=apply_morph,
                    max_images=max_imgs,
                    progress_callback=on_progress,
                )
                bar.empty()
                st.dataframe(summary_df, width="stretch", hide_index=True)
                st.download_button(
                    "Download Per-Image Results CSV",
                    data=dataframe_to_csv_bytes(details_df),
                    file_name="segmentation_per_image_details.csv",
                    mime="text/csv",
                )

    with tab_ml:
        if not audit["has_labels"]:
            st.warning("No diagnosis class labels detected. Use the **PCA & K-Means Exploration** tab instead.")
        else:
            st.info(
                f"Detected real classes: **{audit['class_counts']}** across **{len(audit['slide_counts'])}** slide groups. "
                "Every model uses `Pipeline([StandardScaler(), estimator])` to prevent scaling leakage."
            )

            feat_path = os.path.join("outputs", "dataset_features.csv")
            ml_csv_path = os.path.join("outputs", "classification_benchmark.csv")

            if os.path.isfile(ml_csv_path):
                st.markdown("#### Saved ML Benchmark Table")
                saved_ml_df = pd.read_csv(ml_csv_path)
                st.dataframe(saved_ml_df, width="stretch", hide_index=True)
                fig_ml = make_bar_chart(
                    saved_ml_df,
                    "Model",
                    "F1-Score",
                    "Classifier Comparison (Weighted F1-Score)",
                    color_col="Model",
                )
                fig_ml.update_layout(yaxis_range=[0, 1.05])
                st.plotly_chart(fig_ml, width="stretch")

            st.markdown("#### Train & Evaluate Models Live")
            split_mode = st.selectbox(
                "Validation Split Strategy",
                ["GroupShuffleSplit (Slide-Level)", "Stratified Random Split"],
                index=0,
            )
            test_pct = st.slider("Test Set Proportion", 0.20, 0.40, 0.25, 0.05)

            if st.button("Train & Compare KNN, SVM, Decision Tree & Random Forest", type="primary"):
                if os.path.isfile(feat_path):
                    features_df = pd.read_csv(feat_path)
                else:
                    with st.spinner("Extracting lesion features first..."):
                        features_df = extract_features_for_manifest(manifest_df, mask_source="ground_truth")
                        os.makedirs("outputs", exist_ok=True)
                        features_df.to_csv(feat_path, index=False)

                res = train_and_compare_models(features_df, split_mode=split_mode, test_size=test_pct, save_dir="models")
                st.success(f"Best model: **{res['best_model_name']}** · {res['split_note']}")
                st.dataframe(res["results_df"], width="stretch", hide_index=True)

                cm_cols = st.columns(2)
                idx = 0
                for model_name, cm in res["confusion_matrices"].items():
                    with cm_cols[idx % 2]:
                        fig_cm = make_confusion_matrix_figure(cm, res["class_names"], title=f"{model_name} Confusion Matrix")
                        st.plotly_chart(fig_cm, width="stretch")
                    idx += 1

    with tab_unsup:
        feat_path = os.path.join("outputs", "dataset_features.csv")
        if not os.path.isfile(feat_path):
            st.info("Extract dataset features in **Feature Extraction** first to run PCA & K-Means exploration.")
        else:
            features_df = pd.read_csv(feat_path)
            n_clusters = st.slider("Number of K-Means Clusters", 2, 5, 2, 1)
            pca_df, explained = run_pca_kmeans_exploration(features_df, n_clusters=n_clusters)
            st.caption(f"PCA explained variance: PC1 = **{explained[0]}%**, PC2 = **{explained[1]}%**")

            fig_pca = px.scatter(
                pca_df,
                x="PC1",
                y="PC2",
                color="Cluster",
                symbol="class_label",
                hover_data=["image_name", "class_label"],
                color_discrete_sequence=["#22d3ee", "#f87171", "#34d399", "#fbbf24", "#a78bfa"],
            )
            st.plotly_chart(apply_plotly_dark(fig_pca, "2D PCA Feature Space with K-Means Clusters"), width="stretch")


if __name__ == "__main__":
    main()
