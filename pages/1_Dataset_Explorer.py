# Page 1: Dataset Explorer & Integrity Audit.

import pandas as pd
import streamlit as st
from modules.acquisition import load_manifest_record
from modules.dataset_analysis import inspect_dataset
from utils.image_utils import load_image_rgb, load_mask_binary
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    make_bar_chart,
    render_hero_banner,
)

st.set_page_config(page_title="Dataset Explorer | LesionScope DIP", page_icon="🗂️", layout="wide")


@st.cache_data(show_spinner=False)
def get_audit():
    return inspect_dataset("Dataset")


def main():
    init_session_defaults()
    apply_dark_theme("Dataset Explorer")

    render_hero_banner(
        badge="Module 1 · Read-Only Audit",
        title="Dataset Explorer & Integrity Verification",
        subtitle="Real-time read-only inspection of formats, dimensions, channels, SHA-256 duplicates, ground-truth mask pairing, and diagnosis labels.",
    )

    audit = get_audit()
    if not audit["exists"]:
        st.error("Dataset directory not found. Place images inside `Dataset/` or `samples/`.")
        return

    st.info(f"**Active Data Source:** {audit['source_label']} &nbsp;|&nbsp; **Folder:** `{audit['root']}`")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Valid Images", audit["total_images"])
    m2.metric("Valid Masks", audit["total_masks"])
    m3.metric("Matched Pairs", audit["matched_pairs"])
    m4.metric("Dimension Mismatches", len(audit["dimension_mismatches"]))

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("XML Sidecars (Img / Mask)", f"{audit['sidecar_count_images']} / {audit['sidecar_count_masks']}")
    m6.metric("Corrupted Images / Masks", f"{len(audit['corrupted_images'])} / {len(audit['corrupted_masks'])}")
    m7.metric("SHA-256 Duplicates", f"{len(audit['duplicate_images'])} / {len(audit['duplicate_masks'])}")
    m8.metric("Empty Masks", audit["empty_masks"])

    st.markdown("### Format, Dimension & Channel Breakdown")
    c1, c2, c3 = st.columns(3)
    with c1:
        fmt_df = pd.DataFrame([{"Format": k, "Count": v} for k, v in audit["format_counts"].items()])
        st.plotly_chart(make_bar_chart(fmt_df, "Format", "Count", "Image File Formats"), width="stretch")
    with c2:
        dim_df = pd.DataFrame([{"Dimensions": k, "Count": v} for k, v in audit["dimension_counts"].items()])
        st.plotly_chart(make_bar_chart(dim_df, "Dimensions", "Count", "Image Dimensions (WxH)"), width="stretch")
    with c3:
        mode_df = pd.DataFrame([{"Mode": k, "Count": v} for k, v in audit["mode_counts"].items()])
        st.plotly_chart(make_bar_chart(mode_df, "Mode", "Count", "Color Modes"), width="stretch")

    manifest_df = audit["manifest_df"]
    if len(manifest_df) == 0:
        return

    st.markdown("### Sample Gallery Preview")
    filter_col1, filter_col2 = st.columns(2)
    class_options = ["All"] + sorted(manifest_df["class_label"].unique().tolist())
    with filter_col1:
        selected_class = st.selectbox("Filter by Diagnosis Label", class_options)
    with filter_col2:
        max_preview = st.slider("Number of preview pairs", min_value=2, max_value=min(12, len(manifest_df)), value=min(6, len(manifest_df)))

    filtered_df = manifest_df.copy()
    if selected_class != "All":
        filtered_df = filtered_df[filtered_df["class_label"] == selected_class]
    filtered_df = filtered_df.head(max_preview).reset_index(drop=True)

    cols_per_row = 3
    for row_start in range(0, len(filtered_df), cols_per_row):
        row_cols = st.columns(cols_per_row)
        for offset in range(cols_per_row):
            idx = row_start + offset
            if idx >= len(filtered_df):
                break
            rec = filtered_df.iloc[idx]
            with row_cols[offset]:
                rgb = load_image_rgb(rec["image_path"])
                st.image(rgb, caption=f"{rec['image_filename']} ({rec['class_label']})", width="stretch")
                if bool(rec["has_mask"]):
                    with st.expander("View Ground-Truth Mask"):
                        msk = load_mask_binary(rec["mask_path"])
                        st.image(msk, caption=f"GT Mask · FG: {rec['mask_fg_pct']}%", width="stretch")
                if st.button("Load into Workspace", key=f"load_gal_{idx}"):
                    loaded = load_manifest_record(rec)
                    st.session_state["active_image_rgb"] = loaded["image_rgb"]
                    st.session_state["active_image_name"] = loaded["image_name"]
                    st.session_state["active_gt_mask"] = loaded["gt_mask"]
                    st.session_state["active_class_label"] = loaded["class_label"]
                    st.session_state["active_slide_id"] = loaded["slide_id"]
                    st.session_state["active_denoised_rgb"] = None
                    st.session_state["active_enhanced_gray"] = None
                    st.session_state["active_raw_mask"] = None
                    st.session_state["active_final_mask"] = None
                    st.session_state["active_overlay_rgb"] = None
                    st.success(f"Loaded **{loaded['image_name']}** into active workspace!")

    st.markdown("### Full Paired Manifest")
    display_cols = [
        "image_filename", "mask_filename", "class_label", "slide_id",
        "format", "dimensions", "mode", "size_kb", "mask_fg_pct",
    ]
    st.dataframe(manifest_df[display_cols], width="stretch", hide_index=True)

    st.download_button(
        label="Download Manifest CSV",
        data=manifest_df.to_csv(index=False).encode("utf-8"),
        file_name="dataset_manifest.csv",
        mime="text/csv",
    )


if __name__ == "__main__":
    main()
