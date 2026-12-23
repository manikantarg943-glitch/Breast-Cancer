# Page 2: Image Acquisition (upload with binary header validation + sample loader).

import pandas as pd
import streamlit as st
from modules.acquisition import (
    load_manifest_record,
    validate_and_load_mask_upload,
    validate_and_load_upload,
)
from modules.dataset_analysis import inspect_dataset
from modules.preprocessing import CHANNEL_OPTIONS, compute_intensity_stats, preprocess_image
from utils.visualizations import (
    apply_dark_theme,
    init_session_defaults,
    render_hero_banner,
)

st.set_page_config(page_title="Image Acquisition | LesionScope DIP", page_icon="📥", layout="wide")


@st.cache_data(show_spinner=False)
def get_audit():
    return inspect_dataset("Dataset")


def _reset_downstream_state():
    st.session_state["active_denoised_rgb"] = None
    st.session_state["active_denoised_gray"] = None
    st.session_state["active_denoise_method"] = "None"
    st.session_state["active_enhanced_gray"] = None
    st.session_state["active_enhance_method"] = "None"
    st.session_state["active_raw_mask"] = None
    st.session_state["active_final_mask"] = None
    st.session_state["active_overlay_rgb"] = None
    st.session_state["active_features"] = None


def main():
    init_session_defaults()
    apply_dark_theme("Image Acquisition")

    render_hero_banner(
        badge="Module 2 · Input & Validation",
        title="Medical Scan Acquisition & Binary Header Validation",
        subtitle="Upload single or multiple scans (JPG, JPEG, PNG, BMP, TIFF) with strict Pillow header checks, or load paired samples directly.",
    )

    tab_dataset, tab_upload = st.tabs(["Load from Dataset / Samples", "Upload Custom Scans"])

    with tab_dataset:
        audit = get_audit()
        manifest_df = audit["manifest_df"]
        if len(manifest_df) == 0:
            st.warning("No local dataset or sample images detected.")
        else:
            options = manifest_df["image_filename"].tolist()
            selected_name = st.selectbox("Choose a scan from " + audit["source_label"], options)
            rec = manifest_df[manifest_df["image_filename"] == selected_name].iloc[0]

            col_info, col_btn = st.columns([3, 1])
            with col_info:
                st.write(
                    f"**Class:** `{rec['class_label']}` &nbsp;|&nbsp; "
                    f"**Slide:** `{rec['slide_id']}` &nbsp;|&nbsp; "
                    f"**Dimensions:** `{rec['dimensions']}` &nbsp;|&nbsp; "
                    f"**Mask Available:** `{'Yes' if rec['has_mask'] else 'No'}`"
                )
            with col_btn:
                if st.button("Load Selected Scan", type="primary", width="stretch"):
                    loaded = load_manifest_record(rec)
                    st.session_state["active_image_rgb"] = loaded["image_rgb"]
                    st.session_state["active_image_name"] = loaded["image_name"]
                    st.session_state["active_gt_mask"] = loaded["gt_mask"]
                    st.session_state["active_class_label"] = loaded["class_label"]
                    st.session_state["active_slide_id"] = loaded["slide_id"]
                    _reset_downstream_state()
                    st.success(f"Loaded **{loaded['image_name']}**.")

    with tab_upload:
        uploaded_files = st.file_uploader(
            "Upload one or more scan images",
            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
        )
        optional_mask = st.file_uploader(
            "Optional: Upload a matching ground-truth binary mask (for single-scan evaluation)",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            accept_multiple_files=False,
        )

        if uploaded_files:
            validation_rows = []
            valid_items = []

            for up_file in uploaded_files:
                img_rgb, meta = validate_and_load_upload(up_file)
                validation_rows.append({
                    "Filename": meta["filename"],
                    "Status": "VALID" if meta["valid"] else "REJECTED",
                    "Format": meta["format"] or "-",
                    "Size (WxH)": f"{meta['width']}x{meta['height']}" if meta["valid"] else "-",
                    "Mode": meta["mode"] or "-",
                    "Bytes": meta["size_bytes"],
                    "Message": "OK" if meta["valid"] else meta["error"],
                })
                if meta["valid"]:
                    valid_items.append((meta["filename"], img_rgb))

            st.dataframe(pd.DataFrame(validation_rows), width="stretch", hide_index=True)

            if len(valid_items) > 0:
                st.session_state["acquired_batch"] = valid_items
                pick_names = [item[0] for item in valid_items]
                chosen_upload = st.selectbox("Select validated upload as Active Scan", pick_names)
                if st.button("Activate Uploaded Scan", type="primary"):
                    for name, arr in valid_items:
                        if name == chosen_upload:
                            gt_mask = None
                            if optional_mask is not None:
                                m_arr, m_meta = validate_and_load_mask_upload(optional_mask, expected_shape=arr.shape[:2])
                                if m_meta["valid"]:
                                    gt_mask = m_arr
                                else:
                                    st.warning(f"Mask rejected: {m_meta['error']}")
                            st.session_state["active_image_rgb"] = arr
                            st.session_state["active_image_name"] = name
                            st.session_state["active_gt_mask"] = gt_mask
                            st.session_state["active_class_label"] = "Uploaded"
                            st.session_state["active_slide_id"] = "upload"
                            _reset_downstream_state()
                            st.success(f"Activated **{name}**.")
                            break

    # Active Scan Preview + Channel Selection
    st.markdown("---")
    if st.session_state["active_image_rgb"] is None:
        st.info("Select a scan above to inspect channels and intensity statistics.")
        return

    rgb = st.session_state["active_image_rgb"]
    gt = st.session_state["active_gt_mask"]

    st.markdown(f"### Active Scan Preview: `{st.session_state['active_image_name']}`")
    channel_mode = st.selectbox(
        "Analysis Channel for Segmentation",
        CHANNEL_OPTIONS,
        index=CHANNEL_OPTIONS.index(st.session_state["active_channel_mode"])
        if st.session_state["active_channel_mode"] in CHANNEL_OPTIONS
        else 0,
    )
    st.session_state["active_channel_mode"] = channel_mode

    _, channel_img = preprocess_image(rgb, channel_mode=channel_mode)

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        st.image(rgb, caption="Original RGB Scan", width="stretch")
    with col_b:
        st.image(channel_img, caption=f"Analysis Channel: {channel_mode}", width="stretch")
    with col_c:
        if gt is not None:
            st.image(gt, caption="Ground-Truth Binary Mask", width="stretch")
        else:
            st.info("No ground-truth mask attached to this scan.")

    stats_df = pd.DataFrame([
        {"View": "Original RGB", **compute_intensity_stats(rgb)},
        {"View": channel_mode, **compute_intensity_stats(channel_img)},
    ])
    st.dataframe(stats_df, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()
