# Image acquisition module: validated uploads and dataset/sample pair loaders.

from utils.image_utils import load_image_rgb, load_mask_binary
from utils.validators import validate_image_bytes


def validate_and_load_upload(uploaded_file):
    # Read a Streamlit UploadedFile, validate its binary header, and decode RGB array
    raw_bytes = uploaded_file.getvalue()
    result = validate_image_bytes(raw_bytes, uploaded_file.name)
    if not result["valid"]:
        return None, result

    image_rgb = load_image_rgb(raw_bytes)
    result["shape"] = image_rgb.shape
    return image_rgb, result


def validate_and_load_mask_upload(uploaded_file, expected_shape=None):
    # Validate an optional uploaded ground-truth binary mask
    raw_bytes = uploaded_file.getvalue()
    result = validate_image_bytes(raw_bytes, uploaded_file.name)
    if not result["valid"]:
        return None, result

    mask_bin = load_mask_binary(raw_bytes)
    if expected_shape is not None:
        if mask_bin.shape[0] != expected_shape[0] or mask_bin.shape[1] != expected_shape[1]:
            result["valid"] = False
            result["error"] = (
                f"Mask size {mask_bin.shape[1]}x{mask_bin.shape[0]} does not match "
                f"scan size {expected_shape[1]}x{expected_shape[0]}."
            )
            return None, result

    return mask_bin, result


def load_manifest_record(row):
    # Load an RGB scan and optional matching ground-truth mask from a manifest row
    image_rgb = load_image_rgb(row["image_path"])
    gt_mask = None
    mask_path = str(row.get("mask_path", "") or "")
    if mask_path:
        gt_mask = load_mask_binary(mask_path)

    return {
        "image_rgb": image_rgb,
        "gt_mask": gt_mask,
        "image_name": row["image_filename"],
        "class_label": row.get("class_label", "Unknown"),
        "slide_id": row.get("slide_id", ""),
    }
