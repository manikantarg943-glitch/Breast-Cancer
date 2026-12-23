# Input validation helpers for uploaded scans, binary masks, and filenames.

import io
import os
import re
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MIN_IMAGE_DIM = 16
MAX_IMAGE_DIM = 8192


def sanitize_filename(filename):
    # Remove unsafe path characters and keep a clean file name
    base_name = os.path.basename(str(filename))
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", base_name)
    cleaned = cleaned.strip("._")
    if len(cleaned) == 0:
        return "scan_output.png"
    return cleaned


def has_allowed_extension(filename):
    # Check whether the file extension is a supported medical image format
    extension = os.path.splitext(str(filename))[1].lower()
    return extension in ALLOWED_EXTENSIONS


def validate_image_bytes(raw_bytes, filename):
    # Validate an uploaded image using extension, size, and Pillow binary header checks
    info = {
        "valid": False,
        "filename": sanitize_filename(filename),
        "extension": os.path.splitext(str(filename))[1].lower(),
        "format": "",
        "width": 0,
        "height": 0,
        "mode": "",
        "size_bytes": len(raw_bytes) if raw_bytes is not None else 0,
        "error": "",
    }

    if raw_bytes is None or len(raw_bytes) == 0:
        info["error"] = "File is empty (0 bytes)."
        return info

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        limit_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        info["error"] = f"File exceeds maximum allowed size of {limit_mb:.0f} MB."
        return info

    if not has_allowed_extension(filename):
        allowed_text = ", ".join(sorted(ALLOWED_EXTENSIONS))
        info["error"] = f"Unsupported extension '{info['extension']}'. Allowed: {allowed_text}."
        return info

    try:
        # First verify header integrity without decoding full raster
        buffer = io.BytesIO(raw_bytes)
        with Image.open(buffer) as img:
            img_format = str(img.format or "").upper()
            width, height = img.size
            mode = str(img.mode)
            img.verify()

        # Re-open and decode pixel data to catch truncated files
        buffer2 = io.BytesIO(raw_bytes)
        with Image.open(buffer2) as img2:
            img2.load()

        if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
            info["error"] = f"Image dimensions ({width}x{height}) are too small (min {MIN_IMAGE_DIM}px)."
            return info

        if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
            info["error"] = f"Image dimensions ({width}x{height}) exceed limit ({MAX_IMAGE_DIM}px)."
            return info

        info["valid"] = True
        info["format"] = img_format
        info["width"] = int(width)
        info["height"] = int(height)
        info["mode"] = mode
        return info

    except (UnidentifiedImageError, OSError, ValueError) as exc:
        info["error"] = f"Corrupted or invalid image header: {exc}"
        return info


def validate_image_file(file_path):
    # Validate an image stored on disk
    if not os.path.isfile(file_path):
        return {
            "valid": False,
            "filename": os.path.basename(file_path),
            "extension": os.path.splitext(file_path)[1].lower(),
            "format": "",
            "width": 0,
            "height": 0,
            "mode": "",
            "size_bytes": 0,
            "error": "File does not exist.",
        }

    try:
        with open(file_path, "rb") as fp:
            raw_bytes = fp.read()
        return validate_image_bytes(raw_bytes, os.path.basename(file_path))
    except OSError as exc:
        return {
            "valid": False,
            "filename": os.path.basename(file_path),
            "extension": os.path.splitext(file_path)[1].lower(),
            "format": "",
            "width": 0,
            "height": 0,
            "mode": "",
            "size_bytes": 0,
            "error": f"Could not read file: {exc}",
        }


def validate_binary_mask(mask_array, expected_shape=None):
    # Check that a mask is a 2D array with optional expected height/width
    if mask_array is None:
        return False, "Mask array is None."

    if len(mask_array.shape) != 2:
        return False, f"Expected 2D mask, got shape {mask_array.shape}."

    if expected_shape is not None:
        exp_h = int(expected_shape[0])
        exp_w = int(expected_shape[1])
        if mask_array.shape[0] != exp_h or mask_array.shape[1] != exp_w:
            return False, f"Mask shape {mask_array.shape} does not match image ({exp_h}, {exp_w})."

    return True, "Valid binary mask."
