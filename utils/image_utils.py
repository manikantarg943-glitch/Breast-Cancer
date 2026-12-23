# Image loading, channel conversion, hashing, and encoding utilities.

import hashlib
import io
import os
import cv2
import numpy as np
from PIL import Image


def compute_sha256(file_path):
    # Compute SHA-256 hex digest of a file for duplicate detection
    hasher = hashlib.sha256()
    with open(file_path, "rb") as fp:
        while True:
            chunk = fp.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def load_image_rgb(source):
    # Load an image from a file path or raw bytes and return an uint8 RGB numpy array
    if isinstance(source, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(source))
    else:
        pil_img = Image.open(source)

    with pil_img as img:
        rgb_img = img.convert("RGB")
        return np.array(rgb_img, dtype=np.uint8)


def load_mask_binary(source):
    # Load a ground-truth mask and convert it to a strict 0/255 uint8 2D array
    if isinstance(source, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(source))
    else:
        pil_img = Image.open(source)

    with pil_img as img:
        gray = img.convert("L")
        arr = np.array(gray, dtype=np.uint8)

    binary = np.zeros_like(arr, dtype=np.uint8)
    binary[arr > 127] = 255
    return binary


def to_uint8(image):
    # Safely clip or rescale a numeric image array to uint8 [0, 255]
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        return arr.copy()
    arr_float = arr.astype(np.float64)
    min_val = float(np.min(arr_float))
    max_val = float(np.max(arr_float))
    if max_val <= min_val:
        return np.zeros(arr.shape, dtype=np.uint8)
    if min_val >= 0.0 and max_val <= 1.0:
        scaled = arr_float * 255.0
    else:
        scaled = (arr_float - min_val) / (max_val - min_val) * 255.0
    return np.clip(scaled, 0, 255).astype(np.uint8)


def extract_analysis_channel(image_rgb, channel_mode="Grayscale"):
    # Convert RGB scan into a single 2D uint8 intensity channel for segmentation
    img = to_uint8(image_rgb)
    if img.ndim == 2:
        return img.copy()

    if channel_mode == "Green Channel (H&E Nuclear Contrast)":
        return img[:, :, 1].copy()

    if channel_mode == "Red Channel":
        return img[:, :, 0].copy()

    if channel_mode == "Blue Channel":
        return img[:, :, 2].copy()

    if channel_mode == "Hematoxylin Density (Stain Index)":
        # Approximate darker purple/blue nuclear regions relative to pink tissue
        rgb_f = img.astype(np.float32) + 1.0
        optical_density = -np.log(rgb_f / 256.0)
        # Higher optical density in red & green channels highlights hematoxylin nuclei
        score = 0.55 * optical_density[:, :, 0] + 0.45 * optical_density[:, :, 1] - 0.15 * optical_density[:, :, 2]
        # Invert so dark nuclei remain dark (consistent with dark-object thresholding)
        norm = to_uint8(score)
        return 255 - norm

    if channel_mode == "LAB Lightness (L*)":
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
        return lab[:, :, 0].copy()

    if channel_mode == "HSV Saturation (S)":
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        # Invert saturation so strongly stained nuclei appear darker
        return 255 - hsv[:, :, 1].copy()

    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def to_grayscale(image):
    # Convert an RGB or grayscale array to 2D uint8 grayscale
    img = to_uint8(image)
    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_RGBA2GRAY)
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def resize_keep_aspect(image, max_width=1024, is_mask=False):
    # Downscale large images while preserving aspect ratio
    h = image.shape[0]
    w = image.shape[1]
    if w <= max_width:
        return image.copy()
    scale = float(max_width) / float(w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))
    interp = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    return cv2.resize(image, (new_w, new_h), interpolation=interp)


def encode_image_png(image):
    # Encode a 2D or 3D numpy array into PNG bytes for download
    arr = to_uint8(image)
    pil_img = Image.fromarray(arr)
    buffer = io.BytesIO()
    pil_img.save(buffer, format="PNG")
    return buffer.getvalue()


def save_image_png(image, output_path):
    # Save a numpy image array to disk as PNG
    parent = os.path.dirname(output_path)
    if parent and not os.path.isdir(parent):
        os.makedirs(parent, exist_ok=True)
    arr = to_uint8(image)
    Image.fromarray(arr).save(output_path, format="PNG")


def normalize_binary_mask(mask):
    # Ensure any boolean or numeric mask becomes strict uint8 0 or 255
    arr = np.asarray(mask)
    if arr.ndim == 3:
        arr = arr[:, :, 0]
    binary = np.zeros(arr.shape, dtype=np.uint8)
    binary[arr > 0] = 255
    return binary
