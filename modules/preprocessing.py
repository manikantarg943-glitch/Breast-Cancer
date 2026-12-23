# Preprocessing helpers: channel selection, normalization, and intensity summary stats.

import cv2
import numpy as np
from utils.image_utils import extract_analysis_channel, resize_keep_aspect, to_uint8

CHANNEL_OPTIONS = [
    "Red Channel",
    "Hematoxylin Density (Stain Index)",
    "Grayscale",
    "Green Channel (H&E Nuclear Contrast)",
    "LAB Lightness (L*)",
    "HSV Saturation (S)",
    "Blue Channel",
]


def preprocess_image(image_rgb, channel_mode="Red Channel", normalize=False, max_width=None):
    # Extract the chosen single-channel image with optional min-max normalization and resizing
    img = to_uint8(image_rgb)
    if max_width is not None and img.shape[1] > max_width:
        img = resize_keep_aspect(img, max_width=max_width, is_mask=False)

    channel = extract_analysis_channel(img, channel_mode=channel_mode)

    if normalize:
        channel = cv2.normalize(channel, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
        channel = channel.astype(np.uint8)

    return img, channel


def compute_intensity_stats(image_array):
    # Compute basic descriptive statistics for a 2D or 3D image
    arr = np.asarray(image_array, dtype=np.float64)
    return {
        "min": round(float(np.min(arr)), 2),
        "max": round(float(np.max(arr)), 2),
        "mean": round(float(np.mean(arr)), 2),
        "std": round(float(np.std(arr)), 2),
        "median": round(float(np.median(arr)), 2),
    }
