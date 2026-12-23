# Contrast enhancement transforms for grayscale and RGB medical scans.

import time
import cv2
import numpy as np
from utils.image_utils import to_uint8

ENHANCE_METHODS = [
    "None",
    "CLAHE (Adaptive Histogram Eq.)",
    "Global Histogram Equalization",
    "Gamma Correction",
    "Negative / Inversion",
]


def apply_contrast_enhancement(image, method="None", clip_limit=2.0, tile_grid=8, gamma=1.2):
    # Enhance image contrast using classical histogram or intensity mapping techniques
    src = to_uint8(image)
    start_time = time.perf_counter()

    if method == "None":
        output = src.copy()

    elif method == "CLAHE (Adaptive Histogram Eq.)":
        grid = max(2, int(tile_grid))
        clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(grid, grid))
        if src.ndim == 2:
            output = clahe.apply(src)
        else:
            # Apply CLAHE only to the L lightness channel to preserve tissue color ratios
            lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB)
            lab[:, :, 0] = clahe.apply(lab[:, :, 0])
            output = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    elif method == "Global Histogram Equalization":
        if src.ndim == 2:
            output = cv2.equalizeHist(src)
        else:
            ycrcb = cv2.cvtColor(src, cv2.COLOR_RGB2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            output = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)

    elif method == "Gamma Correction":
        gamma_safe = max(0.1, float(gamma))
        inv_gamma = 1.0 / gamma_safe
        table = np.zeros(256, dtype=np.uint8)
        for idx in range(256):
            normalized = float(idx) / 255.0
            mapped = (normalized ** inv_gamma) * 255.0
            table[idx] = int(np.clip(round(mapped), 0, 255))
        output = cv2.LUT(src, table)

    elif method == "Negative / Inversion":
        output = 255 - src

    else:
        output = src.copy()

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return output, round(elapsed_ms, 2)


def compute_histogram_data(image, bins=256):
    # Return intensity histogram counts for grayscale or RGB images
    src = to_uint8(image)
    if src.ndim == 2:
        counts, edges = np.histogram(src.flatten(), bins=bins, range=(0, 256))
        return {"Gray": counts.tolist(), "edges": edges.tolist()}

    return {
        "Red": np.histogram(src[:, :, 0].flatten(), bins=bins, range=(0, 256))[0].tolist(),
        "Green": np.histogram(src[:, :, 1].flatten(), bins=bins, range=(0, 256))[0].tolist(),
        "Blue": np.histogram(src[:, :, 2].flatten(), bins=bins, range=(0, 256))[0].tolist(),
    }
