# Noise and speckle reduction module using classical spatial filters.

import math
import time
import cv2
import numpy as np
from utils.image_utils import to_uint8

DENOISE_METHODS = [
    "None",
    "Median Filter",
    "Gaussian Smoothing",
    "Bilateral Filter (Edge-Preserving)",
    "Non-Local Means Denoising",
]


def _ensure_odd(value, minimum=3):
    # Make sure filter kernel sizes are positive odd integers
    val = int(value)
    if val < minimum:
        val = minimum
    if val % 2 == 0:
        val += 1
    return val


def apply_denoising(image, method="None", kernel_size=5, sigma_color=45, sigma_space=45, nlm_h=8):
    # Apply selected classical denoising filter to a 2D grayscale or 3D RGB uint8 image
    src = to_uint8(image)
    start_time = time.perf_counter()

    if method == "None":
        output = src.copy()

    elif method == "Median Filter":
        ksize = _ensure_odd(kernel_size, minimum=3)
        output = cv2.medianBlur(src, ksize)

    elif method == "Gaussian Smoothing":
        ksize = _ensure_odd(kernel_size, minimum=3)
        output = cv2.GaussianBlur(src, (ksize, ksize), 0)

    elif method == "Bilateral Filter (Edge-Preserving)":
        diameter = _ensure_odd(kernel_size, minimum=3)
        output = cv2.bilateralFilter(src, d=diameter, sigmaColor=float(sigma_color), sigmaSpace=float(sigma_space))

    elif method == "Non-Local Means Denoising":
        h_val = float(max(1, nlm_h))
        if src.ndim == 2:
            output = cv2.fastNlMeansDenoising(src, None, h=h_val, templateWindowSize=7, searchWindowSize=21)
        else:
            output = cv2.fastNlMeansDenoisingColored(src, None, h=h_val, hColor=h_val, templateWindowSize=7, searchWindowSize=21)

    else:
        output = src.copy()

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return output, round(elapsed_ms, 2)


def compute_denoise_stats(original_image, filtered_image):
    # Compute pixel difference, estimated PSNR, and noise-variance change
    orig = to_uint8(original_image).astype(np.float64)
    filt = to_uint8(filtered_image).astype(np.float64)

    diff = orig - filt
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(np.abs(diff)))

    if mse <= 1e-9:
        psnr = 99.0
    else:
        psnr = 10.0 * math.log10((255.0 * 255.0) / mse)

    orig_std = float(np.std(orig))
    filt_std = float(np.std(filt))

    return {
        "mae": round(mae, 3),
        "mse": round(mse, 3),
        "psnr_db": round(psnr, 2),
        "original_std": round(orig_std, 2),
        "filtered_std": round(filt_std, 2),
        "std_delta": round(filt_std - orig_std, 2),
    }
