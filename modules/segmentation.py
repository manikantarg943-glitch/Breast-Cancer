# Classical Digital Image Processing segmentation algorithms (no deep learning).

import time
import cv2
import numpy as np
from scipy import ndimage
from skimage.segmentation import morphological_chan_vese, watershed
from utils.image_utils import to_grayscale, to_uint8

SEGMENTATION_METHODS = [
    "Otsu Automatic Thresholding",
    "Global Binary Thresholding",
    "Inverse Binary Thresholding",
    "Adaptive Mean Thresholding",
    "Adaptive Gaussian Thresholding",
    "K-Means Clustering",
    "Watershed (Distance Transform)",
    "Active Contour (Chan-Vese)",
]


def _ensure_odd(value, minimum=3):
    # Ensure block size is odd and at least minimum
    val = int(value)
    if val < minimum:
        val = minimum
    if val % 2 == 0:
        val += 1
    return val


def segment_image(
    gray_image,
    method="Otsu Automatic Thresholding",
    dark_objects=True,
    threshold_value=127,
    adaptive_block_size=31,
    adaptive_c=8,
    kmeans_k=3,
    watershed_dist_ratio=0.35,
    chan_vese_iterations=45,
):
    # Run the selected classical segmentation method and return (binary_mask_0_255, metadata_dict)
    gray = to_grayscale(gray_image)
    start_time = time.perf_counter()
    details = {"method": method, "dark_objects": bool(dark_objects)}

    if method == "Global Binary Thresholding":
        thr = int(np.clip(threshold_value, 0, 255))
        _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY)
        details["threshold"] = thr

    elif method == "Inverse Binary Thresholding":
        thr = int(np.clip(threshold_value, 0, 255))
        _, mask = cv2.threshold(gray, thr, 255, cv2.THRESH_BINARY_INV)
        details["threshold"] = thr

    elif method == "Otsu Automatic Thresholding":
        flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
        thr_val, mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        details["otsu_threshold"] = round(float(thr_val), 2)

    elif method == "Adaptive Mean Thresholding":
        block = _ensure_odd(adaptive_block_size, minimum=3)
        c_val = int(adaptive_c)
        flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, flag, block, c_val)
        details["block_size"] = block
        details["c_offset"] = c_val

    elif method == "Adaptive Gaussian Thresholding":
        block = _ensure_odd(adaptive_block_size, minimum=3)
        c_val = int(adaptive_c)
        flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
        mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, flag, block, c_val)
        details["block_size"] = block
        details["c_offset"] = c_val

    elif method == "K-Means Clustering":
        k = int(kmeans_k)
        if k < 2:
            k = 2
        if k > 4:
            k = 4

        pixels = gray.reshape((-1, 1)).astype(np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 25, 0.5)
        cv2.setRNGSeed(42)
        _, labels, centers = cv2.kmeans(pixels, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

        # Pick darkest cluster for dark stained nuclei or brightest cluster for bright lesions
        center_values = centers.flatten()
        if dark_objects:
            target_cluster = int(np.argmin(center_values))
        else:
            target_cluster = int(np.argmax(center_values))

        mask_flat = np.zeros(labels.shape[0], dtype=np.uint8)
        mask_flat[labels.flatten() == target_cluster] = 255
        mask = mask_flat.reshape(gray.shape)
        details["k"] = k
        details["centers"] = [round(float(v), 1) for v in sorted(center_values.tolist())]
        details["selected_center"] = round(float(center_values[target_cluster]), 1)

    elif method == "Watershed (Distance Transform)":
        # Seed watershed using Otsu mask + Euclidean distance transform markers
        flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
        otsu_thr, seed_mask = cv2.threshold(gray, 0, 255, flag + cv2.THRESH_OTSU)
        kernel = np.ones((3, 3), dtype=np.uint8)
        cleaned = cv2.morphologyEx(seed_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        # Compute distance transform inside candidate regions
        dist_map = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)
        max_dist = float(np.max(dist_map))
        if max_dist <= 0.0:
            mask = np.zeros_like(gray, dtype=np.uint8)
            details["regions_found"] = 0
        else:
            ratio = float(np.clip(watershed_dist_ratio, 0.1, 0.85))
            fg_seed = (dist_map >= ratio * max_dist).astype(np.uint8)
            markers, num_markers = ndimage.label(fg_seed)
            ws_labels = watershed(-dist_map, markers, mask=(cleaned > 0))
            mask = np.zeros_like(gray, dtype=np.uint8)
            mask[ws_labels > 0] = 255
            details["otsu_seed_threshold"] = round(float(otsu_thr), 2)
            details["regions_found"] = int(num_markers)
            details["dist_ratio"] = ratio

    elif method == "Active Contour (Chan-Vese)":
        # Downscale moderately for fast interactive execution, then restore original mask size
        orig_h, orig_w = gray.shape
        max_side = 384
        scale = 1.0
        if orig_w > max_side or orig_h > max_side:
            scale = float(max_side) / float(max(orig_w, orig_h))
            work_w = max(32, int(round(orig_w * scale)))
            work_h = max(32, int(round(orig_h * scale)))
            work_gray = cv2.resize(gray, (work_w, work_h), interpolation=cv2.INTER_AREA)
        else:
            work_gray = gray.copy()

        # Initialize level set from an Otsu-based seed mask for stable convergence
        flag = cv2.THRESH_BINARY_INV if dark_objects else cv2.THRESH_BINARY
        _, init_seed = cv2.threshold(work_gray, 0, 255, flag + cv2.THRESH_OTSU)
        init_ls = (init_seed > 0).astype(np.int8)

        iters = int(np.clip(chan_vese_iterations, 10, 120))
        norm_img = work_gray.astype(np.float64) / 255.0
        ls = morphological_chan_vese(norm_img, num_iter=iters, init_level_set=init_ls, smoothing=1)

        # Match polarity so selected foreground corresponds to dark (or bright) structures
        fg_pixels = work_gray[ls > 0]
        bg_pixels = work_gray[ls == 0]
        if fg_pixels.size > 0 and bg_pixels.size > 0:
            fg_mean = float(np.mean(fg_pixels))
            bg_mean = float(np.mean(bg_pixels))
            if dark_objects and fg_mean > bg_mean:
                ls = 1 - ls
            elif (not dark_objects) and fg_mean < bg_mean:
                ls = 1 - ls

        work_mask = np.zeros_like(work_gray, dtype=np.uint8)
        work_mask[ls > 0] = 255

        if scale < 1.0:
            mask = cv2.resize(work_mask, (orig_w, orig_h), interpolation=cv2.INTER_NEAREST)
        else:
            mask = work_mask

        details["iterations"] = iters
        details["work_size"] = f"{work_gray.shape[1]}x{work_gray.shape[0]}"

    else:
        raise ValueError(f"Unsupported segmentation method: {method}")

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    details["latency_ms"] = round(elapsed_ms, 2)
    mask = to_uint8(mask)
    binary = np.zeros_like(mask, dtype=np.uint8)
    binary[mask > 127] = 255
    return binary, details
