# Morphological post-processing operations to refine binary lesion masks.

import cv2
import numpy as np
from scipy import ndimage
from utils.image_utils import normalize_binary_mask


def apply_morphology(
    binary_mask,
    operations=None,
    kernel_size=3,
    iterations=1,
    fill_holes=True,
    min_object_area=30,
    keep_largest_only=False,
):
    # Apply selected morphological operations, hole filling, speckle removal, and optional largest-component filter
    mask = normalize_binary_mask(binary_mask)
    k = int(kernel_size)
    if k < 1:
        k = 1
    if k % 2 == 0:
        k += 1
    iters = max(1, int(iterations))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))

    steps_applied = []
    if operations is None:
        operations = []

    for op in operations:
        if op == "Opening (Remove Speckles)":
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=iters)
            steps_applied.append(f"Opening ({k}x{k}, x{iters})")
        elif op == "Closing (Bridge Gaps)":
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=iters)
            steps_applied.append(f"Closing ({k}x{k}, x{iters})")
        elif op == "Erosion (Shrink)":
            mask = cv2.erode(mask, kernel, iterations=iters)
            steps_applied.append(f"Erosion ({k}x{k}, x{iters})")
        elif op == "Dilation (Expand)":
            mask = cv2.dilate(mask, kernel, iterations=iters)
            steps_applied.append(f"Dilation ({k}x{k}, x{iters})")

    if fill_holes:
        filled = ndimage.binary_fill_holes(mask > 0)
        mask = np.zeros_like(mask, dtype=np.uint8)
        mask[filled] = 255
        steps_applied.append("Fill Holes")

    if int(min_object_area) > 0:
        labeled, count = ndimage.label(mask > 0)
        if count > 0:
            sizes = np.bincount(labeled.ravel())
            keep_mask = np.zeros(count + 1, dtype=bool)
            for label_id in range(1, count + 1):
                if sizes[label_id] >= int(min_object_area):
                    keep_mask[label_id] = True
            filtered = keep_mask[labeled]
            mask = np.zeros_like(mask, dtype=np.uint8)
            mask[filtered] = 255
            steps_applied.append(f"Remove Objects < {int(min_object_area)} px")

    if keep_largest_only:
        labeled, count = ndimage.label(mask > 0)
        if count > 1:
            sizes = np.bincount(labeled.ravel())
            sizes[0] = 0
            largest_id = int(np.argmax(sizes))
            mask = np.zeros_like(mask, dtype=np.uint8)
            mask[labeled == largest_id] = 255
            steps_applied.append("Keep Largest Component")

    return mask, steps_applied


def count_components(binary_mask):
    # Return connected component count and total foreground pixels
    mask = normalize_binary_mask(binary_mask) > 0
    _, count = ndimage.label(mask)
    return int(count), int(np.sum(mask))
