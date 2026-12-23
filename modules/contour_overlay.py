# Contour extraction and clean boundary overlay visualization on original scans.

import cv2
import numpy as np
from utils.image_utils import normalize_binary_mask, to_uint8


def draw_contour_overlay(
    image_rgb,
    binary_mask,
    contour_color=(34, 211, 238),
    fill_color=(16, 185, 129),
    contour_thickness=2,
    fill_alpha=0.22,
    draw_bounding_boxes=False,
    draw_gt_contour=None,
    gt_color=(245, 158, 11),
):
    # Draw smooth segmentation contours, optional translucent fill, boxes, and optional GT reference contour
    base = to_uint8(image_rgb).copy()
    if base.ndim == 2:
        base = cv2.cvtColor(base, cv2.COLOR_GRAY2RGB)

    mask = normalize_binary_mask(binary_mask)
    fg_bool = mask > 0

    if fill_alpha > 0.0 and np.any(fg_bool):
        tinted = base.copy().astype(np.float32)
        tinted[fg_bool] = (1.0 - fill_alpha) * tinted[fg_bool] + fill_alpha * np.array(fill_color, dtype=np.float32)
        base = np.clip(tinted, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if draw_gt_contour is not None:
        gt_mask = normalize_binary_mask(draw_gt_contour)
        gt_contours, _ = cv2.findContours(gt_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(base, gt_contours, -1, gt_color, max(1, int(contour_thickness)))

    cv2.drawContours(base, contours, -1, contour_color, max(1, int(contour_thickness)))

    if draw_bounding_boxes:
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            if w > 2 and h > 2:
                cv2.rectangle(base, (x, y), (x + w, y + h), (250, 204, 21), 1)

    return base, len(contours)
