# Dataset inspection module: reads real Dataset/ (or samples/ fallback) without modifying originals.

import os
import re
import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from utils.image_utils import compute_sha256

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
METADATA_EXTENSIONS = {".xml", ".csv", ".json", ".txt"}


def resolve_dataset_root(preferred_root="Dataset"):
    # Use full Dataset/ when available; otherwise fall back to bundled lightweight samples/
    if os.path.isdir(preferred_root):
        img_sub = os.path.join(preferred_root, "Images")
        if os.path.isdir(img_sub):
            return preferred_root, "Full Local Dataset (Dataset/)"
        # Also allow flat image folders inside Dataset/
        entries = os.listdir(preferred_root)
        if len(entries) > 0:
            return preferred_root, "Full Local Dataset (Dataset/)"

    if os.path.isdir("samples") and os.path.isdir(os.path.join("samples", "Images")):
        return "samples", "Bundled Sample Set (samples/)"

    return preferred_root, "Not Found"


def extract_label_and_slide(filename, xml_path=None):
    # Extract diagnosis label and TMA slide group ID from XML metadata or filename
    label = "Unknown"
    stain = "Unknown"
    stem = os.path.splitext(filename)[0].lower()

    if xml_path and os.path.isfile(xml_path):
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
            for tag in root.findall("tag"):
                name = tag.attrib.get("name", "").lower()
                val = tag.attrib.get("value", "")
                if name == "status":
                    low_val = val.strip().lower()
                    if low_val == "benign":
                        label = "Benign"
                    elif low_val == "malignant":
                        label = "Malignant"
                    elif low_val == "normal":
                        label = "Normal"
                elif name == "staining":
                    stain = val.strip()
        except ET.ParseError:
            pass

    if label == "Unknown":
        if "malignant" in stem:
            label = "Malignant"
        elif "benign" in stem:
            label = "Benign"
        elif "normal" in stem:
            label = "Normal"

    match = re.match(r"^(ytma\d+_\d+)", stem)
    if match:
        slide_id = match.group(1)
    else:
        parts = stem.split("_")
        slide_id = parts[0] if len(parts) > 0 else "unknown"

    return label, slide_id, stain


def normalize_pair_key(filename):
    # Normalize image/mask stem so ytma10_010704_benign1_ccd.tif matches ytma10_010704_benign1.TIF
    stem = os.path.splitext(filename)[0].lower()
    if stem.endswith("_ccd"):
        stem = stem[:-4]
    if stem.endswith("_mask"):
        stem = stem[:-5]
    return stem


def scan_folder_files(folder_path):
    # Inspect all image files in a folder for format, dimensions, mode, corruption, and duplicates
    image_records = []
    sidecar_files = []
    corrupted_files = []
    hash_seen = {}
    duplicate_pairs = []

    if not os.path.isdir(folder_path):
        return image_records, sidecar_files, corrupted_files, duplicate_pairs

    filenames = sorted(os.listdir(folder_path))
    for fname in filenames:
        full_path = os.path.join(folder_path, fname)
        if not os.path.isfile(full_path):
            continue

        ext = os.path.splitext(fname)[1].lower()
        if ext in METADATA_EXTENSIONS:
            sidecar_files.append(fname)
            continue

        if ext not in IMAGE_EXTENSIONS:
            sidecar_files.append(fname)
            continue

        file_size = os.path.getsize(full_path)
        sha256_hash = compute_sha256(full_path)
        if sha256_hash in hash_seen:
            duplicate_pairs.append((hash_seen[sha256_hash], fname))
        else:
            hash_seen[sha256_hash] = fname

        try:
            with Image.open(full_path) as img:
                img.load()
                width, height = img.size
                mode = str(img.mode)
                fmt = str(img.format or ext.replace(".", "").upper()).upper()
                arr = np.array(img)
                channels = 1 if arr.ndim == 2 else int(arr.shape[2])

            image_records.append({
                "filename": fname,
                "path": full_path,
                "pair_key": normalize_pair_key(fname),
                "extension": ext,
                "format": fmt,
                "width": int(width),
                "height": int(height),
                "dimensions": f"{width}x{height}",
                "mode": mode,
                "channels": channels,
                "size_kb": round(float(file_size) / 1024.0, 1),
                "sha256": sha256_hash,
            })
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            corrupted_files.append({"filename": fname, "error": str(exc)})

    return image_records, sidecar_files, corrupted_files, duplicate_pairs


def inspect_dataset(dataset_root="Dataset"):
    # Run complete read-only dataset audit and build paired manifest DataFrame
    resolved_root, source_label = resolve_dataset_root(dataset_root)

    if not os.path.isdir(resolved_root):
        return {
            "exists": False,
            "root": resolved_root,
            "source_label": source_label,
            "total_images": 0,
            "total_masks": 0,
            "matched_pairs": 0,
            "unmatched_images": 0,
            "unmatched_masks": 0,
            "sidecar_count_images": 0,
            "sidecar_count_masks": 0,
            "corrupted_images": [],
            "corrupted_masks": [],
            "duplicate_images": [],
            "duplicate_masks": [],
            "dimension_mismatches": [],
            "has_masks": False,
            "has_labels": False,
            "class_counts": {},
            "format_counts": {},
            "dimension_counts": {},
            "mode_counts": {},
            "mask_fg_stats": {},
            "slide_counts": {},
            "empty_masks": 0,
            "manifest_df": pd.DataFrame(),
        }

    images_dir = os.path.join(resolved_root, "Images")
    masks_dir = os.path.join(resolved_root, "Masks")
    if not os.path.isdir(images_dir):
        images_dir = resolved_root
    has_mask_dir = os.path.isdir(masks_dir)

    img_records, img_sidecars, img_corrupt, img_dups = scan_folder_files(images_dir)
    if has_mask_dir:
        msk_records, msk_sidecars, msk_corrupt, msk_dups = scan_folder_files(masks_dir)
    else:
        msk_records, msk_sidecars, msk_corrupt, msk_dups = [], [], [], []

    mask_lookup = {}
    for rec in msk_records:
        mask_lookup[rec["pair_key"]] = rec

    matched_keys = set()
    dim_mismatches = []
    manifest_rows = []
    class_counts = {}
    format_counts = {}
    dimension_counts = {}
    mode_counts = {}
    slide_counts = {}
    fg_percentages = []
    empty_masks = 0

    for img_rec in img_records:
        key = img_rec["pair_key"]
        xml_candidate = img_rec["path"] + ".xml"
        if not os.path.isfile(xml_candidate):
            xml_candidate = None

        label, slide_id, stain = extract_label_and_slide(img_rec["filename"], xml_candidate)

        format_counts[img_rec["format"]] = format_counts.get(img_rec["format"], 0) + 1
        dimension_counts[img_rec["dimensions"]] = dimension_counts.get(img_rec["dimensions"], 0) + 1
        mode_counts[img_rec["mode"]] = mode_counts.get(img_rec["mode"], 0) + 1
        class_counts[label] = class_counts.get(label, 0) + 1
        slide_counts[slide_id] = slide_counts.get(slide_id, 0) + 1

        mask_rec = mask_lookup.get(key)
        mask_path = ""
        mask_filename = ""
        fg_pct = np.nan
        has_pair = False

        if mask_rec is not None:
            has_pair = True
            matched_keys.add(key)
            mask_path = mask_rec["path"]
            mask_filename = mask_rec["filename"]
            if img_rec["dimensions"] != mask_rec["dimensions"]:
                dim_mismatches.append((img_rec["filename"], img_rec["dimensions"], mask_rec["dimensions"]))

            with Image.open(mask_path) as m_img:
                m_arr = np.array(m_img.convert("L"))
            pct = float(np.mean(m_arr > 127)) * 100.0
            fg_pct = round(pct, 3)
            fg_percentages.append(pct)
            if pct == 0.0:
                empty_masks += 1

        manifest_rows.append({
            "pair_key": key,
            "image_filename": img_rec["filename"],
            "image_path": img_rec["path"],
            "mask_filename": mask_filename,
            "mask_path": mask_path,
            "has_mask": has_pair,
            "class_label": label,
            "slide_id": slide_id,
            "staining": stain,
            "format": img_rec["format"],
            "dimensions": img_rec["dimensions"],
            "width": img_rec["width"],
            "height": img_rec["height"],
            "mode": img_rec["mode"],
            "channels": img_rec["channels"],
            "size_kb": img_rec["size_kb"],
            "mask_fg_pct": fg_pct,
        })

    manifest_df = pd.DataFrame(manifest_rows)
    known_labels = [lbl for lbl in class_counts.keys() if lbl != "Unknown"]
    has_labels = len(known_labels) >= 2

    mask_fg_stats = {}
    if len(fg_percentages) > 0:
        arr_fg = np.array(fg_percentages, dtype=np.float64)
        mask_fg_stats = {
            "min": round(float(np.min(arr_fg)), 3),
            "median": round(float(np.median(arr_fg)), 3),
            "mean": round(float(np.mean(arr_fg)), 3),
            "max": round(float(np.max(arr_fg)), 3),
        }

    unmatched_images = len(img_records) - len(matched_keys)
    unmatched_masks = len(msk_records) - len(matched_keys)

    return {
        "exists": True,
        "root": resolved_root,
        "source_label": source_label,
        "total_images": len(img_records),
        "total_masks": len(msk_records),
        "matched_pairs": len(matched_keys),
        "unmatched_images": unmatched_images,
        "unmatched_masks": unmatched_masks,
        "sidecar_count_images": len(img_sidecars),
        "sidecar_count_masks": len(msk_sidecars),
        "corrupted_images": img_corrupt,
        "corrupted_masks": msk_corrupt,
        "duplicate_images": img_dups,
        "duplicate_masks": msk_dups,
        "dimension_mismatches": dim_mismatches,
        "has_masks": len(matched_keys) > 0,
        "has_labels": has_labels,
        "class_counts": class_counts,
        "format_counts": format_counts,
        "dimension_counts": dimension_counts,
        "mode_counts": mode_counts,
        "mask_fg_stats": mask_fg_stats,
        "slide_counts": slide_counts,
        "empty_masks": empty_masks,
        "manifest_df": manifest_df,
    }
