# Intelligent Breast Cancer Segmentation & Lesion Analysis System

A standalone research and visualization web application built with **Python**, **Streamlit**, **OpenCV**, **scikit-image**, **scikit-learn**, and **Plotly**. It performs classical Digital Image Processing (DIP) segmentation, morphological refinement, quantitative feature extraction, real ground-truth evaluation, and leakage-free statistical classification—without deep learning.

> **Non-Clinical Disclaimer:** This software is strictly for research, exploration, and visualization purposes. It is **not** a medical device and must **not** be used for clinical diagnosis, screening, or treatment decisions.

---

## Key Capabilities

- **Main Dashboard & Dataset Explorer (`app.py`, `pages/1_Dataset_Explorer.py`)**
  - Read-only audit of file formats, image dimensions, color channels, XML metadata sidecars, corrupted files, SHA-256 duplicates, ground-truth mask pairing, diagnosis labels, and slide group distribution.
  - Interactive Plotly charts, sample gallery preview with mask inspection, and downloadable manifest CSV.
- **Image Acquisition (`pages/2_Image_Acquisition.py`)**
  - Single or multiple scan uploads (`JPG`, `JPEG`, `PNG`, `BMP`, `TIFF`) validated via extension checks, file size limits, and Pillow binary header decoding.
  - Built-in loader for local `Dataset/` or bundled lightweight `samples/`.
- **Speckle & Noise Reduction (`pages/3_Noise_Reduction.py`)**
  - Median filtering, Gaussian smoothing, Bilateral edge-preserving filtering, and Non-Local Means denoising with before/after views and PSNR/MAE/Std-Dev diagnostics.
- **Contrast Enhancement (`pages/4_Contrast_Enhancement.py`)**
  - CLAHE, Global Histogram Equalization, Gamma correction, and Negative/Inversion transform with live grayscale and RGB Plotly intensity histograms.
- **Classical Lesion Segmentation (`pages/5_Lesion_Segmentation.py`)**
  - Global Binary Thresholding, Inverse Binary Thresholding, Otsu Automatic Thresholding, Adaptive Mean Thresholding, Adaptive Gaussian Thresholding, K-Means Clustering (`K = 2, 3, 4`), Watershed (Distance Transform), and Active Contour (Chan-Vese).
  - Supports dark-target polarity (ideal for stained H&E nuclei) and bright-target polarity (for bright lesions).
  - Defaults to the **Red Channel**, where pink eosin tissue transmits light strongly while purple-blue hematoxylin nuclei absorb it—more than doubling real Dice scores over Green/Grayscale for several classical methods.
- **Morphological Post-Processing & Overlay (`pages/6_Morphology_and_Overlay.py`)**
  - Erosion, Dilation, Opening, Closing, internal hole filling, small-object speckle removal, and optional largest-component filtering (disabled by default for multi-nuclei microscopy scans; toggleable for single-lesion scans).
  - Clean boundary contour overlay with translucent fill, optional bounding boxes, and optional ground-truth reference contour.
- **Quantitative Lesion Feature Extraction (`pages/7_Feature_Extraction.py`)**
  - **Intensity:** mean, std, median, and skewness inside segmented regions vs. surrounding tissue, plus contrast difference and ratio.
  - **Shape:** object count, total area (px & %), perimeter, aspect ratio, circularity, compactness, extent, solidity, eccentricity, and bounding box.
  - **GLCM Texture:** contrast, homogeneity, energy, and correlation across multiple distances and angles.
  - Per-scan, per-region, and dataset-wide CSV exports.
- **Segmentation Benchmark & Classical ML Evaluation (`pages/8_Evaluation_and_ML.py`)**
  - Pixel-level Dice, IoU (Jaccard Index), Pixel Accuracy, Sensitivity, Specificity, and TP/FP/FN error maps when ground-truth masks exist (or unsupervised area %, boundary contrast, and latency ms otherwise).
  - Compares **KNN**, **SVM (RBF)**, **Decision Tree**, and **Random Forest** using leak-free `Pipeline([StandardScaler(), estimator])` and slide-level `GroupShuffleSplit` (zero slide overlap between train and test), plus 5-fold stratified CV and confusion matrices.
  - Includes unsupervised 2D PCA + K-Means exploration.
- **Reports & Exports (`pages/9_Reports_and_Exports.py`)**
  - Downloads binary masks (PNG), contour overlays (PNG), lesion feature CSVs, evaluation benchmark CSVs, single-scan ReportLab PDF reports, and `reports/System_Benchmark_Report.pdf`.

---

## Verified Dataset Profile (`Dataset/`)

All metrics below were measured directly from the real local `Dataset/` without modifying any original files:

- **Valid scan images:** 58 RGB TIFF images (`Dataset/Images/*.tif`), all `896 × 768`, mode `RGB`
- **Valid ground-truth masks:** 58 binary TIFF masks (`Dataset/Masks/*.TIF`), all `896 × 768`, mode `L`, values `{0, 255}`
- **Matched image–mask pairs:** 58 / 58 (0 unmatched, 0 dimension mismatches)
- **Sidecar metadata:** 58 XML files in `Images/` and 58 XML files in `Masks/`
- **Integrity:** 0 corrupted images, 0 corrupted masks, 0 SHA-256 duplicates, 0 empty masks
- **Diagnosis classes:** `Benign` (32), `Malignant` (26) across **10 unique TMA slide groups** (`ytma*`)
- **Ground-truth mask foreground coverage:** min `0.808%`, median `1.638%`, mean `1.632%`, max `3.173%` (19–66 nuclei components per scan)

---

## Real Benchmark Results (58 Paired Images)

### Classical Segmentation (Red Channel + Morphological Cleanup)

| Method | Images | Mean Latency (ms) | Mean Dice | Median Dice | Mean IoU | Pixel Accuracy | Sensitivity | Specificity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inverse Binary Thresholding | 58 | 0.27 | 0.1855 | 0.1639 | 0.1045 | 0.8955 | 0.6815 | 0.8991 |
| K-Means Clustering (K=3) | 58 | 230.33 | 0.1855 | 0.1663 | 0.1043 | 0.8705 | 0.8266 | 0.8713 |
| Watershed (Distance Transform) | 58 | 55.68 | 0.1488 | 0.1400 | 0.0818 | 0.8327 | 0.7965 | 0.8333 |
| Active Contour (Chan-Vese) | 58 | 728.33 | 0.1389 | 0.1313 | 0.0758 | 0.7838 | 0.9144 | 0.7816 |
| Otsu Automatic Thresholding | 58 | 0.81 | 0.1332 | 0.1290 | 0.0723 | 0.7659 | 0.9636 | 0.7626 |
| Adaptive Gaussian Thresholding | 58 | 7.96 | 0.1255 | 0.1121 | 0.0676 | 0.8015 | 0.8299 | 0.8012 |
| Adaptive Mean Thresholding | 58 | 1.74 | 0.1197 | 0.1097 | 0.0642 | 0.7755 | 0.8987 | 0.7735 |
| Global Binary Thresholding | 58 | 0.26 | 0.0316 | 0.0304 | 0.0160 | 0.0263 | 0.9747 | 0.0106 |

*Note:* Ground-truth nuclear masks cover only ~1.63% of each slide, so classical global intensity methods capture both dark nuclei and denser surrounding tissue. This limitation is reported honestly without mask tuning or synthetic overrides.

### Classical ML Classification (Slide-Grouped, Zero Slide Overlap)

- **Split:** `GroupShuffleSplit` — 7 train slides (40 images), 3 test slides (18 images)
- **Features:** Intensity + shape + GLCM texture extracted from verified ground-truth masks on the Red Channel
- **Preprocessing:** `Pipeline([StandardScaler(), estimator])` inside every model to eliminate scaling leakage

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Stratified 5-Fold CV |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SVM (RBF) | 0.7778 | 0.8462 | 0.7778 | 0.7662 | 0.8765 | 0.8258 |
| Random Forest | 0.7778 | 0.8462 | 0.7778 | 0.7662 | 0.9074 | 0.8258 |
| KNN (K=5) | 0.7222 | 0.8214 | 0.7222 | 0.6990 | 0.9074 | 0.7576 |
| Decision Tree | 0.6667 | 0.8000 | 0.6667 | 0.6250 | 0.6667 | 0.6879 |

---

## Project Structure

```text
.
├── app.py
├── pages/
│   ├── 1_Dataset_Explorer.py
│   ├── 2_Image_Acquisition.py
│   ├── 3_Noise_Reduction.py
│   ├── 4_Contrast_Enhancement.py
│   ├── 5_Lesion_Segmentation.py
│   ├── 6_Morphology_and_Overlay.py
│   ├── 7_Feature_Extraction.py
│   ├── 8_Evaluation_and_ML.py
│   └── 9_Reports_and_Exports.py
├── modules/
│   ├── dataset_analysis.py
│   ├── acquisition.py
│   ├── preprocessing.py
│   ├── denoising.py
│   ├── contrast_enhancement.py
│   ├── segmentation.py
│   ├── postprocessing_morphology.py
│   ├── contour_overlay.py
│   ├── feature_extraction.py
│   ├── classification.py
│   ├── evaluation.py
│   └── reporting.py
├── utils/
│   ├── validators.py
│   ├── image_utils.py
│   ├── metrics.py
│   └── visualizations.py
├── samples/             # Lightweight PNG image/mask pairs (3 Benign, 3 Malignant)
├── models/              # Trained scikit-learn joblib pipelines
├── outputs/             # Benchmark CSVs, extracted features, run history
├── reports/             # System_Benchmark_Report.pdf
├── tests/
│   └── test_pipeline.py
├── .streamlit/
│   └── config.toml
├── requirements.txt
└── .gitignore
```

---

## Quick Start

```bash
pip install -r requirements.txt
streamlit run app.py
```

### Run Automated Tests

```bash
pytest tests/test_pipeline.py -v
```

### Notes on Deployment

- Raw `Dataset/` (~152 MB) is excluded in `.gitignore`.
- Lightweight `samples/` (6 paired PNG images/masks) and trained `models/` are bundled so the application works seamlessly on Streamlit Community Cloud even without the full raw dataset.
