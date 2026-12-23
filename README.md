# Explainable Multi-Disease Retinal Fundus Analyzer

A Clinical Decision Support System (CDSS) for automated multi-disease retinal fundus screening, combining **Asymmetric-Loss Deep Learning**, **Explainable AI (Grad-CAM + Case Retrieval)**, **Quantitative Vascular Biomarkers**, and **Micro-Lesion ICDR Staging**.

## Key Features
- **Multi-Label Disease Classification (`retinal_src/model.py`, `retinal_src/train.py`):** EfficientNet-B0 trained with Asymmetric Loss (ASL) on the RFMiD dataset, supporting 6 clinically grouped pathological categories (`AUROC: 0.9143`, `Sensitivity: 94.69%`).
- **Explainable AI & Case Retrieval (`retinal_src/xai.py`, `retinal_src/retrieval.py`):** Grad-CAM visual attribution heatmaps and 1280-D cosine-similarity retrieval of similar training cases.
- **Vascular & Optic Disc Biomarkers (`retinal_src/biomarkers.py`):** Multiscale Frangi vessel segmentation, vessel density, centerline tortuosity, box-counting fractal dimension, standardized Zone-B annulus (`1.0R–2.2R`), and vertical Cup-to-Disc Ratio (vCDR).
- **Micro-Lesion Detection & ICDR Staging (`retinal_src/micro_lesions.py`, `retinal_src/medsam.py`):** Multi-spectral detection and 4-quadrant counting of Microaneurysms (MAs), Hemorrhages (HEs), Hard Exudates (EXs), and Cotton Wool Spots (CWS) with automated ICDR DR severity grading.
- **Interactive Dashboard & Reporting (`app.py`, `retinal_src/digital_twin.py`, `retinal_src/report.py`):** Streamlit web app featuring dual-viewport lesion inspection, 3D retinal digital twin visualization, and one-click PDF clinical reports.

## Quick Start
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the Streamlit app:
   ```bash
   streamlit run app.py
   ```

## Conference Manuscript
- LaTeX source & figures: `overleaf_bundle/`
- Word manuscript: `manuscript/`
