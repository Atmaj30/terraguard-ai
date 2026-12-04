# 🌍 TerraGuard AI

**AI-Based Land Degradation Assessment and Monitoring Using Remote Sensing & GIS**  
*B.Tech Artificial Intelligence and Data Science Project*

---

## Overview

**TerraGuard AI** is an end-to-end geospatial analytics and machine-learning web application built with **Python**, **Streamlit**, **Rasterio**, **GeoPandas**, **Scikit-learn**, **Folium**, **Plotly**, and **ReportLab**. It enables students, researchers, and environmental analysts to screen multi-temporal land surface changes between two observation periods ($T_1$ and $T_2$) using genuine **Sentinel-2 Level-2A** or **Landsat Collection 2** GeoTIFF imagery—with a particular focus on semi-arid regions of **Maharashtra, India** while supporting any user-defined Area of Interest (AOI).

## Key Features

- **Genuine Earth Observation Ingestion:** Supports multiband GeoTIFFs and individual spectral-band files (`B2` Blue, `B3` Green, `B4` Red, `B8` NIR, `B11` SWIR-1, optional `SCL` cloud mask) plus GeoJSON/Shapefile AOIs—no mandatory API keys.
- **Mixed-Resolution Preprocessing:** Automatically aligns 10 m and 20 m bands (and $T_1$ vs $T_2$ scenes) onto a common spatial grid, clips to AOI, scales digital numbers to surface reflectance, and masks clouds/nodata safely.
- **Spectral Indices Engine:** Computes **NDVI**, **BSI**, and **NDMI** for both periods with zero-denominator and invalid-pixel protection.
- **Temporal Change Detection:** Computes `ΔNDVI`, `ΔBSI`, `ΔNDMI`, safe percentage changes, and a configurable 5-class change map.
- **Explainable AI/ML Module:** Applies `StandardScaler` + **K-Means clustering** to identify exploratory condition groups (plus optional **Random Forest** classification when genuine labeled training vectors are provided).
- **Preliminary Degradation Screening:** Transparent weighted scoring model classifying land into **Low**, **Moderate**, and **High screening concern**.
- **Interactive GIS & Multi-Format Export:** Folium maps with layer controls and legends, Plotly charts, multi-page **PDF** reports, **CSV** tables, **GeoTIFF** rasters, and **GeoJSON** vectors.
- **Offline Testing Mode:** Includes a clearly labeled **`DEMO / SYNTHETIC`** dataset generator for classroom demonstrations and automated `pytest` verification.

---

## Quickstart

### 1. Install Dependencies
*(Note: If your project folder path contains `;` on Windows, Python's `venv` may refuse to create `.venv` inside it; install into your active Python environment or place `.venv` in a semicolon-free path.)*

```powershell
python -m pip install -r requirements.txt
```

### 2. Run Automated Tests
```powershell
python -m pytest -v
```

### 3. Launch the Dashboard
```powershell
python -m streamlit run app.py
```

---

## Project Structure

```text
├── app.py                      # Main Streamlit entry point & Project Overview
├── config.py                   # Sensor profiles, Maharashtra presets, default thresholds
├── requirements.txt            # Compatible Python dependencies
├── data/
│   ├── input/                  # User satellite GeoTIFFs & AOIs
│   ├── processed/              # Intermediate / exported artifacts
│   └── demo/                   # DEMO / SYNTHETIC sample rasters
├── modules/
│   ├── data_loader.py          # Ingestion, validation, metadata, demo generator
│   ├── preprocessing.py        # Grid alignment, resampling, AOI clipping, cloud masking
│   ├── vegetation_indices.py   # NDVI, BSI, NDMI calculations & statistics
│   ├── change_detection.py     # Temporal deltas & 5-class rule classification
│   ├── machine_learning.py     # K-Means clustering & optional Random Forest
│   ├── degradation_screening.py# Weighted screening score & concern categories
│   ├── gis_visualization.py    # Folium interactive maps, Matplotlib & Plotly charts
│   ├── report_generator.py     # ReportLab PDF, CSV, GeoTIFF & GeoJSON exports
│   └── ui_helpers.py           # Shared Streamlit state & pipeline helpers
├── pages/
│   ├── 1_Data_Upload.py
│   ├── 2_Study_Area.py
│   ├── 3_Indices_Analysis.py
│   ├── 4_Change_Detection.py
│   ├── 5_AI_ML_Analysis.py
│   ├── 6_Degradation_Screening.py
│   ├── 7_GIS_Map_Viewer.py
│   └── 8_Reports.py
├── tests/                      # Automated pytest unit & integration tests
├── assets/                     # Custom earthy dashboard CSS
└── docs/                       # Academic & technical documentation
```

---

## Documentation Index

- [Project Plan](docs/PROJECT_PLAN.md)
- [System Architecture](docs/SYSTEM_ARCHITECTURE.md)
- [Dataset Guide](docs/DATASET_GUIDE.md)
- [Methodology](docs/METHODOLOGY.md)
- [Project Abstract](docs/PROJECT_ABSTRACT.md)
- [Project Report](docs/PROJECT_REPORT.md)
- [Installation Guide](docs/INSTALLATION_GUIDE.md)
- [User Guide](docs/USER_GUIDE.md)
- [Limitations](docs/LIMITATIONS.md)
- [References](docs/REFERENCES.md)
