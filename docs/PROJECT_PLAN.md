# PROJECT PLAN: TerraGuard AI

**Project Title:** TerraGuard AI – AI-Based Land Degradation Assessment and Monitoring Using Remote Sensing & GIS  
**Academic Level:** B.Tech in Artificial Intelligence and Data Science  
**Primary Focus Region:** Maharashtra, India (with extensible support for any user-uploaded GeoTIFF/AOI worldwide)

---

## 1. Complete Project Requirements Analysis

### 1.1 Functional Requirements
1. **Satellite Data Ingestion & Validation:**
   - Support genuine Earth Observation imagery: **Sentinel-2 Level-2A** (primary) and **Landsat Collection 2** (optional secondary).
   - Accept single multiband GeoTIFF files or individual spectral band GeoTIFF files (`B2` Blue, `B3` Green, `B4` Red, `B8` NIR, `B11` SWIR for Sentinel-2; configurable band mapping for Landsat).
   - Support Area of Interest (AOI) boundaries in **GeoJSON** or **ESRI Shapefile** (`.zip` or `.shp` components).
   - Provide clear instructions for sourcing free Sentinel-2 L2A imagery from the Copernicus Data Space Ecosystem and optional Google Earth Engine (GEE) export templates, while working 100% offline with uploaded files (no mandatory API keys).
   - Provide clearly labeled **DEMO / SYNTHETIC** multi-temporal sample data for Maharashtra districts (e.g., Marathwada / Vidarbha semi-arid belts) strictly for pipeline testing and demonstration.

2. **Geospatial Preprocessing:**
   - Validate Coordinate Reference Systems (CRS), raster dimensions, affine transforms, nodata values, and data types.
   - Account for mixed spatial resolutions (e.g., Sentinel-2 10 m `B2/B3/B4/B8` vs. 20 m `B11`).
   - Reproject, clip to AOI (when provided), and resample all bands and both time periods (`T1` and `T2`) onto a common target spatial grid before index computation.
   - Apply cloud/invalid-pixel masking (optional SCL band or valid-range masking) and safe reflectance scaling.

3. **Remote Sensing Spectral Indices:**
   - **NDVI** (Normalized Difference Vegetation Index): `(B8 - B4) / (B8 + B4)`
   - **BSI** (Bare Soil Index): `((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))`
   - **NDMI** (Normalized Difference Moisture Index): `(B8 - B11) / (B8 + B11)`
   - Safe division handling zero denominators, `NaN`, `Inf`, and nodata masks.

4. **Temporal Change Detection (`T1` vs `T2`):**
   - Compute pixel-wise differences (`ΔNDVI`, `ΔBSI`, `ΔNDMI`), safe percentage changes where mathematically valid, and spatial distributions.
   - Classify pixels into transparent, configurable change categories:
     - Improving vegetation condition
     - Relatively stable condition
     - Declining vegetation condition
     - Increasing bare-soil exposure
     - Potentially vulnerable areas
   - Present contextual disclaimers (seasonal cycles, rainfall variability, crop phenology, cloud residue).

5. **Explainable AI & Machine Learning Module:**
   - **Primary (Unsupervised):** K-Means clustering on standardized multi-temporal spectral features (`NDVI_T1`, `NDVI_T2`, `BSI_T1`, `BSI_T2`, `NDMI_T1`, `NDMI_T2`, `ΔNDVI`, `ΔBSI`, `ΔNDMI`) to group valid pixels into interpretable **exploratory condition groups**.
   - **Optional (Supervised):** Random Forest classifier enabled *only* when the user uploads genuine labeled ground-truth polygon/point training data (never fabricating accuracy scores without real labels).
   - Automatic cluster profiling (mean feature centroids) and human-readable interpretation labels.

6. **Preliminary Land Degradation Screening Model:**
   - Transparent weighted composite index combining vegetation decline, bare-soil increase, and moisture decline with user-configurable weights and thresholds.
   - Output categories: **Low screening concern**, **Moderate screening concern**, and **High screening concern**.
   - Explicit positioning as a preliminary screening aid requiring field verification.

7. **Interactive GIS Maps, Dashboard & Reports:**
   - Multi-page Streamlit dashboard with an earthy, environmental design.
   - Interactive Folium / Leaflet maps with raster overlays, AOI boundaries, legends, layer controls, and zoom controls.
   - Plotly interactive charts (histograms, time-period comparisons, area breakdowns, cluster profiles).
   - Exports: Multi-page **PDF Report** (ReportLab), **CSV** summary statistics, **GeoTIFF** index/screening rasters, and **GeoJSON** summary/AOI outputs.

### 1.2 Non-Functional Requirements
- **Modularity:** Strict separation between UI (`app.py`, `pages/`), processing logic (`modules/`), configuration (`config.py`), and tests (`tests/`).
- **Resilience:** Graceful error handling and validation warnings; invalid files must never crash the application.
- **Transparency & Scientific Integrity:** No fabricated ground-truth accuracy, no disguised synthetic data, no hardcoded fake metrics.
- **Testability:** Automated `pytest` suite covering math, alignment, edge cases, ML, screening, and report export.

---

## 2. Detailed Implementation Plan (Phased Milestones)

| Phase | Milestone | Key Deliverables |
|---|---|---|
| **Phase 1** | Planning & Architecture | `docs/PROJECT_PLAN.md`, `docs/SYSTEM_ARCHITECTURE.md`, `docs/DATASET_GUIDE.md`, `docs/METHODOLOGY.md` |
| **Phase 2** | Environment & Skeleton | `config.py`, `requirements.txt`, directory layout (`modules/`, `pages/`, `data/`, `tests/`, `assets/`, `docs/`) |
| **Phase 3** | Data Loader & Validation | `modules/data_loader.py` (multiband/single-band GeoTIFF reader, AOI loader, CRS/band validation, demo synthetic generator clearly labeled `DEMO/SYNTHETIC`) |
| **Phase 4** | Preprocessing & Spectral Indices | `modules/preprocessing.py` (grid alignment, resampling, clipping, cloud/nodata masking), `modules/vegetation_indices.py` (NDVI, BSI, NDMI) |
| **Phase 5** | Temporal Change Detection | `modules/change_detection.py` (`Δ` indices, configurable thresholds, 5-class change map, summary statistics) |
| **Phase 6** | AI/ML Module | `modules/machine_learning.py` (StandardScaler + K-Means exploratory clustering + centroid profiling + optional RF when labeled data supplied) |
| **Phase 7** | Degradation Screening Model | `modules/degradation_screening.py` (configurable weighted scoring, Low/Moderate/High concern classification, pixel area calculation in ha/km²) |
| **Phase 8** | GIS Visualization & Dashboard | `modules/gis_visualization.py`, `app.py`, `pages/1..7_*.py` (Folium maps, Plotly charts, earthy UI theme, error handling) |
| **Phase 9** | Report & Geospatial Exports | `modules/report_generator.py` (ReportLab PDF with embedded Matplotlib charts, CSV tables, GeoTIFF & GeoJSON downloads) |
| **Phase 10** | Testing & Academic Docs | `tests/test_*.py`, `README.md`, `docs/PROJECT_ABSTRACT.md`, `docs/PROJECT_REPORT.md`, `docs/INSTALLATION_GUIDE.md`, `docs/USER_GUIDE.md`, `docs/LIMITATIONS.md`, `docs/REFERENCES.md` |
| **Phase 11** | End-to-End Verification | Run `pytest`, launch Streamlit locally, verify uploads, calculations, maps, error paths, and PDF downloads |

---

## 3. System Architecture Summary

TerraGuard AI follows a **four-layer modular architecture**:
1. **Presentation Layer (Streamlit UI):** `app.py` and `pages/` manage user uploads, session state, parameter controls, Plotly charts, Folium GIS maps, and file downloads.
2. **Geospatial Processing & Analytics Layer (`modules/`):** Pure-Python scientific pipeline using `rasterio`, `geopandas`, `numpy`, and `scikit-learn` with zero UI coupling so every module is independently unit-testable.
3. **Configuration & Data Layer (`config.py`, `data/`):** Centralizes band mappings, default thresholds, Maharashtra preset study areas, and clearly tagged `data/demo/` synthetic test rasters.
4. **Reporting & Export Layer (`modules/report_generator.py`):** Generates publication-grade ReportLab PDFs, CSV metrics, GeoTIFF rasters, and GeoJSON vector summaries.

*(See [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) for full diagrams and data-flow contracts.)*

---

## 4. Datasets, Libraries, and Technologies

- **Earth Observation Datasets:** Sentinel-2 Level-2A (10 m & 20 m surface reflectance GeoTIFFs), Landsat 8/9 Collection 2 Level-2 (30 m), optional GeoJSON/Shapefile AOIs, and labeled `DEMO/SYNTHETIC` Maharashtra test datasets.
- **Core Stack:** Python 3.11+, Streamlit, Plotly, Folium (`streamlit-folium`), NumPy, Pandas, Scikit-learn, Rasterio, GeoPandas, Shapely, PyProj, Matplotlib, Pillow, OpenCV (`opencv-python-headless`), ReportLab, Pytest.

---

## 5. Complete Project Folder Structure

```text
Land Degradation/ (TerraGuard AI)
├── app.py                          # Main Streamlit entry point & Home Overview
├── config.py                       # Constants, band maps, Maharashtra presets, thresholds
├── requirements.txt                # Pinned compatible dependencies
├── README.md                       # Quickstart and project overview
│
├── data/
│   ├── input/                      # User-placed satellite GeoTIFFs & AOI boundaries
│   ├── processed/                  # Aligned rasters and exported outputs
│   └── demo/                       # Clearly labeled DEMO/SYNTHETIC datasets
│
├── modules/
│   ├── __init__.py
│   ├── data_loader.py              # Ingestion, validation, metadata, demo data generator
│   ├── preprocessing.py            # Reprojection, resampling, AOI clipping, scaling/masking
│   ├── vegetation_indices.py       # NDVI, BSI, NDMI computation & summary stats
│   ├── change_detection.py         # T1 vs T2 differences & configurable change classes
│   ├── machine_learning.py         # K-Means clustering & optional Random Forest
│   ├── degradation_screening.py    # Weighted preliminary screening score & categories
│   ├── gis_visualization.py        # Folium maps, Matplotlib raster overlays, Plotly figs
│   └── report_generator.py         # ReportLab PDF, CSV, GeoTIFF & GeoJSON exporters
│
├── pages/
│   ├── 1_Data_Upload.py            # GeoTIFF/band upload, validation, demo loader
│   ├── 2_Study_Area.py             # Maharashtra presets, AOI upload, metadata inspection
│   ├── 3_Indices_Analysis.py       # NDVI, BSI, NDMI maps & distributions (T1 & T2)
│   ├── 4_Change_Detection.py       # Temporal Δ maps, thresholds & contextual caveats
│   ├── 5_AI_ML_Analysis.py         # K-Means exploratory clusters & optional RF
│   ├── 6_Degradation_Screening.py  # Configurable screening weights, maps & area metrics
│   └── 7_Reports.py                # PDF, CSV, GeoTIFF, GeoJSON downloads & Methodology
│
├── tests/
│   ├── conftest.py                 # Synthetic raster fixtures for deterministic testing
│   ├── test_data_loader.py
│   ├── test_preprocessing.py
│   ├── test_indices.py
│   ├── test_change_detection.py
│   ├── test_machine_learning.py
│   ├── test_screening.py
│   └── test_report_generator.py
│
├── assets/
│   └── style.css                   # Custom earthy Streamlit styling
│
└── docs/
    ├── PROJECT_PLAN.md
    ├── SYSTEM_ARCHITECTURE.md
    ├── DATASET_GUIDE.md
    ├── METHODOLOGY.md
    ├── PROJECT_ABSTRACT.md
    ├── PROJECT_REPORT.md
    ├── INSTALLATION_GUIDE.md
    ├── USER_GUIDE.md
    ├── LIMITATIONS.md
    └── REFERENCES.md
```

---

## 6. Satellite Data Flow & Output Generation

1. **Input:** User selects a study area (e.g., Aurangabad/Marathwada, Yavatmal/Vidarbha, Ahmednagar, Solapur, or Custom AOI) and uploads `T1` (baseline) and `T2` (comparison) GeoTIFF imagery (multiband or individual bands) + optional AOI GeoJSON/Shapefile.
2. **Validation:** `data_loader.py` verifies readable GeoTIFF headers, valid CRS, finite extents, matching/compatible band assignments, and nodata metadata.
3. **Alignment:** `preprocessing.py` selects a reference grid (highest-resolution 10 m optical grid of `T1`, clipped to AOI if supplied), reprojects/resamples all bands of `T1` and `T2` (`B2`, `B3`, `B4`, `B8`, `B11`) to identical `height × width`, `transform`, and `crs` (using bilinear resampling for continuous reflectance and nearest-neighbor for categorical masks), and computes pixel area in hectares/km².
4. **Indices & Change:** `vegetation_indices.py` computes `NDVI`, `BSI`, and `NDMI` for `T1` and `T2`. `change_detection.py` computes differences and applies configurable decision thresholds.
5. **AI/ML & Screening:** `machine_learning.py` fits K-Means on valid standardized feature vectors and assigns cluster IDs back to the 2D spatial grid. `degradation_screening.py` computes the weighted screening score and categorizes pixels into Low/Moderate/High concern.
6. **Outputs:** `gis_visualization.py` renders Folium layers and Plotly charts; `report_generator.py` compiles a multi-page PDF report, CSV metrics tables, GeoTIFF rasters, and GeoJSON vector summaries.

---

## 7. Technical Limitations & Implementation Challenges

1. **Mixed Spatial Resolutions:** Sentinel-2 `B2/B3/B4/B8` are 10 m while `B11` (SWIR) is 20 m. Resampling `B11` to 10 m aligns pixel grids mathematically but does not create true 10 m SWIR detail.
2. **Large Raster Memory Footprint:** Full Sentinel-2 tiles (10980 × 10980 px per band) can exceed RAM in browser-hosted Streamlit apps. Mitigation: encourage AOI clipping during preprocessing and provide optional downsampling/tiling safeguards.
3. **Cloud, Shadow, and Atmospheric Artifacts:** Unmasked clouds inflate reflectance and distort NDVI/BSI/NDMI. Mitigation: support optional Scene Classification Layer (SCL) / QA masking and warn users to select low-cloud imagery (<10–15%).
4. **Phenological vs. Structural Change:** A decline in NDVI between kharif/rabi harvest and summer fallow reflects normal agricultural seasonality, not necessarily permanent land degradation. Mitigation: recommend anniversary-date comparisons (same season across years) and display explicit interpretation caveats.
5. **Absence of Universal Ground Truth:** Without field soil/erosion surveys, supervised accuracy cannot be claimed. Mitigation: rely on transparent unsupervised K-Means exploratory clustering and clearly disclaim screening outputs.
