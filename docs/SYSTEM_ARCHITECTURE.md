# SYSTEM ARCHITECTURE: TerraGuard AI

## 1. Architectural Overview

TerraGuard AI uses a **decoupled, pipeline-oriented modular architecture** designed for clarity, testability, and academic transparency. All geospatial, mathematical, and machine-learning logic resides inside pure Python modules under `modules/`, completely independent of the Streamlit frontend (`app.py`, `pages/`).

```mermaid
flowchart TD
    User["User / Geospatial Analyst"] --> UI["Streamlit Multi-Page Dashboard (app.py & pages/)"]
    UI --> Loader["Data Loader & Validator (modules/data_loader.py)"]
    Loader --> Preproc["Preprocessing & Grid Alignment (modules/preprocessing.py)"]
    Preproc --> Indices["Spectral Indices Engine (modules/vegetation_indices.py)"]
    Indices --> Change["Temporal Change Detection (modules/change_detection.py)"]
    Indices --> ML["AI/ML Clustering & Optional RF (modules/machine_learning.py)"]
    Change --> ML
    Change --> Screen["Degradation Screening Model (modules/degradation_screening.py)"]
    Preproc --> GIS["GIS & Chart Renderer (modules/gis_visualization.py)"]
    Indices --> GIS
    Change --> GIS
    ML --> GIS
    Screen --> GIS
    GIS --> UI
    Screen --> Report["PDF / CSV / GeoTIFF / GeoJSON Exporter (modules/report_generator.py)"]
    ML --> Report
    Change --> Report
    Report --> UI
```

---

## 2. Layer-by-Layer Design

### 2.1 Configuration & State Layer (`config.py`)
- Defines supported satellite sensors (`Sentinel-2 L2A`, `Landsat 8/9 C2 L2`), expected spectral bands (`B2`, `B3`, `B4`, `B8`, `B11`), default reflectance scaling rules, and nodata conventions.
- Stores Maharashtra preset study regions (e.g., Marathwada / Beed-Aurangabad belt, Vidarbha / Yavatmal, Western Maharashtra / Solapur, Ahmednagar) with bounding boxes and agro-climatic descriptions.
- Holds default configurable thresholds for change classification and degradation screening weights.

### 2.2 Ingestion & Validation Layer (`modules/data_loader.py`)
- **Supported Inputs:**
  - Single multiband GeoTIFF per time period with interactive band-index mapping.
  - Separate single-band GeoTIFF files (`B2`, `B3`, `B4`, `B8`, `B11`, plus optional `SCL` cloud mask).
  - AOI vector boundaries (`.geojson`, `.json`, `.shp` / zipped shapefile).
  - Clearly labeled `DEMO/SYNTHETIC` multi-temporal dataset builder for offline classroom demonstrations.
- **Validation Checks:**
  - Verifies readable raster driver, non-zero width/height, defined CRS (`src.crs is not None`), valid affine transform, and non-empty valid pixel fraction.
  - Produces structured `ValidationResult` objects with clear error/warning messages rather than uncaught exceptions.

### 2.3 Geospatial Preprocessing Layer (`modules/preprocessing.py`)
- **Target Grid Selection:** Uses the finest spatial resolution among required optical bands in Period `T1` (typically 10 m for Sentinel-2 `B2/B3/B4/B8`) as the canonical grid.
- **AOI Clipping & Reprojection:** Reprojects AOI vector geometry to match the raster CRS when needed, crops rasters to the AOI bounding box/polygon, and aligns both `T1` and `T2` bands via `rasterio.warp.reproject` (`Resampling.bilinear` for reflectance, `Resampling.nearest` for categorical masks).
- **Scale & Mask Normalization:** Converts integer DN/scaled reflectance (e.g., Sentinel-2 `0–10000` scaled by `1/10000`) to physical surface reflectance `[0.0, 1.0]` when values exceed `1.5`, masks cloud/shadow pixels if an SCL/QA mask is present, and propagates a unified boolean `valid_mask` across both periods.
- **Area Computation:** Converts pixel dimensions to square meters / hectares using CRS linear units (or geodesic/UTM projection estimation if geographic degrees are encountered).

### 2.4 Spectral Index Layer (`modules/vegetation_indices.py`)
- Computes `NDVI`, `BSI`, and `NDMI` arrays (`float32`) for both `T1` and `T2`.
- Enforces denominator epsilon (`|denom| < 1e-6`) and `valid_mask` checks, outputting `np.nan` for masked/invalid pixels and clamping extreme numerical noise to `[-1.0, 1.0]`.
- Calculates descriptive statistics (`mean`, `median`, `std`, `min`, `max`, `p10`, `p90`, valid pixel count, valid area in ha).

### 2.5 Temporal Change Detection Layer (`modules/change_detection.py`)
- Computes `ΔNDVI = NDVI_T2 - NDVI_T1`, `ΔBSI = BSI_T2 - BSI_T1`, `ΔNDMI = NDMI_T2 - NDMI_T1`.
- Computes relative percentage change safely only where `|T1| >= min_baseline_threshold` (avoiding division-by-zero explosions near zero crossings).
- Applies transparent rule-based classification into 5 interpretable change classes:
  1. Improving vegetation condition
  2. Relatively stable condition
  3. Declining vegetation condition
  4. Increasing bare-soil exposure
  5. Potentially vulnerable areas (simultaneous vegetation & moisture decline with bare-soil increase)

### 2.6 AI / Machine Learning Layer (`modules/machine_learning.py`)
- **Feature Matrix Construction:** Extracts valid pixels into an `(N_valid, D)` feature matrix using `NDVI_T1`, `NDVI_T2`, `BSI_T1`, `BSI_T2`, `NDMI_T1`, `NDMI_T2`, `ΔNDVI`, `ΔBSI`, `ΔNDMI`.
- **Sampling & Scaling:** Subsamples uniformly (e.g., up to 100,000 pixels) for training efficiency if the image is huge, applies `StandardScaler`, fits `KMeans` (`n_clusters` configurable, default `4` or `5`), and predicts cluster assignments for all valid pixels.
- **Cluster Profiling:** Computes cluster centroids in original physical units (`NDVI`, `BSI`, `NDMI`, `ΔNDVI`, `ΔBSI`, `ΔNDMI`) and auto-generates descriptive condition group labels (e.g., *Dense / Healthy Vegetation*, *Moderate / Seasonal Cover*, *Moisture-Stressed Cover*, *Sparse / Bare Soil Exposure*).
- **Optional Supervised Mode:** Accepts user-uploaded labeled GeoJSON polygons/points to train a `RandomForestClassifier` with spatial/stratified holdout evaluation—only active when genuine labeled samples exist.

### 2.7 Land Degradation Screening Layer (`modules/degradation_screening.py`)
- Computes a normalized composite screening score `S ∈ [0, 1]` from three configurable stress signals:
  - Vegetation decline component: `clip((-ΔNDVI) / norm_scale, 0, 1)`
  - Bare-soil increase component: `clip((ΔBSI) / norm_scale, 0, 1)`
  - Moisture decline component: `clip((-ΔNDMI) / norm_scale, 0, 1)`
- Weighted sum: `S = w_ndvi * C_ndvi + w_bsi * C_bsi + w_ndmi * C_ndmi` (weights normalized to sum to 1.0).
- Categorizes into `1: Low screening concern`, `2: Moderate screening concern`, `3: High screening concern` using configurable cutoffs.

### 2.8 GIS Visualization & Export Layer (`modules/gis_visualization.py`, `modules/report_generator.py`)
- Reprojects raster overlays to `EPSG:4326` PNG overlays with transparent nodata alpha channels for crisp rendering inside Folium `ImageOverlay` layers, accompanied by GeoJSON AOI boundaries, layer controls, and custom HTML legends.
- Generates high-DPI Matplotlib figures for PDF embedding and Plotly figures for interactive dashboard inspection.
- Exports multi-page ReportLab PDF reports, summary CSV tables, single/multi-band GeoTIFF files (`rasterio`), and GeoJSON zone summaries (`geopandas`).

---

## 3. Session State Data Contract (Streamlit)

To prevent redundant recomputation across pages, Streamlit `st.session_state` maintains structured state keys:
- `study_area`: Selected region metadata and optional AOI `GeoDataFrame`.
- `t1_bundle` / `t2_bundle`: Loaded band paths/arrays, sensor type, acquisition dates, and `is_demo` flag.
- `aligned_data`: Common-grid `T1` & `T2` reflectance stacks, `crs`, `transform`, `pixel_area_ha`, `valid_mask`.
- `indices_result`: `NDVI`, `BSI`, `NDMI` arrays and statistics for `T1` and `T2`.
- `change_result`: `Δ` arrays, class raster, class area statistics.
- `ml_result`: K-Means labels raster, cluster profiles, optional RF metrics.
- `screening_result`: Screening score array, concern class raster, area summary.
