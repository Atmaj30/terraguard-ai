# ACADEMIC PROJECT REPORT: TerraGuard AI

**Project Title:** TerraGuard AI – AI-Based Land Degradation Assessment and Monitoring Using Remote Sensing & GIS  
**Degree Program:** B.Tech in Artificial Intelligence and Data Science  

---

## Chapter 1: Introduction

### 1.1 Problem Statement
Semi-arid agricultural and scrubland regions—such as the Marathwada, Vidarbha, and Western Maharashtra rain-shadow zones in India—face recurring vegetation stress, topsoil exposure, and surface moisture depletion. Identifying spatial hotspots early requires repeatable, multi-temporal observation across wide geographic extents. Traditional field surveys alone are expensive, slow, and difficult to scale across entire districts.

### 1.2 Motivation
Openly accessible Earth Observation missions such as ESA's **Sentinel-2** (10–20 m resolution) and USGS/NASA **Landsat** (30 m resolution) provide free multi-spectral surface reflectance imagery. However, raw satellite files require CRS verification, multi-resolution band alignment, cloud/nodata masking, spectral index computation, and spatial change synthesis before non-specialists can interpret them. TerraGuard AI bridges this gap with a transparent, self-contained geospatial and AI screening application.

### 1.3 Objectives
1. Ingest and validate genuine multi-temporal GeoTIFF imagery (Sentinel-2 L2A & Landsat C2 L2) and GeoJSON/Shapefile AOIs without mandatory paid APIs.
2. Reproject, clip, and resample mixed-resolution bands (10 m and 20 m) onto a unified grid.
3. Compute **NDVI**, **BSI**, and **NDMI** accurately with numerical and nodata safeguards.
4. Perform $T_1$ vs $T_2$ temporal change detection with configurable thresholds and contextual caveats.
5. Apply explainable **K-Means clustering** (plus optional **Random Forest** strictly when genuine labeled reference data is supplied).
6. Compute a transparent **Preliminary Land Degradation Screening Score** (Low / Moderate / High concern).
7. Deliver interactive GIS maps, Plotly analytics, and automated PDF/CSV/GeoTIFF/GeoJSON exports.

---

## Chapter 2: Existing System vs. Proposed System

| Aspect | Existing Manual / Desktop GIS Workflow | Proposed System (TerraGuard AI) |
|---|---|---|
| **Workflow Integration** | Fragmented across standalone GIS software, scripts, and spreadsheets | Unified end-to-end web dashboard from upload to PDF report |
| **Multi-Resolution Alignment** | Requires manual resampling of 20 m SWIR to 10 m optical grid | Automated grid alignment, AOI clipping, and DN normalization |
| **Change & Screening** | Static single-index NDVI thresholds | Multi-indicator (NDVI + BSI + NDMI) configurable rules & composite score |
| **AI/ML Transparency** | Often black-box or unvalidated supervised claims | Honest unsupervised K-Means exploratory groups; RF gated on genuine labels |
| **Reporting & Export** | Manual chart screenshots and word-processor assembly | Automated ReportLab PDF, CSV, GeoTIFF, and GeoJSON exports |

---

## Chapter 3: System Architecture & Technology Stack

TerraGuard AI separates presentation (`app.py`, `pages/`) from core geospatial and ML processing (`modules/`), centralized settings (`config.py`), and automated tests (`tests/`).  
*(See [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) for the full architecture diagram and data contracts.)*

**Technologies Used:** Python 3.11+ (verified on 3.14.7), Streamlit, Rasterio, GeoPandas, Shapely, PyProj, NumPy, Pandas, Scikit-learn, Folium, Plotly, Matplotlib, Pillow, OpenCV, ReportLab, Pytest.

---

## Chapter 4: Dataset Details & Methodology

- **Primary Dataset:** Sentinel-2 Level-2A surface reflectance (`B2`, `B3`, `B4`, `B8` at 10 m; `B11`, `SCL` at 20 m).
- **Secondary Dataset:** Landsat 8/9 Collection 2 Level-2 (`SR_B2`–`SR_B6` at 30 m).
- **Demonstration Data:** Clearly labeled `DEMO/SYNTHETIC` multi-resolution GeoTIFFs generated in `data/demo/` for offline pipeline verification.

Core algorithms implemented:
1. Bilinear reprojection & resampling (`rasterio.warp.reproject`) + nearest-neighbor SCL cloud masking.
2. Spectral ratios (`NDVI`, `BSI`, `NDMI`) with $|D| < 10^{-6}$ zero-denominator protection.
3. Rule-based temporal change classification (`5` categories).
4. `StandardScaler` + `KMeans` (`k` configurable, deterministic centroid ordering, silhouette cohesion metric) and optional `RandomForestClassifier` with stratified holdout evaluation.
5. Weighted screening score $S \in [0, 1]$ mapped to Low / Moderate / High screening concern.

*(See [DATASET_GUIDE.md](DATASET_GUIDE.md) and [METHODOLOGY.md](METHODOLOGY.md) for equations and download instructions.)*

---

## Chapter 5: Testing, Verification & Results

- Automated verification is implemented in `tests/` using `pytest`, covering spectral index formulas, zero-denominator/NaN guards, invalid file/CRS error handling, mixed 10 m / 20 m alignment, AOI clipping, change detection, K-Means & optional Random Forest training, screening validation, and ReportLab PDF/CSV/GeoTIFF/GeoJSON generation.
- Dashboard verification confirms interactive rendering across all 8 pages without runtime errors, genuine metric computation (zero fabricated statistics in empty state), and working downloads.

---

## Chapter 6: Limitations, Conclusion & Future Scope

TerraGuard AI serves as a preliminary remote-sensing screening system rather than an official soil-degradation certification. Spectral shifts must be interpreted alongside seasonal crop cycles, rainfall records, and field checks. Future extensions include multi-year Sen's slope trend analysis, CHIRPS/IMD rainfall integration (RESTREND), and field-survey-calibrated supervised classification.  
*(See [LIMITATIONS.md](LIMITATIONS.md) for detailed scientific and technical boundaries.)*
