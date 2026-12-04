# LIMITATIONS & FUTURE SCOPE: TerraGuard AI

## 1. Scientific & Remote Sensing Limitations

1. **Seasonal & Phenological Confounding:**
   - Comparing two single-date snapshots ($T_1$ and $T_2$) cannot distinguish permanent soil erosion or desertification from normal seasonal agricultural cycles (crop harvest, summer fallow, delayed monsoon onset).
   - **Mitigation:** Users are advised to compare anniversary dates (same calendar month/season) and supplement bi-temporal screening with multi-year time-series analysis.

2. **Mixed Spatial Resolution Resampling:**
   - Sentinel-2 `B2`, `B3`, `B4`, and `B8` are acquired at **10 m** spatial resolution, whereas `B11` (SWIR-1) and `SCL` are acquired at **20 m**. Bilinear resampling aligns `B11` mathematically onto the 10 m grid, but it does not physically sharpen true SWIR detail beyond 20 m.

3. **Cloud, Shadow, and Atmospheric Contamination:**
   - Unmasked thin cirrus, haze, or cloud shadows alter surface reflectance and can produce false vegetation drops or false bare-soil spikes. Even when the Sentinel-2 `SCL` band is supplied, automated cloud masks are imperfect.

4. **Lack of Universal Ground-Truth Labels:**
   - Without verified soil organic carbon, erosion severity, or field survey labels, supervised classification accuracy cannot be measured. Accordingly, TerraGuard AI defaults to unsupervised K-Means clustering and treats its outputs strictly as **exploratory condition groups**.

5. **Preliminary Screening Scope:**
   - The weighted screening score is a heuristic screening indicator combining `ΔNDVI`, `ΔBSI`, and `ΔNDMI`. It does **not** incorporate slope/topography, rainfall anomalies (e.g., CHIRPS/IMD), soil type, or land-tenure context, and is **not** a substitute for official land degradation certification or field sampling.

---

## 2. Technical & Software Limitations

- **Memory Constraints on Full Tiles:** Processing unclipped full Sentinel-2 tiles (`10980 × 10980` pixels) in browser-based Streamlit sessions can consume substantial RAM; therefore, TerraGuard AI clips to the user's AOI and applies a configurable `max_dimension` downsampling safeguard (`1600 px` default) for interactive responsiveness.
- **Geographic CRS Area Approximation:** When users upload unprojected `EPSG:4326` GeoTIFFs instead of projected UTM GeoTIFFs, pixel area in hectares is estimated using center-latitude metric conversion factors.

---

## 3. Future Research & Engineering Scope

1. **Multi-Year Time-Series Trend Modeling:** Integrate Sen's slope / Mann-Kendall trend analysis and harmonic phenology fitting across 5–10 years of imagery to separate structural trends from inter-annual rainfall variability.
2. **Climate & Ancillary Data Fusion:** Incorporate rainfall datasets (e.g., IMD / CHIRPS) to compute Rain-Use Efficiency (RUE) and Residual Trend (RESTREND) indicators, plus DEM-derived slope/erosion susceptibility.
3. **Soil & Field Validation Integration:** Partner with agricultural universities or watershed programs in Maharashtra to collect geo-tagged field ground truth, enabling calibrated Random Forest / Gradient Boosted land degradation mapping.
4. **Cloud-Native COG Streaming:** Support Cloud-Optimized GeoTIFF (COG) range requests and STAC API browsing (e.g., Copernicus / Element84 Earth Search) for tiled streaming of larger districts.
