# METHODOLOGY: TerraGuard AI

## 1. Scientific & Analytical Workflow

TerraGuard AI implements a six-stage remote sensing and machine learning workflow to screen land surface condition changes between a baseline period ($T_1$) and a comparison period ($T_2$):

1. **Data Validation & Ingestion**
2. **Spatial Alignment & Radiometric Normalization**
3. **Spectral Index Computation (NDVI, BSI, NDMI)**
4. **Multi-Temporal Change Detection**
5. **Unsupervised Machine Learning (K-Means) & Optional Supervised RF**
6. **Transparent Indicator-Based Degradation Screening**

---

## 2. Spatial Alignment & Preprocessing

Satellite sensors acquire bands at different spatial resolutions (Sentinel-2 `B2`, `B3`, `B4`, `B8` at **10 m**; `B11` and `SCL` at **20 m**). Performing pixel-wise arithmetic across mismatched grids produces alignment errors or shape mismatches.

TerraGuard AI enforces a strict canonical grid:
- Reference grid = highest-resolution optical band (`B4`/`B8`) from $T_1$, optionally clipped to the user's AOI polygon.
- Every band in $T_1$ and $T_2$ is reprojected and resampled onto the reference grid via `rasterio.warp.reproject`:
  - **Bilinear interpolation** for continuous surface reflectance bands (`B2`, `B3`, `B4`, `B8`, `B11`).
  - **Nearest-neighbor resampling** for discrete cloud/scene classification masks (`SCL`).
- Integer DN values are converted to physical surface reflectance $[0, 1]$, invalid/nodata/cloud pixels are masked out across both periods simultaneously (`valid_mask = valid_T1 & valid_T2`), ensuring fair pixel-to-pixel temporal comparison.

---

## 3. Spectral Indices

Let $\rho_{\text{Blue}}, \rho_{\text{Green}}, \rho_{\text{Red}}, \rho_{\text{NIR}}, \rho_{\text{SWIR}}$ denote surface reflectance values at each valid pixel.

### 3.1 Normalized Difference Vegetation Index (NDVI)
$$\text{NDVI} = \frac{\rho_{\text{NIR}} - \rho_{\text{Red}}}{\rho_{\text{NIR}} + \rho_{\text{Red}}}$$
- Sentinel-2: `(B8 - B4) / (B8 + B4)`
- **Range:** $[-1, 1]$. Healthy dense vegetation exhibits high NIR reflectance and strong Red absorption ($\text{NDVI} > 0.4$); sparse/stressed vegetation sits around $0.15\text{–}0.35$; bare soil/built-up hovers near $0.0\text{–}0.15$; water is $< 0$.

### 3.2 Bare Soil Index (BSI)
$$\text{BSI} = \frac{(\rho_{\text{SWIR}} + \rho_{\text{Red}}) - (\rho_{\text{NIR}} + \rho_{\text{Blue}})}{(\rho_{\text{SWIR}} + \rho_{\text{Red}}) + (\rho_{\text{NIR}} + \rho_{\text{Blue}})}$$
- Sentinel-2: `((B11 + B4) - (B8 + B2)) / ((B11 + B4) + (B8 + B2))`
- **Range:** $[-1, 1]$. Higher positive values correspond to stronger mineral/exposed bare-soil spectral signatures due to elevated SWIR and Red reflectance relative to NIR and Blue.

### 3.3 Normalized Difference Moisture Index (NDMI)
$$\text{NDMI} = \frac{\rho_{\text{NIR}} - \rho_{\text{SWIR}}}{\rho_{\text{NIR}} + \rho_{\text{SWIR}}}$$
- Sentinel-2: `(B8 - B11) / (B8 + B11)`
- **Range:** $[-1, 1]$. Sensitive to canopy water content and surface moisture; declining NDMI signals drying vegetation or reduced soil-canopy moisture retention.

### 3.4 Numerical Safety
For every ratio $N / D$, pixels where $|D| < 10^{-6}$ or either input band is `NaN`/masked are assigned `np.nan`. Valid ratios are clipped to $[-1.0, 1.0]$ to suppress sensor noise spikes.

---

## 4. Temporal Change Detection ($T_1 \to T_2$)

Absolute changes are computed for every mutually valid pixel:
$$\Delta\text{NDVI} = \text{NDVI}_{T_2} - \text{NDVI}_{T_1}$$
$$\Delta\text{BSI} = \text{BSI}_{T_2} - \text{BSI}_{T_1}$$
$$\Delta\text{NDMI} = \text{NDMI}_{T_2} - \text{NDMI}_{T_1}$$

Percentage change is reported **only** where $|I_{T_1}| \ge 0.05$ to prevent artificial blow-ups when baseline index values cross zero.

### Configurable Change Classification Rules
Using user-adjustable thresholds (defaults: $\tau_{\text{veg}} = 0.08$, $\tau_{\text{soil}} = 0.06$, $\tau_{\text{moist}} = 0.06$):
1. **Potentially vulnerable areas:** $\Delta\text{NDVI} \le -\tau_{\text{veg}}$ AND $\Delta\text{BSI} \ge \tau_{\text{soil}}$ AND $\Delta\text{NDMI} \le -\tau_{\text{moist}}$
2. **Increasing bare-soil exposure:** $\Delta\text{BSI} \ge \tau_{\text{soil}}$ (without meeting all three vulnerability conditions)
3. **Declining vegetation condition:** $\Delta\text{NDVI} \le -\tau_{\text{veg}}$
4. **Improving vegetation condition:** $\Delta\text{NDVI} \ge \tau_{\text{veg}}$ (and $\Delta\text{BSI} < \tau_{\text{soil}}$)
5. **Relatively stable condition:** All remaining valid pixels within tolerance bounds.

> **Important Scientific Caveat:** Spectral change between two dates does **not** by itself prove permanent land degradation. Agricultural crop rotation, harvest timing, monsoon rainfall differences, irrigation shifts, and residual cloud haze can all reduce NDVI or increase BSI temporarily. Anniversary-date pairing (same month/season in $T_1$ and $T_2$) and field verification are essential.

---

## 5. AI & Machine Learning Component

### 5.1 Unsupervised Clustering (K-Means)
- **Why K-Means?** In regional screening tasks without verified field ground-truth labels, supervised accuracy metrics would be scientifically invalid. K-Means provides fast, deterministic, interpretable partitioning of multi-dimensional spectral trajectories into **exploratory condition groups**.
- **Feature Vector (9 features per pixel):**
  `[NDVI_T1, NDVI_T2, BSI_T1, BSI_T2, NDMI_T1, NDMI_T2, ΔNDVI, ΔBSI, ΔNDMI]`
- **Preprocessing:** Zero/NaN removal (`valid_mask`) + `StandardScaler` (zero mean, unit variance) so indices with smaller variance do not get dominated.
- **Training & Output:** K-Means (`n_clusters` configurable, default `5`, `random_state=42`, `n_init=10`) trained on up to 100,000 uniformly sampled valid pixels and applied to all valid pixels. Cluster centroids are inverse-transformed to physical units and ranked/labeled descriptively (e.g., *High-Stress / Bare-Soil Transition*, *Moderate Vegetation Decline*, *Stable Moderate Cover*, *Healthy / Recovering Vegetation*).
- **Limitations:** Assumes roughly spherical clusters in standardized feature space; does not distinguish natural fallow harvesting from soil erosion without external context.

### 5.2 Optional Supervised Random Forest
If—and **only** if—the user uploads a genuine labeled ground-truth vector file (GeoJSON/Shapefile with a class column), TerraGuard AI extracts pixel features inside the labeled geometries, performs a stratified train/test split, trains a `RandomForestClassifier`, and reports honest confusion matrices, precision/recall/F1, and feature importances. No synthetic labels or fabricated accuracy scores are ever generated.

---

## 6. Land Degradation Screening Model

The screening model synthesizes three normalized directional stress indicators:
$$C_{\text{veg}} = \text{clip}\!\left(\frac{-\Delta\text{NDVI}}{S_{\text{veg}}}, 0, 1\right), \quad C_{\text{soil}} = \text{clip}\!\left(\frac{\Delta\text{BSI}}{S_{\text{soil}}}, 0, 1\right), \quad C_{\text{moist}} = \text{clip}\!\left(\frac{-\Delta\text{NDMI}}{S_{\text{moist}}}, 0, 1\right)$$
with default normalization scales $S_{\text{veg}} = S_{\text{soil}} = S_{\text{moist}} = 0.30$ (configurable) and default normalized weights $w_{\text{veg}} = 0.40$, $w_{\text{soil}} = 0.35$, $w_{\text{moist}} = 0.25$:
$$\text{Screening Score} = w_{\text{veg}} C_{\text{veg}} + w_{\text{soil}} C_{\text{soil}} + w_{\text{moist}} C_{\text{moist}} \in [0, 1]$$

**Screening Categories (configurable cutoffs, defaults $0.25$ and $0.55$):**
- **Low screening concern:** $\text{Score} < 0.25$
- **Moderate screening concern:** $0.25 \le \text{Score} < 0.55$
- **High screening concern:** $\text{Score} \ge 0.55$

**Disclaimer:** This score is an indicator-based **preliminary screening aid** designed to prioritize locations for closer inspection—it is **not** an official UNCCD/ISRO land degradation certification or a replacement for soil sampling and field surveys.
