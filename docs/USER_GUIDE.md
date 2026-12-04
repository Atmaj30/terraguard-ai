# USER GUIDE: TerraGuard AI

## First-Time User Workflow

Follow these steps to run a complete land degradation screening session in TerraGuard AI:

### Step 1: Launch the Application
Run `python -m streamlit run app.py` and open `http://localhost:8501`.

### Step 2: Select a Study Area (`2_Study_Area`)
1. Open **Study Area** in the left sidebar.
2. Choose a Maharashtra preset district (e.g., *Beed (Marathwada)*, *Solapur*, *Yavatmal*) or upload your own `.geojson` / zipped `.zip` ESRI Shapefile boundary.
3. Click **Apply Preset Study Area Name** (or verify your uploaded AOI appears on the preview map).

### Step 3: Load Satellite Imagery (`1_Data_Upload`)
- **Option A — Genuine Satellite GeoTIFFs:**
  1. Choose **Sentinel-2 L2A** (or **Landsat 8/9 C2 L2**).
  2. Pick either **Single Multiband GeoTIFF per Period** or **Individual Spectral Band GeoTIFFs**.
  3. Upload Period 1 ($T_1$) and Period 2 ($T_2$) GeoTIFFs, enter observation dates, verify band mappings (`B2`, `B3`, `B4`, `B8`, `B11`, optional `SCL`), and click **Validate & Run Full Pipeline**.
- **Option B — Quick Offline Walkthrough (`DEMO / SYNTHETIC`):**
  1. Open the **Load DEMO / SYNTHETIC Dataset** tab.
  2. Select a Maharashtra region and click **Generate & Run DEMO / SYNTHETIC Pipeline**.
  3. Notice the amber **`DEMO / SYNTHETIC DATA ACTIVE`** banner confirming you are viewing simulated demonstration data.

### Step 4: Inspect Spectral Indices (`3_Indices_Analysis`)
- Switch across the **NDVI**, **BSI**, and **NDMI** tabs to inspect Period 1 vs Period 2 spatial maps, mean/median metrics, overlapping histograms, and download GeoTIFF layers.

### Step 5: Examine Temporal Change Detection (`4_Change_Detection`)
- View `ΔNDVI`, `ΔBSI`, `ΔNDMI`, and the 5-class Temporal Change Map.
- Expand **Configure Change Detection Thresholds** to test sensitivity to different cutoffs and click **Apply Thresholds & Recompute Downstream Outputs**.

### Step 6: Explore AI/ML Condition Groups (`5_AI_ML_Analysis`)
- Review **K-Means** cluster maps and centroid profiles (exploratory condition groups).
- Optionally, switch to the **Optional Supervised Random Forest** tab if you have a genuine labeled ground-truth GeoJSON/Shapefile covering at least 2 classes within the scene.

### Step 7: Review Preliminary Degradation Screening (`6_Degradation_Screening`)
- Adjust vegetation, bare-soil, and moisture stress weights or concern thresholds if needed.
- Inspect the Low / Moderate / High screening concern area table and map.

### Step 8: Unified GIS Viewer & Downloads (`7_GIS_Map_Viewer` & `8_Reports`)
- Use **GIS Map Viewer** to toggle any of the 9+ spatial overlays together with basemap and AOI layers.
- Open **Reports & About** to build and download `TerraGuard_AI_Assessment_Report.pdf`, CSV summary metrics, GeoTIFFs, and GeoJSON vector zones.
