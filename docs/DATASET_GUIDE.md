# DATASET GUIDE: TerraGuard AI

## 1. Primary Earth Observation Dataset: Sentinel-2 Level-2A

**Source:** European Space Agency (ESA) Copernicus Sentinel-2 Mission  
**Product Level:** Level-2A (Bottom-of-Atmosphere / Surface Reflectance, atmospherically corrected)  
**Scale Factor:** Integer DN values (`0–10000`, where `reflectance = DN / 10000.0`) or pre-scaled floating-point reflectance (`0.0–1.0`). TerraGuard AI automatically detects and normalizes `>1.5` DN values by dividing by `10000.0`.

### Required Spectral Bands

| Band | Name | Central Wavelength | Native Resolution | Role in TerraGuard AI |
|---|---|---|---|---|
| **B2** | Blue | ~490 nm | 10 m | Bare Soil Index (BSI) |
| **B3** | Green | ~560 nm | 10 m | True-color / visual verification & optional extensions |
| **B4** | Red | ~665 nm | 10 m | NDVI & BSI |
| **B8** | Near Infrared (NIR) | ~842 nm | 10 m | NDVI, BSI & NDMI |
| **B11** | Shortwave Infrared (SWIR-1) | ~1610 nm | 20 m | BSI & NDMI |
| **SCL** *(Optional)* | Scene Classification Layer | — | 20 m | Cloud, cloud shadow, cirrus & nodata masking |

---

## 2. Optional Secondary Dataset: Landsat 8/9 Collection 2 Level-2

**Source:** USGS / NASA Landsat Collection 2 Level-2 Surface Reflectance  
**Native Resolution:** 30 m across optical/SWIR bands  

| Band (OLI / OLI-2) | Name | Role in TerraGuard AI |
|---|---|---|
| **SR_B2** | Blue | Mapped to `Blue` (BSI) |
| **SR_B3** | Green | Mapped to `Green` |
| **SR_B4** | Red | Mapped to `Red` (NDVI, BSI) |
| **SR_B5** | NIR | Mapped to `NIR` (NDVI, BSI, NDMI) |
| **SR_B6** | SWIR-1 | Mapped to `SWIR` (BSI, NDMI) |

*(Note: Landsat Collection 2 Level-2 integer surface reflectance uses scale `0.0000275 * DN - 0.2`. TerraGuard AI includes a sensor selector so users can choose Sentinel-2 L2A or Landsat C2 L2 scaling, or pre-scaled float GeoTIFFs.)*

---

## 3. Area of Interest (AOI) Vector Boundaries

- **Accepted Formats:** `.geojson` / `.json` (RFC 7946 GeoJSON) or zipped ESRI Shapefile (`.zip` containing `.shp`, `.shx`, `.dbf`, `.prj`).
- **CRS Handling:** Any valid EPSG/WKT CRS is accepted and automatically reprojected to match the satellite raster CRS prior to clipping.
- **Maharashtra Study Area Presets:**
  - **Aurangabad / Chhatrapati Sambhajinagar (Marathwada):** Semi-arid rain-fed agricultural belt prone to seasonal moisture stress.
  - **Beed (Marathwada):** Drought-sensitive agrarian district with variable fallow/crop dynamics.
  - **Yavatmal (Vidarbha):** Mixed cotton/soybean cropland and scrubland fringe.
  - **Solapur (Western Maharashtra):** Rain-shadow zone with high bare-soil exposure during dry months.
  - **Ahmednagar / Ahilyanagar:** Semi-arid plateau with irrigated vs. rain-fed contrast.

---

## 4. How to Download Genuine Satellite Data (No Paid API Required)

### Method A: Copernicus Data Space Ecosystem (Browser)
1. Register a free account at **https://dataspace.copernicus.eu/**.
2. Open **Copernicus Browser** (`https://browser.dataspace.copernicus.eu/`).
3. Search or draw a polygon over your Maharashtra study area (e.g., Beed or Solapur).
4. Filter by **Sentinel-2** → **L2A**, **Cloud cover < 10%**.
5. Pick **Period 1 (T1)** (e.g., Post-monsoon Nov–Jan of Year 1) and **Period 2 (T2)** (same calendar window of Year 2 or 3 to minimize seasonal bias).
6. Use **Download / Analytical Export** → select **GeoTIFF (16-bit or 32-bit float)** with bands **B02, B03, B04, B08, B11** (and optionally **SCL**), or download the full `.SAFE` archive and extract the `IMG_DATA` `.jp2`/`.tif` bands (convertible with QGIS or `rasterio`).

### Method B: USGS EarthExplorer (Landsat Collection 2)
1. Create a free USGS ERS account at **https://earthexplorer.usgs.gov/**.
2. Select AOI, choose **Landsat Collection 2 Level-2**, filter `< 10%` cloud cover, and download the GeoTIFF band bundle.

### Method C: Optional Google Earth Engine (GEE) Export Script
For users who already have a free GEE account, a ready-to-paste export script is provided in the dashboard's **Data Upload** guide to export clipped 5-band Sentinel-2 L2A GeoTIFFs directly to Google Drive. **GEE authentication is completely optional**—TerraGuard AI runs fully offline using uploaded GeoTIFFs.

---

## 5. Demonstration Data Policy (`DEMO/SYNTHETIC`)

For classroom testing, automated `pytest` suites, and first-time UI walkthroughs without downloading gigabytes of imagery, TerraGuard AI provides a **synthetic multi-temporal dataset generator** saved under `data/demo/`.
- Every synthetic file and UI view is explicitly badged **`DEMO / SYNTHETIC DATA`**.
- Synthetic rasters simulate realistic Sentinel-2 reflectance ranges, mixed 10 m / 20 m grids, vegetation decline patches, bare-soil expansion zones, and moisture stress gradients—strictly for software demonstration, never presented as real satellite observations.
