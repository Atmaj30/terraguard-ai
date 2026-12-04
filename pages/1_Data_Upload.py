"""Page 1: Satellite Data Upload, Validation, Band Mapping, and Demo Loader."""

from __future__ import annotations

import streamlit as st

from config import CANONICAL_BANDS, MAHARASHTRA_PRESETS, SENSOR_PROFILES
from modules.data_loader import (
    generate_demo_dataset,
    inspect_raster_metadata,
    load_multiband_geotiff,
    load_singleband_geotiffs,
)
from modules.ui_helpers import init_page, render_hero, render_sidebar_status, run_full_pipeline

init_page("Data Upload", icon="🛰️")
render_sidebar_status()
render_hero(
    "🛰️ Satellite Data Upload & Ingestion",
    "Load genuine Sentinel-2 L2A or Landsat GeoTIFF imagery (multiband or individual bands) or run the DEMO / SYNTHETIC pipeline.",
)

with st.expander("📖 How to Obtain Genuine Satellite Data (Copernicus / USGS / Optional GEE)", expanded=False):
    st.markdown(
        """
        **1. Copernicus Data Space Ecosystem (Free Sentinel-2 L2A — Recommended):**
        - Visit [dataspace.copernicus.eu](https://dataspace.copernicus.eu/) and open **Copernicus Browser**.
        - Zoom to your target district in Maharashtra (e.g., Beed, Solapur, Yavatmal, Chhatrapati Sambhajinagar).
        - Filter **Sentinel-2 → L2A**, **Cloud coverage < 10%**.
        - Select **Period 1 (T1)** and **Period 2 (T2)** from the *same calendar season* (e.g., Nov–Jan of two different years) to reduce seasonal crop-cycle bias.
        - Export GeoTIFF bands **B02 (Blue), B03 (Green), B04 (Red), B08 (NIR), B11 (SWIR-1)**, and optionally **SCL**.

        **2. USGS EarthExplorer (Landsat 8/9 Collection 2 Level-2):**
        - Download SR_B2, SR_B3, SR_B4, SR_B5, SR_B6 from [earthexplorer.usgs.gov](https://earthexplorer.usgs.gov/).

        **3. Optional Google Earth Engine (GEE) Export Snippet (No API key needed in TerraGuard AI):**
        ```javascript
        // Paste in code.earthengine.google.com to export a clipped 5-band Sentinel-2 L2A GeoTIFF
        var aoi = ee.Geometry.Rectangle([75.65, 18.88, 75.95, 19.12]); // Example: Beed
        var s2 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
          .filterBounds(aoi)
          .filterDate('2024-11-01', '2024-12-15')
          .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 10))
          .median()
          .select(['B2', 'B3', 'B4', 'B8', 'B11', 'SCL']);
        Export.image.toDrive({image: s2.clip(aoi), description: 'S2_Beed_T2', scale: 10, region: aoi});
        ```
        """
    )

tab_real, tab_demo = st.tabs(["📂 Upload Genuine GeoTIFF Imagery", "🧪 Load DEMO / SYNTHETIC Dataset"])

with tab_demo:
    st.warning(
        "**DEMO / SYNTHETIC DATA:** Generates simulated 10m (B2, B3, B4, B8) and 20m (B11, SCL) "
        "Sentinel-2 GeoTIFF files in `data/demo/` strictly for testing and academic demonstration. "
        "Synthetic grids do NOT represent actual ground conditions."
    )
    demo_region = st.selectbox(
        "Select Maharashtra Region for Synthetic Grid Placement",
        [k for k in MAHARASHTRA_PRESETS.keys() if "Custom" not in k],
        index=1,
    )
    if st.button("🚀 Generate & Run DEMO / SYNTHETIC Pipeline", type="primary"):
        with st.spinner("Generating mixed-resolution synthetic Sentinel-2 GeoTIFFs..."):
            demo_out = generate_demo_dataset(region_name=demo_region)
            st.session_state["study_area_name"] = f"{demo_region} [DEMO/SYNTHETIC]"
            st.session_state["aoi_gdf"] = demo_out["aoi_gdf"]
            st.session_state["t1_bundle"] = demo_out["t1_bundle"]
            st.session_state["t2_bundle"] = demo_out["t2_bundle"]
        if run_full_pipeline():
            st.success("DEMO / SYNTHETIC dataset loaded and full pipeline completed!")

with tab_real:
    col_cfg1, col_cfg2, col_cfg3 = st.columns(3)
    with col_cfg1:
        sensor = st.selectbox("Satellite Dataset", list(SENSOR_PROFILES.keys()))
    with col_cfg2:
        upload_mode = st.radio(
            "Upload Format",
            ["Single Multiband GeoTIFF per Period", "Individual Spectral Band GeoTIFFs"],
            horizontal=False,
        )
    with col_cfg3:
        apply_scl = st.checkbox(
            "Apply SCL Cloud/Shadow Mask (if provided)",
            value=st.session_state.get("apply_cloud_mask", True),
        )
        st.session_state["apply_cloud_mask"] = apply_scl

    profile = SENSOR_PROFILES[sensor]
    band_labels = profile["band_labels"]

    if upload_mode == "Single Multiband GeoTIFF per Period":
        c_t1, c_t2 = st.columns(2)

        def _render_multiband_uploader(col, period_key: str, default_date: str):
            with col:
                st.markdown(f"#### Period {period_key}")
                acq_date = st.text_input(
                    f"{period_key} Observation Date / Label",
                    value=default_date,
                    key=f"mb_date_{period_key}",
                )
                up_file = st.file_uploader(
                    f"Upload {period_key} Multiband GeoTIFF (.tif/.tiff)",
                    type=["tif", "tiff"],
                    key=f"mb_file_{period_key}",
                )
                if up_file is not None:
                    val = inspect_raster_metadata(up_file)
                    if not val.is_valid:
                        for err in val.errors:
                            st.error(err)
                        return None
                    for warn in val.warnings:
                        st.warning(warn)

                    meta = val.metadata
                    st.caption(
                        f"Dimensions: `{meta['width']} × {meta['height']}` | "
                        f"Bands: `{meta['count']}` | CRS: `{meta['crs']}`"
                    )
                    band_count = int(meta["count"])
                    options = list(range(1, band_count + 1))
                    descs = meta["descriptions"]
                    fmt = lambda i: f"Band {i} ({descs[i - 1]})"

                    mapping: dict[str, int] = {}
                    for idx_pos, role in enumerate(CANONICAL_BANDS):
                        default_idx = min(idx_pos, band_count - 1)
                        mapping[role] = st.selectbox(
                            f"{period_key} → {band_labels[role]}",
                            options=options,
                            index=default_idx,
                            format_func=fmt,
                            key=f"mb_map_{period_key}_{role}",
                        )
                    scl_choice = st.selectbox(
                        f"{period_key} → Optional Cloud/SCL Band",
                        options=[None] + options,
                        index=0,
                        format_func=lambda x: "None" if x is None else fmt(x),
                        key=f"mb_map_{period_key}_scl",
                    )
                    return {
                        "file": up_file,
                        "mapping": mapping,
                        "scl": scl_choice,
                        "date": acq_date,
                    }
                return None

        cfg_t1 = _render_multiband_uploader(c_t1, "T1", "2022-11-15")
        cfg_t2 = _render_multiband_uploader(c_t2, "T2", "2025-11-15")

        if st.button("⚙️ Validate & Run Full Pipeline", type="primary", disabled=(cfg_t1 is None or cfg_t2 is None)):
            b1, v1 = load_multiband_geotiff(
                cfg_t1["file"],
                cfg_t1["mapping"],
                scl_band=cfg_t1["scl"],
                period_label="T1",
                acquisition_date=cfg_t1["date"],
                sensor=sensor,
                is_demo=False,
            )
            b2, v2 = load_multiband_geotiff(
                cfg_t2["file"],
                cfg_t2["mapping"],
                scl_band=cfg_t2["scl"],
                period_label="T2",
                acquisition_date=cfg_t2["date"],
                sensor=sensor,
                is_demo=False,
            )
            for v in (v1, v2):
                for e in v.errors:
                    st.error(e)
                for w in v.warnings:
                    st.warning(w)

            if b1 is not None and b2 is not None:
                st.session_state["t1_bundle"] = b1
                st.session_state["t2_bundle"] = b2
                if run_full_pipeline():
                    st.success("Uploaded imagery validated, aligned, and analyzed successfully!")

    else:
        c_t1, c_t2 = st.columns(2)

        def _render_singleband_uploader(col, period_key: str, default_date: str):
            with col:
                st.markdown(f"#### Period {period_key} Individual Bands")
                acq_date = st.text_input(
                    f"{period_key} Observation Date / Label",
                    value=default_date,
                    key=f"sb_date_{period_key}",
                )
                files: dict[str, object] = {}
                for role in CANONICAL_BANDS:
                    req_tag = " *(optional)*" if role == "green" else " *(required)*"
                    files[role] = st.file_uploader(
                        f"{period_key} {band_labels[role]}{req_tag}",
                        type=["tif", "tiff"],
                        key=f"sb_{period_key}_{role}",
                    )
                scl_up = st.file_uploader(
                    f"{period_key} Optional SCL / Cloud Mask (.tif)",
                    type=["tif", "tiff"],
                    key=f"sb_{period_key}_scl",
                )
                ready = all(files[r] is not None for r in ("blue", "red", "nir", "swir"))
                return {"files": files, "scl": scl_up, "date": acq_date, "ready": ready}

        sb_t1 = _render_singleband_uploader(c_t1, "T1", "2022-11-15")
        sb_t2 = _render_singleband_uploader(c_t2, "T2", "2025-11-15")

        if st.button(
            "⚙️ Validate & Run Full Pipeline",
            type="primary",
            disabled=not (sb_t1["ready"] and sb_t2["ready"]),
        ):
            b1, v1 = load_singleband_geotiffs(
                sb_t1["files"],
                scl_source=sb_t1["scl"],
                period_label="T1",
                acquisition_date=sb_t1["date"],
                sensor=sensor,
                is_demo=False,
            )
            b2, v2 = load_singleband_geotiffs(
                sb_t2["files"],
                scl_source=sb_t2["scl"],
                period_label="T2",
                acquisition_date=sb_t2["date"],
                sensor=sensor,
                is_demo=False,
            )
            for v in (v1, v2):
                for e in v.errors:
                    st.error(e)
                for w in v.warnings:
                    st.warning(w)
            if b1 is not None and b2 is not None:
                st.session_state["t1_bundle"] = b1
                st.session_state["t2_bundle"] = b2
                if run_full_pipeline():
                    st.success("Individual bands aligned across resolutions and analyzed successfully!")

# Satellite Data Information panel
aligned = st.session_state.get("aligned_data")
if aligned is not None:
    st.divider()
    st.subheader("📋 Satellite Data Information & Preprocessing Log")
    i1, i2, i3, i4 = st.columns(4)
    i1.metric("Sensor", aligned.sensor)
    i2.metric("Grid Shape", f"{aligned.width} × {aligned.height}")
    i3.metric("CRS", str(aligned.crs))
    i4.metric("Pixel Area", f"{aligned.pixel_area_m2:.1f} m²")
    for note in aligned.preprocessing_notes:
        st.caption(f"• {note}")
