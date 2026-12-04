"""Page 8: Download Reports (PDF, CSV, GeoTIFF, GeoJSON) & Project Methodology."""

from __future__ import annotations

import streamlit as st

from config import CHANGE_CLASSES, SCREENING_CLASSES
from modules.report_generator import (
    build_summary_csv_bytes,
    export_categorical_geojson_bytes,
    export_geotiff_bytes,
    generate_pdf_report,
)
from modules.ui_helpers import (
    init_page,
    render_hero,
    render_sidebar_status,
    require_processed_data,
)

init_page("Reports & About", icon="📄")
render_sidebar_status()
render_hero(
    "📄 Reports, Exports & Methodology",
    "Generate downloadable PDF assessment reports, numerical CSV tables, GeoTIFF rasters, and GeoJSON layers.",
)

tab_dl, tab_about = st.tabs(["⬇️ Download Reports & GIS Exports", "📚 About Project & Methodology"])

with tab_dl:
    if require_processed_data():
        aligned = st.session_state["aligned_data"]
        indices = st.session_state["indices_result"]
        change = st.session_state["change_result"]
        ml_res = st.session_state["ml_result"]
        screening = st.session_state["screening_result"]
        study_name = st.session_state.get("study_area_name", "Custom Study Area")

        st.markdown("#### 1. Comprehensive Assessment Report (PDF) & Summary Metrics (CSV)")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("📝 Build PDF Assessment Report", type="primary"):
                with st.spinner("Rendering maps, tables, and multi-page PDF via ReportLab..."):
                    pdf_bytes = generate_pdf_report(
                        study_area_name=study_name,
                        aligned=aligned,
                        indices=indices,
                        change=change,
                        screening=screening,
                        ml_result=ml_res,
                    )
                    st.session_state["cached_pdf_bytes"] = pdf_bytes
                st.success("PDF report ready for download!")

            if st.session_state.get("cached_pdf_bytes"):
                st.download_button(
                    "⬇️ Download TerraGuard_AI_Report.pdf",
                    data=st.session_state["cached_pdf_bytes"],
                    file_name="TerraGuard_AI_Assessment_Report.pdf",
                    mime="application/pdf",
                )

        with c2:
            csv_bytes = build_summary_csv_bytes(
                aligned, indices, change, screening, ml_result=ml_res
            )
            st.download_button(
                "⬇️ Download Numerical Summary (CSV)",
                data=csv_bytes,
                file_name="TerraGuard_AI_Summary_Metrics.csv",
                mime="text/csv",
            )

        st.divider()
        st.markdown("#### 2. Geospatial Raster (GeoTIFF) & Vector (GeoJSON) Outputs")
        g1, g2, g3, g4 = st.columns(4)
        g1.download_button(
            "⬇️ Screening Score (.tif)",
            data=export_geotiff_bytes(
                screening.score, aligned.crs, aligned.transform, description="Screening_Score"
            ),
            file_name="screening_score.tif",
            mime="image/tiff",
        )
        g2.download_button(
            "⬇️ Screening Classes (.tif)",
            data=export_geotiff_bytes(
                screening.screening_class,
                aligned.crs,
                aligned.transform,
                dtype="uint8",
                nodata=0,
                description="Screening_Class",
            ),
            file_name="screening_classes.tif",
            mime="image/tiff",
        )
        g3.download_button(
            "⬇️ Change Classes (.tif)",
            data=export_geotiff_bytes(
                change.change_class,
                aligned.crs,
                aligned.transform,
                dtype="uint8",
                nodata=0,
                description="Change_Classes",
            ),
            file_name="change_classes.tif",
            mime="image/tiff",
        )
        g4.download_button(
            "⬇️ ML Clusters (.tif)",
            data=export_geotiff_bytes(
                ml_res.cluster_map,
                aligned.crs,
                aligned.transform,
                dtype="uint8",
                nodata=0,
                description="KMeans_Clusters",
            ),
            file_name="kmeans_clusters.tif",
            mime="image/tiff",
        )

        v1, v2 = st.columns(2)
        v1.download_button(
            "⬇️ Screening Concern Zones (.geojson)",
            data=export_categorical_geojson_bytes(
                screening.screening_class,
                aligned.crs,
                aligned.transform,
                {k: v["label"] for k, v in SCREENING_CLASSES.items()},
            ),
            file_name="screening_zones.geojson",
            mime="application/geo+json",
        )
        v2.download_button(
            "⬇️ Change Detection Zones (.geojson)",
            data=export_categorical_geojson_bytes(
                change.change_class,
                aligned.crs,
                aligned.transform,
                {k: v["label"] for k, v in CHANGE_CLASSES.items()},
            ),
            file_name="change_zones.geojson",
            mime="application/geo+json",
        )

with tab_about:
    st.markdown(
        """
        ### About TerraGuard AI
        **TerraGuard AI** is a B.Tech Artificial Intelligence & Data Science project focused on
        preliminary land degradation screening using multi-temporal optical/SWIR Earth Observation imagery.

        #### Pipeline Architecture
        1. **Ingestion & Validation:** Accepts Sentinel-2 L2A (`B2, B3, B4, B8, B11`, optional `SCL`) or Landsat C2 L2 GeoTIFFs and GeoJSON/Shapefile AOIs.
        2. **Preprocessing:** Reprojects and resamples mixed-resolution bands (e.g., 10 m optical and 20 m SWIR) onto a canonical spatial grid before any pixel-wise math.
        3. **Spectral Indices:** Computes `NDVI`, `BSI`, and `NDMI` with safe zero-denominator and nodata handling.
        4. **Change Detection:** Computes `ΔNDVI`, `ΔBSI`, `ΔNDMI` and classifies shifts using configurable thresholds.
        5. **Explainable AI/ML:** Uses `StandardScaler` + `KMeans` to identify exploratory condition groups without fabricating ground truth; optional Random Forest activates only when genuine labeled vectors are uploaded.
        6. **Preliminary Screening Score:** Combines directional vegetation, bare-soil, and moisture stress signals with transparent weights into **Low / Moderate / High screening concern**.

        #### Ethical & Scientific Guardrails
        - Synthetic test data is always explicitly badged **`DEMO / SYNTHETIC`**.
        - No accuracy scores or statistics are ever invented without genuine reference data.
        - All outputs are preliminary screening indicators requiring seasonal context and field verification.
        """
    )
