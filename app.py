"""TerraGuard AI — Main Streamlit entry point and Project Overview."""

import numpy as np
import streamlit as st

from config import MAHARASHTRA_PRESETS, PROJECT_NAME, PROJECT_SUBTITLE
from modules.ui_helpers import init_page, render_hero, render_sidebar_status

init_page("Home", icon="🌍")
render_sidebar_status()

render_hero(
    f"🌍 {PROJECT_NAME}",
    PROJECT_SUBTITLE,
)

st.markdown(
    """
    <div class="tg-card">
        <h4>Project Overview</h4>
        <p>
        <b>TerraGuard AI</b> is an end-to-end Remote Sensing, GIS, and Explainable Machine Learning
        system designed to screen multi-temporal land surface changes—specifically vegetation vigor
        (<b>NDVI</b>), bare-soil exposure (<b>BSI</b>), and surface/canopy moisture (<b>NDMI</b>)—across
        Maharashtra, India and user-defined study areas worldwide.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

indices = st.session_state.get("indices_result")
aligned = st.session_state.get("aligned_data")
change = st.session_state.get("change_result")
screening = st.session_state.get("screening_result")

if indices is None or aligned is None or screening is None:
    st.subheader("Getting Started")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="tg-card">
                <h4>1. Study Area & Data Upload</h4>
                <p>Select a Maharashtra preset or upload an AOI boundary (GeoJSON/Shapefile),
                then load Period 1 (T1) and Period 2 (T2) Sentinel-2 L2A or Landsat GeoTIFFs—or try
                the clearly labeled <b>DEMO / SYNTHETIC</b> dataset.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="tg-card">
                <h4>2. Spectral Indices & AI/ML</h4>
                <p>TerraGuard AI aligns mixed 10m/20m grids, computes NDVI, BSI, and NDMI,
                detects temporal shifts, runs K-Means exploratory clustering, and calculates a
                configurable preliminary screening score.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="tg-card">
                <h4>3. Interactive GIS & Reports</h4>
                <p>Inspect interactive Folium maps with legends and layer controls, then export
                multi-page PDF reports, CSV metrics, GeoTIFF rasters, and GeoJSON outputs.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.info(
        "No dataset has been processed yet, so no analytical metrics are displayed. "
        "Open **1 Data Upload** from the left sidebar to begin."
    )
else:
    st.subheader("Active Analysis Summary")
    valid_px = int(np.sum(indices.valid_mask))
    total_ha = valid_px * aligned.pixel_area_ha
    high_row = screening.summary_df[screening.summary_df["Concern Level"] == 3].iloc[0]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Study Area", st.session_state.get("study_area_name", "Custom"))
    m2.metric("Valid Analyzed Area", f"{total_ha:,.2f} ha", f"{valid_px:,} px")
    m3.metric(
        "Mean NDVI (T1 → T2)",
        f"{indices.stats['T2']['NDVI']['mean']:.3f}",
        f"{change.delta_stats['delta_ndvi']['mean']:+.3f}",
    )
    m4.metric(
        "High Screening Concern",
        f"{high_row['Area (ha)']:,.2f} ha",
        f"{high_row['Share (%)']:.2f}% of AOI",
        delta_color="inverse",
    )

    m5, m6, m7, m8 = st.columns(4)
    m5.metric("Sensor", aligned.sensor)
    m6.metric("Observation Dates", f"{aligned.t1_date} vs {aligned.t2_date}")
    m7.metric(
        "Mean BSI (T1 → T2)",
        f"{indices.stats['T2']['BSI']['mean']:.3f}",
        f"{change.delta_stats['delta_bsi']['mean']:+.3f}",
        delta_color="inverse",
    )
    m8.metric(
        "Mean NDMI (T1 → T2)",
        f"{indices.stats['T2']['NDMI']['mean']:.3f}",
        f"{change.delta_stats['delta_ndmi']['mean']:+.3f}",
    )

    st.markdown("#### Screening Area Breakdown")
    st.dataframe(
        screening.summary_df[["Category", "Pixel Count", "Area (ha)", "Area (km²)", "Share (%)"]],
        use_container_width=True,
        hide_index=True,
    )

st.markdown(
    """
    <div class="tg-disclaimer">
        <b>Scientific Disclaimer:</b> TerraGuard AI provides a <i>preliminary remote-sensing screening
        assessment</i>. Spectral index changes between two dates can reflect seasonal crop cycles,
        rainfall variability, harvest timing, or atmospheric residual effects—not solely permanent
        land degradation. Field validation is required before land-management conclusions.
    </div>
    """,
    unsafe_allow_html=True,
)
