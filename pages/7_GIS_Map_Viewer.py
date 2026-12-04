"""Page 7: Unified Multi-Layer GIS Map Viewer (All 9+ Layers with Controls)."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from config import CHANGE_CLASSES, SCREENING_CLASSES
from modules.gis_visualization import (
    build_folium_raster_map,
    default_change_legend,
    default_screening_legend,
)
from modules.ui_helpers import (
    init_page,
    render_hero,
    render_sidebar_status,
    require_processed_data,
)

init_page("GIS Map Viewer", icon="🗺️")
render_sidebar_status()
render_hero(
    "🗺️ Interactive GIS Map Viewer",
    "Explore all spectral, temporal change, ML cluster, and screening layers in one interactive map with basemap and layer toggles.",
)

if not require_processed_data():
    st.stop()

aligned = st.session_state["aligned_data"]
indices = st.session_state["indices_result"]
change = st.session_state["change_result"]
ml_res = st.session_state["ml_result"]
screening = st.session_state["screening_result"]

st.info(
    f"**Study Area:** {st.session_state.get('study_area_name', 'Custom')} | "
    f"**Periods:** {aligned.t1_date} vs {aligned.t2_date} | "
    f"**CRS:** {aligned.crs} | Use the top-right layer switcher on the map to toggle any layer."
)

active_default = st.selectbox(
    "Initial Visible Overlay & Legend",
    [
        "Land Degradation Screening Map",
        "Temporal Change Classes",
        "Machine-Learning Cluster Map",
        "NDVI (T2)",
        "BSI (T2)",
        "NDMI (T2)",
        "NDVI Change (ΔNDVI)",
        "BSI Change (ΔBSI)",
        "NDMI Change (ΔNDMI)",
    ],
)

layers = [
    {
        "name": "Land Degradation Screening Map",
        "array": screening.screening_class,
        "kind": "categorical",
        "color_map": {k: v["color"] for k, v in SCREENING_CLASSES.items()},
        "show": active_default == "Land Degradation Screening Map",
    },
    {
        "name": "Temporal Change Classes",
        "array": change.change_class,
        "kind": "categorical",
        "color_map": {k: v["color"] for k, v in CHANGE_CLASSES.items()},
        "show": active_default == "Temporal Change Classes",
    },
    {
        "name": "Machine-Learning Cluster Map",
        "array": ml_res.cluster_map,
        "kind": "categorical",
        "color_map": ml_res.color_map,
        "show": active_default == "Machine-Learning Cluster Map",
    },
    {
        "name": f"NDVI — T1 ({aligned.t1_date})",
        "array": indices.t1.ndvi,
        "kind": "continuous",
        "cmap": "RdYlGn",
        "vmin": -0.2,
        "vmax": 0.85,
        "show": False,
    },
    {
        "name": f"NDVI — T2 ({aligned.t2_date})",
        "array": indices.t2.ndvi,
        "kind": "continuous",
        "cmap": "RdYlGn",
        "vmin": -0.2,
        "vmax": 0.85,
        "show": active_default == "NDVI (T2)",
    },
    {
        "name": f"BSI — T1 ({aligned.t1_date})",
        "array": indices.t1.bsi,
        "kind": "continuous",
        "cmap": "YlOrBr",
        "vmin": -0.4,
        "vmax": 0.45,
        "show": False,
    },
    {
        "name": f"BSI — T2 ({aligned.t2_date})",
        "array": indices.t2.bsi,
        "kind": "continuous",
        "cmap": "YlOrBr",
        "vmin": -0.4,
        "vmax": 0.45,
        "show": active_default == "BSI (T2)",
    },
    {
        "name": f"NDMI — T1 ({aligned.t1_date})",
        "array": indices.t1.ndmi,
        "kind": "continuous",
        "cmap": "BrBG",
        "vmin": -0.45,
        "vmax": 0.55,
        "show": False,
    },
    {
        "name": f"NDMI — T2 ({aligned.t2_date})",
        "array": indices.t2.ndmi,
        "kind": "continuous",
        "cmap": "BrBG",
        "vmin": -0.45,
        "vmax": 0.55,
        "show": active_default == "NDMI (T2)",
    },
    {
        "name": "NDVI Change (ΔNDVI)",
        "array": change.delta_ndvi,
        "kind": "continuous",
        "cmap": "RdYlGn",
        "vmin": -0.35,
        "vmax": 0.35,
        "show": active_default == "NDVI Change (ΔNDVI)",
    },
    {
        "name": "BSI Change (ΔBSI)",
        "array": change.delta_bsi,
        "kind": "continuous",
        "cmap": "RdYlGn_r",
        "vmin": -0.30,
        "vmax": 0.30,
        "show": active_default == "BSI Change (ΔBSI)",
    },
    {
        "name": "NDMI Change (ΔNDMI)",
        "array": change.delta_ndmi,
        "kind": "continuous",
        "cmap": "BrBG",
        "vmin": -0.30,
        "vmax": 0.30,
        "show": active_default == "NDMI Change (ΔNDMI)",
    },
]

if active_default == "Land Degradation Screening Map":
    leg_title = "Preliminary Screening"
    leg_entries = default_screening_legend()
elif active_default == "Temporal Change Classes":
    leg_title = "Temporal Change Classes"
    leg_entries = default_change_legend()
elif active_default == "Machine-Learning Cluster Map":
    leg_title = "K-Means Exploratory Groups"
    leg_entries = [
        (
            f"C{int(r['Cluster'])}: {r['Exploratory Interpretation'].replace('Exploratory Group: ', '')}",
            r["Color"],
        )
        for _, r in ml_res.profile_df.iterrows()
    ]
else:
    leg_title = active_default
    leg_entries = [("Higher / Positive", "#2E7D32"), ("Neutral / Mid", "#E5D89F"), ("Lower / Stressed", "#B83227")]

fmap = build_folium_raster_map(
    layers=layers,
    src_crs=aligned.crs,
    src_transform=aligned.transform,
    aoi_gdf=aligned.aoi_gdf_aligned,
    legend_title=leg_title,
    legend_entries=leg_entries,
)

st_folium(fmap, width=None, height=620, key=f"unified_gis_map_{active_default}")
