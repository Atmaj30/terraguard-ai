"""Page 2: Study Area Selection (Maharashtra Presets & Custom AOI Vector Upload)."""

from __future__ import annotations

import folium
import geopandas as gpd
import streamlit as st
from shapely.geometry import box
from streamlit_folium import st_folium

from config import MAHARASHTRA_PRESETS
from modules.data_loader import load_aoi_boundary
from modules.ui_helpers import init_page, render_hero, render_sidebar_status, run_full_pipeline

init_page("Study Area", icon="📍")
render_sidebar_status()
render_hero(
    "📍 Study Area & Boundary Selection",
    "Choose a Maharashtra focus district or upload a custom GeoJSON / ESRI Shapefile (.zip) boundary.",
)

col_left, col_right = st.columns([1.05, 1.35])

with col_left:
    preset_names = list(MAHARASHTRA_PRESETS.keys())
    current = st.session_state.get("study_area_name", preset_names[1])
    base_match = next((p for p in preset_names if p in current), preset_names[1])
    selected_preset = st.selectbox(
        "Maharashtra Study Area Preset / Mode",
        preset_names,
        index=preset_names.index(base_match),
    )
    info = MAHARASHTRA_PRESETS[selected_preset]
    st.markdown(
        f"""
        <div class="tg-card">
            <h4>{info['district']}</h4>
            <p><b>Region:</b> {info['region']}<br/>
            <b>Agro-Climatic Zone:</b> {info['agro_zone']}<br/>
            <b>Context:</b> {info['notes']}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if st.button("Apply Preset Study Area Name"):
        st.session_state["study_area_name"] = selected_preset
        if info["bbox"] is not None:
            b = info["bbox"]
            preset_gdf = gpd.GeoDataFrame(
                {"name": [selected_preset]},
                geometry=[box(b[0], b[1], b[2], b[3])],
                crs="EPSG:4326",
            )
            st.session_state["aoi_gdf"] = preset_gdf
        st.success(f"Study area set to: {selected_preset}")

    st.divider()
    st.markdown("#### Upload Custom AOI Boundary (Optional)")
    aoi_file = st.file_uploader(
        "GeoJSON (.geojson / .json) or Zipped Shapefile (.zip)",
        type=["geojson", "json", "zip"],
    )
    if aoi_file is not None:
        gdf, val = load_aoi_boundary(aoi_file, filename=aoi_file.name)
        if not val.is_valid:
            for e in val.errors:
                st.error(e)
        else:
            for w in val.warnings:
                st.warning(w)
            st.session_state["aoi_gdf"] = gdf
            st.session_state["study_area_name"] = f"Custom AOI ({aoi_file.name})"
            st.success(
                f"AOI loaded: {val.metadata['feature_count']} feature(s), CRS `{val.metadata['crs']}`."
            )

    if st.session_state.get("aoi_gdf") is not None:
        if st.button("Clear AOI Clipping (Use Full Raster Extent)"):
            st.session_state["aoi_gdf"] = None
            st.info("AOI polygon cleared.")

    if st.session_state.get("t1_bundle") and st.session_state.get("t2_bundle"):
        if st.button("🔄 Re-run Pipeline with Updated AOI", type="primary"):
            if run_full_pipeline():
                st.success("Pipeline updated with current AOI.")

with col_right:
    st.markdown("#### Study Area Map Preview")
    aoi_gdf = st.session_state.get("aoi_gdf")
    if aoi_gdf is not None and not aoi_gdf.empty:
        aoi_wgs = aoi_gdf.to_crs("EPSG:4326")
        bounds = aoi_wgs.total_bounds
        c_lat = (bounds[1] + bounds[3]) / 2.0
        c_lon = (bounds[0] + bounds[2]) / 2.0
        m = folium.Map(location=[c_lat, c_lon], zoom_start=11, control_scale=True)
        folium.GeoJson(
            aoi_wgs.__geo_interface__,
            name="Selected AOI",
            style_function=lambda _: {
                "fillColor": "#5C7A52",
                "fillOpacity": 0.2,
                "color": "#1F3B1D",
                "weight": 2.5,
            },
        ).add_to(m)
        m.fit_bounds([[bounds[1], bounds[0]], [bounds[3], bounds[2]]])
    elif info["bbox"] is not None:
        b = info["bbox"]
        m = folium.Map(
            location=[(b[1] + b[3]) / 2.0, (b[0] + b[2]) / 2.0],
            zoom_start=10,
            control_scale=True,
        )
        folium.Rectangle(
            bounds=[[b[1], b[0]], [b[3], b[2]]],
            color="#2D5A27",
            fill=True,
            fill_opacity=0.15,
            tooltip=selected_preset,
        ).add_to(m)
    else:
        # Center on Maharashtra, India
        m = folium.Map(location=[19.4, 76.0], zoom_start=6, control_scale=True)

    st_folium(m, width=None, height=480, key="study_area_map")
