"""Page 3: NDVI, BSI, and NDMI Spectral Indices Analysis (Period T1 & Period T2)."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from modules.gis_visualization import build_folium_raster_map, plotly_index_histogram
from modules.report_generator import export_geotiff_bytes
from modules.ui_helpers import (
    init_page,
    render_hero,
    render_sidebar_status,
    require_processed_data,
)

init_page("Indices Analysis", icon="🌿")
render_sidebar_status()
render_hero(
    "🌿 Spectral Indices Analysis (NDVI, BSI, NDMI)",
    "Examine vegetation vigor, bare-soil exposure, and surface/canopy moisture across both observation periods.",
)

if not require_processed_data():
    st.stop()

aligned = st.session_state["aligned_data"]
indices = st.session_state["indices_result"]

tab_ndvi, tab_bsi, tab_ndmi = st.tabs(
    ["🌱 NDVI (Vegetation)", "🏜️ BSI (Bare Soil)", "💧 NDMI (Moisture)"]
)


def _render_index_tab(
    idx_key: str,
    title: str,
    formula: str,
    purpose: str,
    arr_t1,
    arr_t2,
    cmap: str,
    vmin: float,
    vmax: float,
    legend_entries: list[tuple[str, str]],
) -> None:
    st.markdown(
        f"""
        <div class="tg-card">
            <h4>{title}</h4>
            <p><b>Formula:</b> <code>{formula}</code><br/>{purpose}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1 = indices.stats["T1"][idx_key]
    s2 = indices.stats["T2"][idx_key]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(f"{idx_key} Mean ({aligned.t1_date})", f"{s1['mean']:.4f}", f"Median: {s1['median']:.4f}")
    c2.metric(f"{idx_key} Mean ({aligned.t2_date})", f"{s2['mean']:.4f}", f"Median: {s2['median']:.4f}")
    c3.metric(f"{idx_key} Range (T2)", f"[{s2['min']:.3f}, {s2['max']:.3f}]")
    c4.metric("Valid Analyzed Area", f"{s2['valid_area_ha']:,.2f} ha")

    period_view = st.radio(
        f"Map Layer Selection ({idx_key})",
        [f"Period 1 ({aligned.t1_date})", f"Period 2 ({aligned.t2_date})", "Both Layers (Toggle in Map)"],
        horizontal=True,
        key=f"view_{idx_key}",
    )

    layers = []
    if "Period 1" in period_view or "Both" in period_view:
        layers.append(
            {
                "name": f"{idx_key} — T1 ({aligned.t1_date})",
                "array": arr_t1,
                "kind": "continuous",
                "cmap": cmap,
                "vmin": vmin,
                "vmax": vmax,
                "show": "Period 1" in period_view,
            }
        )
    if "Period 2" in period_view or "Both" in period_view:
        layers.append(
            {
                "name": f"{idx_key} — T2 ({aligned.t2_date})",
                "array": arr_t2,
                "kind": "continuous",
                "cmap": cmap,
                "vmin": vmin,
                "vmax": vmax,
                "show": True,
            }
        )

    fmap = build_folium_raster_map(
        layers=layers,
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title=f"{idx_key} Scale",
        legend_entries=legend_entries,
    )
    st_folium(fmap, width=None, height=460, key=f"map_{idx_key}")

    fig = plotly_index_histogram(
        arr_t1, arr_t2, idx_key, t1_label=aligned.t1_date, t2_label=aligned.t2_date
    )
    st.plotly_chart(fig, use_container_width=True)

    d1, d2 = st.columns(2)
    with d1:
        st.download_button(
            f"⬇️ Download {idx_key} (T1) GeoTIFF",
            data=export_geotiff_bytes(
                arr_t1, aligned.crs, aligned.transform, description=f"{idx_key}_T1"
            ),
            file_name=f"{idx_key}_T1.tif",
            mime="image/tiff",
            key=f"dl_{idx_key}_t1",
        )
    with d2:
        st.download_button(
            f"⬇️ Download {idx_key} (T2) GeoTIFF",
            data=export_geotiff_bytes(
                arr_t2, aligned.crs, aligned.transform, description=f"{idx_key}_T2"
            ),
            file_name=f"{idx_key}_T2.tif",
            mime="image/tiff",
            key=f"dl_{idx_key}_t2",
        )


with tab_ndvi:
    _render_index_tab(
        "NDVI",
        "Normalized Difference Vegetation Index (NDVI)",
        "(NIR - Red) / (NIR + Red)  |  Sentinel-2: (B8 - B4) / (B8 + B4)",
        "Higher positive values indicate healthier, denser green vegetation; values near zero indicate bare soil or sparse cover.",
        indices.t1.ndvi,
        indices.t2.ndvi,
        cmap="RdYlGn",
        vmin=-0.2,
        vmax=0.85,
        legend_entries=[
            ("Dense Vegetation (> 0.50)", "#1A9850"),
            ("Moderate Cover (0.25 – 0.50)", "#A6D96A"),
            ("Sparse / Stressed (0.05 – 0.25)", "#FEE08B"),
            ("Bare Soil / Non-Veg (< 0.05)", "#D73027"),
        ],
    )

with tab_bsi:
    _render_index_tab(
        "BSI",
        "Bare Soil Index (BSI)",
        "((SWIR + Red) - (NIR + Blue)) / ((SWIR + Red) + (NIR + Blue))",
        "Positive values highlight exposed mineral soil, fallow fields, or sparsely vegetated surfaces.",
        indices.t1.bsi,
        indices.t2.bsi,
        cmap="YlOrBr",
        vmin=-0.4,
        vmax=0.45,
        legend_entries=[
            ("High Bare-Soil Signal (> 0.15)", "#8C2D04"),
            ("Moderate Exposed Soil (0.00 – 0.15)", "#EC7014"),
            ("Mixed / Vegetated (< 0.00)", "#FFF7BC"),
        ],
    )

with tab_ndmi:
    _render_index_tab(
        "NDMI",
        "Normalized Difference Moisture Index (NDMI)",
        "(NIR - SWIR) / (NIR + SWIR)  |  Sentinel-2: (B8 - B11) / (B8 + B11)",
        "Captures vegetation canopy water content and surface moisture; negative shifts suggest drying or water stress.",
        indices.t1.ndmi,
        indices.t2.ndmi,
        cmap="BrBG",
        vmin=-0.45,
        vmax=0.55,
        legend_entries=[
            ("High Moisture / Canopy Water (> 0.20)", "#01665E"),
            ("Moderate Moisture (0.00 – 0.20)", "#80CDC1"),
            ("Dry / Water-Stressed (< 0.00)", "#8C510A"),
        ],
    )
