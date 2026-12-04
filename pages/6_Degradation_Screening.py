"""Page 6: Transparent Indicator-Based Preliminary Land Degradation Screening."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from config import DEFAULT_SCREENING_CONFIG, SCREENING_CLASSES
from modules.degradation_screening import compute_degradation_screening
from modules.gis_visualization import (
    build_folium_raster_map,
    default_screening_legend,
    plotly_category_bar,
)
from modules.report_generator import export_categorical_geojson_bytes, export_geotiff_bytes
from modules.ui_helpers import (
    init_page,
    render_hero,
    render_sidebar_status,
    require_processed_data,
)

init_page("Degradation Screening", icon="🛡️")
render_sidebar_status()
render_hero(
    "🛡️ Preliminary Land Degradation Screening",
    "Transparent weighted screening score combining vegetation loss, bare-soil increase, and moisture decline.",
)

if not require_processed_data():
    st.stop()

aligned = st.session_state["aligned_data"]
indices = st.session_state["indices_result"]
change = st.session_state["change_result"]
screening = st.session_state["screening_result"]

with st.expander("⚙️ Configure Screening Weights, Normalization & Concern Cutoffs", expanded=False):
    cur = st.session_state.get("screening_config", dict(DEFAULT_SCREENING_CONFIG))
    w1, w2, w3 = st.columns(3)
    w_veg = w1.slider("Weight: Vegetation Decline (-ΔNDVI)", 0.0, 1.0, float(cur["weight_veg"]), 0.05)
    w_soil = w2.slider("Weight: Bare-Soil Increase (+ΔBSI)", 0.0, 1.0, float(cur["weight_soil"]), 0.05)
    w_moist = w3.slider("Weight: Moisture Decline (-ΔNDMI)", 0.0, 1.0, float(cur["weight_moist"]), 0.05)

    c1, c2, c3 = st.columns(3)
    norm_scale = c1.slider("Stress Normalization Scale (Δ magnitude for 1.0)", 0.10, 0.60, float(cur["norm_scale_veg"]), 0.05)
    low_max = c2.slider("Low → Moderate Cutoff", 0.05, 0.50, float(cur["low_max"]), 0.05)
    mod_max = c3.slider("Moderate → High Cutoff", 0.25, 0.90, float(cur["moderate_max"]), 0.05)

    if st.button("Apply Screening Parameters", type="primary"):
        if (w_veg + w_soil + w_moist) <= 0:
            st.error("At least one weight must be greater than 0.")
        elif mod_max <= low_max:
            st.error("Moderate → High cutoff must exceed Low → Moderate cutoff.")
        else:
            new_cfg = {
                "weight_veg": w_veg,
                "weight_soil": w_soil,
                "weight_moist": w_moist,
                "norm_scale_veg": norm_scale,
                "norm_scale_soil": norm_scale,
                "norm_scale_moist": norm_scale,
                "low_max": low_max,
                "moderate_max": mod_max,
            }
            st.session_state["screening_config"] = new_cfg
            screening = compute_degradation_screening(
                change, indices.valid_mask, aligned.pixel_area_ha, new_cfg
            )
            st.session_state["screening_result"] = screening
            st.success("Screening score and categories recomputed!")

used = screening.config_used
st.markdown(
    f"""
    <div class="tg-card">
        <h4>Score Formula (Normalized Weights)</h4>
        <p>
        <code>Score = {used['weight_veg']:.2f} × clip(-ΔNDVI/{used['norm_scale_veg']:.2f}, 0, 1)
        + {used['weight_soil']:.2f} × clip(ΔBSI/{used['norm_scale_soil']:.2f}, 0, 1)
        + {used['weight_moist']:.2f} × clip(-ΔNDMI/{used['norm_scale_moist']:.2f}, 0, 1)</code><br/>
        Cutoffs: <b>Low</b> (&lt; {used['low_max']:.2f}), <b>Moderate</b> ({used['low_max']:.2f} – {used['moderate_max']:.2f}),
        <b>High</b> (≥ {used['moderate_max']:.2f}).
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Metrics row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Mean Screening Score", f"{screening.score_stats['mean']:.3f}", f"Max: {screening.score_stats['max']:.3f}")
for col_obj, lvl in zip((m2, m3, m4), (1, 2, 3)):
    row = screening.summary_df[screening.summary_df["Concern Level"] == lvl].iloc[0]
    col_obj.metric(row["Category"], f"{row['Area (ha)']:,.2f} ha", f"{row['Share (%)']:.2f}%")

view_mode = st.radio(
    "Map View",
    ["Screening Concern Categories", "Continuous Screening Score (0 to 1)"],
    horizontal=True,
)

if view_mode == "Screening Concern Categories":
    fmap = build_folium_raster_map(
        layers=[
            {
                "name": "Preliminary Screening Categories",
                "array": screening.screening_class,
                "kind": "categorical",
                "color_map": {k: v["color"] for k, v in SCREENING_CLASSES.items()},
                "show": True,
            }
        ],
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title="Preliminary Screening Concern",
        legend_entries=default_screening_legend(),
    )
else:
    fmap = build_folium_raster_map(
        layers=[
            {
                "name": "Composite Screening Score",
                "array": screening.score,
                "kind": "continuous",
                "cmap": "RdYlGn_r",
                "vmin": 0.0,
                "vmax": 0.85,
                "show": True,
            }
        ],
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title="Screening Score",
        legend_entries=[
            ("High Concern (≥ 0.55)", "#B83227"),
            ("Moderate Concern (0.25–0.55)", "#D99B26"),
            ("Low Concern (< 0.25)", "#3B8C52"),
        ],
    )

st_folium(fmap, width=None, height=470, key=f"scr_map_{view_mode}")

c1, c2 = st.columns([1.05, 1.15])
with c1:
    st.markdown("#### Area Breakdown by Screening Category")
    st.dataframe(
        screening.summary_df[["Category", "Pixel Count", "Area (ha)", "Area (km²)", "Share (%)"]],
        use_container_width=True,
        hide_index=True,
    )
with c2:
    fig = plotly_category_bar(
        screening.summary_df,
        "Category",
        "Area (ha)",
        "Color",
        "Screening Area Breakdown (ha)",
    )
    st.plotly_chart(fig, use_container_width=True)

d1, d2, d3 = st.columns(3)
d1.download_button(
    "⬇️ Screening Score GeoTIFF",
    data=export_geotiff_bytes(screening.score, aligned.crs, aligned.transform, description="Screening_Score"),
    file_name="screening_score.tif",
    mime="image/tiff",
)
d2.download_button(
    "⬇️ Screening Categories GeoTIFF",
    data=export_geotiff_bytes(
        screening.screening_class, aligned.crs, aligned.transform, dtype="uint8", nodata=0, description="Screening_Class"
    ),
    file_name="screening_classes.tif",
    mime="image/tiff",
)
d3.download_button(
    "⬇️ Screening Zones GeoJSON",
    data=export_categorical_geojson_bytes(
        screening.screening_class,
        aligned.crs,
        aligned.transform,
        {k: v["label"] for k, v in SCREENING_CLASSES.items()},
    ),
    file_name="screening_zones.geojson",
    mime="application/geo+json",
)

st.markdown(
    """
    <div class="tg-disclaimer">
        <b>Preliminary Screening Notice:</b> This output is a <b>preliminary indicator-based screening tool</b>
        to help prioritize locations for closer inspection. It is <b>not</b> an official land degradation
        certification or a substitute for soil testing and ground-truth field validation.
    </div>
    """,
    unsafe_allow_html=True,
)
