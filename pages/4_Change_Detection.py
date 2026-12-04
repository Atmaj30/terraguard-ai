"""Page 4: Temporal Change Detection (T1 vs T2) with Configurable Thresholds."""

from __future__ import annotations

import streamlit as st
from streamlit_folium import st_folium

from config import CHANGE_CLASSES, DEFAULT_CHANGE_THRESHOLDS
from modules.change_detection import detect_changes
from modules.degradation_screening import compute_degradation_screening
from modules.gis_visualization import (
    build_folium_raster_map,
    default_change_legend,
    plotly_category_bar,
)
from modules.machine_learning import run_kmeans_clustering
from modules.report_generator import export_geotiff_bytes
from modules.ui_helpers import (
    init_page,
    render_hero,
    render_sidebar_status,
    require_processed_data,
)

init_page("Change Detection", icon="📈")
render_sidebar_status()
render_hero(
    "📈 Temporal Change Detection (T1 vs T2)",
    "Compare spectral shifts between observation periods using transparent, configurable thresholds.",
)

if not require_processed_data():
    st.stop()

aligned = st.session_state["aligned_data"]
indices = st.session_state["indices_result"]
change = st.session_state["change_result"]

with st.expander("⚙️ Configure Change Detection Thresholds", expanded=False):
    cur = st.session_state.get("change_thresholds", dict(DEFAULT_CHANGE_THRESHOLDS))
    tc1, tc2, tc3, tc4 = st.columns(4)
    ndvi_dec = tc1.slider("NDVI Decline Threshold (≤)", -0.40, -0.01, float(cur["ndvi_decline"]), 0.01)
    ndvi_imp = tc2.slider("NDVI Improvement Threshold (≥)", 0.01, 0.40, float(cur["ndvi_improve"]), 0.01)
    bsi_inc = tc3.slider("BSI Bare-Soil Increase (≥)", 0.01, 0.40, float(cur["bsi_increase"]), 0.01)
    ndmi_dec = tc4.slider("NDMI Moisture Decline (≤)", -0.40, -0.01, float(cur["ndmi_decline"]), 0.01)

    if st.button("Apply Thresholds & Recompute Downstream Outputs", type="primary"):
        new_thresh = {
            "ndvi_decline": ndvi_dec,
            "ndvi_improve": ndvi_imp,
            "bsi_increase": bsi_inc,
            "ndmi_decline": ndmi_dec,
            "min_pct_baseline": float(cur.get("min_pct_baseline", 0.05)),
        }
        st.session_state["change_thresholds"] = new_thresh
        change = detect_changes(indices, new_thresh)
        st.session_state["change_result"] = change
        st.session_state["ml_result"] = run_kmeans_clustering(
            indices, change, n_clusters=st.session_state.get("n_clusters", 5)
        )
        st.session_state["screening_result"] = compute_degradation_screening(
            change,
            indices.valid_mask,
            aligned.pixel_area_ha,
            st.session_state.get("screening_config"),
        )
        st.success("Change detection, ML clusters, and screening updated!")

# Summary metrics
m1, m2, m3 = st.columns(3)
m1.metric(
    "Mean ΔNDVI (T2 - T1)",
    f"{change.delta_stats['delta_ndvi']['mean']:+.4f}",
    f"Median % change*: {change.delta_stats['pct_ndvi']['median']:+.1f}%",
)
m2.metric(
    "Mean ΔBSI (T2 - T1)",
    f"{change.delta_stats['delta_bsi']['mean']:+.4f}",
    f"Median % change*: {change.delta_stats['pct_bsi']['median']:+.1f}%",
    delta_color="inverse",
)
m3.metric(
    "Mean ΔNDMI (T2 - T1)",
    f"{change.delta_stats['delta_ndmi']['mean']:+.4f}",
    f"Median % change*: {change.delta_stats['pct_ndmi']['median']:+.1f}%",
)
st.caption("*Relative percentage change is computed only for pixels where |T1 index| ≥ 0.05 to avoid zero-crossing blowups.")

map_choice = st.radio(
    "Select Change Layer to Inspect",
    [
        "Classified Temporal Change Map",
        "ΔNDVI (Vegetation Change)",
        "ΔBSI (Bare-Soil Change)",
        "ΔNDMI (Moisture Change)",
    ],
    horizontal=True,
)

if map_choice == "Classified Temporal Change Map":
    fmap = build_folium_raster_map(
        layers=[
            {
                "name": "Temporal Change Classes",
                "array": change.change_class,
                "kind": "categorical",
                "color_map": {k: v["color"] for k, v in CHANGE_CLASSES.items()},
                "show": True,
            }
        ],
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title="Change Categories",
        legend_entries=default_change_legend(),
    )
elif map_choice == "ΔNDVI (Vegetation Change)":
    fmap = build_folium_raster_map(
        layers=[
            {
                "name": "ΔNDVI (T2 - T1)",
                "array": change.delta_ndvi,
                "kind": "continuous",
                "cmap": "RdYlGn",
                "vmin": -0.35,
                "vmax": 0.35,
                "show": True,
            }
        ],
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title="ΔNDVI",
        legend_entries=[("Vegetation Gain (+)", "#1A9850"), ("No Change (0)", "#FFFFBF"), ("Vegetation Loss (-)", "#D73027")],
    )
elif map_choice == "ΔBSI (Bare-Soil Change)":
    fmap = build_folium_raster_map(
        layers=[
            {
                "name": "ΔBSI (T2 - T1)",
                "array": change.delta_bsi,
                "kind": "continuous",
                "cmap": "RdYlGn_r",
                "vmin": -0.30,
                "vmax": 0.30,
                "show": True,
            }
        ],
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title="ΔBSI",
        legend_entries=[("Increased Bare Soil (+)", "#D73027"), ("No Change (0)", "#FFFFBF"), ("Reduced Bare Soil (-)", "#1A9850")],
    )
else:
    fmap = build_folium_raster_map(
        layers=[
            {
                "name": "ΔNDMI (T2 - T1)",
                "array": change.delta_ndmi,
                "kind": "continuous",
                "cmap": "BrBG",
                "vmin": -0.30,
                "vmax": 0.30,
                "show": True,
            }
        ],
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title="ΔNDMI",
        legend_entries=[("Moisture Increase (+)", "#01665E"), ("No Change (0)", "#F5F5F5"), ("Moisture Decline (-)", "#8C510A")],
    )

st_folium(fmap, width=None, height=470, key=f"chg_map_{map_choice}")

c_tbl, c_plt = st.columns([1.05, 1.15])
with c_tbl:
    st.markdown("#### Spatial Distribution of Change Classes")
    st.dataframe(
        change.class_summary[["Category", "Pixel Count", "Area (ha)", "Share (%)"]],
        use_container_width=True,
        hide_index=True,
    )
with c_plt:
    fig = plotly_category_bar(
        change.class_summary,
        "Category",
        "Area (ha)",
        "Color",
        "Area by Temporal Change Category (ha)",
    )
    st.plotly_chart(fig, use_container_width=True)

dl1, dl2, dl3, dl4 = st.columns(4)
dl1.download_button(
    "⬇️ ΔNDVI GeoTIFF",
    data=export_geotiff_bytes(change.delta_ndvi, aligned.crs, aligned.transform, description="Delta_NDVI"),
    file_name="delta_ndvi.tif",
    mime="image/tiff",
)
dl2.download_button(
    "⬇️ ΔBSI GeoTIFF",
    data=export_geotiff_bytes(change.delta_bsi, aligned.crs, aligned.transform, description="Delta_BSI"),
    file_name="delta_bsi.tif",
    mime="image/tiff",
)
dl3.download_button(
    "⬇️ ΔNDMI GeoTIFF",
    data=export_geotiff_bytes(change.delta_ndmi, aligned.crs, aligned.transform, description="Delta_NDMI"),
    file_name="delta_ndmi.tif",
    mime="image/tiff",
)
dl4.download_button(
    "⬇️ Change Classes GeoTIFF",
    data=export_geotiff_bytes(
        change.change_class, aligned.crs, aligned.transform, dtype="uint8", nodata=0, description="Change_Classes"
    ),
    file_name="change_classes.tif",
    mime="image/tiff",
)

st.markdown(
    """
    <div class="tg-disclaimer">
        <b>Important Interpretation Note:</b> An NDVI decline or BSI increase between two single-date
        scenes does <b>not</b> automatically prove permanent land degradation. Seasonal harvest cycles,
        delayed or uneven monsoon rainfall, tillage practices, land-use conversion, or undetected cloud
        haze can produce similar spectral shifts. Compare anniversary dates across multiple years and
        verify locally.
    </div>
    """,
    unsafe_allow_html=True,
)
