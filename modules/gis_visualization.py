"""GIS mapping (Folium), static publication maps (Matplotlib), and interactive charts (Plotly)."""

from __future__ import annotations

import io
from typing import Any

import branca.element as branca_el
import folium
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from rasterio.transform import Affine
from rasterio.warp import Resampling, calculate_default_transform, reproject

from config import CHANGE_CLASSES, SCREENING_CLASSES


def _hex_to_rgba(hex_color: str, alpha: int = 215) -> tuple[int, int, int, int]:
    """Convert #RRGGBB or #RRGGBBAA hex string into RGBA 0-255 tuple."""
    h = hex_color.lstrip("#")
    if len(h) == 8:
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), alpha


def reproject_array_to_wgs84(
    array: np.ndarray,
    src_crs: Any,
    src_transform: Affine,
    is_categorical: bool = False,
) -> tuple[np.ndarray, list[list[float]]]:
    """Reproject a 2D array to EPSG:4326 for Folium ImageOverlay."""
    h, w = array.shape
    left = float(src_transform.c)
    top = float(src_transform.f)
    right = float(src_transform.c + src_transform.a * w)
    bottom = float(src_transform.f + src_transform.e * h)

    dst_crs = "EPSG:4326"
    dst_transform, dst_w, dst_h = calculate_default_transform(
        src_crs, dst_crs, w, h, left, bottom, right, top
    )

    if is_categorical:
        dst = np.zeros((dst_h, dst_w), dtype=np.int32)
        reproject(
            source=array.astype(np.int32),
            destination=dst,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=0,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=0,
            resampling=Resampling.nearest,
        )
    else:
        dst = np.full((dst_h, dst_w), np.nan, dtype=np.float32)
        reproject(
            source=array.astype(np.float32),
            destination=dst,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )

    w_left = float(dst_transform.c)
    w_top = float(dst_transform.f)
    w_right = float(dst_transform.c + dst_transform.a * dst_w)
    w_bottom = float(dst_transform.f + dst_transform.e * dst_h)
    folium_bounds = [[w_bottom, w_left], [w_top, w_right]]
    return dst, folium_bounds


def continuous_to_rgba(
    arr: np.ndarray, cmap_name: str, vmin: float, vmax: float, alpha: float = 0.85
) -> np.ndarray:
    """Colorize a continuous 2D float array into RGBA uint8 with transparent NaNs."""
    cmap = plt.get_cmap(cmap_name)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    valid = np.isfinite(arr)
    safe_arr = np.where(valid, arr, vmin)
    rgba_float = cmap(norm(safe_arr))
    rgba_float[..., 3] = np.where(valid, alpha, 0.0)
    return (rgba_float * 255).astype(np.uint8)


def categorical_to_rgba(
    arr: np.ndarray, color_map: dict[int, str], alpha: int = 215
) -> np.ndarray:
    """Colorize an integer class raster into RGBA uint8 with class 0 transparent."""
    rgba = np.zeros((*arr.shape, 4), dtype=np.uint8)
    for cid, hex_col in color_map.items():
        if cid == 0:
            continue
        r, g, b, a = _hex_to_rgba(hex_col, alpha=alpha)
        mask = arr == cid
        rgba[mask] = (r, g, b, a)
    return rgba


def _add_legend_html(
    fmap: folium.Map,
    title: str,
    entries: list[tuple[str, str]],
) -> None:
    """Attach a compact floating legend box to a Folium map."""
    items_html = "".join(
        f'<div style="display:flex;align-items:center;margin:3px 0;">'
        f'<span style="display:inline-block;width:13px;height:13px;background:{col};'
        f'border:1px solid #444;margin-right:7px;border-radius:2px;"></span>'
        f'<span style="font-size:12px;color:#222;">{lbl}</span></div>'
        for lbl, col in entries
    )
    html = (
        f'<div style="position:fixed;bottom:24px;left:24px;z-index:9999;'
        f'background:rgba(255,255,255,0.93);padding:9px 12px;border-radius:8px;'
        f'border:1px solid #ccc;box-shadow:0 2px 6px rgba(0,0,0,0.18);max-width:260px;">'
        f'<div style="font-weight:700;font-size:12.5px;margin-bottom:5px;color:#1f3b1d;">{title}</div>'
        f'{items_html}</div>'
    )
    fmap.get_root().html.add_child(branca_el.Element(html))


def build_folium_raster_map(
    layers: list[dict[str, Any]],
    src_crs: Any,
    src_transform: Affine,
    aoi_gdf: gpd.GeoDataFrame | None = None,
    legend_title: str | None = None,
    legend_entries: list[tuple[str, str]] | None = None,
    zoom_start: int = 12,
) -> folium.Map:
    """Create a Folium map with one or more raster ImageOverlays, AOI boundary, and controls.

    Each item in `layers` is a dict with keys:
      - name: str
      - array: 2D np.ndarray
      - kind: "continuous" | "categorical"
      - cmap: str (for continuous)
      - vmin, vmax: float (for continuous)
      - color_map: dict[int, str] (for categorical)
      - show: bool (default True for first layer)
    """
    bounds_wgs84 = None
    prepared_layers = []

    for idx, layer in enumerate(layers):
        is_cat = layer["kind"] == "categorical"
        reproj_arr, bounds = reproject_array_to_wgs84(
            layer["array"], src_crs, src_transform, is_categorical=is_cat
        )
        bounds_wgs84 = bounds
        if is_cat:
            rgba = categorical_to_rgba(reproj_arr, layer["color_map"])
        else:
            rgba = continuous_to_rgba(
                reproj_arr,
                layer.get("cmap", "RdYlGn"),
                layer.get("vmin", -1.0),
                layer.get("vmax", 1.0),
            )
        prepared_layers.append(
            {
                "name": layer["name"],
                "rgba": rgba,
                "bounds": bounds,
                "show": layer.get("show", idx == 0),
            }
        )

    if bounds_wgs84 is not None:
        center_lat = (bounds_wgs84[0][0] + bounds_wgs84[1][0]) / 2.0
        center_lon = (bounds_wgs84[0][1] + bounds_wgs84[1][1]) / 2.0
    elif aoi_gdf is not None and not aoi_gdf.empty:
        b = aoi_gdf.to_crs("EPSG:4326").total_bounds
        center_lat = (b[1] + b[3]) / 2.0
        center_lon = (b[0] + b[2]) / 2.0
    else:
        center_lat, center_lon = 19.0, 75.5

    fmap = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=zoom_start,
        tiles="OpenStreetMap",
        control_scale=True,
    )
    folium.TileLayer(
        tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        attr="Esri World Imagery",
        name="Satellite Basemap (Esri)",
        overlay=False,
        control=True,
    ).add_to(fmap)

    for item in prepared_layers:
        folium.raster_layers.ImageOverlay(
            image=item["rgba"],
            bounds=item["bounds"],
            name=item["name"],
            opacity=0.88,
            interactive=True,
            cross_origin=False,
            show=item["show"],
        ).add_to(fmap)

    if aoi_gdf is not None and not aoi_gdf.empty:
        aoi_wgs = aoi_gdf.to_crs("EPSG:4326")
        folium.GeoJson(
            aoi_wgs.__geo_interface__,
            name="Study Area Boundary (AOI)",
            style_function=lambda _: {
                "fillColor": "none",
                "color": "#1B4332",
                "weight": 2.5,
                "dashArray": "5, 4",
            },
        ).add_to(fmap)

    if bounds_wgs84 is not None:
        fmap.fit_bounds(bounds_wgs84)

    folium.LayerControl(collapsed=False).add_to(fmap)

    if legend_title and legend_entries:
        _add_legend_html(fmap, legend_title, legend_entries)

    return fmap


def render_static_map_png(
    array: np.ndarray,
    title: str,
    kind: str = "continuous",
    cmap: str = "RdYlGn",
    vmin: float = -1.0,
    vmax: float = 1.0,
    color_map: dict[int, str] | None = None,
    labels_map: dict[int, str] | None = None,
    colorbar_label: str = "",
) -> bytes:
    """Render a crisp Matplotlib map PNG in memory for report embedding or quick preview."""
    fig, ax = plt.subplots(figsize=(6.2, 4.8), dpi=160)
    ax.set_facecolor("#F3F1EC")

    if kind == "categorical" and color_map is not None:
        rgba = categorical_to_rgba(array.astype(np.int32), color_map, alpha=235)
        ax.imshow(rgba)
        if labels_map:
            handles = []
            for cid, lbl in labels_map.items():
                if cid == 0 or cid not in color_map:
                    continue
                handles.append(
                    plt.Line2D(
                        [0],
                        [0],
                        marker="s",
                        color="w",
                        markerfacecolor=color_map[cid][:7],
                        markersize=9,
                        label=lbl,
                    )
                )
            if handles:
                ax.legend(
                    handles=handles,
                    loc="lower center",
                    bbox_to_anchor=(0.5, -0.22),
                    ncol=2,
                    fontsize=7.5,
                    frameon=True,
                )
    else:
        cmap_obj = plt.get_cmap(cmap).with_extremes(bad="#E8E4DC")
        im = ax.imshow(array, cmap=cmap_obj, vmin=vmin, vmax=vmax)
        cbar = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.04)
        if colorbar_label:
            cbar.set_label(colorbar_label, fontsize=8.5)

    ax.set_title(title, fontsize=11, fontweight="bold", color="#1F3B1D", pad=8)
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf.getvalue()


def plotly_index_histogram(
    arr_t1: np.ndarray,
    arr_t2: np.ndarray,
    index_name: str,
    t1_label: str = "T1",
    t2_label: str = "T2",
    max_samples: int = 40_000,
) -> go.Figure:
    """Create overlapping Plotly histogram comparing T1 and T2 distributions."""
    v1 = arr_t1[np.isfinite(arr_t1)]
    v2 = arr_t2[np.isfinite(arr_t2)]
    rng = np.random.default_rng(42)
    if v1.size > max_samples:
        v1 = rng.choice(v1, size=max_samples, replace=False)
    if v2.size > max_samples:
        v2 = rng.choice(v2, size=max_samples, replace=False)

    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=v1,
            name=f"{t1_label}",
            opacity=0.6,
            marker_color="#6B8E23",
            nbinsx=45,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=v2,
            name=f"{t2_label}",
            opacity=0.6,
            marker_color="#B85D3B",
            nbinsx=45,
        )
    )
    fig.update_layout(
        barmode="overlay",
        title=f"{index_name} Pixel Distribution ({t1_label} vs {t2_label})",
        xaxis_title=index_name,
        yaxis_title="Pixel Frequency",
        template="plotly_white",
        height=360,
        margin=dict(l=30, r=20, t=45, b=35),
    )
    return fig


def plotly_category_bar(
    df: pd.DataFrame,
    category_col: str,
    value_col: str,
    color_col: str | None,
    title: str,
) -> go.Figure:
    """Render an area/percentage bar chart from a summary DataFrame."""
    colors = df[color_col].tolist() if color_col and color_col in df.columns else "#2D5A27"
    fig = go.Figure(
        data=[
            go.Bar(
                x=df[category_col],
                y=df[value_col],
                marker_color=colors,
                text=[f"{v:.2f}" for v in df[value_col]],
                textposition="outside",
            )
        ]
    )
    fig.update_layout(
        title=title,
        xaxis_title="",
        yaxis_title=value_col,
        template="plotly_white",
        height=370,
        margin=dict(l=30, r=20, t=45, b=60),
    )
    return fig


def default_change_legend() -> list[tuple[str, str]]:
    """Legend entries for the 5-class temporal change layer."""
    return [
        (CHANGE_CLASSES[cid]["label"], CHANGE_CLASSES[cid]["color"])
        for cid in (1, 2, 3, 4, 5)
    ]


def default_screening_legend() -> list[tuple[str, str]]:
    """Legend entries for Low / Moderate / High screening classes."""
    return [
        (SCREENING_CLASSES[cid]["label"], SCREENING_CLASSES[cid]["color"])
        for cid in (1, 2, 3)
    ]
