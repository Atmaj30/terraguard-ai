"""Report and geospatial export module: ReportLab PDF, CSV, GeoTIFF, and GeoJSON."""

from __future__ import annotations

import io
from datetime import datetime
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.features import shapes as raster_shapes
from rasterio.io import MemoryFile
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from shapely.geometry import shape

from config import CHANGE_CLASSES, PROJECT_NAME, PROJECT_SUBTITLE, SCREENING_CLASSES
from modules.change_detection import ChangeDetectionResult
from modules.degradation_screening import ScreeningResult
from modules.gis_visualization import render_static_map_png
from modules.machine_learning import ClusteringResult
from modules.preprocessing import AlignedData
from modules.vegetation_indices import IndicesResult


def export_geotiff_bytes(
    array: np.ndarray,
    crs: Any,
    transform: Any,
    dtype: str = "float32",
    nodata: float | int | None = np.nan,
    description: str = "TerraGuard AI Output",
) -> bytes:
    """Serialize a 2D array as an in-memory GeoTIFF byte buffer."""
    out_arr = array.astype(dtype)
    with MemoryFile() as memfile:
        with memfile.open(
            driver="GTiff",
            height=out_arr.shape[0],
            width=out_arr.shape[1],
            count=1,
            dtype=dtype,
            crs=crs,
            transform=transform,
            nodata=nodata,
            compress="lzw",
        ) as dst:
            dst.write(out_arr, 1)
            dst.set_band_description(1, description)
        return memfile.read()


def export_categorical_geojson_bytes(
    class_raster: np.ndarray,
    crs: Any,
    transform: Any,
    labels_map: dict[int, str],
) -> bytes:
    """Vectorize a categorical class raster into WGS84 GeoJSON bytes."""
    mask = class_raster > 0
    records = []
    for geom_dict, val in raster_shapes(
        class_raster.astype(np.int32), mask=mask, transform=transform
    ):
        cid = int(val)
        records.append(
            {
                "class_id": cid,
                "category": labels_map.get(cid, f"Class {cid}"),
                "geometry": shape(geom_dict),
            }
        )

    if not records:
        gdf = gpd.GeoDataFrame(
            {"class_id": [], "category": []}, geometry=[], crs="EPSG:4326"
        )
    else:
        gdf = gpd.GeoDataFrame(records, crs=crs).to_crs("EPSG:4326")

    return gdf.to_json().encode("utf-8")


def build_summary_csv_bytes(
    aligned: AlignedData,
    indices: IndicesResult,
    change: ChangeDetectionResult,
    screening: ScreeningResult,
    ml_result: ClusteringResult | None = None,
) -> bytes:
    """Compile spectral, change, screening, and ML summary metrics into CSV bytes."""
    rows = []
    for period in ("T1", "T2"):
        for idx_name in ("NDVI", "BSI", "NDMI"):
            st = indices.stats[period][idx_name]
            rows.append(
                {
                    "Section": f"Spectral Index ({period})",
                    "Metric": idx_name,
                    "Mean": round(st["mean"], 4),
                    "Median": round(st["median"], 4),
                    "Std": round(st["std"], 4),
                    "Min": round(st["min"], 4),
                    "Max": round(st["max"], 4),
                    "Area_ha": round(st["valid_area_ha"], 2),
                }
            )

    for key, label in (
        ("delta_ndvi", "ΔNDVI (T2 - T1)"),
        ("delta_bsi", "ΔBSI (T2 - T1)"),
        ("delta_ndmi", "ΔNDMI (T2 - T1)"),
    ):
        st = change.delta_stats[key]
        rows.append(
            {
                "Section": "Temporal Change",
                "Metric": label,
                "Mean": round(st["mean"], 4),
                "Median": round(st["median"], 4),
                "Std": round(st["std"], 4),
                "Min": round(st["min"], 4),
                "Max": round(st["max"], 4),
                "Area_ha": round(st["valid_area_ha"], 2),
            }
        )

    for _, r in screening.summary_df.iterrows():
        rows.append(
            {
                "Section": "Preliminary Screening",
                "Metric": r["Category"],
                "Mean": r["Share (%)"],
                "Median": np.nan,
                "Std": np.nan,
                "Min": np.nan,
                "Max": np.nan,
                "Area_ha": r["Area (ha)"],
            }
        )

    if ml_result is not None:
        for _, r in ml_result.profile_df.iterrows():
            rows.append(
                {
                    "Section": "K-Means Exploratory Clusters",
                    "Metric": f"Cluster {r['Cluster']} - {r['Exploratory Interpretation']}",
                    "Mean": r["Share (%)"],
                    "Median": r["Mean NDVI (T2)"],
                    "Std": np.nan,
                    "Min": np.nan,
                    "Max": np.nan,
                    "Area_ha": r["Area (ha)"],
                }
            )

    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def _styled_table(data: list[list[Any]], col_widths: list[float] | None = None) -> Table:
    """Create a clean ReportLab table with earthy header styling."""
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2D5A27")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 9),
                ("FONTSIZE", (0, 1), (-1, -1), 8.5),
                ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                ("ALIGN", (0, 0), (0, -1), "LEFT"),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CFC8BA")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F7F5F0")]),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return tbl


def generate_pdf_report(
    study_area_name: str,
    aligned: AlignedData,
    indices: IndicesResult,
    change: ChangeDetectionResult,
    screening: ScreeningResult,
    ml_result: ClusteringResult | None = None,
) -> bytes:
    """Generate a comprehensive multi-page PDF assessment report via ReportLab."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
        title=f"{PROJECT_NAME} Assessment Report",
    )

    styles = getSampleStyleSheet()
    h1 = ParagraphStyle(
        "TG_H1",
        parent=styles["Heading1"],
        fontSize=18,
        textColor=colors.HexColor("#1F3B1D"),
        spaceAfter=6,
    )
    h2 = ParagraphStyle(
        "TG_H2",
        parent=styles["Heading2"],
        fontSize=13,
        textColor=colors.HexColor("#2D5A27"),
        spaceBefore=10,
        spaceAfter=5,
    )
    body = ParagraphStyle(
        "TG_Body",
        parent=styles["BodyText"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#232B24"),
        spaceAfter=6,
    )
    notice = ParagraphStyle(
        "TG_Notice",
        parent=styles["BodyText"],
        fontSize=9,
        leading=12.5,
        backColor=colors.HexColor("#FFF3CD"),
        borderColor=colors.HexColor("#E0B153"),
        borderWidth=0.6,
        borderPadding=6,
        textColor=colors.HexColor("#5C3C00"),
        spaceAfter=8,
    )

    story: list[Any] = []

    # Header
    story.append(Paragraph(f"{PROJECT_NAME}", h1))
    story.append(Paragraph(PROJECT_SUBTITLE, body))
    story.append(
        Paragraph(
            f"<b>Generated:</b> {datetime.now().strftime('%Y-%m-%d %H:%M')} &nbsp;|&nbsp; "
            f"<b>Study Area:</b> {study_area_name}",
            body,
        )
    )

    if aligned.is_demo:
        story.append(
            Paragraph(
                "<b>DEMO / SYNTHETIC DATA NOTICE:</b> This report was generated from synthetic "
                "demonstration rasters strictly for software verification and academic demonstration. "
                "Do not interpret synthetic outputs as real ground conditions.",
                notice,
            )
        )

    # 1. Satellite Metadata
    story.append(Paragraph("1. Satellite Data & Study Configuration", h2))
    valid_px = int(np.sum(indices.valid_mask))
    total_area_ha = round(valid_px * aligned.pixel_area_ha, 2)
    meta_rows = [
        ["Parameter", "Value"],
        ["Study Area", study_area_name],
        ["Satellite / Sensor", aligned.sensor],
        ["Observation Period 1 (T1)", aligned.t1_date],
        ["Observation Period 2 (T2)", aligned.t2_date],
        ["Aligned Grid Dimensions", f"{aligned.width} × {aligned.height} pixels"],
        ["Coordinate Reference System", str(aligned.crs)],
        ["Pixel Area / Valid Analyzed Area", f"{aligned.pixel_area_m2:.1f} m² / {total_area_ha:,.2f} ha"],
        ["Data Origin", "DEMO / SYNTHETIC" if aligned.is_demo else "User-Uploaded Earth Observation GeoTIFF"],
    ]
    story.append(_styled_table(meta_rows, col_widths=[2.3 * inch, 4.7 * inch]))
    story.append(Spacer(1, 8))

    # 2. Methodology Summary
    story.append(Paragraph("2. Methodology Overview", h2))
    story.append(
        Paragraph(
            "All spectral bands were reprojected and resampled onto a common spatial grid prior to "
            "index calculation. Three normalized spectral indices were derived for T1 and T2: "
            "<b>NDVI = (NIR - Red)/(NIR + Red)</b> for vegetation vigor, "
            "<b>BSI = ((SWIR + Red) - (NIR + Blue))/((SWIR + Red) + (NIR + Blue))</b> for bare-soil exposure, and "
            "<b>NDMI = (NIR - SWIR)/(NIR + SWIR)</b> for canopy/surface moisture. Temporal differences (T2 - T1) "
            "were combined with unsupervised K-Means clustering and a transparent weighted preliminary screening model.",
            body,
        )
    )

    # 3. Spectral Index Statistics
    story.append(Paragraph("3. Spectral Index Summary (T1 vs T2)", h2))
    idx_rows = [["Index", "T1 Mean", "T1 Median", "T2 Mean", "T2 Median", "Mean Δ (T2 - T1)"]]
    for name, dkey in (("NDVI", "delta_ndvi"), ("BSI", "delta_bsi"), ("NDMI", "delta_ndmi")):
        s1 = indices.stats["T1"][name]
        s2 = indices.stats["T2"][name]
        ds = change.delta_stats[dkey]
        idx_rows.append(
            [
                name,
                f"{s1['mean']:.4f}",
                f"{s1['median']:.4f}",
                f"{s2['mean']:.4f}",
                f"{s2['median']:.4f}",
                f"{ds['mean']:+.4f}",
            ]
        )
    story.append(_styled_table(idx_rows))
    story.append(Spacer(1, 10))

    # Embed NDVI T1/T2 + ΔNDVI maps
    ndvi_t1_png = render_static_map_png(
        indices.t1.ndvi, f"NDVI ({aligned.t1_date})", "continuous", "RdYlGn", -0.2, 0.85, colorbar_label="NDVI"
    )
    ndvi_t2_png = render_static_map_png(
        indices.t2.ndvi, f"NDVI ({aligned.t2_date})", "continuous", "RdYlGn", -0.2, 0.85, colorbar_label="NDVI"
    )
    img_tbl = Table(
        [
            [
                RLImage(io.BytesIO(ndvi_t1_png), width=3.3 * inch, height=2.6 * inch),
                RLImage(io.BytesIO(ndvi_t2_png), width=3.3 * inch, height=2.6 * inch),
            ]
        ]
    )
    story.append(img_tbl)
    story.append(PageBreak())

    # 4. Change Detection
    story.append(Paragraph("4. Temporal Change Detection Results", h2))
    chg_rows = [["Change Category", "Pixels", "Area (ha)", "Share (%)"]]
    for _, r in change.class_summary.iterrows():
        chg_rows.append(
            [r["Category"], f"{int(r['Pixel Count']):,}", f"{r['Area (ha)']:,.2f}", f"{r['Share (%)']:.2f}%"]
        )
    story.append(_styled_table(chg_rows, col_widths=[3.2 * inch, 1.2 * inch, 1.3 * inch, 1.3 * inch]))
    story.append(Spacer(1, 8))

    chg_png = render_static_map_png(
        change.change_class,
        "Temporal Change Classification Map",
        kind="categorical",
        color_map={k: v["color"] for k, v in CHANGE_CLASSES.items()},
        labels_map={k: v["label"] for k, v in CHANGE_CLASSES.items()},
    )
    story.append(RLImage(io.BytesIO(chg_png), width=4.6 * inch, height=3.8 * inch))
    story.append(Spacer(1, 8))

    # 5. Preliminary Screening Assessment
    story.append(Paragraph("5. Preliminary Land Degradation Screening Assessment", h2))
    scr_rows = [["Screening Concern Category", "Pixels", "Area (ha)", "Area (km²)", "Share (%)"]]
    for _, r in screening.summary_df.iterrows():
        scr_rows.append(
            [
                r["Category"],
                f"{int(r['Pixel Count']):,}",
                f"{r['Area (ha)']:,.2f}",
                f"{r['Area (km²)']:.4f}",
                f"{r['Share (%)']:.2f}%",
            ]
        )
    story.append(_styled_table(scr_rows))
    story.append(Spacer(1, 8))

    scr_png = render_static_map_png(
        screening.screening_class,
        "Preliminary Degradation Screening Map",
        kind="categorical",
        color_map={k: v["color"] for k, v in SCREENING_CLASSES.items()},
        labels_map={k: v["label"] for k, v in SCREENING_CLASSES.items()},
    )
    story.append(RLImage(io.BytesIO(scr_png), width=4.5 * inch, height=3.6 * inch))

    # 6. ML Results
    if ml_result is not None:
        story.append(PageBreak())
        story.append(Paragraph("6. AI/ML Exploratory Clustering (K-Means)", h2))
        story.append(
            Paragraph(
                f"Unsupervised K-Means clustering (k={ml_result.n_clusters}) partitioned valid pixels "
                "using standardized multi-temporal NDVI, BSI, NDMI, and Δ features into exploratory "
                "condition groups (without ground-truth labels, these represent spectral groupings rather "
                "than verified land-use classes).",
                body,
            )
        )
        ml_rows = [["Cluster", "Exploratory Condition Group", "Mean NDVI (T2)", "Mean ΔNDVI", "Area (ha)", "Share (%)"]]
        for _, r in ml_result.profile_df.iterrows():
            ml_rows.append(
                [
                    str(r["Cluster"]),
                    r["Exploratory Interpretation"],
                    f"{r['Mean NDVI (T2)']:.3f}",
                    f"{r['Mean ΔNDVI']:+.3f}",
                    f"{r['Area (ha)']:,.2f}",
                    f"{r['Share (%)']:.2f}%",
                ]
            )
        story.append(_styled_table(ml_rows, col_widths=[0.6 * inch, 2.7 * inch, 1.0 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch]))
        story.append(Spacer(1, 8))

        ml_png = render_static_map_png(
            ml_result.cluster_map,
            f"K-Means Exploratory Condition Clusters (k={ml_result.n_clusters})",
            kind="categorical",
            color_map=ml_result.color_map,
            labels_map={
                int(r["Cluster"]): f"C{r['Cluster']}: {r['Exploratory Interpretation'].replace('Exploratory Group: ', '')}"
                for _, r in ml_result.profile_df.iterrows()
            },
        )
        story.append(RLImage(io.BytesIO(ml_png), width=4.6 * inch, height=3.8 * inch))

    # 7. Limitations & Conclusion
    story.append(Paragraph("7. Scientific Limitations & Conclusion", h2))
    story.append(
        Paragraph(
            "<b>Limitations:</b> Spectral index differences between two dates may reflect seasonal crop "
            "phenology, monsoon rainfall variation, harvest timing, or residual haze/cloud contamination "
            "rather than permanent soil degradation. Sentinel-2 SWIR (B11, 20m) is resampled to 10m for "
            "grid alignment, which does not add native 10m SWIR spatial detail. Unsupervised clustering "
            "groups pixels by spectral similarity without field-verified labels.",
            body,
        )
    )
    story.append(
        Paragraph(
            "<b>Conclusion:</b> This screening report identifies spatial hotspots showing combined "
            "vegetation decline, moisture stress, and increased bare-soil signature between "
            f"{aligned.t1_date} and {aligned.t2_date}. High-concern zones should be prioritized for "
            "multi-year time-series checks and on-ground field/soil validation before policy intervention.",
            body,
        )
    )

    doc.build(story)
    buf.seek(0)
    return buf.getvalue()
