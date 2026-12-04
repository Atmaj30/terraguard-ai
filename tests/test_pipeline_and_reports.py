"""Tests for temporal change detection, K-Means/RF ML, screening, and report export."""

import io

import geopandas as gpd
import numpy as np
import pytest
import rasterio
from shapely.geometry import box

from modules.change_detection import detect_changes
from modules.degradation_screening import compute_degradation_screening
from modules.machine_learning import run_kmeans_clustering, run_optional_random_forest
from modules.report_generator import (
    build_summary_csv_bytes,
    export_categorical_geojson_bytes,
    export_geotiff_bytes,
    generate_pdf_report,
)


def test_change_detection_classes_and_thresholds(demo_pipeline):
    chg = demo_pipeline["change"]
    assert chg.delta_ndvi.shape == chg.change_class.shape
    # Demo scene contains simulated hotspots AND recovery patch
    unique_classes = set(np.unique(chg.change_class))
    assert 1 in unique_classes  # improving
    assert 2 in unique_classes  # stable
    assert 5 in unique_classes or 4 in unique_classes  # stress/bare-soil hotspot
    assert chg.class_summary["Share (%)"].sum() == pytest.approx(100.0, abs=0.2)


def test_screening_score_and_validation(demo_pipeline):
    scr = demo_pipeline["screening"]
    valid = demo_pipeline["indices"].valid_mask
    assert np.all(scr.score[valid] >= 0.0)
    assert np.all(scr.score[valid] <= 1.0)
    assert scr.summary_df["Share (%)"].sum() == pytest.approx(100.0, abs=0.2)

    with pytest.raises(ValueError, match="weight"):
        compute_degradation_screening(
            demo_pipeline["change"],
            valid,
            demo_pipeline["aligned"].pixel_area_ha,
            {"weight_veg": 0.0, "weight_soil": 0.0, "weight_moist": 0.0},
        )


def test_kmeans_and_optional_random_forest(demo_pipeline):
    ml = demo_pipeline["ml"]
    assert ml.n_clusters == 4
    assert len(ml.profile_df) == 4
    assert ml.silhouette is not None and -1.0 <= ml.silhouette <= 1.0

    # Test optional Random Forest with genuine 2-class spatial polygons inside scene bounds
    aligned = demo_pipeline["aligned"]
    left, bottom, right, top = aligned.bounds
    mid_y = (bottom + top) / 2.0
    poly_a = box(left + 100, mid_y + 100, right - 100, top - 100)
    poly_b = box(left + 100, bottom + 100, right - 100, mid_y - 100)
    labeled = gpd.GeoDataFrame(
        {"condition": ["NorthernZone", "SouthernZone"]},
        geometry=[poly_a, poly_b],
        crs=aligned.crs,
    )
    rf = run_optional_random_forest(
        demo_pipeline["indices"],
        demo_pipeline["change"],
        labeled,
        "condition",
        aligned.crs,
        aligned.transform,
    )
    assert 0.0 <= rf.accuracy <= 1.0
    assert rf.n_train_pixels > 0 and rf.n_test_pixels > 0


def test_report_and_geospatial_exports(demo_pipeline):
    aligned = demo_pipeline["aligned"]
    indices = demo_pipeline["indices"]
    change = demo_pipeline["change"]
    screening = demo_pipeline["screening"]
    ml = demo_pipeline["ml"]

    pdf_bytes = generate_pdf_report(
        "Beed (Marathwada) [DEMO/SYNTHETIC]",
        aligned,
        indices,
        change,
        screening,
        ml_result=ml,
    )
    assert pdf_bytes[:4] == b"%PDF"
    assert len(pdf_bytes) > 10_000

    csv_bytes = build_summary_csv_bytes(aligned, indices, change, screening, ml_result=ml)
    csv_text = csv_bytes.decode("utf-8")
    assert "NDVI" in csv_text and "Preliminary Screening" in csv_text

    tif_bytes = export_geotiff_bytes(screening.score, aligned.crs, aligned.transform)
    with rasterio.MemoryFile(tif_bytes) as mf:
        with mf.open() as src:
            assert src.width == aligned.width
            assert src.height == aligned.height

    gj_bytes = export_categorical_geojson_bytes(
        screening.screening_class,
        aligned.crs,
        aligned.transform,
        {1: "Low", 2: "Moderate", 3: "High"},
    )
    gdf_back = gpd.read_file(io.BytesIO(gj_bytes))
    assert not gdf_back.empty
