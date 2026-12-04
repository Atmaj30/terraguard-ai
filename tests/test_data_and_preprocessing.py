"""Tests for file validation, nodata handling, mixed-resolution alignment, and AOI clipping."""

import numpy as np
import geopandas as gpd
import pytest
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

from modules.data_loader import (
    inspect_raster_metadata,
    load_aoi_boundary,
    load_multiband_geotiff,
    load_singleband_geotiffs,
)
from modules.preprocessing import align_and_preprocess


def test_invalid_file_and_missing_crs(tmp_path):
    bad_file = tmp_path / "not_a_tif.tif"
    bad_file.write_bytes(b"corrupt-bytes")
    res = inspect_raster_metadata(bad_file)
    assert not res.is_valid
    assert len(res.errors) >= 1

    no_crs_tif = tmp_path / "no_crs.tif"
    arr = np.ones((10, 10), dtype=np.float32)
    with rasterio.open(
        no_crs_tif,
        "w",
        driver="GTiff",
        height=10,
        width=10,
        count=1,
        dtype="float32",
        transform=from_origin(0, 10, 1, 1),
    ) as dst:
        dst.write(arr, 1)

    res2 = inspect_raster_metadata(no_crs_tif)
    assert not res2.is_valid
    assert any("CRS" in e for e in res2.errors)


def test_missing_bands_and_empty_aoi(tmp_path):
    valid_tif = tmp_path / "one_band.tif"
    with rasterio.open(
        valid_tif,
        "w",
        driver="GTiff",
        height=8,
        width=8,
        count=1,
        dtype="float32",
        crs="EPSG:32643",
        transform=from_origin(500000, 2100000, 10, 10),
    ) as dst:
        dst.write(np.full((8, 8), 0.3, dtype=np.float32), 1)

    bundle, val = load_multiband_geotiff(valid_tif, {"blue": 1, "red": 1})  # missing nir & swir
    assert bundle is None
    assert not val.is_valid

    bundle2, val2 = load_singleband_geotiffs({"blue": valid_tif})
    assert bundle2 is None
    assert not val2.is_valid

    empty_geojson = tmp_path / "empty.geojson"
    gpd.GeoDataFrame({"name": []}, geometry=[], crs="EPSG:4326").to_file(
        empty_geojson, driver="GeoJSON"
    )
    gdf, aoi_val = load_aoi_boundary(empty_geojson, "empty.geojson")
    assert gdf is None
    assert not aoi_val.is_valid


def test_mixed_resolution_alignment_and_disjoint_aoi(demo_pipeline):
    aligned = demo_pipeline["aligned"]
    # Demo AOI clips 240x240 @10m (2.4km) to 2.24km -> 224x224
    assert aligned.height == aligned.width == 224
    assert aligned.pixel_area_m2 == pytest.approx(100.0, rel=1e-3)
    # Corner nodata and synthetic SCL cloud patch must be masked out
    assert not np.all(aligned.valid_mask)
    assert np.sum(aligned.valid_mask) > 40000

    # Disjoint AOI must raise a clear ValueError
    demo = demo_pipeline["demo"]
    far_aoi = gpd.GeoDataFrame(
        {"name": ["Far Away"]},
        geometry=[box(0.0, 0.0, 0.1, 0.1)],
        crs="EPSG:4326",
    )
    with pytest.raises(ValueError, match="overlap"):
        align_and_preprocess(demo["t1_bundle"], demo["t2_bundle"], aoi_gdf=far_aoi)
