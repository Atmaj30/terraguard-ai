"""Multiband GeoTIFF loading test and Streamlit AppTest smoke tests."""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin
from streamlit.testing.v1 import AppTest

from modules.data_loader import load_multiband_geotiff

ROOT = Path(__file__).resolve().parent.parent


def test_multiband_geotiff_loader_roundtrip(tmp_path):
    tif_path = tmp_path / "multiband_s2.tif"
    data = np.full((5, 16, 16), 2500, dtype=np.uint16)
    data[3] = 4500  # NIR
    data[2] = 1200  # Red
    with rasterio.open(
        tif_path,
        "w",
        driver="GTiff",
        height=16,
        width=16,
        count=5,
        dtype="uint16",
        crs="EPSG:32643",
        transform=from_origin(550000, 2100000, 10, 10),
        nodata=0,
    ) as dst:
        dst.write(data)

    bundle, val = load_multiband_geotiff(
        tif_path,
        {"blue": 1, "green": 2, "red": 3, "nir": 4, "swir": 5},
        period_label="T1",
        acquisition_date="2024-11-10",
    )
    assert val.is_valid
    assert bundle is not None
    assert "nir" in bundle.bands and "swir" in bundle.bands


def test_streamlit_pages_smoke_render():
    for page_rel in (
        "app.py",
        "pages/1_Data_Upload.py",
        "pages/2_Study_Area.py",
        "pages/3_Indices_Analysis.py",
        "pages/4_Change_Detection.py",
        "pages/5_AI_ML_Analysis.py",
        "pages/6_Degradation_Screening.py",
        "pages/7_GIS_Map_Viewer.py",
        "pages/8_Reports.py",
    ):
        at = AppTest.from_file(str(ROOT / page_rel), default_timeout=20)
        at.run()
        assert not at.exception, f"{page_rel} raised exception: {at.exception}"
