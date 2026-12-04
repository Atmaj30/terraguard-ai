"""Satellite GeoTIFF & AOI ingestion, validation, metadata inspection, and demo generator."""

from __future__ import annotations

import io
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.io import MemoryFile
from rasterio.transform import Affine, from_origin
from shapely.geometry import box

from config import DEMO_DIR, MAHARASHTRA_PRESETS


@dataclass
class ValidationResult:
    """Structured outcome of validating a raster or vector input."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class BandData:
    """Container for a single spectral band or mask array with geospatial metadata."""

    array: np.ndarray
    crs: Any
    transform: Affine
    nodata: float | None
    bounds: tuple[float, float, float, float]
    resolution: tuple[float, float]
    dtype: str


@dataclass
class RasterPeriodBundle:
    """All bands and metadata belonging to a single observation period (T1 or T2)."""

    period_label: str
    acquisition_date: str
    sensor: str
    bands: dict[str, BandData]
    scl: BandData | None = None
    is_demo: bool = False
    source_description: str = ""


def _open_raster(source: str | Path | bytes | BinaryIO):
    """Open a raster from a file path, bytes buffer, or Streamlit UploadedFile."""
    if isinstance(source, (str, Path)):
        return rasterio.open(str(source))
    if isinstance(source, bytes):
        memfile = MemoryFile(source)
        return memfile.open()
    if hasattr(source, "getvalue"):
        data = source.getvalue()
        memfile = MemoryFile(data)
        return memfile.open()
    if hasattr(source, "read"):
        pos = source.tell() if hasattr(source, "tell") else None
        data = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)
        memfile = MemoryFile(data)
        return memfile.open()
    raise TypeError(f"Unsupported raster source type: {type(source)}")


def inspect_raster_metadata(source: str | Path | bytes | BinaryIO) -> ValidationResult:
    """Inspect GeoTIFF headers and validate CRS, dimensions, and band count."""
    errors: list[str] = []
    warnings: list[str] = []
    metadata: dict[str, Any] = {}

    try:
        with _open_raster(source) as src:
            if src.width <= 0 or src.height <= 0:
                errors.append("Raster has zero width or height.")
            if src.count < 1:
                errors.append("Raster contains no bands.")
            if src.crs is None:
                errors.append(
                    "Raster is missing a Coordinate Reference System (CRS). "
                    "Please upload a georeferenced GeoTIFF."
                )
            bounds = src.bounds
            if not all(np.isfinite([bounds.left, bounds.bottom, bounds.right, bounds.top])):
                errors.append("Raster spatial bounds contain non-finite coordinates.")

            descriptions = [
                desc if desc else f"Band {idx}"
                for idx, desc in enumerate(src.descriptions, start=1)
            ]
            metadata = {
                "driver": src.driver,
                "width": src.width,
                "height": src.height,
                "count": src.count,
                "crs": str(src.crs) if src.crs else None,
                "res": src.res,
                "bounds": (bounds.left, bounds.bottom, bounds.right, bounds.top),
                "dtypes": list(src.dtypes),
                "nodata": src.nodata,
                "descriptions": descriptions,
            }

            if src.crs and src.crs.is_geographic:
                warnings.append(
                    "Raster is in geographic coordinates (degrees). TerraGuard AI will "
                    "estimate metric area; projected UTM GeoTIFFs are recommended for highest precision."
                )
    except Exception as exc:
        errors.append(f"Unable to read GeoTIFF file: {exc}")

    return ValidationResult(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metadata=metadata,
    )


def _read_band_as_float(src: rasterio.DatasetReader, band_index: int) -> BandData:
    """Read a single 1-based band index as float32 with nodata mapped to NaN."""
    raw = src.read(band_index).astype(np.float32)
    nodata_val = src.nodatavals[band_index - 1]
    if nodata_val is None:
        nodata_val = src.nodata

    if nodata_val is not None and np.isfinite(nodata_val):
        raw[raw == np.float32(nodata_val)] = np.nan

    bounds = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
    return BandData(
        array=raw,
        crs=src.crs,
        transform=src.transform,
        nodata=nodata_val,
        bounds=bounds,
        resolution=(abs(src.res[0]), abs(src.res[1])),
        dtype=src.dtypes[band_index - 1],
    )


def load_multiband_geotiff(
    source: str | Path | bytes | BinaryIO,
    band_mapping: dict[str, int],
    scl_band: int | None = None,
    period_label: str = "T1",
    acquisition_date: str = "",
    sensor: str = "Sentinel-2 L2A",
    is_demo: bool = False,
    source_description: str = "Uploaded Multiband GeoTIFF",
) -> tuple[RasterPeriodBundle | None, ValidationResult]:
    """Load selected spectral bands from a multiband GeoTIFF into a RasterPeriodBundle."""
    required = ("blue", "red", "nir", "swir")
    missing = [b for b in required if b not in band_mapping or band_mapping[b] is None]
    if missing:
        return None, ValidationResult(
            is_valid=False,
            errors=[f"Missing required band assignments: {', '.join(missing)}"],
        )

    meta_check = inspect_raster_metadata(source)
    if not meta_check.is_valid:
        return None, meta_check

    errors: list[str] = []
    warnings: list[str] = list(meta_check.warnings)
    bands: dict[str, BandData] = {}
    scl_data: BandData | None = None

    try:
        with _open_raster(source) as src:
            for role, idx in band_mapping.items():
                if idx is None:
                    continue
                if idx < 1 or idx > src.count:
                    errors.append(
                        f"Band index {idx} for '{role}' is out of range (1..{src.count})."
                    )
                    continue
                band_obj = _read_band_as_float(src, int(idx))
                if np.all(~np.isfinite(band_obj.array)):
                    errors.append(f"Band '{role}' (index {idx}) contains only nodata/NaN values.")
                bands[role] = band_obj

            if scl_band is not None:
                if 1 <= scl_band <= src.count:
                    scl_raw = src.read(int(scl_band)).astype(np.float32)
                    bounds = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
                    scl_data = BandData(
                        array=scl_raw,
                        crs=src.crs,
                        transform=src.transform,
                        nodata=src.nodata,
                        bounds=bounds,
                        resolution=(abs(src.res[0]), abs(src.res[1])),
                        dtype=src.dtypes[int(scl_band) - 1],
                    )
                else:
                    warnings.append(
                        f"Optional SCL band index {scl_band} is out of range; skipping cloud mask."
                    )
    except Exception as exc:
        errors.append(f"Failed reading multiband GeoTIFF: {exc}")

    if errors:
        return None, ValidationResult(
            is_valid=False, errors=errors, warnings=warnings, metadata=meta_check.metadata
        )

    bundle = RasterPeriodBundle(
        period_label=period_label,
        acquisition_date=acquisition_date,
        sensor=sensor,
        bands=bands,
        scl=scl_data,
        is_demo=is_demo,
        source_description=source_description,
    )
    return bundle, ValidationResult(
        is_valid=True, errors=[], warnings=warnings, metadata=meta_check.metadata
    )


def load_singleband_geotiffs(
    band_sources: dict[str, str | Path | bytes | BinaryIO],
    scl_source: str | Path | bytes | BinaryIO | None = None,
    period_label: str = "T1",
    acquisition_date: str = "",
    sensor: str = "Sentinel-2 L2A",
    is_demo: bool = False,
    source_description: str = "Individual Spectral Band GeoTIFFs",
) -> tuple[RasterPeriodBundle | None, ValidationResult]:
    """Load individual single-band GeoTIFFs (e.g., 10m B2/B3/B4/B8 and 20m B11)."""
    required = ("blue", "red", "nir", "swir")
    missing = [b for b in required if b not in band_sources or band_sources[b] is None]
    if missing:
        return None, ValidationResult(
            is_valid=False,
            errors=[f"Missing required band files: {', '.join(missing)}"],
        )

    errors: list[str] = []
    warnings: list[str] = []
    bands: dict[str, BandData] = {}
    scl_data: BandData | None = None
    band_meta: dict[str, Any] = {}

    for role, src_obj in band_sources.items():
        if src_obj is None:
            continue
        check = inspect_raster_metadata(src_obj)
        if not check.is_valid:
            errors.extend([f"[{role}] {e}" for e in check.errors])
            continue
        warnings.extend([f"[{role}] {w}" for w in check.warnings])
        band_meta[role] = check.metadata

        try:
            with _open_raster(src_obj) as src:
                if src.count > 1:
                    warnings.append(
                        f"[{role}] File has {src.count} bands; reading band 1."
                    )
                band_obj = _read_band_as_float(src, 1)
                if np.all(~np.isfinite(band_obj.array)):
                    errors.append(f"[{role}] Band contains only nodata/NaN values.")
                bands[role] = band_obj
        except Exception as exc:
            errors.append(f"[{role}] Error reading band: {exc}")

    if scl_source is not None and not errors:
        scl_check = inspect_raster_metadata(scl_source)
        if scl_check.is_valid:
            try:
                with _open_raster(scl_source) as src:
                    scl_raw = src.read(1).astype(np.float32)
                    bounds = (src.bounds.left, src.bounds.bottom, src.bounds.right, src.bounds.top)
                    scl_data = BandData(
                        array=scl_raw,
                        crs=src.crs,
                        transform=src.transform,
                        nodata=src.nodata,
                        bounds=bounds,
                        resolution=(abs(src.res[0]), abs(src.res[1])),
                        dtype=src.dtypes[0],
                    )
            except Exception as exc:
                warnings.append(f"Could not read optional SCL band: {exc}")
        else:
            warnings.extend([f"[SCL] {e}" for e in scl_check.errors])

    if errors:
        return None, ValidationResult(
            is_valid=False, errors=errors, warnings=warnings, metadata=band_meta
        )

    bundle = RasterPeriodBundle(
        period_label=period_label,
        acquisition_date=acquisition_date,
        sensor=sensor,
        bands=bands,
        scl=scl_data,
        is_demo=is_demo,
        source_description=source_description,
    )
    return bundle, ValidationResult(
        is_valid=True, errors=[], warnings=list(dict.fromkeys(warnings)), metadata=band_meta
    )


def load_aoi_boundary(
    source: str | Path | bytes | BinaryIO, filename: str = "aoi.geojson"
) -> tuple[gpd.GeoDataFrame | None, ValidationResult]:
    """Load an AOI polygon from GeoJSON, JSON, Shapefile, or zipped Shapefile."""
    errors: list[str] = []
    warnings: list[str] = []

    try:
        lower_name = filename.lower()
        if isinstance(source, (str, Path)):
            gdf = gpd.read_file(str(source))
        else:
            raw_bytes = (
                source
                if isinstance(source, bytes)
                else (source.getvalue() if hasattr(source, "getvalue") else source.read())
            )
            if lower_name.endswith(".zip"):
                with tempfile.TemporaryDirectory() as tmpdir:
                    zip_path = Path(tmpdir) / "aoi.zip"
                    zip_path.write_bytes(raw_bytes)
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        zf.extractall(tmpdir)
                    shp_files = list(Path(tmpdir).rglob("*.shp"))
                    if not shp_files:
                        return None, ValidationResult(
                            is_valid=False,
                            errors=["Zip archive does not contain a .shp shapefile."],
                        )
                    gdf = gpd.read_file(shp_files[0])
            else:
                gdf = gpd.read_file(io.BytesIO(raw_bytes))

        if gdf.empty:
            errors.append("Uploaded AOI boundary contains zero features.")
        else:
            gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
            if gdf.empty:
                errors.append("Uploaded AOI boundary has no valid non-empty geometries.")

        if gdf.crs is None and not errors:
            gdf = gdf.set_crs("EPSG:4326")
            warnings.append(
                "AOI file lacked a CRS definition; assumed WGS84 (EPSG:4326)."
            )

        if not errors:
            valid_geoms = gdf.geometry.make_valid()
            gdf["geometry"] = valid_geoms
            bounds = tuple(float(v) for v in gdf.to_crs("EPSG:4326").total_bounds)
            return gdf, ValidationResult(
                is_valid=True,
                errors=[],
                warnings=warnings,
                metadata={
                    "feature_count": len(gdf),
                    "crs": str(gdf.crs),
                    "bounds_wgs84": bounds,
                },
            )
    except Exception as exc:
        errors.append(f"Failed to parse AOI vector file '{filename}': {exc}")

    return None, ValidationResult(is_valid=False, errors=errors, warnings=warnings)


def _write_geotiff(
    path: Path,
    array: np.ndarray,
    crs: str,
    transform: Affine,
    nodata: float | int | None = 0,
    dtype: str = "uint16",
    description: str = "",
) -> None:
    """Write a single-band GeoTIFF to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=array.shape[0],
        width=array.shape[1],
        count=1,
        dtype=dtype,
        crs=crs,
        transform=transform,
        nodata=nodata,
        compress="lzw",
    ) as dst:
        dst.write(array.astype(dtype), 1)
        if description:
            dst.set_band_description(1, description)


def generate_demo_dataset(
    region_name: str = "Beed (Marathwada)",
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate clearly labeled DEMO/SYNTHETIC Sentinel-2-like T1 & T2 GeoTIFFs.

    Creates 10 m bands (B2, B3, B4, B8: 240x240) and 20 m bands (B11, SCL: 120x120)
    in UTM Zone 43N (EPSG:32643) so mixed-resolution resampling, cloud masking,
    AOI clipping, spectral indices, change detection, ML, and screening are all
    exercised realistically.
    """
    target_dir = Path(output_dir) if output_dir else DEMO_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    preset = MAHARASHTRA_PRESETS.get(
        region_name, MAHARASHTRA_PRESETS["Beed (Marathwada)"]
    )
    bbox = preset["bbox"] or [75.65, 18.88, 75.95, 19.12]
    center_lon = (bbox[0] + bbox[2]) / 2.0
    center_lat = (bbox[1] + bbox[3]) / 2.0

    # Project center to UTM Zone 43N (covers most of central/western Maharashtra)
    utm_crs = "EPSG:32643"
    center_gdf = gpd.GeoSeries([box(center_lon, center_lat, center_lon, center_lat)], crs="EPSG:4326").to_crs(utm_crs)
    cx, cy = center_gdf.geometry.iloc[0].centroid.x, center_gdf.geometry.iloc[0].centroid.y

    # 240 x 240 pixels @ 10m = 2.4 km x 2.4 km demo scene
    h10, w10 = 240, 240
    h20, w20 = 120, 120
    x0 = round(cx - 1200.0, 1)
    y_top = round(cy + 1200.0, 1)
    transform_10m = from_origin(x0, y_top, 10.0, 10.0)
    transform_20m = from_origin(x0, y_top, 20.0, 20.0)

    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[0:h10, 0:w10]
    yn = yy / float(h10)
    xn = xx / float(w10)

    # Spatial landscape zones (riverine green belt, rainfed cropland, degraded hotspot, rocky ridge)
    green_belt = np.exp(-((yn - 0.25) ** 2) / 0.025)
    hotspot_1 = np.exp(-(((xn - 0.68) ** 2 + (yn - 0.66) ** 2) / 0.022))
    hotspot_2 = np.exp(-(((xn - 0.30) ** 2 + (yn - 0.72) ** 2) / 0.018))
    recovery_patch = np.exp(-(((xn - 0.25) ** 2 + (yn - 0.28) ** 2) / 0.020))

    # Baseline T1 reflectance (scaled 0..10000 like Sentinel-2 L2A)
    b2_t1 = 0.055 + 0.030 * xn + 0.020 * hotspot_2 + rng.normal(0, 0.004, (h10, w10))
    b3_t1 = 0.085 + 0.025 * green_belt + 0.025 * xn + rng.normal(0, 0.004, (h10, w10))
    b4_t1 = 0.075 - 0.030 * green_belt + 0.045 * (1.0 - green_belt) * yn + rng.normal(0, 0.005, (h10, w10))
    b8_t1 = 0.260 + 0.170 * green_belt + 0.040 * hotspot_1 - 0.040 * yn + rng.normal(0, 0.008, (h10, w10))
    b11_t1_10m = 0.180 - 0.060 * green_belt + 0.055 * yn + rng.normal(0, 0.006, (h10, w10))

    # T2 reflectance: simulates localized vegetation loss + bare-soil exposure in hotspots,
    # modest recovery in recovery_patch, and stable conditions elsewhere.
    stress = np.clip(0.85 * hotspot_1 + 0.65 * hotspot_2, 0.0, 1.0)
    b2_t2 = b2_t1 + 0.020 * stress + rng.normal(0, 0.004, (h10, w10))
    b3_t2 = b3_t1 + 0.015 * stress + 0.010 * recovery_patch + rng.normal(0, 0.004, (h10, w10))
    b4_t2 = b4_t1 + 0.095 * stress - 0.030 * recovery_patch + rng.normal(0, 0.005, (h10, w10))
    b8_t2 = b8_t1 - 0.145 * stress + 0.090 * recovery_patch + rng.normal(0, 0.008, (h10, w10))
    b11_t2_10m = b11_t1_10m + 0.125 * stress - 0.040 * recovery_patch + rng.normal(0, 0.006, (h10, w10))

    def _to_dn(arr: np.ndarray) -> np.ndarray:
        dn = np.clip(arr * 10000.0, 100.0, 9500.0).astype(np.uint16)
        # Inject small nodata corner triangle for realistic validation testing
        dn[:6, :6] = 0
        return dn

    def _downsample_20m(arr: np.ndarray) -> np.ndarray:
        dn10 = _to_dn(arr)
        # Average 2x2 blocks cleanly
        block = dn10.reshape(h20, 2, w20, 2).mean(axis=(1, 3)).astype(np.uint16)
        block[:3, :3] = 0
        return block

    # Synthetic SCL (4=vegetation, 5=bare soil, 9=high prob cloud in small patch)
    scl_t1 = np.full((h20, w20), 4, dtype=np.uint16)
    scl_t1[60:, :] = 5
    scl_t1[:3, :3] = 0

    scl_t2 = scl_t1.copy()
    scl_t2[12:18, 95:103] = 9  # small synthetic cloud patch to test cloud masking

    files_t1 = {
        "blue": target_dir / "DEMO_SYNTHETIC_T1_B02_10m.tif",
        "green": target_dir / "DEMO_SYNTHETIC_T1_B03_10m.tif",
        "red": target_dir / "DEMO_SYNTHETIC_T1_B04_10m.tif",
        "nir": target_dir / "DEMO_SYNTHETIC_T1_B08_10m.tif",
        "swir": target_dir / "DEMO_SYNTHETIC_T1_B11_20m.tif",
    }
    files_t2 = {
        "blue": target_dir / "DEMO_SYNTHETIC_T2_B02_10m.tif",
        "green": target_dir / "DEMO_SYNTHETIC_T2_B03_10m.tif",
        "red": target_dir / "DEMO_SYNTHETIC_T2_B04_10m.tif",
        "nir": target_dir / "DEMO_SYNTHETIC_T2_B08_10m.tif",
        "swir": target_dir / "DEMO_SYNTHETIC_T2_B11_20m.tif",
    }
    scl_t1_path = target_dir / "DEMO_SYNTHETIC_T1_SCL_20m.tif"
    scl_t2_path = target_dir / "DEMO_SYNTHETIC_T2_SCL_20m.tif"

    _write_geotiff(files_t1["blue"], _to_dn(b2_t1), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B2 Blue")
    _write_geotiff(files_t1["green"], _to_dn(b3_t1), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B3 Green")
    _write_geotiff(files_t1["red"], _to_dn(b4_t1), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B4 Red")
    _write_geotiff(files_t1["nir"], _to_dn(b8_t1), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B8 NIR")
    _write_geotiff(files_t1["swir"], _downsample_20m(b11_t1_10m), utm_crs, transform_20m, 0, "uint16", "DEMO/SYNTHETIC B11 SWIR")
    _write_geotiff(scl_t1_path, scl_t1, utm_crs, transform_20m, 0, "uint16", "DEMO/SYNTHETIC SCL")

    _write_geotiff(files_t2["blue"], _to_dn(b2_t2), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B2 Blue")
    _write_geotiff(files_t2["green"], _to_dn(b3_t2), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B3 Green")
    _write_geotiff(files_t2["red"], _to_dn(b4_t2), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B4 Red")
    _write_geotiff(files_t2["nir"], _to_dn(b8_t2), utm_crs, transform_10m, 0, "uint16", "DEMO/SYNTHETIC B8 NIR")
    _write_geotiff(files_t2["swir"], _downsample_20m(b11_t2_10m), utm_crs, transform_20m, 0, "uint16", "DEMO/SYNTHETIC B11 SWIR")
    _write_geotiff(scl_t2_path, scl_t2, utm_crs, transform_20m, 0, "uint16", "DEMO/SYNTHETIC SCL")

    # AOI slightly inset inside the 2.4km x 2.4km raster so clipping is visibly tested
    aoi_poly = box(x0 + 80.0, y_top - 2320.0, x0 + 2320.0, y_top - 80.0)
    aoi_gdf = gpd.GeoDataFrame(
        {
            "name": [f"DEMO/SYNTHETIC AOI - {preset['district']}"],
            "dataset_type": ["DEMO/SYNTHETIC"],
        },
        geometry=[aoi_poly],
        crs=utm_crs,
    )
    aoi_path = target_dir / "DEMO_SYNTHETIC_AOI.geojson"
    aoi_gdf.to_crs("EPSG:4326").to_file(aoi_path, driver="GeoJSON")

    t1_bundle, t1_val = load_singleband_geotiffs(
        files_t1,
        scl_source=scl_t1_path,
        period_label="T1",
        acquisition_date="2022-11-15 (DEMO/SYNTHETIC)",
        sensor="Sentinel-2 L2A",
        is_demo=True,
        source_description=f"DEMO/SYNTHETIC Multi-Band Set ({preset['district']}, 10m/20m)",
    )
    t2_bundle, t2_val = load_singleband_geotiffs(
        files_t2,
        scl_source=scl_t2_path,
        period_label="T2",
        acquisition_date="2025-11-15 (DEMO/SYNTHETIC)",
        sensor="Sentinel-2 L2A",
        is_demo=True,
        source_description=f"DEMO/SYNTHETIC Multi-Band Set ({preset['district']}, 10m/20m)",
    )

    return {
        "t1_bundle": t1_bundle,
        "t2_bundle": t2_bundle,
        "t1_validation": t1_val,
        "t2_validation": t2_val,
        "aoi_gdf": aoi_gdf,
        "aoi_path": aoi_path,
        "files_t1": files_t1,
        "files_t2": files_t2,
        "region_name": region_name,
    }
