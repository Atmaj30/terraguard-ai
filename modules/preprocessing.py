"""Geospatial preprocessing: reprojection, resampling, AOI clipping, scaling, and masking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
from rasterio.features import geometry_mask
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject
from rasterio.windows import from_bounds
from rasterio.windows import transform as window_transform

from config import CANONICAL_BANDS, SENSOR_PROFILES
from modules.data_loader import BandData, RasterPeriodBundle


@dataclass
class AlignedData:
    """Common-grid, radiometrically normalized multi-temporal reflectance stack."""

    t1_bands: dict[str, np.ndarray]
    t2_bands: dict[str, np.ndarray]
    valid_mask: np.ndarray
    crs: Any
    transform: Affine
    bounds: tuple[float, float, float, float]
    height: int
    width: int
    pixel_area_m2: float
    pixel_area_ha: float
    sensor: str
    t1_date: str
    t2_date: str
    is_demo: bool = False
    aoi_gdf_aligned: gpd.GeoDataFrame | None = None
    preprocessing_notes: list[str] = field(default_factory=list)


def _estimate_pixel_area_m2(crs: Any, transform: Affine, bounds: tuple[float, float, float, float]) -> tuple[float, str | None]:
    """Compute single-pixel ground area in square meters."""
    px_w = abs(float(transform.a))
    px_h = abs(float(transform.e))

    if crs is not None and crs.is_projected:
        try:
            unit_factor = float(crs.linear_units_factor[1])
        except Exception:
            unit_factor = 1.0
        return (px_w * unit_factor) * (px_h * unit_factor), None

    # Geographic CRS (degrees): approximate at scene center latitude
    center_lat = (bounds[1] + bounds[3]) / 2.0
    m_per_deg_lat = 110574.0
    m_per_deg_lon = 111320.0 * max(np.cos(np.radians(center_lat)), 0.05)
    area_m2 = (px_w * m_per_deg_lon) * (px_h * m_per_deg_lat)
    note = (
        "Area computed from geographic degrees using center-latitude metric approximation; "
        "UTM projection is recommended for exact area calculations."
    )
    return float(area_m2), note


def _reproject_band_to_grid(
    band: BandData,
    dst_crs: Any,
    dst_transform: Affine,
    dst_height: int,
    dst_width: int,
    resampling: Resampling,
) -> np.ndarray:
    """Reproject and resample a BandData array onto the canonical target grid."""
    dst = np.full((dst_height, dst_width), np.nan, dtype=np.float32)
    reproject(
        source=band.array.astype(np.float32),
        destination=dst,
        src_transform=band.transform,
        src_crs=band.crs,
        src_nodata=np.nan,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=resampling,
    )
    return dst


def _normalize_reflectance(arr: np.ndarray, sensor: str) -> tuple[np.ndarray, bool]:
    """Convert raw DN to surface reflectance [0, 1] when values exceed dn_threshold."""
    profile = SENSOR_PROFILES.get(sensor, SENSOR_PROFILES["Sentinel-2 L2A"])
    dn_thresh = float(profile.get("dn_threshold", 1.5))
    mult = float(profile.get("scale_multiplier", 0.0001))
    offset = float(profile.get("scale_offset", 0.0))

    finite = arr[np.isfinite(arr)]
    scaled = False
    out = arr.astype(np.float32, copy=True)

    if finite.size > 0 and float(np.nanpercentile(finite, 98)) > dn_thresh:
        out = out * np.float32(mult) + np.float32(offset)
        scaled = True

    # Invalid extreme artifacts outside reasonable surface reflectance [-0.05, 1.2]
    invalid = (out < -0.05) | (out > 1.2)
    out[invalid] = np.nan
    out = np.clip(out, 0.0, 1.0)
    return out, scaled


def align_and_preprocess(
    t1_bundle: RasterPeriodBundle,
    t2_bundle: RasterPeriodBundle,
    aoi_gdf: gpd.GeoDataFrame | None = None,
    apply_cloud_mask: bool = True,
    max_dimension: int = 1600,
) -> AlignedData:
    """Align T1 and T2 bands to a common grid, clip to AOI, scale reflectance, and mask clouds.

    Args:
        t1_bundle: Baseline period RasterPeriodBundle.
        t2_bundle: Comparison period RasterPeriodBundle.
        aoi_gdf: Optional GeoDataFrame defining the study area polygon.
        apply_cloud_mask: Mask cloudy/invalid pixels when SCL band is present.
        max_dimension: Optional cap on output raster height/width to prevent memory exhaustion.

    Returns:
        AlignedData with matched float32 reflectance arrays and unified valid_mask.
    """
    notes: list[str] = []

    # 1. Select finest-resolution optical band from T1 as reference grid
    candidate_roles = [r for r in ("red", "nir", "blue", "green", "swir") if r in t1_bundle.bands]
    if not candidate_roles:
        raise ValueError("Period T1 contains no usable spectral bands.")

    ref_role = min(
        candidate_roles,
        key=lambda r: t1_bundle.bands[r].resolution[0] * t1_bundle.bands[r].resolution[1],
    )
    ref_band = t1_bundle.bands[ref_role]
    dst_crs = ref_band.crs
    dst_transform = ref_band.transform
    dst_height, dst_width = ref_band.array.shape
    dst_bounds = ref_band.bounds

    res_set = {
        (round(b.resolution[0], 4), round(b.resolution[1], 4))
        for b in list(t1_bundle.bands.values()) + list(t2_bundle.bands.values())
    }
    if len(res_set) > 1:
        notes.append(
            f"Mixed input resolutions detected ({sorted(res_set)}); "
            f"resampled all bands onto the {ref_band.resolution[0]:.2f}m × {ref_band.resolution[1]:.2f}m grid ({ref_role})."
        )

    # 2. Clip target grid to AOI bounding box if provided
    aoi_aligned: gpd.GeoDataFrame | None = None
    aoi_poly_mask: np.ndarray | None = None

    if aoi_gdf is not None and not aoi_gdf.empty:
        aoi_aligned = aoi_gdf.to_crs(dst_crs)
        ab_left, ab_bottom, ab_right, ab_top = [float(x) for x in aoi_aligned.total_bounds]
        rb_left, rb_bottom, rb_right, rb_top = dst_bounds

        ov_left = max(ab_left, rb_left)
        ov_bottom = max(ab_bottom, rb_bottom)
        ov_right = min(ab_right, rb_right)
        ov_top = min(ab_top, rb_top)

        if ov_left >= ov_right or ov_bottom >= ov_top:
            raise ValueError(
                "The selected AOI boundary does not spatially overlap the uploaded satellite imagery."
            )

        win = from_bounds(ov_left, ov_bottom, ov_right, ov_top, transform=ref_band.transform)
        win = win.round_offsets().round_lengths()
        col_off = max(0, int(win.col_off))
        row_off = max(0, int(win.row_off))
        w_win = min(ref_band.array.shape[1] - col_off, int(win.width))
        h_win = min(ref_band.array.shape[0] - row_off, int(win.height))

        if w_win < 2 or h_win < 2:
            raise ValueError(
                "Overlap between AOI boundary and satellite raster is smaller than 2×2 pixels."
            )

        from rasterio.windows import Window

        clipped_win = Window(col_off, row_off, w_win, h_win)
        dst_transform = window_transform(clipped_win, ref_band.transform)
        dst_height = h_win
        dst_width = w_win
        dst_bounds = (
            float(dst_transform.c),
            float(dst_transform.f + dst_transform.e * dst_height),
            float(dst_transform.c + dst_transform.a * dst_width),
            float(dst_transform.f),
        )
        notes.append(f"Clipped imagery to AOI extent ({dst_width} × {dst_height} pixels).")

    # 3. Downsample safeguard for very large scenes
    if max(dst_height, dst_width) > max_dimension:
        scale_down = max(dst_height, dst_width) / float(max_dimension)
        new_w = max(2, int(round(dst_width / scale_down)))
        new_h = max(2, int(round(dst_height / scale_down)))
        dst_transform = Affine(
            dst_transform.a * (dst_width / new_w),
            dst_transform.b,
            dst_transform.c,
            dst_transform.d,
            dst_transform.e * (dst_height / new_h),
            dst_transform.f,
        )
        notes.append(
            f"Large scene downsampled from {dst_width}×{dst_height} to {new_w}×{new_h} "
            f"for responsive interactive analysis."
        )
        dst_width, dst_height = new_w, new_h

    if aoi_aligned is not None:
        aoi_poly_mask = geometry_mask(
            aoi_aligned.geometry,
            out_shape=(dst_height, dst_width),
            transform=dst_transform,
            invert=True,
        )

    # 4. Reproject & normalize bands for T1 and T2
    t1_norm: dict[str, np.ndarray] = {}
    t2_norm: dict[str, np.ndarray] = {}
    t1_scaled_flag = False
    t2_scaled_flag = False

    for role in CANONICAL_BANDS:
        if role in t1_bundle.bands:
            arr1 = _reproject_band_to_grid(
                t1_bundle.bands[role],
                dst_crs,
                dst_transform,
                dst_height,
                dst_width,
                Resampling.bilinear,
            )
            arr1, s1 = _normalize_reflectance(arr1, t1_bundle.sensor)
            t1_scaled_flag = t1_scaled_flag or s1
            t1_norm[role] = arr1

        if role in t2_bundle.bands:
            arr2 = _reproject_band_to_grid(
                t2_bundle.bands[role],
                dst_crs,
                dst_transform,
                dst_height,
                dst_width,
                Resampling.bilinear,
            )
            arr2, s2 = _normalize_reflectance(arr2, t2_bundle.sensor)
            t2_scaled_flag = t2_scaled_flag or s2
            t2_norm[role] = arr2

    if t1_scaled_flag or t2_scaled_flag:
        notes.append("Converted raw digital numbers (DN) to surface reflectance [0.0, 1.0].")

    # Ensure required optical bands exist in both periods
    required = ("blue", "red", "nir", "swir")
    for req in required:
        if req not in t1_norm or req not in t2_norm:
            raise ValueError(f"Required spectral band '{req}' missing in T1 or T2 after alignment.")

    # 5. Build combined validity mask (finite in all required bands + AOI + optional cloud mask)
    valid_mask = np.ones((dst_height, dst_width), dtype=bool)
    for req in required:
        valid_mask &= np.isfinite(t1_norm[req]) & np.isfinite(t2_norm[req])

    if aoi_poly_mask is not None:
        valid_mask &= aoi_poly_mask

    if apply_cloud_mask:
        for label, bundle in (("T1", t1_bundle), ("T2", t2_bundle)):
            if bundle.scl is not None:
                scl_vals = SENSOR_PROFILES.get(
                    bundle.sensor, SENSOR_PROFILES["Sentinel-2 L2A"]
                ).get("scl_mask_values", [])
                if scl_vals:
                    scl_grid = _reproject_band_to_grid(
                        bundle.scl,
                        dst_crs,
                        dst_transform,
                        dst_height,
                        dst_width,
                        Resampling.nearest,
                    )
                    cloud_pixels = np.isin(np.round(scl_grid), scl_vals)
                    masked_count = int(np.sum(cloud_pixels & valid_mask))
                    valid_mask &= ~cloud_pixels
                    if masked_count > 0:
                        notes.append(
                            f"Masked {masked_count:,} cloud/shadow/invalid pixels in {label} using SCL."
                        )

    # Propagate unified mask as NaN into all output bands
    for band_dict in (t1_norm, t2_norm):
        for role in list(band_dict.keys()):
            arr = band_dict[role].copy()
            arr[~valid_mask] = np.nan
            band_dict[role] = arr

    if int(np.sum(valid_mask)) == 0:
        raise ValueError(
            "Zero valid pixels remain after alignment, AOI clipping, and cloud/nodata masking."
        )

    pixel_area_m2, area_note = _estimate_pixel_area_m2(dst_crs, dst_transform, dst_bounds)
    if area_note:
        notes.append(area_note)

    return AlignedData(
        t1_bands=t1_norm,
        t2_bands=t2_norm,
        valid_mask=valid_mask,
        crs=dst_crs,
        transform=dst_transform,
        bounds=dst_bounds,
        height=dst_height,
        width=dst_width,
        pixel_area_m2=pixel_area_m2,
        pixel_area_ha=pixel_area_m2 / 10000.0,
        sensor=f"{t1_bundle.sensor} / {t2_bundle.sensor}"
        if t1_bundle.sensor != t2_bundle.sensor
        else t1_bundle.sensor,
        t1_date=t1_bundle.acquisition_date or "Period T1",
        t2_date=t2_bundle.acquisition_date or "Period T2",
        is_demo=bool(t1_bundle.is_demo or t2_bundle.is_demo),
        aoi_gdf_aligned=aoi_aligned,
        preprocessing_notes=notes,
    )
