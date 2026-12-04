"""Remote sensing spectral indices: NDVI, BSI, and NDMI with safe division and statistics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from modules.preprocessing import AlignedData

_EPS = 1e-6


@dataclass
class PeriodIndices:
    """Computed spectral index arrays for one observation period."""

    ndvi: np.ndarray
    bsi: np.ndarray
    ndmi: np.ndarray


@dataclass
class IndicesResult:
    """Spectral indices and summary statistics for T1 and T2."""

    t1: PeriodIndices
    t2: PeriodIndices
    valid_mask: np.ndarray
    stats: dict[str, dict[str, dict[str, float]]]
    pixel_area_ha: float


def _safe_normalized_diff(
    numerator: np.ndarray,
    denominator: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute numerator / denominator safely, guarding zero denominators and NaNs."""
    num = np.asarray(numerator, dtype=np.float32)
    den = np.asarray(denominator, dtype=np.float32)

    valid = np.isfinite(num) & np.isfinite(den) & (np.abs(den) >= _EPS)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)

    out = np.full(num.shape, np.nan, dtype=np.float32)
    out[valid] = np.clip(num[valid] / den[valid], -1.0, 1.0)
    return out


def compute_ndvi(
    nir: np.ndarray, red: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Compute Normalized Difference Vegetation Index: (NIR - Red) / (NIR + Red)."""
    return _safe_normalized_diff(nir - red, nir + red, valid_mask=valid_mask)


def compute_bsi(
    swir: np.ndarray,
    red: np.ndarray,
    nir: np.ndarray,
    blue: np.ndarray,
    valid_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute Bare Soil Index: ((SWIR + Red) - (NIR + Blue)) / ((SWIR + Red) + (NIR + Blue))."""
    term_a = swir + red
    term_b = nir + blue
    return _safe_normalized_diff(term_a - term_b, term_a + term_b, valid_mask=valid_mask)


def compute_ndmi(
    nir: np.ndarray, swir: np.ndarray, valid_mask: np.ndarray | None = None
) -> np.ndarray:
    """Compute Normalized Difference Moisture Index: (NIR - SWIR) / (NIR + SWIR)."""
    return _safe_normalized_diff(nir - swir, nir + swir, valid_mask=valid_mask)


def summarize_index(arr: np.ndarray, pixel_area_ha: float = 0.01) -> dict[str, float]:
    """Compute descriptive statistics for a 2D spectral index array."""
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "max": float("nan"),
            "p10": float("nan"),
            "p90": float("nan"),
            "valid_pixels": 0,
            "valid_area_ha": 0.0,
        }

    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "std": float(np.std(finite)),
        "min": float(np.min(finite)),
        "max": float(np.max(finite)),
        "p10": float(np.percentile(finite, 10)),
        "p90": float(np.percentile(finite, 90)),
        "valid_pixels": int(finite.size),
        "valid_area_ha": float(finite.size * pixel_area_ha),
    }


def compute_all_indices(aligned: AlignedData) -> IndicesResult:
    """Compute NDVI, BSI, and NDMI for both T1 and T2 on aligned reflectance stacks."""
    mask = aligned.valid_mask.copy()

    t1_ndvi = compute_ndvi(aligned.t1_bands["nir"], aligned.t1_bands["red"], mask)
    t1_bsi = compute_bsi(
        aligned.t1_bands["swir"],
        aligned.t1_bands["red"],
        aligned.t1_bands["nir"],
        aligned.t1_bands["blue"],
        mask,
    )
    t1_ndmi = compute_ndmi(aligned.t1_bands["nir"], aligned.t1_bands["swir"], mask)

    t2_ndvi = compute_ndvi(aligned.t2_bands["nir"], aligned.t2_bands["red"], mask)
    t2_bsi = compute_bsi(
        aligned.t2_bands["swir"],
        aligned.t2_bands["red"],
        aligned.t2_bands["nir"],
        aligned.t2_bands["blue"],
        mask,
    )
    t2_ndmi = compute_ndmi(aligned.t2_bands["nir"], aligned.t2_bands["swir"], mask)

    combined_valid = (
        mask
        & np.isfinite(t1_ndvi)
        & np.isfinite(t1_bsi)
        & np.isfinite(t1_ndmi)
        & np.isfinite(t2_ndvi)
        & np.isfinite(t2_bsi)
        & np.isfinite(t2_ndmi)
    )

    for arr in (t1_ndvi, t1_bsi, t1_ndmi, t2_ndvi, t2_bsi, t2_ndmi):
        arr[~combined_valid] = np.nan

    t1_idx = PeriodIndices(ndvi=t1_ndvi, bsi=t1_bsi, ndmi=t1_ndmi)
    t2_idx = PeriodIndices(ndvi=t2_ndvi, bsi=t2_bsi, ndmi=t2_ndmi)

    stats = {
        "T1": {
            "NDVI": summarize_index(t1_ndvi, aligned.pixel_area_ha),
            "BSI": summarize_index(t1_bsi, aligned.pixel_area_ha),
            "NDMI": summarize_index(t1_ndmi, aligned.pixel_area_ha),
        },
        "T2": {
            "NDVI": summarize_index(t2_ndvi, aligned.pixel_area_ha),
            "BSI": summarize_index(t2_bsi, aligned.pixel_area_ha),
            "NDMI": summarize_index(t2_ndmi, aligned.pixel_area_ha),
        },
    }

    return IndicesResult(
        t1=t1_idx,
        t2=t2_idx,
        valid_mask=combined_valid,
        stats=stats,
        pixel_area_ha=aligned.pixel_area_ha,
    )
