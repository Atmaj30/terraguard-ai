"""Temporal change detection between T1 and T2 with transparent threshold classification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import CHANGE_CLASSES, DEFAULT_CHANGE_THRESHOLDS
from modules.vegetation_indices import IndicesResult, summarize_index


@dataclass
class ChangeDetectionResult:
    """Multi-temporal index differences, percentage changes, and change classifications."""

    delta_ndvi: np.ndarray
    delta_bsi: np.ndarray
    delta_ndmi: np.ndarray
    pct_ndvi: np.ndarray
    pct_bsi: np.ndarray
    pct_ndmi: np.ndarray
    change_class: np.ndarray
    class_summary: pd.DataFrame
    delta_stats: dict[str, dict[str, float]]
    thresholds: dict[str, float]


def _safe_pct_change(
    t1: np.ndarray, delta: np.ndarray, valid_mask: np.ndarray, min_baseline: float
) -> np.ndarray:
    """Compute relative % change only where |T1| >= min_baseline to prevent zero-crossing blowups."""
    pct = np.full(t1.shape, np.nan, dtype=np.float32)
    eligible = valid_mask & np.isfinite(t1) & np.isfinite(delta) & (np.abs(t1) >= min_baseline)
    pct[eligible] = (delta[eligible] / np.abs(t1[eligible])) * 100.0
    return pct


def detect_changes(
    indices: IndicesResult,
    thresholds: dict[str, float] | None = None,
) -> ChangeDetectionResult:
    """Compute T2 - T1 differences, safe percentage changes, and 5-class change map."""
    cfg = dict(DEFAULT_CHANGE_THRESHOLDS)
    if thresholds:
        cfg.update(thresholds)

    valid = indices.valid_mask
    d_ndvi = np.full(valid.shape, np.nan, dtype=np.float32)
    d_bsi = np.full(valid.shape, np.nan, dtype=np.float32)
    d_ndmi = np.full(valid.shape, np.nan, dtype=np.float32)

    d_ndvi[valid] = indices.t2.ndvi[valid] - indices.t1.ndvi[valid]
    d_bsi[valid] = indices.t2.bsi[valid] - indices.t1.bsi[valid]
    d_ndmi[valid] = indices.t2.ndmi[valid] - indices.t1.ndmi[valid]

    min_base = float(cfg["min_pct_baseline"])
    pct_ndvi = _safe_pct_change(indices.t1.ndvi, d_ndvi, valid, min_base)
    pct_bsi = _safe_pct_change(indices.t1.bsi, d_bsi, valid, min_base)
    pct_ndmi = _safe_pct_change(indices.t1.ndmi, d_ndmi, valid, min_base)

    ndvi_dec = float(cfg["ndvi_decline"])
    ndvi_imp = float(cfg["ndvi_improve"])
    bsi_inc = float(cfg["bsi_increase"])
    ndmi_dec = float(cfg["ndmi_decline"])

    cls = np.zeros(valid.shape, dtype=np.uint8)
    # Default valid pixels to class 2 (Relatively stable condition)
    cls[valid] = 2

    # Class 1: Improving vegetation condition
    c1 = valid & (d_ndvi >= ndvi_imp) & (d_bsi < bsi_inc)
    cls[c1] = 1

    # Class 3: Declining vegetation condition
    c3 = valid & (d_ndvi <= ndvi_dec)
    cls[c3] = 3

    # Class 4: Increasing bare-soil exposure
    c4 = valid & (d_bsi >= bsi_inc)
    cls[c4] = 4

    # Class 5: Potentially vulnerable areas (simultaneous veg decline + soil exposure + moisture decline)
    c5 = valid & (d_ndvi <= ndvi_dec) & (d_bsi >= bsi_inc) & (d_ndmi <= ndmi_dec)
    cls[c5] = 5

    total_valid = int(np.sum(valid))
    rows = []
    for cid in (1, 2, 3, 4, 5):
        count = int(np.sum(cls == cid))
        area_ha = float(count * indices.pixel_area_ha)
        share_pct = (count / total_valid * 100.0) if total_valid > 0 else 0.0
        rows.append(
            {
                "Class ID": cid,
                "Category": CHANGE_CLASSES[cid]["label"],
                "Color": CHANGE_CLASSES[cid]["color"],
                "Pixel Count": count,
                "Area (ha)": round(area_ha, 2),
                "Share (%)": round(share_pct, 2),
            }
        )
    summary_df = pd.DataFrame(rows)

    delta_stats = {
        "delta_ndvi": summarize_index(d_ndvi, indices.pixel_area_ha),
        "delta_bsi": summarize_index(d_bsi, indices.pixel_area_ha),
        "delta_ndmi": summarize_index(d_ndmi, indices.pixel_area_ha),
        "pct_ndvi": summarize_index(pct_ndvi, indices.pixel_area_ha),
        "pct_bsi": summarize_index(pct_bsi, indices.pixel_area_ha),
        "pct_ndmi": summarize_index(pct_ndmi, indices.pixel_area_ha),
    }

    return ChangeDetectionResult(
        delta_ndvi=d_ndvi,
        delta_bsi=d_bsi,
        delta_ndmi=d_ndmi,
        pct_ndvi=pct_ndvi,
        pct_bsi=pct_bsi,
        pct_ndmi=pct_ndmi,
        change_class=cls,
        class_summary=summary_df,
        delta_stats=delta_stats,
        thresholds=cfg,
    )
