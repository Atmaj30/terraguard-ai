"""Transparent indicator-based preliminary land degradation screening model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config import DEFAULT_SCREENING_CONFIG, SCREENING_CLASSES
from modules.change_detection import ChangeDetectionResult
from modules.vegetation_indices import summarize_index


@dataclass
class ScreeningResult:
    """Composite screening score, stress components, and concern categories."""

    score: np.ndarray
    comp_veg: np.ndarray
    comp_soil: np.ndarray
    comp_moist: np.ndarray
    screening_class: np.ndarray  # 0=nodata, 1=Low, 2=Moderate, 3=High
    summary_df: pd.DataFrame
    score_stats: dict[str, float]
    config_used: dict[str, float]


def compute_degradation_screening(
    change: ChangeDetectionResult,
    valid_mask: np.ndarray,
    pixel_area_ha: float,
    screening_config: dict[str, float] | None = None,
) -> ScreeningResult:
    """Calculate preliminary degradation screening score and Low/Moderate/High categories.

    Score = w_veg * clip(-ΔNDVI / s_veg, 0, 1)
          + w_soil * clip(ΔBSI / s_soil, 0, 1)
          + w_moist * clip(-ΔNDMI / s_moist, 0, 1)
    """
    cfg = dict(DEFAULT_SCREENING_CONFIG)
    if screening_config:
        cfg.update(screening_config)

    w_veg = max(0.0, float(cfg["weight_veg"]))
    w_soil = max(0.0, float(cfg["weight_soil"]))
    w_moist = max(0.0, float(cfg["weight_moist"]))
    w_sum = w_veg + w_soil + w_moist
    if w_sum <= 0.0:
        raise ValueError("At least one screening weight must be greater than zero.")

    # Normalize weights to sum to 1.0
    w_veg_n = w_veg / w_sum
    w_soil_n = w_soil / w_sum
    w_moist_n = w_moist / w_sum

    s_veg = max(1e-3, float(cfg["norm_scale_veg"]))
    s_soil = max(1e-3, float(cfg["norm_scale_soil"]))
    s_moist = max(1e-3, float(cfg["norm_scale_moist"]))

    low_max = float(cfg["low_max"])
    mod_max = max(low_max + 0.01, float(cfg["moderate_max"]))

    shape = valid_mask.shape
    comp_veg = np.full(shape, np.nan, dtype=np.float32)
    comp_soil = np.full(shape, np.nan, dtype=np.float32)
    comp_moist = np.full(shape, np.nan, dtype=np.float32)
    score = np.full(shape, np.nan, dtype=np.float32)

    comp_veg[valid_mask] = np.clip(-change.delta_ndvi[valid_mask] / s_veg, 0.0, 1.0)
    comp_soil[valid_mask] = np.clip(change.delta_bsi[valid_mask] / s_soil, 0.0, 1.0)
    comp_moist[valid_mask] = np.clip(-change.delta_ndmi[valid_mask] / s_moist, 0.0, 1.0)

    score[valid_mask] = (
        w_veg_n * comp_veg[valid_mask]
        + w_soil_n * comp_soil[valid_mask]
        + w_moist_n * comp_moist[valid_mask]
    )

    cls = np.zeros(shape, dtype=np.uint8)
    cls[valid_mask & (score < low_max)] = 1
    cls[valid_mask & (score >= low_max) & (score < mod_max)] = 2
    cls[valid_mask & (score >= mod_max)] = 3

    total_valid = int(np.sum(valid_mask))
    rows = []
    for cid in (1, 2, 3):
        count = int(np.sum(cls == cid))
        area_ha = float(count * pixel_area_ha)
        share_pct = (count / total_valid * 100.0) if total_valid > 0 else 0.0
        rows.append(
            {
                "Concern Level": cid,
                "Category": SCREENING_CLASSES[cid]["label"],
                "Color": SCREENING_CLASSES[cid]["color"],
                "Pixel Count": count,
                "Area (ha)": round(area_ha, 2),
                "Area (km²)": round(area_ha / 100.0, 4),
                "Share (%)": round(share_pct, 2),
            }
        )

    summary_df = pd.DataFrame(rows)
    score_stats = summarize_index(score, pixel_area_ha)

    normalized_cfg = {
        "weight_veg": round(w_veg_n, 4),
        "weight_soil": round(w_soil_n, 4),
        "weight_moist": round(w_moist_n, 4),
        "norm_scale_veg": s_veg,
        "norm_scale_soil": s_soil,
        "norm_scale_moist": s_moist,
        "low_max": low_max,
        "moderate_max": mod_max,
    }

    return ScreeningResult(
        score=score,
        comp_veg=comp_veg,
        comp_soil=comp_soil,
        comp_moist=comp_moist,
        screening_class=cls,
        summary_df=summary_df,
        score_stats=score_stats,
        config_used=normalized_cfg,
    )
