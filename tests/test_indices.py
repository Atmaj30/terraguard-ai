"""Unit tests for spectral index formulas, zero-denominator guards, and nodata."""

import numpy as np

from modules.vegetation_indices import compute_bsi, compute_ndmi, compute_ndvi


def test_ndvi_exact_and_zero_denom():
    nir = np.array([[0.5, 0.0, 0.2], [0.4, np.nan, 0.1]], dtype=np.float32)
    red = np.array([[0.1, 0.0, 0.4], [0.1, 0.2, 0.1]], dtype=np.float32)
    mask = np.array([[True, True, True], [True, True, False]], dtype=bool)

    ndvi = compute_ndvi(nir, red, valid_mask=mask)
    assert np.isclose(ndvi[0, 0], (0.5 - 0.1) / (0.5 + 0.1), atol=1e-5)
    assert np.isnan(ndvi[0, 1])  # 0 + 0 denominator
    assert np.isclose(ndvi[0, 2], (0.2 - 0.4) / (0.2 + 0.4), atol=1e-5)
    assert np.isclose(ndvi[1, 0], 0.6, atol=1e-5)
    assert np.isnan(ndvi[1, 1])  # NaN input
    assert np.isnan(ndvi[1, 2])  # masked out


def test_bsi_exact_and_zero_denom():
    swir = np.array([[0.30, 0.0]], dtype=np.float32)
    red = np.array([[0.20, 0.0]], dtype=np.float32)
    nir = np.array([[0.15, 0.0]], dtype=np.float32)
    blue = np.array([[0.05, 0.0]], dtype=np.float32)

    bsi = compute_bsi(swir, red, nir, blue)
    expected = ((0.30 + 0.20) - (0.15 + 0.05)) / ((0.30 + 0.20) + (0.15 + 0.05))
    assert np.isclose(bsi[0, 0], expected, atol=1e-5)
    assert np.isnan(bsi[0, 1])


def test_ndmi_exact_and_bounds():
    nir = np.array([[0.45, 0.10, 0.0]], dtype=np.float32)
    swir = np.array([[0.15, 0.30, 0.0]], dtype=np.float32)
    ndmi = compute_ndmi(nir, swir)

    assert np.isclose(ndmi[0, 0], 0.5, atol=1e-5)
    assert np.isclose(ndmi[0, 1], -0.5, atol=1e-5)
    assert np.isnan(ndmi[0, 2])
