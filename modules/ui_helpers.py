"""Shared Streamlit session state, CSS styling, and pipeline orchestration helpers."""

from __future__ import annotations

import streamlit as st

from config import (
    ASSETS_DIR,
    DEFAULT_CHANGE_THRESHOLDS,
    DEFAULT_SCREENING_CONFIG,
    MAHARASHTRA_PRESETS,
    PROJECT_NAME,
    PROJECT_SUBTITLE,
)
from modules.change_detection import detect_changes
from modules.degradation_screening import compute_degradation_screening
from modules.machine_learning import run_kmeans_clustering
from modules.preprocessing import align_and_preprocess
from modules.vegetation_indices import compute_all_indices


def init_page(page_title: str, icon: str = "🌍") -> None:
    """Configure page metadata, load earthy CSS, and initialize session state."""
    st.set_page_config(
        page_title=f"{page_title} | {PROJECT_NAME}",
        page_icon=icon,
        layout="wide",
        initial_sidebar_state="expanded",
    )
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

    defaults = {
        "study_area_name": "Beed (Marathwada)",
        "aoi_gdf": None,
        "t1_bundle": None,
        "t2_bundle": None,
        "aligned_data": None,
        "indices_result": None,
        "change_result": None,
        "ml_result": None,
        "rf_result": None,
        "screening_result": None,
        "change_thresholds": dict(DEFAULT_CHANGE_THRESHOLDS),
        "screening_config": dict(DEFAULT_SCREENING_CONFIG),
        "n_clusters": 5,
        "apply_cloud_mask": True,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def render_sidebar_status() -> None:
    """Display compact pipeline status in the sidebar without inventing metrics."""
    with st.sidebar:
        st.markdown(f"### 🌿 {PROJECT_NAME}")
        st.caption(PROJECT_SUBTITLE)
        st.divider()

        study_name = st.session_state.get("study_area_name", "Not selected")
        t1 = st.session_state.get("t1_bundle")
        t2 = st.session_state.get("t2_bundle")
        aligned = st.session_state.get("aligned_data")
        indices = st.session_state.get("indices_result")
        screening = st.session_state.get("screening_result")

        st.markdown("**Pipeline Status**")
        st.write(f"📍 **Area:** {study_name}")
        st.write(f"🛰️ **Period 1 (T1):** {'Loaded' if t1 else 'Waiting for data'}")
        st.write(f"🛰️ **Period 2 (T2):** {'Loaded' if t2 else 'Waiting for data'}")
        st.write(f"📐 **Aligned & Indices:** {'Ready' if indices else 'Pending'}")
        st.write(f"🛡️ **Screening:** {'Ready' if screening else 'Pending'}")

        if aligned and aligned.is_demo:
            st.warning("⚠️ Active mode: **DEMO / SYNTHETIC DATA**")

        st.divider()
        if st.button("🔄 Clear Loaded Data", use_container_width=True):
            for k in (
                "t1_bundle",
                "t2_bundle",
                "aligned_data",
                "indices_result",
                "change_result",
                "ml_result",
                "rf_result",
                "screening_result",
            ):
                st.session_state[k] = None
            st.rerun()


def render_hero(title: str, subtitle: str) -> None:
    """Render top earthy gradient banner and optional DEMO badge."""
    st.markdown(
        f'<div class="tg-hero"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )
    aligned = st.session_state.get("aligned_data")
    t1 = st.session_state.get("t1_bundle")
    if (aligned and aligned.is_demo) or (t1 and t1.is_demo):
        st.markdown(
            '<div class="tg-demo-badge">🧪 DEMO / SYNTHETIC DATA ACTIVE — '
            "Simulated Sentinel-2 grids for pipeline verification only (not real observations)</div>",
            unsafe_allow_html=True,
        )


def run_full_pipeline() -> bool:
    """Execute preprocessing, indices, change detection, K-Means ML, and screening."""
    t1 = st.session_state.get("t1_bundle")
    t2 = st.session_state.get("t2_bundle")
    if t1 is None or t2 is None:
        st.error("Please load both Period 1 (T1) and Period 2 (T2) imagery first.")
        return False

    try:
        progress = st.progress(0, text="Aligning spatial grids and normalizing reflectance...")
        aligned = align_and_preprocess(
            t1,
            t2,
            aoi_gdf=st.session_state.get("aoi_gdf"),
            apply_cloud_mask=st.session_state.get("apply_cloud_mask", True),
        )
        st.session_state["aligned_data"] = aligned

        progress.progress(30, text="Computing NDVI, BSI, and NDMI spectral indices...")
        indices = compute_all_indices(aligned)
        st.session_state["indices_result"] = indices

        progress.progress(55, text="Running temporal change detection (T1 vs T2)...")
        change = detect_changes(indices, st.session_state.get("change_thresholds"))
        st.session_state["change_result"] = change

        progress.progress(75, text="Fitting K-Means exploratory clustering...")
        ml_res = run_kmeans_clustering(
            indices, change, n_clusters=st.session_state.get("n_clusters", 5)
        )
        st.session_state["ml_result"] = ml_res

        progress.progress(90, text="Computing preliminary land degradation screening...")
        scr_res = compute_degradation_screening(
            change,
            indices.valid_mask,
            aligned.pixel_area_ha,
            st.session_state.get("screening_config"),
        )
        st.session_state["screening_result"] = scr_res

        progress.progress(100, text="Analysis complete.")
        return True
    except Exception as exc:
        st.error(f"Processing failed: {exc}")
        return False


def require_processed_data() -> bool:
    """Guard analytical pages with clear empty-state instructions when no data is processed."""
    if st.session_state.get("indices_result") is not None:
        return True

    st.info(
        "No satellite imagery has been processed yet. "
        "Go to **1_Data_Upload** to upload Sentinel-2 / Landsat GeoTIFFs "
        "(or load the clearly labeled **DEMO / SYNTHETIC** dataset) and run the pipeline."
    )
    return False
