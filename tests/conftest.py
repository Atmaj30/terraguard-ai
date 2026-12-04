"""Shared pytest fixtures for TerraGuard AI unit and integration tests."""

import sys
from pathlib import Path

import pytest

# Ensure repository root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modules.change_detection import detect_changes
from modules.data_loader import generate_demo_dataset
from modules.degradation_screening import compute_degradation_screening
from modules.machine_learning import run_kmeans_clustering
from modules.preprocessing import align_and_preprocess
from modules.vegetation_indices import compute_all_indices


@pytest.fixture(scope="session")
def demo_pipeline(tmp_path_factory):
    """Run the full pipeline once on an isolated DEMO/SYNTHETIC temp dataset."""
    demo_dir = tmp_path_factory.mktemp("demo_rasters")
    demo = generate_demo_dataset("Beed (Marathwada)", output_dir=demo_dir)
    aligned = align_and_preprocess(
        demo["t1_bundle"],
        demo["t2_bundle"],
        aoi_gdf=demo["aoi_gdf"],
        apply_cloud_mask=True,
    )
    indices = compute_all_indices(aligned)
    change = detect_changes(indices)
    ml_res = run_kmeans_clustering(indices, change, n_clusters=4)
    screening = compute_degradation_screening(
        change, indices.valid_mask, aligned.pixel_area_ha
    )
    return {
        "demo": demo,
        "aligned": aligned,
        "indices": indices,
        "change": change,
        "ml": ml_res,
        "screening": screening,
    }
