"""Explainable AI/ML module: K-Means exploratory clustering and optional Random Forest."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.features import rasterize
from rasterio.transform import Affine
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from modules.change_detection import ChangeDetectionResult
from modules.vegetation_indices import IndicesResult

FEATURE_NAMES = [
    "NDVI_T1",
    "NDVI_T2",
    "BSI_T1",
    "BSI_T2",
    "NDMI_T1",
    "NDMI_T2",
    "Delta_NDVI",
    "Delta_BSI",
    "Delta_NDMI",
]

CLUSTER_PALETTE = [
    "#B71C1C",  # 1: Most stressed / bare-soil transition
    "#D96B27",  # 2: High bare-soil / dry stress
    "#E09F3E",  # 3: Moderate / transitional cover
    "#7FA650",  # 4: Stable moderate vegetation
    "#2E7D32",  # 5: Dense / healthy vegetation
    "#1B5E20",  # 6: Very dense / improving vegetation
    "#4E8098",  # 7: Extra group (cool/moist)
    "#6D6875",  # 8: Extra group
]


@dataclass
class ClusteringResult:
    """Outputs of unsupervised K-Means exploratory condition clustering."""

    cluster_map: np.ndarray  # 0 = nodata/masked, 1..K = exploratory condition groups
    n_clusters: int
    feature_names: list[str]
    profile_df: pd.DataFrame
    silhouette: float | None
    inertia: float
    color_map: dict[int, str]
    notes: list[str] = field(default_factory=list)


@dataclass
class SupervisedRFResult:
    """Outputs of optional Random Forest classification when genuine labels are supplied."""

    prediction_map: np.ndarray  # 0 = nodata, 1..C = encoded classes
    class_labels: dict[int, str]
    accuracy: float
    macro_f1: float
    confusion_matrix: np.ndarray
    classification_report_df: pd.DataFrame
    feature_importance_df: pd.DataFrame
    n_train_pixels: int
    n_test_pixels: int


def build_feature_stack(
    indices: IndicesResult, change: ChangeDetectionResult
) -> np.ndarray:
    """Stack 9 multi-temporal spectral features into shape (H, W, 9)."""
    return np.stack(
        [
            indices.t1.ndvi,
            indices.t2.ndvi,
            indices.t1.bsi,
            indices.t2.bsi,
            indices.t1.ndmi,
            indices.t2.ndmi,
            change.delta_ndvi,
            change.delta_bsi,
            change.delta_ndmi,
        ],
        axis=-1,
    ).astype(np.float32)


def _describe_cluster(row: dict[str, float]) -> str:
    """Generate an interpretable exploratory condition label from cluster centroids."""
    ndvi_t2 = row["Mean NDVI (T2)"]
    bsi_t2 = row["Mean BSI (T2)"]
    d_ndvi = row["Mean ΔNDVI"]
    d_bsi = row["Mean ΔBSI"]
    d_ndmi = row["Mean ΔNDMI"]

    if d_ndvi <= -0.07 and d_bsi >= 0.05:
        return "Exploratory Group: Vegetation Loss & Bare-Soil Increase"
    if bsi_t2 >= 0.08 and ndvi_t2 < 0.25:
        return "Exploratory Group: High Bare-Soil / Sparse Cover"
    if d_ndvi <= -0.05 or d_ndmi <= -0.06:
        return "Exploratory Group: Moisture / Vegetation Stress"
    if d_ndvi >= 0.06 and ndvi_t2 >= 0.35:
        return "Exploratory Group: Recovering / Dense Vegetation"
    if ndvi_t2 >= 0.45:
        return "Exploratory Group: Dense Healthy Vegetation"
    if ndvi_t2 >= 0.25:
        return "Exploratory Group: Moderate / Seasonal Vegetation"
    return "Exploratory Group: Low-Vegetation / Transitional Surface"


def run_kmeans_clustering(
    indices: IndicesResult,
    change: ChangeDetectionResult,
    n_clusters: int = 5,
    max_train_samples: int = 100_000,
    random_state: int = 42,
) -> ClusteringResult:
    """Run StandardScaler + K-Means on valid pixels to identify exploratory condition groups."""
    valid = indices.valid_mask
    stack = build_feature_stack(indices, change)
    valid_features = stack[valid]  # shape (N_valid, 9)

    n_valid = valid_features.shape[0]
    if n_valid < 2:
        raise ValueError("Insufficient valid pixels for K-Means clustering.")

    k = max(2, min(int(n_clusters), n_valid, 8))
    notes: list[str] = []
    if k != int(n_clusters):
        notes.append(f"Adjusted cluster count from {n_clusters} to {k} based on available valid pixels.")

    rng = np.random.default_rng(random_state)
    if n_valid > max_train_samples:
        sample_idx = rng.choice(n_valid, size=max_train_samples, replace=False)
        train_x = valid_features[sample_idx]
        notes.append(
            f"Fitted StandardScaler + K-Means on {max_train_samples:,} uniformly sampled pixels "
            f"and predicted across all {n_valid:,} valid pixels."
        )
    else:
        train_x = valid_features

    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_x)
    all_scaled = scaler.transform(valid_features)

    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    kmeans.fit(train_scaled)
    raw_labels = kmeans.predict(all_scaled)

    # Order clusters deterministically from most stressed/bare-soil to healthiest vegetation
    # using composite physical centroid score: (NDVI_T2 - BSI_T2 + ΔNDVI)
    raw_stats = []
    for cid in range(k):
        pts = valid_features[raw_labels == cid]
        if pts.shape[0] == 0:
            score = 0.0
        else:
            score = float(np.mean(pts[:, 1]) - np.mean(pts[:, 3]) + np.mean(pts[:, 6]))
        raw_stats.append((cid, score))
    raw_stats.sort(key=lambda item: item[1])
    remap = {old_cid: new_cid for new_cid, (old_cid, _) in enumerate(raw_stats, start=1)}

    ordered_labels = np.array([remap[int(lbl)] for lbl in raw_labels], dtype=np.uint8)

    cluster_map = np.zeros(valid.shape, dtype=np.uint8)
    cluster_map[valid] = ordered_labels

    # Internal cohesion metric on a bounded sample
    sil: float | None = None
    if k >= 2 and n_valid >= 20:
        sil_n = min(3000, n_valid)
        sil_idx = rng.choice(n_valid, size=sil_n, replace=False)
        if len(np.unique(ordered_labels[sil_idx])) >= 2:
            sil = float(silhouette_score(all_scaled[sil_idx], ordered_labels[sil_idx]))

    # Build human-readable profile table
    rows = []
    color_map: dict[int, str] = {0: "#00000000"}
    for new_cid in range(1, k + 1):
        pts = valid_features[ordered_labels == new_cid]
        count = int(pts.shape[0])
        area_ha = float(count * indices.pixel_area_ha)
        share_pct = float(count / n_valid * 100.0) if n_valid > 0 else 0.0
        if count > 0:
            means = np.mean(pts, axis=0)
        else:
            means = np.zeros(len(FEATURE_NAMES), dtype=np.float32)

        row_dict: dict[str, Any] = {
            "Cluster": new_cid,
            "Mean NDVI (T1)": round(float(means[0]), 4),
            "Mean NDVI (T2)": round(float(means[1]), 4),
            "Mean BSI (T1)": round(float(means[2]), 4),
            "Mean BSI (T2)": round(float(means[3]), 4),
            "Mean NDMI (T1)": round(float(means[4]), 4),
            "Mean NDMI (T2)": round(float(means[5]), 4),
            "Mean ΔNDVI": round(float(means[6]), 4),
            "Mean ΔBSI": round(float(means[7]), 4),
            "Mean ΔNDMI": round(float(means[8]), 4),
            "Pixel Count": count,
            "Area (ha)": round(area_ha, 2),
            "Share (%)": round(share_pct, 2),
        }
        row_dict["Exploratory Interpretation"] = _describe_cluster(row_dict)
        color_idx = min(new_cid - 1, len(CLUSTER_PALETTE) - 1)
        color_map[new_cid] = CLUSTER_PALETTE[color_idx]
        row_dict["Color"] = color_map[new_cid]
        rows.append(row_dict)

    profile_df = pd.DataFrame(rows)
    return ClusteringResult(
        cluster_map=cluster_map,
        n_clusters=k,
        feature_names=FEATURE_NAMES,
        profile_df=profile_df,
        silhouette=sil,
        inertia=float(kmeans.inertia_),
        color_map=color_map,
        notes=notes,
    )


def run_optional_random_forest(
    indices: IndicesResult,
    change: ChangeDetectionResult,
    labeled_gdf: gpd.GeoDataFrame,
    label_column: str,
    raster_crs: Any,
    raster_transform: Affine,
    test_size: float = 0.3,
    random_state: int = 42,
) -> SupervisedRFResult:
    """Train and evaluate a Random Forest ONLY when genuine labeled geometries are provided."""
    if labeled_gdf is None or labeled_gdf.empty:
        raise ValueError("No labeled ground-truth geometries provided.")
    if label_column not in labeled_gdf.columns:
        raise ValueError(f"Label column '{label_column}' not found in uploaded vector file.")

    gdf = labeled_gdf[[label_column, "geometry"]].dropna(subset=[label_column, "geometry"]).copy()
    gdf = gdf[~gdf.geometry.is_empty]
    if gdf.empty:
        raise ValueError("Labeled vector file contains no valid labeled geometries.")

    gdf = gdf.to_crs(raster_crs)
    unique_names = sorted(gdf[label_column].astype(str).unique().tolist())
    if len(unique_names) < 2:
        raise ValueError("Supervised classification requires at least 2 distinct label classes.")

    name_to_id = {name: idx for idx, name in enumerate(unique_names, start=1)}
    id_to_name = {idx: name for name, idx in name_to_id.items()}

    shapes = [
        (geom, name_to_id[str(lbl)])
        for geom, lbl in zip(gdf.geometry, gdf[label_column])
    ]
    h, w = indices.valid_mask.shape
    label_raster = rasterize(
        shapes=shapes,
        out_shape=(h, w),
        transform=raster_transform,
        fill=0,
        dtype="int32",
    )

    sample_mask = indices.valid_mask & (label_raster > 0)
    stack = build_feature_stack(indices, change)
    X_labeled = stack[sample_mask]
    y_labeled = label_raster[sample_mask]

    if len(y_labeled) < 20:
        raise ValueError(
            f"Only {len(y_labeled)} labeled valid pixels intersect the raster; "
            "at least 20 labeled pixels across >=2 classes are required."
        )

    counts = pd.Series(y_labeled).value_counts()
    if (counts < 3).any() or len(counts) < 2:
        raise ValueError(
            "Each labeled class must cover at least 3 valid raster pixels for stratified evaluation."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X_labeled,
        y_labeled,
        test_size=test_size,
        stratify=y_labeled,
        random_state=random_state,
    )

    rf = RandomForestClassifier(
        n_estimators=120,
        max_depth=12,
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=sorted(id_to_name.keys()))

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=sorted(id_to_name.keys()),
        target_names=[id_to_name[k] for k in sorted(id_to_name.keys())],
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report_dict).T.reset_index().rename(columns={"index": "Class"})

    fi_df = (
        pd.DataFrame(
            {
                "Feature": FEATURE_NAMES,
                "Importance": np.round(rf.feature_importances_, 4),
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    pred_map = np.zeros((h, w), dtype=np.uint8)
    pred_map[indices.valid_mask] = rf.predict(stack[indices.valid_mask]).astype(np.uint8)

    return SupervisedRFResult(
        prediction_map=pred_map,
        class_labels=id_to_name,
        accuracy=acc,
        macro_f1=macro_f1,
        confusion_matrix=cm,
        classification_report_df=report_df,
        feature_importance_df=fi_df,
        n_train_pixels=int(len(y_train)),
        n_test_pixels=int(len(y_test)),
    )
