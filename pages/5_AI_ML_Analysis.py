"""Page 5: Explainable AI/ML Analysis (K-Means Exploratory Clustering + Optional RF)."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from streamlit_folium import st_folium

from modules.data_loader import load_aoi_boundary
from modules.gis_visualization import build_folium_raster_map, plotly_category_bar
from modules.machine_learning import (
    FEATURE_NAMES,
    run_kmeans_clustering,
    run_optional_random_forest,
)
from modules.ui_helpers import (
    init_page,
    render_hero,
    render_sidebar_status,
    require_processed_data,
)

init_page("AI/ML Analysis", icon="🤖")
render_sidebar_status()
render_hero(
    "🤖 AI & Machine Learning Analysis",
    "Unsupervised K-Means exploratory condition grouping (and optional Random Forest when genuine labeled training vectors are supplied).",
)

if not require_processed_data():
    st.stop()

aligned = st.session_state["aligned_data"]
indices = st.session_state["indices_result"]
change = st.session_state["change_result"]
ml_res = st.session_state["ml_result"]

tab_kmeans, tab_rf = st.tabs(
    ["🧩 Unsupervised K-Means Clustering (Default)", "🌳 Optional Supervised Random Forest (Requires Labeled Data)"]
)

with tab_kmeans:
    with st.expander("📘 Why K-Means & How Features Are Used", expanded=False):
        st.markdown(
            f"""
            - **Algorithm:** K-Means clustering after `StandardScaler` normalization (`z = (x - μ) / σ`).
            - **Why Unsupervised?** Without verified ground-truth field labels, claiming supervised classification accuracy is scientifically invalid. K-Means groups pixels by spectral similarity into **exploratory condition groups**.
            - **Input Features (9):** `{", ".join(FEATURE_NAMES)}`.
            - **Ordering:** Clusters are sorted deterministically by mean `(NDVI_T2 - BSI_T2 + ΔNDVI)` from highest stress/bare-soil signature to healthiest vegetation.
            - **Limitations:** Assumes spherical clusters in standardized space and cannot distinguish temporary fallow/harvest from permanent degradation without field validation.
            """
        )

    c_ctrl1, c_ctrl2 = st.columns([1, 2])
    with c_ctrl1:
        k_val = st.slider(
            "Number of Exploratory Clusters (k)",
            min_value=2,
            max_value=8,
            value=int(st.session_state.get("n_clusters", 5)),
        )
        if st.button("🔄 Re-run K-Means Clustering", type="primary"):
            with st.spinner("Fitting K-Means on standardized spectral features..."):
                st.session_state["n_clusters"] = k_val
                ml_res = run_kmeans_clustering(indices, change, n_clusters=k_val)
                st.session_state["ml_result"] = ml_res
            st.success(f"K-Means clustering updated with k={ml_res.n_clusters}.")

    with c_ctrl2:
        m1, m2, m3 = st.columns(3)
        m1.metric("Clusters (k)", str(ml_res.n_clusters))
        m2.metric(
            "Silhouette Score (Sampled)",
            f"{ml_res.silhouette:.3f}" if ml_res.silhouette is not None else "N/A",
        )
        m3.metric("K-Means Inertia", f"{ml_res.inertia:,.0f}")

    legend_entries = [
        (
            f"C{int(r['Cluster'])}: {r['Exploratory Interpretation'].replace('Exploratory Group: ', '')}",
            r["Color"],
        )
        for _, r in ml_res.profile_df.iterrows()
    ]
    fmap = build_folium_raster_map(
        layers=[
            {
                "name": f"K-Means Exploratory Clusters (k={ml_res.n_clusters})",
                "array": ml_res.cluster_map,
                "kind": "categorical",
                "color_map": ml_res.color_map,
                "show": True,
            }
        ],
        src_crs=aligned.crs,
        src_transform=aligned.transform,
        aoi_gdf=aligned.aoi_gdf_aligned,
        legend_title="Exploratory Condition Groups",
        legend_entries=legend_entries,
    )
    st_folium(fmap, width=None, height=460, key="ml_kmeans_map")

    st.markdown("#### Cluster Centroid Profiles (Exploratory Condition Groups)")
    display_cols = [
        "Cluster",
        "Exploratory Interpretation",
        "Mean NDVI (T1)",
        "Mean NDVI (T2)",
        "Mean ΔNDVI",
        "Mean BSI (T2)",
        "Mean ΔBSI",
        "Mean NDMI (T2)",
        "Area (ha)",
        "Share (%)",
    ]
    st.dataframe(ml_res.profile_df[display_cols], use_container_width=True, hide_index=True)

    fig_bar = plotly_category_bar(
        ml_res.profile_df,
        "Exploratory Interpretation",
        "Area (ha)",
        "Color",
        "Area per K-Means Exploratory Group (ha)",
    )
    st.plotly_chart(fig_bar, use_container_width=True)

with tab_rf:
    st.info(
        "Supervised Random Forest is **disabled by default** because TerraGuard AI never fabricates "
        "training labels or accuracy scores. Upload a genuine labeled polygon/point GeoJSON or zipped "
        "Shapefile covering at least 2 distinct land-condition classes within your imagery extent to run it."
    )
    lbl_file = st.file_uploader(
        "Upload Genuine Labeled Training Geometries (.geojson / .json / .zip)",
        type=["geojson", "json", "zip"],
        key="rf_label_file",
    )
    if lbl_file is not None:
        lbl_gdf, lbl_val = load_aoi_boundary(lbl_file, filename=lbl_file.name)
        if not lbl_val.is_valid:
            for e in lbl_val.errors:
                st.error(e)
        else:
            non_geom_cols = [c for c in lbl_gdf.columns if c != "geometry"]
            if not non_geom_cols:
                st.error("Uploaded vector file has no attribute columns to use as class labels.")
            else:
                target_col = st.selectbox("Select Class Label Column", non_geom_cols)
                if st.button("🌳 Train & Evaluate Random Forest", type="primary"):
                    try:
                        with st.spinner("Extracting training pixels and fitting Random Forest..."):
                            rf_res = run_optional_random_forest(
                                indices,
                                change,
                                lbl_gdf,
                                target_col,
                                aligned.crs,
                                aligned.transform,
                            )
                            st.session_state["rf_result"] = rf_res
                        st.success("Random Forest trained and evaluated on holdout test split!")
                    except Exception as exc:
                        st.error(f"Random Forest training error: {exc}")

    rf_res = st.session_state.get("rf_result")
    if rf_res is not None:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Holdout Accuracy", f"{rf_res.accuracy * 100:.2f}%")
        r2.metric("Macro F1-Score", f"{rf_res.macro_f1:.3f}")
        r3.metric("Train Pixels", f"{rf_res.n_train_pixels:,}")
        r4.metric("Test Pixels", f"{rf_res.n_test_pixels:,}")

        c_rep, c_fi = st.columns(2)
        with c_rep:
            st.markdown("##### Classification Report (Holdout Split)")
            st.dataframe(rf_res.classification_report_df, use_container_width=True, hide_index=True)
        with c_fi:
            st.markdown("##### Feature Importance")
            fig_fi = px.bar(
                rf_res.feature_importance_df,
                x="Importance",
                y="Feature",
                orientation="h",
                color_discrete_sequence=["#2D5A27"],
            )
            fig_fi.update_layout(template="plotly_white", height=320, yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_fi, use_container_width=True)
