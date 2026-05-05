"""
src/clustering.py
─────────────────
Module 5 – Machine Learning (K-Means Clustering)

Clusters districts into deficit categories using K-Means:
  • High Deficit   – cluster with lowest composite scores
  • Medium Deficit
  • Low Deficit    – cluster with highest composite scores

Outputs:
  • Elbow method plot
  • Cluster scatter (PCA 2-D projection)
  • data/processed/clustered.csv
  • clustered_districts table in SQL

Usage:
    from src.clustering import run_clustering
    clustered_df = run_clustering(features_df)
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sqlalchemy import create_engine

log = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
PLOTS_DIR = os.path.join(ROOT, "outputs", "plots")
DB_PATH = os.path.join(ROOT, "database", "phc_analytics.db")

K = 3  # Fixed clusters: High / Medium / Low Deficit
RANDOM_STATE = 42

FEATURE_COLS = [
    "doctor_ratio",
    "equipment_score",
    "service_index",
    "population_density",
    "accessibility_score",
]

CLUSTER_LABEL_MAP = {
    0: "High Deficit",
    1: "Medium Deficit",
    2: "Low Deficit",
}


def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


# ── Elbow plot ────────────────────────────────────────────────────────────────
def plot_elbow(X_scaled: np.ndarray) -> None:
    """Plot within-cluster sum of squares (WCSS) vs k to validate choice of k=3."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    k_range = range(2, 9)
    inertias = []
    sil_scores = []

    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
        km.fit(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, km.labels_))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")

    # WCSS
    ax1.plot(list(k_range), inertias, "o-", color="#58a6ff", linewidth=2, markersize=8)
    ax1.axvline(K, color="#f85149", linestyle="--", linewidth=1.5, label=f"Chosen k={K}")
    ax1.set_title("Elbow Method – WCSS", color="white", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Number of Clusters (k)", color="#aaaaaa")
    ax1.set_ylabel("Inertia (WCSS)", color="#aaaaaa")
    ax1.tick_params(colors="#aaaaaa")
    ax1.legend(facecolor="#21262d", labelcolor="white")
    for spine in ax1.spines.values():
        spine.set_edgecolor("#30363d")

    # Silhouette
    ax2.plot(list(k_range), sil_scores, "o-", color="#3fb950", linewidth=2, markersize=8)
    ax2.axvline(K, color="#f85149", linestyle="--", linewidth=1.5, label=f"Chosen k={K}")
    ax2.set_title("Silhouette Score vs k", color="white", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Number of Clusters (k)", color="#aaaaaa")
    ax2.set_ylabel("Silhouette Score", color="#aaaaaa")
    ax2.tick_params(colors="#aaaaaa")
    ax2.legend(facecolor="#21262d", labelcolor="white")
    for spine in ax2.spines.values():
        spine.set_edgecolor("#30363d")

    plt.suptitle("K-Means Cluster Validation", color="white", fontsize=15,
                 fontweight="bold", y=1.02)
    plt.tight_layout()

    path = os.path.join(PLOTS_DIR, "cluster_elbow.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    log.info("[clustering] Elbow plot saved to %s", path)


# ── Cluster scatter (PCA 2-D) ─────────────────────────────────────────────────
def plot_cluster_scatter(df: pd.DataFrame, X_scaled: np.ndarray) -> None:
    """PCA 2-D projection coloured by deficit label."""
    os.makedirs(PLOTS_DIR, exist_ok=True)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(X_scaled)
    df = df.copy()
    df["pca_x"] = coords[:, 0]
    df["pca_y"] = coords[:, 1]

    colors = {
        "High Deficit": "#f85149",
        "Medium Deficit": "#e3b341",
        "Low Deficit":  "#3fb950",
    }

    fig, ax = plt.subplots(figsize=(11, 8))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    for label, grp in df.groupby("deficit_label"):
        ax.scatter(
            grp["pca_x"], grp["pca_y"],
            c=colors.get(label, "#aaaaaa"),
            label=label,
            s=55, alpha=0.82,
            edgecolors="#ffffff22", linewidths=0.3,
        )

    # Variance explained
    var = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}% variance)", color="#aaaaaa", fontsize=11)
    ax.set_ylabel(f"PC2 ({var[1]*100:.1f}% variance)", color="#aaaaaa", fontsize=11)
    ax.set_title("K-Means District Clusters – PCA 2-D Projection\n"
                 "Healthcare Deficit Segmentation",
                 color="white", fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")

    legend = ax.legend(facecolor="#21262d", labelcolor="white",
                       title="Deficit Level", title_fontsize=10,
                       fontsize=10, framealpha=0.8)
    legend.get_title().set_color("white")

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "cluster_scatter.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    log.info("[clustering] Cluster scatter saved to %s", path)


# ── Label assignment ──────────────────────────────────────────────────────────
def _assign_deficit_labels(df: pd.DataFrame, cluster_ids: np.ndarray) -> pd.DataFrame:
    """
    Map numeric cluster IDs to semantic labels.
    The cluster with the highest mean phc_effectiveness_score → Low Deficit.
    The cluster with the lowest mean                          → High Deficit.
    """
    df = df.copy()
    df["cluster_id"] = cluster_ids

    cluster_means = df.groupby("cluster_id")["phc_effectiveness_score"].mean().sort_values()
    # cluster_means index: [worst_cluster, medium_cluster, best_cluster]
    label_map = {}
    labels_ordered = ["High Deficit", "Medium Deficit", "Low Deficit"]
    for rank, cid in enumerate(cluster_means.index):
        label_map[cid] = labels_ordered[rank]

    df["deficit_label"] = df["cluster_id"].map(label_map)
    return df


# ── Public entry point ────────────────────────────────────────────────────────
def run_clustering(features_df: pd.DataFrame) -> pd.DataFrame:
    """
    K-Means clustering on district-level engineered features.

    Parameters
    ----------
    features_df : output of run_feature_engineering()

    Returns
    -------
    pd.DataFrame
        features_df + cluster_id + deficit_label columns
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    engine = get_engine()

    df = features_df.copy()

    # ── Prepare feature matrix ────────────────────────────────────────────────
    available_cols = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available_cols].copy()

    # Impute any residual NaNs
    X = X.fillna(X.median())

    # Normalise population_density if present (wide scale)
    if "population_density" in X.columns:
        X["population_density"] = (
            (X["population_density"] - X["population_density"].min())
            / (X["population_density"].max() - X["population_density"].min() + 1e-9)
        )

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    log.info("[clustering] Feature matrix shape: %s", X_scaled.shape)

    # ── Elbow validation ──────────────────────────────────────────────────────
    plot_elbow(X_scaled)

    # ── Fit K-Means ───────────────────────────────────────────────────────────
    km = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=20, max_iter=500)
    cluster_ids = km.fit_predict(X_scaled)

    sil = silhouette_score(X_scaled, cluster_ids)
    log.info("[clustering] K-Means fit complete. Silhouette score: %.4f", sil)

    # ── Assign deficit labels ─────────────────────────────────────────────────
    df = _assign_deficit_labels(df, cluster_ids)

    # ── Cluster scatter ───────────────────────────────────────────────────────
    plot_cluster_scatter(df, X_scaled)

    # ── Summary ───────────────────────────────────────────────────────────────
    summary = df.groupby("deficit_label").agg(
        districts=("district_code", "count"),
        avg_score=("phc_effectiveness_score", "mean"),
    ).round(4)
    log.info("[clustering] Cluster summary:\n%s", summary.to_string())

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(PROCESSED_DIR, "clustered.csv")
    df.to_csv(out_path, index=False)
    log.info("[clustering] Saved clustered.csv (%d rows)", len(df))

    cluster_out = df[
        ["district_code", "district_name", "state_name",
         "cluster_id", "deficit_label", "phc_effectiveness_score"]
    ]
    cluster_out.to_sql("clustered_districts", engine, if_exists="replace", index=False)
    log.info("[clustering] Table 'clustered_districts' written to SQL")

    return df


if __name__ == "__main__":
    from src.data_ingestion import run_ingestion
    from src.preprocessing import run_preprocessing
    from src.feature_engineering import run_feature_engineering

    data = run_ingestion()
    merged = run_preprocessing(data["phc"], data["population"], data["districts"])
    features = run_feature_engineering(merged)
    clustered = run_clustering(features)
    print(clustered[["district_name", "deficit_label", "phc_effectiveness_score"]].head(10))
