"""
src/geospatial_analysis.py
──────────────────────────
Module 4 – Geospatial Analysis

Uses geopandas to:
  • Create a GeoDataFrame from district centroids
  • Generate choropleth maps for PHC density, doctor ratio, effectiveness score
  • Identify underserved regions (low PHC density + high population)
  • Produce spatial gap analysis plot

Outputs are saved to outputs/plots/.

Usage:
    from src.geospatial_analysis import run_geospatial_analysis
    run_geospatial_analysis(features_df)
"""

import os
import logging
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import FancyBboxPatch
import matplotlib.cm as cm

warnings.filterwarnings("ignore")
log = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(ROOT, "outputs", "plots")


def _ensure_plots_dir():
    os.makedirs(PLOTS_DIR, exist_ok=True)


# ── Try geopandas; degrade gracefully ────────────────────────────────────────
def _try_geopandas():
    try:
        import geopandas as gpd
        from shapely.geometry import Point
        return gpd, Point
    except ImportError:
        return None, None


# ── Helper: styled scatter map ────────────────────────────────────────────────
def _scatter_map(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    fname: str,
    cmap: str = "RdYlGn",
    label: str = "",
) -> None:
    """Render a lat/lon scatter plot coloured by value_col."""
    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    valid = df.dropna(subset=["centroid_lat", "centroid_lon", value_col])
    sc = ax.scatter(
        valid["centroid_lon"],
        valid["centroid_lat"],
        c=valid[value_col],
        cmap=cmap,
        s=60,
        alpha=0.85,
        edgecolors="#ffffff22",
        linewidths=0.3,
    )

    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(label or value_col, color="white", fontsize=11)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    ax.set_title(title, color="white", fontsize=15, fontweight="bold", pad=15)
    ax.set_xlabel("Longitude", color="#aaaaaa", fontsize=10)
    ax.set_ylabel("Latitude", color="#aaaaaa", fontsize=10)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")

    # India bounding box
    ax.set_xlim(67, 98)
    ax.set_ylim(7, 38)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, fname)
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    log.info("[geo] Saved %s", path)


# ── Map 1: PHC Effectiveness Score ───────────────────────────────────────────
def map_effectiveness_score(df: pd.DataFrame) -> None:
    _scatter_map(
        df,
        value_col="phc_effectiveness_score",
        title="PHC Effectiveness Score – India District Map",
        fname="geo_effectiveness_score.png",
        cmap="RdYlGn",
        label="Effectiveness Score (0–1)",
    )


# ── Map 2: Doctor Ratio ───────────────────────────────────────────────────────
def map_doctor_ratio(df: pd.DataFrame) -> None:
    _scatter_map(
        df,
        value_col="doctor_ratio",
        title="Doctor-to-Population Ratio (normalised) – India Districts",
        fname="geo_doctor_ratio.png",
        cmap="YlOrRd",
        label="Normalised Doctor Ratio",
    )


# ── Map 3: PHC Density (PHCs per 100 sq km) ──────────────────────────────────
def map_phc_density(df: pd.DataFrame) -> None:
    df = df.copy()
    df["phc_density"] = (df["phc_count"] / df["area_sq_km"].replace(0, np.nan) * 100).fillna(0)
    _scatter_map(
        df,
        value_col="phc_density",
        title="PHC Density (per 100 sq km) – India Districts",
        fname="geo_phc_density.png",
        cmap="Blues",
        label="PHCs per 100 sq km",
    )


# ── Map 4: Healthcare Gap Map ─────────────────────────────────────────────────
def map_healthcare_gaps(df: pd.DataFrame) -> None:
    """
    Highlight underserved regions: HIGH population density + LOW PHC effectiveness.
    """
    fig, ax = plt.subplots(figsize=(14, 10))
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    valid = df.dropna(subset=["centroid_lat", "centroid_lon",
                               "population_density", "phc_effectiveness_score"])

    # Gap score: high pop density + low effectiveness
    pop_norm = (valid["population_density"] - valid["population_density"].min()) / \
               (valid["population_density"].max() - valid["population_density"].min() + 1e-9)
    gap_score = pop_norm * (1 - valid["phc_effectiveness_score"])

    sc = ax.scatter(
        valid["centroid_lon"],
        valid["centroid_lat"],
        c=gap_score,
        cmap="hot",
        s=80,
        alpha=0.88,
        edgecolors="#ffffff11",
        linewidths=0.3,
    )

    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Healthcare Gap Score (high = more underserved)", color="white", fontsize=10)
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    # Annotate top-10 gap districts
    top_idx = gap_score.nlargest(10).index
    for idx in top_idx:
        row = valid.loc[idx]
        ax.annotate(
            row["district_name"],
            xy=(row["centroid_lon"], row["centroid_lat"]),
            fontsize=6, color="white", alpha=0.7,
            xytext=(3, 3), textcoords="offset points",
        )

    ax.set_title("Healthcare Gap Hotspots – India Districts\n"
                 "(High Population Density + Low PHC Effectiveness)",
                 color="white", fontsize=13, fontweight="bold", pad=15)
    ax.set_xlabel("Longitude", color="#aaaaaa", fontsize=10)
    ax.set_ylabel("Latitude", color="#aaaaaa", fontsize=10)
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#333333")
    ax.set_xlim(67, 98)
    ax.set_ylim(7, 38)

    plt.tight_layout()
    path = os.path.join(PLOTS_DIR, "geo_healthcare_gaps.png")
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    log.info("[geo] Saved %s", path)


# ── GeoDataFrame export (optional) ───────────────────────────────────────────
def export_geodataframe(df: pd.DataFrame) -> None:
    """Create a GeoDataFrame and export to GeoJSON if geopandas is available."""
    gpd, Point = _try_geopandas()
    if gpd is None:
        log.warning("[geo] geopandas not available; skipping GeoDataFrame export")
        return

    valid = df.dropna(subset=["centroid_lat", "centroid_lon"])
    geometry = [Point(lon, lat) for lon, lat in
                zip(valid["centroid_lon"], valid["centroid_lat"])]
    gdf = gpd.GeoDataFrame(valid, geometry=geometry, crs="EPSG:4326")

    out_path = os.path.join(PLOTS_DIR, "phc_districts.geojson")
    gdf.to_file(out_path, driver="GeoJSON")
    log.info("[geo] GeoJSON exported to %s", out_path)


# ── Public entry point ────────────────────────────────────────────────────────
def run_geospatial_analysis(features_df: pd.DataFrame) -> None:
    """
    Run all geospatial analyses and save maps.

    Parameters
    ----------
    features_df : output of run_feature_engineering()
    """
    _ensure_plots_dir()
    log.info("[geo] Generating geospatial maps …")

    map_effectiveness_score(features_df)
    map_doctor_ratio(features_df)
    map_phc_density(features_df)
    map_healthcare_gaps(features_df)
    export_geodataframe(features_df)

    log.info("[geo] All geospatial maps saved to %s", PLOTS_DIR)


if __name__ == "__main__":
    from src.data_ingestion import run_ingestion
    from src.preprocessing import run_preprocessing
    from src.feature_engineering import run_feature_engineering

    data = run_ingestion()
    merged = run_preprocessing(data["phc"], data["population"], data["districts"])
    features = run_feature_engineering(merged)
    run_geospatial_analysis(features)
