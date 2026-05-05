"""
src/feature_engineering.py
──────────────────────────
Module 3 – Feature Engineering

Computes per-district metrics:
  a) doctor_ratio          – doctors per 10,000 population (normalised 0-1)
  b) equipment_score       – weighted presence of 6 equipment types (0-1)
  c) service_index         – weighted presence of 4 service types (0-1)
  d) accessibility_score   – proxy via PHC-per-area density (0-1)
  e) phc_effectiveness_score – composite: 0.4·dr + 0.3·eq + 0.3·si

Usage:
    from src.feature_engineering import run_feature_engineering
    features_df = run_feature_engineering(merged_df)
"""

import os
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sqlalchemy import create_engine

log = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
DB_PATH = os.path.join(ROOT, "database", "phc_analytics.db")


def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


# ── Equipment score ───────────────────────────────────────────────────────────
EQUIPMENT_WEIGHTS = {
    "rate_lab": 0.25,
    "rate_xray": 0.20,
    "rate_bp_machine": 0.15,
    "rate_weighing_scale": 0.10,
    "rate_refrigerator": 0.15,
    "rate_medicines": 0.15,
}


def compute_equipment_score(df: pd.DataFrame) -> pd.Series:
    """
    Weighted average of equipment availability rates.
    Missing columns default to 0.
    Score is already in [0,1] since rates are fractions.
    """
    score = pd.Series(0.0, index=df.index)
    total_weight = 0.0
    for col, weight in EQUIPMENT_WEIGHTS.items():
        if col in df.columns:
            score += df[col] * weight
            total_weight += weight
    if total_weight > 0:
        score = score / total_weight
    return score.clip(0, 1)


# ── Service index ─────────────────────────────────────────────────────────────
SERVICE_WEIGHTS = {
    "rate_operation_theatre": 0.30,
    "rate_delivery_room": 0.30,
    "rate_24x7_service": 0.25,
    "rate_emergency": 0.15,
}


def compute_service_index(df: pd.DataFrame) -> pd.Series:
    """Weighted average of service availability rates."""
    score = pd.Series(0.0, index=df.index)
    total_weight = 0.0
    for col, weight in SERVICE_WEIGHTS.items():
        if col in df.columns:
            score += df[col] * weight
            total_weight += weight
    if total_weight > 0:
        score = score / total_weight
    return score.clip(0, 1)


# ── Doctor ratio (raw + normalised) ──────────────────────────────────────────
def compute_doctor_ratio(df: pd.DataFrame) -> pd.Series:
    """
    Doctors per 10,000 population.
    Returns raw value (not yet normalised).
    """
    pop = df["total_population"].replace(0, np.nan).fillna(1)
    return (df["total_doctors"] / pop * 10_000).clip(lower=0)


# ── Accessibility score ───────────────────────────────────────────────────────
def compute_accessibility_score(df: pd.DataFrame) -> pd.Series:
    """
    Proxy: PHCs per 100 sq km.
    Higher density → better accessibility.
    Returned as raw value; normalised downstream.
    """
    area = df["area_sq_km"].replace(0, np.nan).fillna(1)
    return (df["phc_count"] / area * 100).clip(lower=0)


# ── MinMax normalise ──────────────────────────────────────────────────────────
def minmax_normalise(series: pd.Series) -> pd.Series:
    """Normalise a Series to [0, 1]."""
    mn, mx = series.min(), series.max()
    if mx - mn < 1e-9:
        return pd.Series(0.5, index=series.index)
    return (series - mn) / (mx - mn)


# ── Public entry point ────────────────────────────────────────────────────────
def run_feature_engineering(merged_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all engineered features and the composite PHC Effectiveness Score.

    Parameters
    ----------
    merged_df : district-level merged DataFrame from preprocessing

    Returns
    -------
    pd.DataFrame
        One row per district with all engineered features
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    engine = get_engine()

    df = merged_df.copy()

    log.info("[feature_eng] Computing doctor ratio …")
    df["doctor_ratio_raw"] = compute_doctor_ratio(df)
    df["doctor_ratio"] = minmax_normalise(df["doctor_ratio_raw"])

    log.info("[feature_eng] Computing equipment score …")
    df["equipment_score"] = compute_equipment_score(df)

    log.info("[feature_eng] Computing service index …")
    df["service_index"] = compute_service_index(df)

    log.info("[feature_eng] Computing accessibility score …")
    df["accessibility_raw"] = compute_accessibility_score(df)
    df["accessibility_score"] = minmax_normalise(df["accessibility_raw"])

    log.info("[feature_eng] Computing composite PHC Effectiveness Score …")
    df["phc_effectiveness_score"] = (
        0.4 * df["doctor_ratio"]
        + 0.3 * df["equipment_score"]
        + 0.3 * df["service_index"]
    ).clip(0, 1)

    # ── Select output columns ─────────────────────────────────────────────────
    id_cols = ["district_code", "state_name", "district_name"]
    feat_cols = [
        "phc_count", "total_doctors", "total_nurses",
        "total_population", "rural_population", "area_sq_km", "population_density",
        "centroid_lat", "centroid_lon",
        "doctor_ratio_raw", "doctor_ratio",
        "equipment_score", "service_index",
        "accessibility_raw", "accessibility_score",
        "phc_effectiveness_score",
    ]
    # Keep rate_ columns too for downstream use
    rate_cols = [c for c in df.columns if c.startswith("rate_")]
    out_cols = id_cols + feat_cols + rate_cols
    out_cols = [c for c in out_cols if c in df.columns]

    features_df = df[out_cols].copy()

    # ── Validate ──────────────────────────────────────────────────────────────
    for check_col in ["doctor_ratio", "equipment_score", "service_index", "phc_effectiveness_score"]:
        assert features_df[check_col].between(0, 1).all(), \
            f"{check_col} has values outside [0,1]"

    log.info("[feature_eng] Score range: %.4f – %.4f",
             features_df["phc_effectiveness_score"].min(),
             features_df["phc_effectiveness_score"].max())

    # ── Save ──────────────────────────────────────────────────────────────────
    out_path = os.path.join(PROCESSED_DIR, "features.csv")
    features_df.to_csv(out_path, index=False)
    log.info("[feature_eng] Saved features.csv (%d rows)", len(features_df))

    features_df.to_sql("engineered_features", engine, if_exists="replace", index=False)
    log.info("[feature_eng] Table 'engineered_features' written to SQL")

    return features_df


if __name__ == "__main__":
    from src.data_ingestion import run_ingestion
    from src.preprocessing import run_preprocessing

    data = run_ingestion()
    merged = run_preprocessing(data["phc"], data["population"], data["districts"])
    features = run_feature_engineering(merged)
    print(features[["district_name", "doctor_ratio", "equipment_score",
                     "service_index", "phc_effectiveness_score"]].head(10))
