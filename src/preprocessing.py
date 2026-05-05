"""
src/preprocessing.py
────────────────────
Module 2 – Data Wrangling & Merging

Responsibilities:
  • Merge PHC facility data with population dataset on district key
  • Normalise inconsistent district name spellings (fuzzy matching)
  • Aggregate PHC records to district level
  • Ensure referential integrity
  • Output merged_district.csv + store to SQL

Usage:
    from src.preprocessing import run_preprocessing
    merged_df = run_preprocessing(phc_df, pop_df, dist_df)
"""

import os
import logging
import pandas as pd
import numpy as np
from sqlalchemy import create_engine

log = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
DB_PATH = os.path.join(ROOT, "database", "phc_analytics.db")


def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


# ── District name normaliser ──────────────────────────────────────────────────
def _normalise_name(name: str) -> str:
    """Lowercase, strip extra spaces, remove punctuation for comparison."""
    import re
    name = str(name).lower().strip()
    name = re.sub(r"[^a-z0-9 ]", "", name)
    name = re.sub(r"\s+", " ", name)
    return name


def fuzzy_match_districts(
    source_names: pd.Series,
    target_names: pd.Series,
    threshold: int = 80,
) -> dict:
    """
    Build a name→name mapping using rapidfuzz.
    Falls back gracefully if rapidfuzz is not installed.

    Parameters
    ----------
    source_names : names to be mapped
    target_names : reference names
    threshold    : minimum similarity score (0-100)

    Returns
    -------
    dict  {source_name: best_target_name}
    """
    try:
        from rapidfuzz import process, fuzz
        mapping = {}
        target_norm = {_normalise_name(t): t for t in target_names}
        target_keys = list(target_norm.keys())
        for src in source_names.unique():
            src_norm = _normalise_name(src)
            if src_norm in target_norm:
                mapping[src] = target_norm[src_norm]
            else:
                result = process.extractOne(
                    src_norm, target_keys, scorer=fuzz.token_sort_ratio
                )
                if result and result[1] >= threshold:
                    mapping[src] = target_norm[result[0]]
                    if result[1] < 100:
                        log.debug("Fuzzy matched '%s' → '%s' (score %d)", src, mapping[src], result[1])
                else:
                    mapping[src] = src  # keep original
        return mapping
    except ImportError:
        log.warning("rapidfuzz not available; skipping fuzzy matching")
        return {n: n for n in source_names.unique()}


# ── PHC aggregation to district level ────────────────────────────────────────
def aggregate_phc_to_district(phc_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate individual PHC records to district-level summary statistics.

    Returns a DataFrame with one row per district containing:
      phc_count, total_doctors, total_nurses, avg_lat, avg_lon,
      has_* equipment rates (fraction of PHCs with each feature)
    """
    flag_cols = [c for c in phc_df.columns if c.startswith("has_")]

    agg_dict = {
        "phc_id": "count",
        "doctors_available": "sum",
        "nurses_available": "sum",
        "latitude": "mean",
        "longitude": "mean",
        **{col: "mean" for col in flag_cols},
    }

    agg = (
        phc_df.groupby(["district_code", "state_name", "district_name"])
        .agg(agg_dict)
        .reset_index()
    )
    agg = agg.rename(columns={
        "phc_id": "phc_count",
        "doctors_available": "total_doctors",
        "nurses_available": "total_nurses",
        "latitude": "centroid_lat",
        "longitude": "centroid_lon",
    })

    # Rate columns: rename has_* to rate_*
    rename_map = {col: col.replace("has_", "rate_") for col in flag_cols}
    agg = agg.rename(columns=rename_map)

    log.info("[preprocessing] Aggregated %d PHC records → %d districts", len(phc_df), len(agg))
    return agg


# ── Merge ─────────────────────────────────────────────────────────────────────
def merge_datasets(
    phc_agg: pd.DataFrame,
    pop_df: pd.DataFrame,
    dist_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Merge aggregated PHC data with population data.

    Strategy:
    1. Primary join on district_code (exact)
    2. For unmatched rows, attempt fuzzy join on district_name
    """
    # ---- Primary join on code ----
    merged = phc_agg.merge(
        pop_df[[
            "district_code", "total_population", "rural_population",
            "area_sq_km", "population_density",
        ]],
        on="district_code",
        how="left",
    )

    n_missing = merged["total_population"].isna().sum()
    if n_missing > 0:
        log.warning("%d districts missing population after code join; attempting name match", n_missing)

        # Fuzzy name match for stragglers
        pop_indexed = pop_df.set_index("district_name")
        mapping = fuzzy_match_districts(
            merged.loc[merged["total_population"].isna(), "district_name"],
            pop_df["district_name"],
        )
        for src_name, tgt_name in mapping.items():
            if tgt_name in pop_indexed.index:
                row = pop_indexed.loc[tgt_name]
                mask = (merged["district_name"] == src_name) & merged["total_population"].isna()
                for col in ["total_population", "rural_population", "area_sq_km", "population_density"]:
                    merged.loc[mask, col] = row[col]

    # ---- Fallback: impute remaining NaNs ----
    for col in ["total_population", "rural_population", "area_sq_km", "population_density"]:
        if merged[col].isna().any():
            merged[col] = merged[col].fillna(merged[col].median())

    # ---- Referential integrity check ----
    unmatched = merged[merged["total_population"].isna()]["district_name"].tolist()
    if unmatched:
        log.error("Still unmatched after fuzzy merge: %s", unmatched[:10])

    log.info("[preprocessing] Final merged dataset: %d districts", len(merged))
    return merged


# ── Public entry point ────────────────────────────────────────────────────────
def run_preprocessing(
    phc_df: pd.DataFrame,
    pop_df: pd.DataFrame,
    dist_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Full preprocessing pipeline.

    Returns
    -------
    pd.DataFrame
        District-level merged dataset
    """
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    engine = get_engine()

    phc_agg = aggregate_phc_to_district(phc_df)
    merged = merge_datasets(phc_agg, pop_df, dist_df)

    # Save
    out_path = os.path.join(PROCESSED_DIR, "merged_district.csv")
    merged.to_csv(out_path, index=False)
    log.info("[preprocessing] Saved merged_district.csv (%d rows)", len(merged))

    merged.to_sql("merged_district", engine, if_exists="replace", index=False)
    log.info("[preprocessing] Table 'merged_district' written to SQL")

    return merged


if __name__ == "__main__":
    from src.data_ingestion import run_ingestion
    data = run_ingestion()
    result = run_preprocessing(data["phc"], data["population"], data["districts"])
    print(result.shape)
    print(result.head(3))
