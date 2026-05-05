"""
src/data_ingestion.py
─────────────────────
Module 1 – Data Ingestion

Responsibilities:
  • Load raw CSV files into pandas DataFrames
  • Standardise column names to snake_case
  • Handle missing / null values robustly
  • Store cleaned data into SQLite via SQLAlchemy

Usage:
    from src.data_ingestion import run_ingestion
    run_ingestion()
"""

import os
import logging
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(ROOT, "data", "raw")
DB_PATH = os.path.join(ROOT, "database", "phc_analytics.db")


def get_engine():
    """Return a SQLAlchemy engine connected to the project SQLite DB."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return create_engine(f"sqlite:///{DB_PATH}", echo=False)


# ── Name normalisation ────────────────────────────────────────────────────────
def _snake_case(name: str) -> str:
    """Convert any column name to lowercase snake_case."""
    return (
        name.strip()
        .lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace(".", "_")
        .replace("/", "_")
    )


def normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename all DataFrame columns to snake_case."""
    df.columns = [_snake_case(c) for c in df.columns]
    return df


# ── Missing-value handlers ────────────────────────────────────────────────────
def _impute_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Fill numeric NaNs with column median."""
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            log.debug("Imputed %d NaNs in '%s' with median %.4f", n_missing, col, median_val)
    return df


def _impute_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """Fill categorical NaNs with column mode."""
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in cat_cols:
        n_missing = df[col].isna().sum()
        if n_missing > 0:
            mode_val = df[col].mode().iloc[0] if not df[col].mode().empty else "Unknown"
            df[col] = df[col].fillna(mode_val)
            log.debug("Imputed %d NaNs in '%s' with mode '%s'", n_missing, col, mode_val)
    return df


def clean_dataframe(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Normalise columns and impute missing values."""
    df = normalise_columns(df)
    initial_rows = len(df)
    df = df.drop_duplicates()
    df = _impute_numeric(df)
    df = _impute_categorical(df)
    log.info("[%s] Rows after dedup: %d → %d", table_name, initial_rows, len(df))
    return df


# ── Individual loaders ────────────────────────────────────────────────────────
def load_phc_facilities() -> pd.DataFrame:
    """Load and clean PHC facility data."""
    path = os.path.join(RAW_DIR, "phc_facilities.csv")
    log.info("Loading PHC facilities from %s", path)
    df = pd.read_csv(path, low_memory=False)
    df = clean_dataframe(df, "phc_data")
    # Clip binary flag columns to 0/1
    flag_cols = [c for c in df.columns if c.startswith("has_")]
    for col in flag_cols:
        df[col] = df[col].clip(0, 1).astype(int)
    # Ensure doctor/nurse counts are non-negative integers
    for col in ["doctors_available", "nurses_available"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0).astype(int)
    log.info("[phc_data] %d records loaded", len(df))
    return df


def load_population_data() -> pd.DataFrame:
    """Load and clean population / census data."""
    path = os.path.join(RAW_DIR, "population_data.csv")
    log.info("Loading population data from %s", path)
    df = pd.read_csv(path, low_memory=False)
    df = clean_dataframe(df, "population_data")
    # Ensure positive values
    for col in ["total_population", "rural_population", "area_sq_km", "population_density"]:
        if col in df.columns:
            df[col] = df[col].clip(lower=0)
    log.info("[population_data] %d records loaded", len(df))
    return df


def load_district_metadata() -> pd.DataFrame:
    """Load and clean district metadata."""
    path = os.path.join(RAW_DIR, "district_metadata.csv")
    log.info("Loading district metadata from %s", path)
    df = pd.read_csv(path, low_memory=False)
    df = clean_dataframe(df, "district_metadata")
    log.info("[district_metadata] %d records loaded", len(df))
    return df


# ── SQL storage ───────────────────────────────────────────────────────────────
def store_to_sql(df: pd.DataFrame, table_name: str, engine) -> None:
    """Persist a DataFrame to SQLite, replacing existing table."""
    df.to_sql(table_name, engine, if_exists="replace", index=False)
    log.info("[SQL] Table '%s' written: %d rows", table_name, len(df))


def create_indexes(engine) -> None:
    """Add useful indexes for downstream JOIN performance."""
    indexes = [
        "CREATE INDEX IF NOT EXISTS idx_phc_district ON phc_data(district_code)",
        "CREATE INDEX IF NOT EXISTS idx_phc_state    ON phc_data(state_name)",
        "CREATE INDEX IF NOT EXISTS idx_pop_district ON population_data(district_code)",
        "CREATE INDEX IF NOT EXISTS idx_pop_state    ON population_data(state_name)",
    ]
    with engine.connect() as conn:
        for sql in indexes:
            conn.execute(text(sql))
        conn.commit()
    log.info("[SQL] Indexes created")


# ── Public entry point ────────────────────────────────────────────────────────
def run_ingestion() -> dict:
    """
    Full ingestion pipeline.

    Returns
    -------
    dict
        {'phc': df_phc, 'population': df_pop, 'districts': df_dist}
    """
    engine = get_engine()

    phc_df = load_phc_facilities()
    pop_df = load_population_data()
    dist_df = load_district_metadata()

    store_to_sql(phc_df, "phc_data", engine)
    store_to_sql(pop_df, "population_data", engine)
    store_to_sql(dist_df, "district_metadata", engine)
    create_indexes(engine)

    log.info("Data ingestion complete.")
    return {"phc": phc_df, "population": pop_df, "districts": dist_df}


if __name__ == "__main__":
    result = run_ingestion()
    for name, df in result.items():
        print(f"{name}: {df.shape}")
