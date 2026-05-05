"""
run_pipeline.py
───────────────
Master orchestrator for the PHC Analytics Pipeline.

Execution order:
  1. generate_synthetic_data  – create raw CSVs (if not already present)
  2. data_ingestion           – load, clean, store to SQLite
  3. preprocessing            – merge, aggregate, normalize
  4. feature_engineering      – compute all scores
  5. geospatial_analysis      – generate geo maps
  6. clustering               – K-Means deficit segmentation
  7. visualization            – 6 matplotlib figures

Run:
    python run_pipeline.py
"""

import os
import sys
import time
import logging

# ── Logging setup ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def banner(msg: str) -> None:
    line = "─" * 60
    log.info(line)
    log.info("  %s", msg)
    log.info(line)


def step(label: str, fn, *args, **kwargs):
    banner(label)
    t0 = time.time()
    result = fn(*args, **kwargs)
    elapsed = time.time() - t0
    log.info("  ✓ Done in %.1fs", elapsed)
    return result


def main():
    total_start = time.time()

    # ── Step 0: Generate synthetic data if raw files missing ─────────────────
    raw_dir = os.path.join(ROOT, "data", "raw")
    phc_csv = os.path.join(raw_dir, "phc_facilities.csv")
    if not os.path.exists(phc_csv):
        banner("STEP 0 – Generating Synthetic Data")
        import generate_synthetic_data
        generate_synthetic_data.main()
    else:
        log.info("Raw data found – skipping synthetic data generation")

    # ── Step 1: Data Ingestion ────────────────────────────────────────────────
    from src.data_ingestion import run_ingestion
    ingestion_data = step("STEP 1 – Data Ingestion", run_ingestion)

    phc_df  = ingestion_data["phc"]
    pop_df  = ingestion_data["population"]
    dist_df = ingestion_data["districts"]

    log.info("  PHC records:       %d", len(phc_df))
    log.info("  Population records: %d", len(pop_df))
    log.info("  Districts:          %d", len(dist_df))

    # ── Step 2: Preprocessing ─────────────────────────────────────────────────
    from src.preprocessing import run_preprocessing
    merged_df = step("STEP 2 – Preprocessing & Merging", run_preprocessing,
                     phc_df, pop_df, dist_df)
    log.info("  Merged district records: %d", len(merged_df))

    # ── Step 3: Feature Engineering ──────────────────────────────────────────
    from src.feature_engineering import run_feature_engineering
    features_df = step("STEP 3 – Feature Engineering", run_feature_engineering, merged_df)

    log.info("  Score range: %.4f – %.4f",
             features_df["phc_effectiveness_score"].min(),
             features_df["phc_effectiveness_score"].max())

    # ── Step 4: Geospatial Analysis ───────────────────────────────────────────
    from src.geospatial_analysis import run_geospatial_analysis
    step("STEP 4 – Geospatial Analysis", run_geospatial_analysis, features_df)

    # ── Step 5: Clustering ────────────────────────────────────────────────────
    from src.clustering import run_clustering
    clustered_df = step("STEP 5 – K-Means Clustering", run_clustering, features_df)

    summary = clustered_df.groupby("deficit_label").agg(
        districts=("district_code", "count"),
        avg_score=("phc_effectiveness_score", "mean"),
    ).round(3)
    log.info("  Cluster summary:\n%s", summary.to_string())

    # ── Step 6: Visualization ─────────────────────────────────────────────────
    from src.visualization import run_visualization
    step("STEP 6 – Visualization", run_visualization, clustered_df)

    # ── Final summary ─────────────────────────────────────────────────────────
    total_elapsed = time.time() - total_start
    banner(f"PIPELINE COMPLETE  ·  Total time: {total_elapsed:.1f}s")

    plots_dir = os.path.join(ROOT, "outputs", "plots")
    plots = [f for f in os.listdir(plots_dir) if f.endswith(".png")]
    log.info("  Plots generated:        %d", len(plots))
    log.info("  Processed CSV files:    data/processed/")
    log.info("  SQLite database:        database/phc_analytics.db")
    log.info("")
    log.info("  Next: streamlit run dashboard/app.py")


if __name__ == "__main__":
    main()
