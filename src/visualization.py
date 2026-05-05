"""
src/visualization.py
────────────────────
Module 6 – Data Visualization (matplotlib)

Generates 6 publication-quality matplotlib figures:
  1. Doctor shortage bar chart (top 20 deficit districts)
  2. Population vs PHC coverage scatter
  3. PHC Effectiveness Score distribution (histogram + KDE)
  4. State-wise average effectiveness heatmap
  5. Equipment availability radar chart
  6. Deficit cluster distribution (pie / donut)

All figures saved to outputs/plots/.

Usage:
    from src.visualization import run_visualization
    run_visualization(clustered_df)
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

log = logging.getLogger(__name__)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLOTS_DIR = os.path.join(ROOT, "outputs", "plots")

# ── Dark theme palette ────────────────────────────────────────────────────────
BG = "#0d1117"
PANEL = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
ACCENT = "#58a6ff"
GREEN = "#3fb950"
RED = "#f85149"
AMBER = "#e3b341"
PURPLE = "#bc8cff"

DEFICIT_COLORS = {
    "High Deficit": RED,
    "Medium Deficit": AMBER,
    "Low Deficit": GREEN,
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": TEXT,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
})


def _save(fig: plt.Figure, fname: str) -> None:
    os.makedirs(PLOTS_DIR, exist_ok=True)
    path = os.path.join(PLOTS_DIR, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    log.info("[viz] Saved %s", path)


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL)
    for spine in ax.spines.values():
        spine.set_edgecolor(BORDER)
    ax.tick_params(colors=MUTED, length=3)
    ax.grid(color=BORDER, linewidth=0.5, linestyle="--", alpha=0.6)


# ── Figure 1: Doctor Shortage – Top 20 Districts ─────────────────────────────
def plot_doctor_shortage(df: pd.DataFrame) -> None:
    """Bar chart of the 20 districts with the fewest doctors per 10,000 population."""
    top20 = df.nsmallest(20, "doctor_ratio_raw")[
        ["district_name", "state_name", "doctor_ratio_raw"]
    ].sort_values("doctor_ratio_raw")

    fig, ax = plt.subplots(figsize=(13, 8))
    fig.patch.set_facecolor(BG)
    _style_ax(ax)

    bar_colors = [RED if v < 0.5 else AMBER for v in top20["doctor_ratio_raw"]]
    bars = ax.barh(
        top20["district_name"] + "\n(" + top20["state_name"] + ")",
        top20["doctor_ratio_raw"],
        color=bar_colors, edgecolor="#ffffff11", linewidth=0.5,
    )

    # Value labels
    for bar, val in zip(bars, top20["doctor_ratio_raw"]):
        ax.text(
            bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", ha="left", color=TEXT, fontsize=8,
        )

    # WHO guideline line (1 doctor per 1000 = ratio of 10 per 10k, normalised ≈ 0.1)
    ax.axvline(0.1, color=PURPLE, linewidth=1.5, linestyle="--",
               label="WHO guideline threshold")

    ax.set_title("🚨 Top 20 Districts: Doctor Shortage\n(Doctors per 10,000 Population – Normalised)",
                 color=TEXT, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Normalised Doctor Ratio", color=MUTED)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=9)
    plt.tight_layout()
    _save(fig, "viz_doctor_shortage.png")


# ── Figure 2: Population vs PHC Coverage ─────────────────────────────────────
def plot_population_vs_coverage(df: pd.DataFrame) -> None:
    """Scatter: total_population vs phc_count, coloured by deficit label."""
    fig, ax = plt.subplots(figsize=(12, 7))
    fig.patch.set_facecolor(BG)
    _style_ax(ax)

    for label, grp in df.groupby("deficit_label"):
        ax.scatter(
            grp["total_population"] / 1e6,
            grp["phc_count"],
            c=DEFICIT_COLORS.get(label, ACCENT),
            label=label,
            s=55, alpha=0.8,
            edgecolors="#ffffff22", linewidths=0.4,
        )

    ax.set_title("Population vs PHC Coverage by District\n"
                 "(Coloured by Deficit Cluster)",
                 color=TEXT, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Total Population (millions)", color=MUTED)
    ax.set_ylabel("Number of PHCs", color=MUTED)

    legend = ax.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=10,
                       title="Deficit Level", title_fontsize=10)
    legend.get_title().set_color(TEXT)
    plt.tight_layout()
    _save(fig, "viz_population_vs_coverage.png")


# ── Figure 3: Effectiveness Score Distribution ────────────────────────────────
def plot_score_distribution(df: pd.DataFrame) -> None:
    """Histogram + KDE of PHC Effectiveness Score."""
    from scipy.stats import gaussian_kde

    scores = df["phc_effectiveness_score"].dropna()

    fig, ax = plt.subplots(figsize=(11, 6))
    fig.patch.set_facecolor(BG)
    _style_ax(ax)

    n, bins, patches = ax.hist(
        scores, bins=30, color=ACCENT, alpha=0.65,
        edgecolor=BORDER, linewidth=0.5, density=True,
    )

    # KDE
    kde = gaussian_kde(scores, bw_method=0.3)
    x_range = np.linspace(scores.min() - 0.05, scores.max() + 0.05, 300)
    ax.plot(x_range, kde(x_range), color=GREEN, linewidth=2.5, label="KDE")

    # Mean / median lines
    ax.axvline(scores.mean(), color=AMBER, linewidth=1.8, linestyle="--",
               label=f"Mean: {scores.mean():.3f}")
    ax.axvline(scores.median(), color=PURPLE, linewidth=1.8, linestyle=":",
               label=f"Median: {scores.median():.3f}")

    ax.set_title("PHC Effectiveness Score Distribution – All Districts",
                 color=TEXT, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("PHC Effectiveness Score (0–1)", color=MUTED)
    ax.set_ylabel("Density", color=MUTED)
    ax.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=10)
    plt.tight_layout()
    _save(fig, "viz_score_distribution.png")


# ── Figure 4: State-wise Heatmap ──────────────────────────────────────────────
def plot_state_heatmap(df: pd.DataFrame) -> None:
    """Horizontal bar chart (ranked) of state-wise avg PHC Effectiveness Score."""
    state_avg = (
        df.groupby("state_name")["phc_effectiveness_score"]
        .mean()
        .sort_values()
        .reset_index()
    )
    state_avg.columns = ["state_name", "avg_score"]

    colors = [RED if v < 0.35 else AMBER if v < 0.55 else GREEN
              for v in state_avg["avg_score"]]

    fig, ax = plt.subplots(figsize=(13, 9))
    fig.patch.set_facecolor(BG)
    _style_ax(ax)

    bars = ax.barh(state_avg["state_name"], state_avg["avg_score"],
                   color=colors, edgecolor="#ffffff11", linewidth=0.4)

    for bar, val in zip(bars, state_avg["avg_score"]):
        ax.text(bar.get_width() + 0.004, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", ha="left", color=TEXT, fontsize=8.5)

    # Legend
    custom = [
        Line2D([0], [0], color=RED, lw=4, label="High Deficit (< 0.35)"),
        Line2D([0], [0], color=AMBER, lw=4, label="Medium Deficit (0.35–0.55)"),
        Line2D([0], [0], color=GREEN, lw=4, label="Low Deficit (> 0.55)"),
    ]
    ax.legend(handles=custom, facecolor=PANEL, labelcolor=TEXT, fontsize=9)

    ax.set_title("State-wise Average PHC Effectiveness Score",
                 color=TEXT, fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Average PHC Effectiveness Score", color=MUTED)
    plt.tight_layout()
    _save(fig, "viz_state_heatmap.png")


# ── Figure 5: Equipment Radar Chart ──────────────────────────────────────────
def plot_equipment_radar(df: pd.DataFrame) -> None:
    """Radar chart comparing equipment availability across deficit levels."""
    rate_cols = [c for c in df.columns if c.startswith("rate_") and
                 not c.startswith("rate_24x7") and c not in
                 ["rate_operation_theatre", "rate_emergency"]]
    rate_cols = rate_cols[:6]
    if not rate_cols:
        log.warning("[viz] No rate_ columns found for radar chart; skipping")
        return

    labels = [c.replace("rate_", "").replace("_", " ").title() for c in rate_cols]
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw={"polar": True})
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(PANEL)
    ax.spines["polar"].set_color(BORDER)
    ax.grid(color=BORDER, linewidth=0.5)

    deficit_order = ["High Deficit", "Medium Deficit", "Low Deficit"]
    colors_list = [RED, AMBER, GREEN]

    for label, color in zip(deficit_order, colors_list):
        grp = df[df["deficit_label"] == label]
        if grp.empty:
            continue
        values = grp[rate_cols].mean().tolist()
        values += values[:1]
        ax.plot(angles, values, color=color, linewidth=2, label=label)
        ax.fill(angles, values, color=color, alpha=0.15)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color=TEXT, fontsize=10)
    ax.set_ylim(0, 1)
    ax.yaxis.set_tick_params(labelcolor=MUTED)
    ax.set_title("Equipment Availability by Deficit Level",
                 color=TEXT, fontsize=13, fontweight="bold", pad=25)

    legend = ax.legend(facecolor=PANEL, labelcolor=TEXT, fontsize=10,
                       loc="upper right", bbox_to_anchor=(1.35, 1.1))
    plt.tight_layout()
    _save(fig, "viz_equipment_radar.png")


# ── Figure 6: Cluster Donut ───────────────────────────────────────────────────
def plot_cluster_donut(df: pd.DataFrame) -> None:
    """Donut chart showing proportion of districts in each deficit cluster."""
    counts = df["deficit_label"].value_counts()
    labels = [k for k in ["High Deficit", "Medium Deficit", "Low Deficit"] if k in counts]
    sizes = [counts[k] for k in labels]
    colors = [DEFICIT_COLORS[k] for k in labels]

    fig, ax = plt.subplots(figsize=(8, 8))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    wedges, texts, autotexts = ax.pie(
        sizes,
        labels=labels,
        colors=colors,
        autopct="%1.1f%%",
        startangle=90,
        pctdistance=0.78,
        wedgeprops={"linewidth": 2, "edgecolor": BG, "width": 0.55},
    )
    for t in texts:
        t.set_color(TEXT)
        t.set_fontsize(12)
    for at in autotexts:
        at.set_color(BG)
        at.set_fontsize(11)
        at.set_fontweight("bold")

    ax.text(0, 0, f"{sum(sizes)}\nDistricts", ha="center", va="center",
            color=TEXT, fontsize=14, fontweight="bold")

    ax.set_title("District Distribution by Healthcare Deficit Level",
                 color=TEXT, fontsize=13, fontweight="bold", pad=18)
    plt.tight_layout()
    _save(fig, "viz_cluster_donut.png")


# ── Public entry point ────────────────────────────────────────────────────────
def run_visualization(clustered_df: pd.DataFrame) -> None:
    """
    Generate all 6 visualization figures.

    Parameters
    ----------
    clustered_df : output of run_clustering() (includes deficit_label)
    """
    os.makedirs(PLOTS_DIR, exist_ok=True)
    log.info("[viz] Generating visualizations …")

    plot_doctor_shortage(clustered_df)
    plot_population_vs_coverage(clustered_df)
    plot_score_distribution(clustered_df)
    plot_state_heatmap(clustered_df)
    plot_equipment_radar(clustered_df)
    plot_cluster_donut(clustered_df)

    log.info("[viz] All 6 figures saved to %s", PLOTS_DIR)


if __name__ == "__main__":
    from src.data_ingestion import run_ingestion
    from src.preprocessing import run_preprocessing
    from src.feature_engineering import run_feature_engineering
    from src.clustering import run_clustering

    data = run_ingestion()
    merged = run_preprocessing(data["phc"], data["population"], data["districts"])
    features = run_feature_engineering(merged)
    clustered = run_clustering(features)
    run_visualization(clustered)
