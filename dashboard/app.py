"""
dashboard/app.py
────────────────
Streamlit Interactive Dashboard – PHC Effectiveness & Accessibility Analytics
Redesigned: Light, airy UI inspired by modern health dashboards.
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import base64

# ── Logo loader ───────────────────────────────────────────────────────────────
def _load_logo_b64() -> str:
    logo_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
    with open(logo_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

LOGO_B64 = _load_logo_b64()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="PHC Analytics India",
    page_icon="+",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading data …")
def load_data() -> pd.DataFrame:
    clustered_path = os.path.join(ROOT, "data", "processed", "clustered.csv")
    features_path  = os.path.join(ROOT, "data", "processed", "features.csv")
    if os.path.exists(clustered_path):
        df = pd.read_csv(clustered_path)
    elif os.path.exists(features_path):
        df = pd.read_csv(features_path)
        df["deficit_label"] = "Unknown"
        df["cluster_id"] = -1
    else:
        st.error("Run `python run_pipeline.py` first to generate processed data.")
        st.stop()
    return df

df_full = load_data()

# ── Global CSS ────────────────────────────────────────────────────────────────
BASE_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=Playfair+Display:wght@600;700;800&display=swap');

  html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

  /* ── Main content push-down ── */
  section[data-testid="stMain"] > div { padding: 1.5rem 2rem; }
  section[data-testid="stMain"] > div:first-child { padding-top: 3.5rem !important; }

  /* ── Page header ── */
  .page-header {
    display: flex; align-items: center;
    gap: 14px; margin-bottom: 0.3rem; margin-top: 1rem;
  }
  .page-header h1 {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 2rem !important; font-weight: 700 !important;
    margin: 0 !important; padding: 0 !important;
    line-height: 1.2 !important; letter-spacing: -0.01em;
  }
  .page-subheader {
    font-size: 0.9rem; font-weight: 500; margin-bottom: 1.5rem;
  }

  /* ── Chart subheadings ── */
  .chart-title {
    font-family: 'Inter', sans-serif !important;
    font-size: 0.92rem; font-weight: 600;
    letter-spacing: 0.01em; margin-bottom: 0.8rem;
    text-transform: none;
  }

  /* ── KPI Cards ── */
  .kpi-card {
    border-radius: 18px; padding: 1.4rem 1.6rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.07);
    transition: transform 0.25s ease, box-shadow 0.25s ease;
    height: 100%;
  }
  .kpi-card:hover { transform: translateY(-4px); box-shadow: 0 12px 32px rgba(0,0,0,0.13); }
  .kpi-label {
    font-size: 0.70rem; font-weight: 700;
    letter-spacing: 0.09em; text-transform: uppercase; margin-bottom: 0.5rem;
  }
  .kpi-row { display: flex; align-items: baseline; gap: 10px; flex-wrap: nowrap; }
  .kpi-value { font-size: 2.4rem; font-weight: 800; line-height: 1.1; white-space: nowrap; }
  .kpi-sub   { font-size: 0.78rem; margin-top: 0.45rem; font-weight: 500; }

  /* ── Badges ── */
  .badge-up    { display:inline-flex;align-items:center;gap:3px;font-size:0.70rem;font-weight:700;color:#059669;background:#d1fae5;padding:3px 8px;border-radius:20px;white-space:nowrap; }
  .badge-down  { display:inline-flex;align-items:center;gap:3px;font-size:0.70rem;font-weight:700;color:#dc2626;background:#fee2e2;padding:3px 8px;border-radius:20px;white-space:nowrap; }
  .badge-neutral{ display:inline-flex;align-items:center;gap:3px;font-size:0.70rem;font-weight:700;color:#7c3aed;background:#ede9fe;padding:3px 8px;border-radius:20px;white-space:nowrap; }

  /* ── Scrollbar ── */
  ::-webkit-scrollbar { width:6px; height:6px; }
  ::-webkit-scrollbar-track { background:transparent; }
  ::-webkit-scrollbar-thumb { background:rgba(99,102,241,0.3); border-radius:99px; }
  hr { border-color: rgba(148,163,184,0.25) !important; }

  /* ── Dropdown / Popover overlays — always dark text on white ── */
  /* These portals render outside the sidebar so must be fixed globally */
  [data-baseweb="popover"],
  [data-baseweb="popover"] *,
  [data-baseweb="menu"],
  [data-baseweb="menu"] *,
  [role="listbox"],
  [role="listbox"] *,
  [role="option"],
  [data-baseweb="select"] [role="option"],
  ul[data-testid="stSelectboxVirtualDropdown"],
  ul[data-testid="stSelectboxVirtualDropdown"] * {
    color: #1e293b !important;
    background-color: #ffffff;
  }
  /* Hover state for dropdown items */
  [role="option"]:hover,
  [data-baseweb="menu"] li:hover {
    background-color: #f1f5f9 !important;
    color: #0f172a !important;
  }
  /* Selected item highlight */
  [aria-selected="true"] {
    background-color: #ede9fe !important;
    color: #4f46e5 !important;
  }
  /* Selectbox input field text (the chosen value) */
  [data-testid="stSidebar"] [data-baseweb="select"] [data-testid="stMarkdownContainer"] p,
  [data-testid="stSidebar"] [data-baseweb="select"] span,
  [data-testid="stSidebar"] [data-baseweb="select"] div[class*="placeholder"],
  [data-testid="stSidebar"] input { color: #1e293b !important; }
  /* Multiselect tags */
  [data-testid="stSidebar"] [data-baseweb="tag"] { color: #1e293b !important; }
</style>
"""
st.markdown(BASE_CSS, unsafe_allow_html=True)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"""
    <div style='display:flex;align-items:center;gap:10px;margin-bottom:1rem;'>
      <img src='data:image/png;base64,{LOGO_B64}'
           style='width:40px;height:40px;object-fit:contain;flex-shrink:0;' />
      <div>
        <div style='font-size:1rem;font-weight:800;'>PHC Analytics</div>
        <div style='font-size:0.72rem;font-weight:500;opacity:0.6;'>India &middot; NHM Data</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    dark_mode = st.toggle("Dark Mode", value=False)
    st.divider()

    nav_selection = st.radio(
        "Navigation",
        ["Overview", "Districts", "Indicators", "Maps", "Reports"],
        label_visibility="collapsed"
    )
    st.divider()

    st.markdown("<div style='font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:0.6rem;opacity:0.55;'>Filters</div>", unsafe_allow_html=True)
    all_states = sorted(df_full["state_name"].dropna().unique())
    selected_state = st.selectbox("State", options=["All States"] + all_states)

    all_deficits = ["High Deficit", "Medium Deficit", "Low Deficit"]
    selected_deficits = st.multiselect(
        "Deficit Level", options=all_deficits, default=[], placeholder="All levels"
    )

# ── Apply filters ─────────────────────────────────────────────────────────────
df = df_full.copy()
if selected_state != "All States":
    df = df[df["state_name"] == selected_state]
if selected_deficits:
    df = df[df["deficit_label"].isin(selected_deficits)]

# ── Theme variables (dark / light) ────────────────────────────────────────────
if dark_mode:
    THEME_CSS = """
    <style>
      .stApp { background: linear-gradient(135deg,#0f172a 0%,#1e1b4b 50%,#1a1035 100%) !important; }
      [data-testid="stSidebar"] {
        background: rgba(15,23,42,0.92) !important;
        border-right: 1px solid rgba(99,102,241,0.2) !important;
      }
      [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
      [data-testid="stSidebar"] .stRadio label:hover { background: rgba(99,102,241,0.15) !important; }
      .page-header h1  { color: #f1f5f9 !important; }
      .page-subheader  { color: #94a3b8 !important; }
      .chart-title     { color: #cbd5e1 !important; }
      .kpi-card {
        background: rgba(30,41,59,0.85) !important;
        border: 1px solid rgba(99,102,241,0.25) !important;
      }
      .kpi-label { color: #94a3b8 !important; }
      .kpi-value { color: #f1f5f9 !important; }
      .kpi-sub   { color: #64748b !important; }
      .badge-neutral { color: #a78bfa !important; background: rgba(139,92,246,0.18) !important; }
      .badge-up      { color: #34d399 !important; background: rgba(16,185,129,0.15) !important; }
      .badge-down    { color: #f87171 !important; background: rgba(239,68,68,0.15) !important; }
      hr { border-color: rgba(99,102,241,0.2) !important; }
      p, span, div { color: #cbd5e1; }
    </style>
    """
    PLOT_BG   = "rgba(15,23,42,0)"
    PLOT_TEXT = "#e2e8f0"
    GRID_COL  = "rgba(51,65,85,0.8)"
    MAP_STYLE = "carto-darkmatter"
else:
    THEME_CSS = """
    <style>
      .stApp { background: linear-gradient(135deg,#dbeafe 0%,#ede9fe 40%,#fce7f3 100%) !important; }
      [data-testid="stSidebar"] {
        background: rgba(255,255,255,0.72) !important;
        border-right: 1px solid rgba(255,255,255,0.5) !important;
        backdrop-filter: blur(16px);
      }
      [data-testid="stSidebar"] * { color: #1e293b !important; }
      .page-header h1  { color: #0f172a !important; }
      .page-subheader  { color: #64748b !important; }
      .chart-title     { color: #334155 !important; }
      .kpi-card {
        background: rgba(255,255,255,0.82) !important;
        border: 1px solid rgba(255,255,255,0.7) !important;
        backdrop-filter: blur(12px);
      }
      .kpi-label { color: #64748b !important; }
      .kpi-value { color: #0f172a !important; }
      .kpi-sub   { color: #94a3b8 !important; }
    </style>
    """
    PLOT_BG   = "rgba(255,255,255,0)"
    PLOT_TEXT = "#1e293b"
    GRID_COL  = "rgba(226,232,240,0.7)"
    MAP_STYLE = "carto-positron"

st.markdown(THEME_CSS, unsafe_allow_html=True)

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='page-header'>
  <h1>PHC Effectiveness &amp; Accessibility Analytics</h1>
</div>
""", unsafe_allow_html=True)

loc_label = f"{selected_state}" if selected_state != "All States" else "All States"
st.markdown(
    f"<div class='page-subheader'>{loc_label} &nbsp;&middot;&nbsp; {len(df):,} Districts in view</div>",
    unsafe_allow_html=True
)

# ── KPI Cards ─────────────────────────────────────────────────────────────────
avg_phc  = df["phc_effectiveness_score"].mean()
avg_doc  = df["doctor_ratio_raw"].mean()
hi_def   = int((df["deficit_label"] == "High Deficit").sum())
tot_phc  = int(df["phc_count"].sum())
tot_dist = len(df)

# Compute state avg change for badge context
pct_high = round(hi_def / tot_dist * 100, 1) if tot_dist else 0

kpi_data = [
    {
        "label": "Avg PHC Score",
        "value": f"{avg_phc:.3f}" if not pd.isna(avg_phc) else "0.000",
        "badge_cls": "badge-up",
        "badge_txt": "↗ Composite",
        "sub": "Score 0–1 composite",
    },
    {
        "label": "Total Districts",
        "value": f"{tot_dist:,}",
        "badge_cls": "badge-neutral",
        "badge_txt": f"{len(df_full['state_name'].unique())} States",
        "sub": "In current filter",
    },
    {
        "label": "Avg Doctors / 10K",
        "value": f"{avg_doc:.2f}" if not pd.isna(avg_doc) else "0.00",
        "badge_cls": "badge-down",
        "badge_txt": "↘ Low coverage",
        "sub": "Doctors per 10,000 pop.",
    },
    {
        "label": "High Deficit Districts",
        "value": f"{hi_def:,}",
        "badge_cls": "badge-down",
        "badge_txt": f"{pct_high}% of total",
        "sub": "Critical priority zones",
    },
    {
        "label": "Total PHCs",
        "value": f"{tot_phc:,}",
        "badge_cls": "badge-neutral",
        "badge_txt": "Facilities",
        "sub": "Primary health centres",
    },
]

cols = st.columns(5)
for col, kpi in zip(cols, kpi_data):
    with col:
        st.markdown(f"""
        <div class="kpi-card">
          <div class="kpi-label">{kpi['label']}</div>
          <div class="kpi-row">
            <div class="kpi-value">{kpi['value']}</div>
            <span class="{kpi['badge_cls']}">{kpi['badge_txt']}</span>
          </div>
          <div class="kpi-sub">{kpi['sub']}</div>
        </div>
        """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Map + Donut ───────────────────────────────────────────────────────────────
if nav_selection in ["Overview", "Maps"]:
    col_map, col_donut = st.columns([2.4, 1])

    with col_map:
        st.markdown("<div class='chart-title'>District Map — PHC Effectiveness Score</div>", unsafe_allow_html=True)
        valid_geo = df.dropna(subset=["centroid_lat", "centroid_lon"])
        if not valid_geo.empty:
            # ── India bounding box — tightens when a state is selected ──
            if selected_state != "All States":
                pad = 1.5
                lat_min = max(valid_geo["centroid_lat"].min() - pad, 6.0)
                lat_max = min(valid_geo["centroid_lat"].max() + pad, 38.0)
                lon_min = max(valid_geo["centroid_lon"].min() - pad, 66.0)
                lon_max = min(valid_geo["centroid_lon"].max() + pad, 98.0)
            else:
                lat_min, lat_max = 6.0, 38.0
                lon_min, lon_max = 66.0, 98.0

            # ── Colours adapt to dark / light mode ──
            if dark_mode:
                land_col  = "#1e293b"
                ocean_col = "#0f172a"
                bdr_col   = "#475569"
            else:
                land_col  = "#f1f5f9"
                ocean_col = "#dbeafe"
                bdr_col   = "#94a3b8"

            fig_map = px.scatter_geo(
                valid_geo,
                lat="centroid_lat", lon="centroid_lon",
                color="phc_effectiveness_score",
                size="phc_count", size_max=16,
                hover_name="district_name",
                hover_data={
                    "state_name": True,
                    "deficit_label": True,
                    "phc_effectiveness_score": ":.3f",
                    "doctor_ratio_raw": ":.3f",
                    "phc_count": True,
                    "centroid_lat": False,
                    "centroid_lon": False,
                },
                color_continuous_scale="RdYlGn",
                range_color=[0, 1],
                height=580,
            )
            # Lock the projection strictly to India's data points
            fig_map.update_geos(
                visible=True,
                resolution=50,
                scope="asia",
                fitbounds="locations",
                showland=True,       landcolor=land_col,
                showocean=True,      oceancolor=ocean_col,
                showlakes=False,
                showrivers=False,
                showcountries=True,  countrycolor=bdr_col,
                showcoastlines=True, coastlinecolor=bdr_col,
                showsubunits=True,   subunitcolor=bdr_col,
                bgcolor=PLOT_BG,
            )
            fig_map.update_layout(
                paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
                font=dict(family="Inter", color=PLOT_TEXT),
                coloraxis_colorbar=dict(
                    title="PHC Score",
                    tickfont=dict(color=PLOT_TEXT, size=10),
                    title_font=dict(color=PLOT_TEXT, size=10),
                    orientation="h", y=-0.06, x=0.5,
                    xanchor="center", thickness=10, len=0.6,
                ),
                margin=dict(l=0, r=0, t=0, b=40),
            )
            st.plotly_chart(fig_map, use_container_width=True)
        else:
            st.info("No geographic data available for the current selection.")

    with col_donut:
        st.markdown("<div class='chart-title'>Deficit Breakdown</div>", unsafe_allow_html=True)
        counts = df["deficit_label"].value_counts().reindex(
            ["Low Deficit", "Medium Deficit", "High Deficit"], fill_value=0
        )
        fig_donut = go.Figure(go.Pie(
            labels=counts.index, values=counts.values,
            hole=0.72,
            marker_colors=["#10b981", "#f59e0b", "#ef4444"],
            textinfo="none", hoverinfo="label+percent+value", sort=False,
        ))
        fig_donut.update_layout(
            paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(family="Inter", color=PLOT_TEXT),
            showlegend=True,
            legend=dict(orientation="v", yanchor="top", y=0.15, xanchor="center", x=0.5, font=dict(size=14, color=PLOT_TEXT)),
            height=580,
            margin=dict(l=10, r=10, t=10, b=40),
            annotations=[dict(
                text=f"<b style='font-size:34px;color:{PLOT_TEXT}'>{tot_dist}</b><br><span style='font-size:11px;color:#64748b'>DISTRICTS</span>",
                x=0.5, y=0.5, showarrow=False, align="center",
            )],
        )
        st.plotly_chart(fig_donut, use_container_width=True)

# ── Bar Charts ────────────────────────────────────────────────────────────────
if nav_selection in ["Overview", "Indicators", "Districts"]:
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        st.markdown("<div class='chart-title'>Top 15 Worst Scoring Districts</div>", unsafe_allow_html=True)
        worst = df.nsmallest(15, "phc_effectiveness_score")[
            ["district_name", "state_name", "phc_effectiveness_score", "deficit_label"]
        ]
        fig_worst = px.bar(
            worst, x="phc_effectiveness_score", y="district_name", orientation="h",
            color="deficit_label",
            color_discrete_map={"High Deficit": "#ef4444", "Medium Deficit": "#f59e0b", "Low Deficit": "#10b981"},
            hover_data={"state_name": True},
            labels={"phc_effectiveness_score": "PHC Score", "district_name": "District"},
            height=420,
        )
        fig_worst.update_layout(
            paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(family="Inter", color=PLOT_TEXT), showlegend=False,
            xaxis=dict(gridcolor=GRID_COL, title_font=dict(size=11)),
            yaxis=dict(gridcolor=GRID_COL, title_font=dict(size=11)),
            margin=dict(l=0, r=10, t=0, b=0),
        )
        st.plotly_chart(fig_worst, use_container_width=True)

    with col_b2:
        st.markdown("<div class='chart-title'>State-wise Average PHC Score</div>", unsafe_allow_html=True)
        state_avg = df.groupby("state_name")["phc_effectiveness_score"].mean().sort_values().reset_index()
        state_avg.columns = ["state_name", "avg_score"]
        state_avg["color"] = state_avg["avg_score"].apply(
            lambda v: "#ef4444" if v < 0.35 else "#f59e0b" if v < 0.55 else "#10b981"
        )
        fig_state = px.bar(
            state_avg, x="avg_score", y="state_name", orientation="h",
            color="color", color_discrete_map="identity",
            labels={"avg_score": "Avg Score", "state_name": "State"},
            height=420,
        )
        fig_state.update_layout(
            paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(family="Inter", color=PLOT_TEXT), showlegend=False,
            xaxis=dict(gridcolor=GRID_COL, title_font=dict(size=11)),
            yaxis=dict(gridcolor=GRID_COL, title_font=dict(size=11)),
            margin=dict(l=0, r=10, t=0, b=0),
        )
        st.plotly_chart(fig_state, use_container_width=True)

# ── Scatter + Histogram ───────────────────────────────────────────────────────
if nav_selection in ["Overview", "Indicators"]:
    col_sc, col_hist = st.columns(2)

    with col_sc:
        st.markdown("<div class='chart-title'>Population vs PHC Coverage</div>", unsafe_allow_html=True)
        fig_sc = px.scatter(
            df, x="total_population", y="phc_count",
            color="deficit_label", size="phc_effectiveness_score", size_max=18,
            hover_name="district_name",
            color_discrete_map={"High Deficit": "#ef4444", "Medium Deficit": "#f59e0b", "Low Deficit": "#10b981"},
            labels={"total_population": "Population", "phc_count": "PHC Count", "deficit_label": "Deficit Level", "phc_effectiveness_score": "PHC Score"},
            height=380,
        )
        fig_sc.update_layout(
            paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(family="Inter", color=PLOT_TEXT),
            xaxis=dict(gridcolor=GRID_COL), yaxis=dict(gridcolor=GRID_COL),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=PLOT_TEXT, size=11)),
            margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig_sc, use_container_width=True)

    with col_hist:
        st.markdown("<div class='chart-title'>PHC Score Distribution</div>", unsafe_allow_html=True)
        fig_hist = px.histogram(
            df, x="phc_effectiveness_score", nbins=30,
            color="deficit_label",
            color_discrete_map={"High Deficit": "#ef4444", "Medium Deficit": "#f59e0b", "Low Deficit": "#10b981"},
            barmode="overlay", opacity=0.75,
            labels={"phc_effectiveness_score": "PHC Score", "deficit_label": "Deficit Level"},
            height=380,
        )
        fig_hist.update_layout(
            paper_bgcolor=PLOT_BG, plot_bgcolor=PLOT_BG,
            font=dict(family="Inter", color=PLOT_TEXT),
            xaxis=dict(gridcolor=GRID_COL), yaxis=dict(gridcolor=GRID_COL),
            legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=PLOT_TEXT, size=11)),
            bargap=0.05, margin=dict(l=0, r=0, t=0, b=0),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

# ── Data Table ────────────────────────────────────────────────────────────────
if nav_selection in ["Overview", "Reports", "Districts"]:
    st.markdown("<div class='chart-title'>District-Level Data</div>", unsafe_allow_html=True)

    display_cols = [
        "district_name", "state_name", "deficit_label",
        "phc_effectiveness_score", "doctor_ratio_raw",
        "equipment_score", "service_index", "phc_count",
        "total_population",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    table_df = (
        df[display_cols]
        .sort_values("phc_effectiveness_score")
        .reset_index(drop=True)
    )

    # Rename columns: remove underscores, proper capitalization
    rename_map = {
        "district_name":            "District",
        "state_name":               "State",
        "deficit_label":            "Deficit Level",
        "phc_effectiveness_score":  "PHC Score",
        "doctor_ratio_raw":         "Doctors / 10K",
        "equipment_score":          "Equipment Score",
        "service_index":            "Service Index",
        "phc_count":                "PHC Count",
        "total_population":         "Population",
    }
    table_df = table_df.rename(columns=rename_map)

    col_cfg = {
        "PHC Score": st.column_config.ProgressColumn(
            "PHC Score", help="Composite effectiveness score (0–1)",
            min_value=0.0, max_value=1.0, format="%.3f",
        ),
        "Doctors / 10K": st.column_config.NumberColumn(
            "Doctors / 10K", format="%.2f"
        ),
        "Equipment Score": st.column_config.NumberColumn(
            "Equipment Score", format="%.3f"
        ),
        "Service Index": st.column_config.NumberColumn(
            "Service Index", format="%.3f"
        ),
        "Population": st.column_config.NumberColumn(
            "Population", format="%d"
        ),
        "PHC Count": st.column_config.NumberColumn(
            "PHC Count", format="%d"
        ),
    }

    st.dataframe(
        table_df, column_config=col_cfg,
        use_container_width=True, height=380,
    )

# ── Footer ────────────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<p style='text-align:center;color:#94a3b8;font-size:0.78rem;font-family:Inter,sans-serif;'>"
    "PHC Analytics Platform &nbsp;·&nbsp; Data: NHM / MoHFW / Census India (Synthetic Demo) &nbsp;·&nbsp; "
    "Built with Python · pandas · scikit-learn · Plotly · Streamlit"
    "</p>",
    unsafe_allow_html=True,
)
