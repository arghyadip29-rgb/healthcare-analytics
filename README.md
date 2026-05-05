# PHC Effectiveness & Accessibility Analytics Platform (India)

> **An end-to-end data analytics system evaluating the effectiveness and accessibility
> of Primary Health Centres (PHCs) across India — identifying healthcare gaps and
> generating a composite PHC Effectiveness Score per district.**

---

## Project Structure

```
Healthcare_DA/
├── data/
│   ├── raw/                   # Source CSVs (synthetic or real)
│   └── processed/             # Cleaned, merged, feature-engineered outputs
├── database/
│   └── phc_analytics.db       # SQLite database (auto-created)
├── notebooks/
│   └── EDA.ipynb              # Exploratory Data Analysis
├── src/
│   ├── data_ingestion.py      # Module 1 – Load, clean, store to SQL
│   ├── preprocessing.py       # Module 2 – Merge, aggregate, normalise
│   ├── feature_engineering.py # Module 3 – Compute all scores
│   ├── geospatial_analysis.py # Module 4 – Map generation
│   ├── clustering.py          # Module 5 – K-Means deficit clustering
│   └── visualization.py       # Module 6 – 6 matplotlib charts
├── dashboard/
│   └── app.py                 # Streamlit interactive dashboard
├── outputs/
│   └── plots/                 # Saved PNG visualizations
├── generate_synthetic_data.py # Standalone synthetic data generator
├── run_pipeline.py            # Master orchestrator
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note**: `geopandas` on Windows sometimes requires pre-built wheels.
> If you hit errors, install with:
> ```bash
> pip install geopandas --find-links https://girder.github.io/large_image_wheels
> ```

### 2. Run the Full Pipeline

```bash
python run_pipeline.py
```

This single command:
- Generates 25,000+ synthetic PHC records (or uses your real CSVs)
- Ingests and cleans all data into SQLite
- Engineers all features and composite scores
- Generates 4 geospatial maps
- Runs K-Means clustering (High / Medium / Low Deficit)
- Produces 6 matplotlib visualisation plots

### 3. Launch the Streamlit Dashboard

```bash
streamlit run dashboard/app.py
```

Open `http://localhost:8501` in your browser.

---

## Using Real Data

Drop your real CSV files into `data/raw/` with the following column schemas:

### `phc_facilities.csv`
| Column | Type | Description |
|---|---|---|
| `phc_id` | str | Unique PHC identifier |
| `state_name` | str | State name |
| `district_name` | str | District name |
| `district_code` | str | District code |
| `block_name` | str | Block name |
| `latitude` | float | PHC latitude |
| `longitude` | float | PHC longitude |
| `doctors_available` | int | Number of doctors |
| `nurses_available` | int | Number of nurses |
| `has_lab` | 0/1 | Laboratory present |
| `has_xray` | 0/1 | X-ray facility present |
| `has_bp_machine` | 0/1 | BP machine present |
| `has_medicines` | 0/1 | Essential medicines stocked |
| `has_operation_theatre` | 0/1 | OT present |
| `has_delivery_room` | 0/1 | Delivery room present |
| `has_24x7_service` | 0/1 | 24×7 service available |
| `has_emergency` | 0/1 | Emergency care available |

### `population_data.csv`
| Column | Type | Description |
|---|---|---|
| `district_code` | str | District code (join key) |
| `state_name` | str | State name |
| `district_name` | str | District name |
| `total_population` | int | Total population |
| `rural_population` | int | Rural population |
| `area_sq_km` | float | District area |
| `population_density` | float | People per sq km |

---

## Feature Engineering

| Feature | Formula | Weight in Score |
|---|---|---|
| `doctor_ratio` | doctors / population × 10,000 (normalised) | 40% |
| `equipment_score` | Weighted avg of 6 equipment flags | 30% |
| `service_index` | Weighted avg of OT/Delivery/24×7/Emergency | 30% |
| `accessibility_score` | PHCs per 100 sq km (normalised) | — |
| **`phc_effectiveness_score`** | **0.4×dr + 0.3×eq + 0.3×si** | **Composite** |

---

## Deficit Clustering

K-Means (k=3) is applied on `[doctor_ratio, equipment_score, service_index,
population_density, accessibility_score]`.

| Label | Description |
|---|---|
| 🔴 High Deficit | Lowest composite PHC scores — priority intervention needed |
| 🟡 Medium Deficit | Moderate gaps — targeted improvements recommended |
| 🟢 Low Deficit | Adequate coverage — maintain and monitor |

---

## Output Files

| File | Description |
|---|---|
| `data/processed/merged_district.csv` | Merged district-level data |
| `data/processed/features.csv` | All engineered features |
| `data/processed/clustered.csv` | Final dataset with deficit labels |
| `database/phc_analytics.db` | SQLite DB with 5 tables |
| `outputs/plots/geo_*.png` | Geospatial maps (4 maps) |
| `outputs/plots/viz_*.png` | Analytical charts (6 charts) |
| `outputs/plots/cluster_*.png` | Clustering plots (2 plots) |

---

## SQL Database Schema

```sql
phc_data             -- Raw PHC facility records
population_data      -- District census data
district_metadata    -- State-district mapping
merged_district      -- Aggregated district-level joined data
engineered_features  -- All computed scores per district
clustered_districts  -- K-Means cluster labels per district
```

---

## Data Sources (Real Data)

| Source | URL |
|---|---|
| NHM Facility Registry | https://data.gov.in/resources/health-facility-registry |
| Rural Health Statistics | https://main.mohfw.gov.in |
| Census Population Data | https://censusindia.gov.in |

---

## Technology Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core programming |
| pandas | Data wrangling |
| numpy | Numerical computations |
| SQLite + SQLAlchemy | Data storage & querying |
| geopandas + shapely | Geospatial analysis |
| scikit-learn | K-Means clustering |
| matplotlib + seaborn | Static visualizations |
| Plotly + Streamlit | Interactive dashboard |
| rapidfuzz | Fuzzy district name matching |

---

## Power BI Integration

Export CSVs from `data/processed/` and connect them in Power BI Desktop:
1. Open Power BI Desktop
2. **Get Data → Text/CSV**
3. Load: `features.csv`, `clustered.csv`
4. Build visuals using pre-computed `phc_effectiveness_score` and `deficit_label`

Recommended visuals:
- Filled map: `state_name` + `avg phc_effectiveness_score`
- Bar chart: `district_name` sorted by `phc_effectiveness_score`
- Donut: `deficit_label` count
- Scatter: `total_population` vs `phc_count`

---

*Built for policy makers and health data analysts to prioritize PHC resource allocation across India.*
