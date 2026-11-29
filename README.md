# Geospatial Hotspot & Store Cannibalization Analysis

The Streamlit dashboard offers two separate workflows:

- **India store-overlap demo:** multi-city order hotspots, store service areas,
  potential demand overlap, fringe orders, and GMM zones. Bundled data is synthetic;
  results are not evidence about real stores or revenue.
- **Brazil Olist hotspots:** postal-location density using Haversine DBSCAN and
  geographic zones using a Gaussian Mixture Model (GMM).

Olist's geolocation file contains postal-location records, not store assignments,
delivery orders, or revenue. The Brazil workflow therefore does not report store
cannibalization or sales impact.

## Run the dashboard

### Prerequisites

- Python 3.10 or newer
- PowerShell or another terminal
- Optional: a virtual environment

### Windows setup

```powershell
cd "C:\project\ML PROJECT"
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Start the app

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit and choose a workflow from the sidebar.

The India workflow starts with the bundled synthetic files:

- `data/india_orders_synthetic.csv`
- `data/india_dark_stores_synthetic.csv`

You can optionally upload both an orders CSV and a store locations CSV in the
dashboard. Orders require `order_id`, `timestamp`, `latitude`, `longitude`,
`order_value`, `delivery_time_min`, `assigned_store_id`, and `city`. Stores require
`store_id`, `name`, `city`, `lat`, `lon`, and `service_radius_km`. Include at least
20 valid orders and one store per city; store IDs must be unique within each city.
Coordinates must fall inside the supported India bounds. An optional `state` column
is used in city summaries. The order-value currency is kept as supplied by the
uploaded data. Order IDs must be unique, timestamps valid, and each assigned store
must exist in the uploaded store file.

The Olist workflow can upload its dataset or read
`data/olist_geolocation_dataset.csv` when it is available locally.

Upload `olist_geolocation_dataset.csv` in the dashboard, or place it at
`data/olist_geolocation_dataset.csv`. The expected columns are:

- `geolocation_zip_code_prefix`
- `geolocation_lat`
- `geolocation_lng`
- `geolocation_city`
- `geolocation_state`

The app validates the schema and Brazil coordinate bounds, aggregates duplicate
ZIP-prefix/state rows while retaining source-row counts as DBSCAN sample weights,
and offers interactive DBSCAN settings. Its map has toggleable heat, DBSCAN, and
GMM zone-center layers using OpenStreetMap tiles. Uploaded data is processed in
memory; it is not saved by the dashboard.

The raw Olist dataset is excluded from Git. The current run used a public Git-LFS
mirror of Olist's Kaggle v2 geolocation CSV
([mirror](https://github.com/cognitrilha/datasets/tree/main/olist_dataset));
the canonical dataset page lists it under the CC BY-NC-SA 4.0 license. Retain
Olist/Kaggle attribution and follow that license for any redistribution.

## Analysis methods

### Store-overlap demo

- The bundled synthetic example intentionally includes shared service-area demand
  so the store-pair ranking demonstrates non-zero overlap. Uploaded data is
  analyzed as supplied.
- **City-local analysis:** DBSCAN uses Haversine distance; GMM identifies soft
  demand zones independently for each city.
- **Store pair ranking:** counts orders whose coordinates fall inside both stores'
  configured service-radius circles and sums their order value. This is a geometric
  overlap indicator—not a causal estimate of lost sales or store-closure impact.
  The displayed 0–1 index is a heuristic combining 65% shared-order share (relative
  to the smaller assigned-store order count) and 35% physical circle overlap.
- **Fringe orders:** identifies DBSCAN noise points farther from the nearest store
  than the selected threshold. These are candidates for review, not confirmed
  unserviceable demand.
- **Map and downloads:** provides a multi-city map, enriched order CSV, overlap
  ranking, and city summary.

Straight-line service circles do not represent road-network travel times. Use real,
quality-checked order and store data before making operational decisions.

### Olist geospatial workflow

- **DBSCAN:** Haversine distance in kilometers to discover dense postal zones and
  flag sparse locations as noise.
- **GMM + EM:** Fits probabilistic zones to global Earth-centered XYZ coordinates
  (kilometers), avoiding the distortion of using one local UTM projection for all
  of Brazil. The app compares component counts using BIC/AIC and reports posterior
  assignment ambiguity.
- **Map:** Visualizes the postal-location heat density, DBSCAN groups/noise, and
  GMM zone centers. Dense point layers are sampled for browser performance.

These are exploratory geographic patterns—not road-network service areas. ZIP
centroids, Gaussian zone shapes, and straight-line distances have limitations.

## Current Olist run

The local run retained 1,000,123 of 1,000,163 source rows, aggregated them into
19,018 ZIP-prefix/state locations across 27 states, and found 3,826 DBSCAN
clusters. Noise represented 0.50% of source rows (1,368 unique locations).
Full-covariance GMM BIC was compared on a reproducible 3,000-location sample
and selected 15 components—the upper end of the tested 2–15 range. All 14
candidate fits converged, and the selected model was refit to all valid
locations. 2.39% met the dashboard's soft-assignment ambiguity rule. Because
the best model is at the search boundary, test a wider range before treating 15
as a final optimum.

Generated artifacts:

- `outputs/maps/olist_geolocation_map.html`
- `outputs/figures/olist_geolocation_density.png`
- `outputs/figures/olist_gmm_model_selection.png`
- `outputs/tables/olist_locations_enriched.csv`
- `outputs/tables/olist_dbscan_clusters.csv`
- `outputs/tables/olist_gmm_zones.csv`
- `outputs/tables/olist_gmm_model_selection.csv`
- `outputs/tables/olist_summary.json`

The input CSV is kept locally and excluded from Git. To reproduce these results,
download the source dataset from Kaggle and place the geolocation CSV at
`data/olist_geolocation_dataset.csv`.

## Project layout

```text
app.py                    # Streamlit dashboard
data/
  india_orders_synthetic.csv
  india_dark_stores_synthetic.csv
  olist_geolocation_dataset.csv   # provide locally; not bundled
notebooks/
  olist_geospatial_hotspots.ipynb  # active Olist analysis
  geospatial_hotspot_cannibalization.ipynb
src/
  data.py
  dbscan_utils.py
  india_dashboard.py
  india.py
  metrics.py
  olist.py
  viz.py
tests/
  test_india_cannibalization.py
  test_olist.py
.github/
  workflows/
    python-validation.yml
outputs/
  figures/
  maps/
  tables/
requirements.txt
```

Run `notebooks/olist_geospatial_hotspots.ipynb` top-to-bottom for the narrated
Olist analysis. `geospatial_hotspot_cannibalization.ipynb` contains the earlier
Bengaluru synthetic analysis. The Olist workflow never substitutes Indian demo data
when its CSV is missing.

## Validation and testing

Run the automated validation suite and package consistency check with:

```powershell
python -m compileall app.py src tests
python -m pip check
python -m unittest discover -s tests -p "test_*.py"
```

The unit tests cover store-pair overlap metrics, Olist CSV schema validation, and
the Olist DBSCAN/GMM pipeline on a small synthetic frame. GitHub Actions runs the
same validation on Windows for pushes and pull requests.

Optionally start the dashboard for an interactive smoke test:

```powershell
streamlit run app.py --server.headless true
```

Stop the temporary server after confirming that it starts and can display the
dashboard. When changing the analysis pipeline, also run the relevant notebook
top-to-bottom and review the generated figures and CSV/JSON outputs.

To test data handling without adding a large external dataset, use the synthetic
CSV files in `data/`; the Olist dashboard itself requires data with the documented
geolocation schema.

## Report outline

1. **Introduction** — geographic density and the Olist data scope.
2. **Data** — schema, validation, deduplication, and limitations.
3. **Methods** — Haversine distance, DBSCAN, and GMM/EM.
4. **Results** — clusters, noise, selected GMM, posterior zones, and map.
5. **Discussion** — parameter sensitivity and postal-coordinate caveats.
6. **Conclusion** — geographic findings and data needed for store analysis.

## Dataset

Olist Brazilian E-Commerce Public Dataset:
<https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce>
