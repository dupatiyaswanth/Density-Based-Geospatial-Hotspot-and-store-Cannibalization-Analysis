"""Streamlit dashboard for geospatial hotspot and store-overlap workflows."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st

from src.olist import analyze_olist_csv_bytes, build_olist_map

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "olist_geolocation_dataset.csv"

st.set_page_config(
    page_title="Geospatial Hotspot & Cannibalization Analysis",
    page_icon="📍",
    layout="wide",
)

workflow = st.sidebar.radio(
    "Analysis workflow",
    ["India store cannibalization demo", "Brazil geospatial hotspots (Olist)"],
)

if workflow == "India store cannibalization demo":
    from src.india_dashboard import render_india_dashboard

    render_india_dashboard()
    st.stop()


@st.cache_data(show_spinner=False)
def analyze_uploaded_file(
    csv_bytes: bytes,
    eps_km: float,
    min_samples: int,
    pipeline_fingerprint: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    """Cache a completed analysis by file content and DBSCAN settings."""
    _ = pipeline_fingerprint
    return analyze_olist_csv_bytes(csv_bytes, eps_km=eps_km, min_samples=min_samples)


st.title("🇧🇷 Brazil Geospatial Hotspots")
st.caption("Brazilian postal-location density · Haversine DBSCAN · 3D Earth-centered GMM")
st.info(
    "This dashboard analyzes the Olist geolocation reference table. Its rows describe "
    "ZIP-prefix locations, not order deliveries, store assignments, or sales. "
    "Store cannibalization and revenue-at-risk metrics are therefore not inferred."
)

uploaded_file = st.file_uploader(
    "Upload olist_geolocation_dataset.csv",
    type=["csv"],
    help="Expected Olist columns: geolocation_zip_code_prefix, geolocation_lat, "
    "geolocation_lng, geolocation_city, geolocation_state.",
)

if uploaded_file is not None:
    csv_bytes = uploaded_file.getvalue()
    source_name = uploaded_file.name
elif DEFAULT_DATA.is_file():
    csv_bytes = DEFAULT_DATA.read_bytes()
    source_name = DEFAULT_DATA.name
else:
    st.warning(
        "Olist data is not available yet. Download `olist_geolocation_dataset.csv` "
        "from the Olist Brazilian E-Commerce Public Dataset and upload it above, or "
        "place it at `data/olist_geolocation_dataset.csv`."
    )
    st.link_button(
        "Open Olist dataset on Kaggle",
        "https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce",
    )
    st.caption("Uploaded file contents are processed in memory and are not written to disk by this app.")
    st.stop()

with st.sidebar:
    st.header("DBSCAN settings")
    eps_km = st.slider("Neighborhood radius (km)", min_value=1.0, max_value=20.0, value=8.0, step=0.5)
    min_samples = st.slider("Minimum samples", min_value=3, max_value=30, value=8, step=1)

try:
    with st.spinner("Aggregating postal locations and fitting DBSCAN/GMM..."):
        locations, cluster_summary, zone_summary, model_selection, summary = analyze_uploaded_file(
            csv_bytes,
            eps_km,
            min_samples,
            hashlib.sha256((ROOT / "src" / "olist.py").read_bytes()).hexdigest(),
        )
except (ValueError, KeyError, pd.errors.ParserError) as exc:
    st.error(f"Could not analyze {source_name}: {exc}")
    st.stop()

best_model = model_selection.iloc[0]
noise_unique = int(summary["noise_zip_locations"])
noise_rate = float(summary["noise_record_pct"])

st.caption(f"Source file: `{source_name}` · Dataset scope: Brazil")
metric_cols = st.columns(5)
metric_cols[0].metric("Input geolocation rows", f"{int(summary['raw_rows']):,}")
metric_cols[1].metric("Valid rows retained", f"{int(summary['valid_rows']):,}")
metric_cols[2].metric("Unique ZIP/state locations", f"{int(summary['unique_zip_locations']):,}")
metric_cols[3].metric(
    "DBSCAN clusters",
    f"{int(summary['dbscan_clusters']):,}",
    f"{noise_unique:,} ZIP locations are noise",
)
metric_cols[4].metric("Selected GMM", f"K={int(best_model['n_components'])}", "lowest BIC")

view = st.radio(
    "Analysis view",
    ["Brazil map", "DBSCAN results", "GMM soft zones", "Data & downloads"],
    horizontal=True,
    label_visibility="collapsed",
)

if view == "Brazil map":
    st.subheader("Interactive Olist geolocation map")
    st.caption(
        "ZIP-prefix heat density, DBSCAN ZIP points, and GMM zone centers are separate "
        "toggleable layers. The map samples dense point layers for browser performance."
    )
    st.iframe(
        build_olist_map(locations, zone_summary),
        height=720,
        alt="Interactive map of Brazilian Olist postal locations and GMM zones",
    )

elif view == "DBSCAN results":
    left, right = st.columns(2)
    with left:
        st.metric("Noise share of source rows", f"{noise_rate:.2f}%")
        st.metric("Rows filtered as invalid/outside Brazil", f"{int(summary['invalid_rows']):,}")
        st.metric("States represented", f"{int(summary['state_count']):,}")
    with right:
        st.subheader("DBSCAN clusters by represented source rows")
        st.bar_chart(cluster_summary.set_index("dbscan_label")[["source_records"]])
    st.dataframe(cluster_summary, width="stretch", hide_index=True)
    st.caption(
        f"DBSCAN uses Haversine distance with eps={eps_km:.1f} km and "
        f"min_samples={min_samples}. Duplicate rows are aggregated by ZIP prefix/state "
        "and retained as sample weights."
    )

elif view == "GMM soft zones":
    st.subheader("GMM model selection")
    st.caption(
        "GMM is fitted to deduplicated postal centroids represented in global "
        "Earth-centered XYZ kilometers, avoiding one city-specific UTM zone for Brazil."
    )
    st.dataframe(model_selection, width="stretch", hide_index=True)
    st.subheader("Posterior zone summary")
    st.dataframe(zone_summary, width="stretch", hide_index=True)
    st.metric("Ambiguous ZIP-prefix locations", f"{summary['ambiguous_zip_pct']:.2f}%")

else:
    st.subheader("Aggregated Olist locations")
    st.dataframe(locations.head(1000), width="stretch", hide_index=True)
    st.download_button(
        "Download analyzed ZIP-prefix locations",
        data=locations.to_csv(index=False).encode("utf-8"),
        file_name="olist_geolocation_analyzed.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Olist geolocation is a Brazilian postal-location reference dataset. DBSCAN/GMM "
    "describe its spatial structure; there are no store or order-value fields for "
    "cannibalization analysis. OpenStreetMap tiles require internet access and follow "
    "the OSM tile usage policy."
)
