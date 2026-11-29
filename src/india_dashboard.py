"""Streamlit workflow for multi-city store overlap analysis."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import streamlit as st

from .india import (
    analyze_india_orders,
    analyze_store_cannibalization,
    build_india_hotspot_map,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ORDERS = ROOT / "data" / "india_orders_synthetic.csv"
DEFAULT_STORES = ROOT / "data" / "india_dark_stores_synthetic.csv"


@st.cache_data(show_spinner=False)
def analyze_uploaded_india_data(
    orders_csv: bytes,
    stores_csv: bytes,
    eps_km: float,
    min_samples: int,
    fringe_distance_km: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    orders = pd.read_csv(BytesIO(orders_csv))
    stores = pd.read_csv(BytesIO(stores_csv))
    enriched, city_summary, zone_summary = analyze_india_orders(
        orders,
        stores,
        eps_km=eps_km,
        min_samples=min_samples,
        fringe_distance_km=fringe_distance_km,
    )
    cannibalization = analyze_store_cannibalization(enriched, stores)
    return enriched, city_summary, zone_summary, cannibalization


@st.cache_data(show_spinner=False)
def build_cached_india_map(
    orders_csv: bytes,
    stores_csv: bytes,
    city_summary_csv: bytes,
    zone_summary_csv: bytes,
) -> str:
    orders = pd.read_csv(BytesIO(orders_csv))
    stores = pd.read_csv(BytesIO(stores_csv))
    city_summary = pd.read_csv(BytesIO(city_summary_csv))
    zone_summary = pd.read_csv(BytesIO(zone_summary_csv))
    with TemporaryDirectory() as temp_dir:
        output = build_india_hotspot_map(
            orders,
            stores,
            city_summary,
            zone_summary,
            Path(temp_dir) / "india_hotspots.html",
        )
        return output.read_text(encoding="utf-8")


def render_india_dashboard() -> None:
    """Render the synthetic demo or analyze user-supplied multi-city CSV files."""
    st.title("India Store Cannibalization & Hotspot Analysis")
    st.markdown(
        "Upload order and store CSVs to analyze your own supported city data. "
        "The app compares observed orders inside pairs of store service radii; "
        "it does not estimate causal sales loss from closing a store."
    )

    orders_upload = st.file_uploader(
        "Orders CSV",
        type=["csv"],
        help=(
            "Required: order_id, timestamp, latitude, longitude, order_value, "
            "delivery_time_min, assigned_store_id, city. Optional: state."
        ),
        key="india_orders_upload",
    )
    stores_upload = st.file_uploader(
        "Store locations CSV",
        type=["csv"],
        help="Required: store_id, name, city, lat, lon, service_radius_km.",
        key="india_stores_upload",
    )

    if bool(orders_upload) != bool(stores_upload):
        st.error("Upload both CSV files together, or leave both empty to use the bundled demo.")
        st.stop()
    if orders_upload and stores_upload:
        orders_csv = orders_upload.getvalue()
        stores_csv = stores_upload.getvalue()
        source_label = "Uploaded data"
    else:
        orders_csv = DEFAULT_ORDERS.read_bytes()
        stores_csv = DEFAULT_STORES.read_bytes()
        source_label = "Bundled synthetic demo"
    if source_label == "Bundled synthetic demo":
        st.warning(
            "The bundled example data is synthetic. Results are a workflow demonstration, "
            "not evidence about real stores, customers, or revenue."
        )
    else:
        st.info(
            "Results are based on the uploaded data. The overlap score is a heuristic, "
            "not a causal estimate of lost sales."
        )

    with st.sidebar:
        st.header("Analysis settings")
        eps_km = st.slider(
            "DBSCAN neighborhood radius (km)",
            min_value=0.2,
            max_value=2.0,
            value=0.65,
            step=0.05,
        )
        min_samples = st.slider(
            "DBSCAN minimum samples",
            min_value=3,
            max_value=30,
            value=8,
            step=1,
        )
        fringe_distance_km = st.slider(
            "Fringe distance from nearest store (km)",
            min_value=0.5,
            max_value=10.0,
            value=3.0,
            step=0.5,
        )

    try:
        with st.spinner("Analyzing city hotspots, store overlap, and GMM zones..."):
            enriched, city_summary, zone_summary, cannibalization = analyze_uploaded_india_data(
                orders_csv,
                stores_csv,
                eps_km,
                min_samples,
                fringe_distance_km,
            )
    except (ValueError, KeyError, pd.errors.ParserError) as exc:
        st.error(f"Could not analyze the selected data: {exc}")
        st.stop()

    stores = pd.read_csv(BytesIO(stores_csv))
    total_orders = len(enriched)
    total_revenue = float(enriched["order_value"].sum())
    metric_cols = st.columns(4)
    metric_cols[0].metric("Orders analyzed", f"{total_orders:,}")
    metric_cols[1].metric("Cities", f"{city_summary['city'].nunique():,}")
    metric_cols[2].metric("Stores", f"{stores['store_id'].nunique():,}")
    metric_cols[3].metric("Order value", f"{total_revenue:,.0f}")
    st.caption(f"Data source: {source_label} · Output values use the currency in `order_value`.")

    view = st.radio(
        "Analysis view",
        ["City overview & map", "Store overlap ranking", "Hotspots & service gaps", "Data & downloads"],
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "City overview & map":
        st.subheader("City performance")
        st.dataframe(city_summary, width="stretch", hide_index=True)
        map_html = build_cached_india_map(
            orders_csv,
            stores_csv,
            city_summary.to_csv(index=False).encode("utf-8"),
            zone_summary.to_csv(index=False).encode("utf-8"),
        )
        st.subheader("Demand, GMM zones, and store locations")
        st.caption("Use the map layer control to show or hide each city's zones and stores.")
        st.iframe(
            map_html,
            height=720,
            alt="Interactive map of Indian order demand, GMM zones, and stores",
        )

    elif view == "Store overlap ranking":
        st.subheader("Potential store-pair demand overlap")
        st.caption(
            "Shared-radius order count and gross order value count orders located inside "
            "both stores' configured circles. This is potential overlap, not causal "
            "revenue at risk or a closure forecast. The displayed index is a heuristic: "
            "65% shared-order share and 35% physical service-circle overlap."
        )
        selected_city = st.selectbox("City", ["All cities", *city_summary["city"].tolist()])
        city_pairs = cannibalization
        if selected_city != "All cities":
            city_pairs = city_pairs.loc[city_pairs["city"] == selected_city]
        if city_pairs.empty:
            st.info("No store pairs are available for this selection.")
        else:
            top_pair = city_pairs.iloc[0]
            pair_cols = st.columns(3)
            pair_cols[0].metric(
                "Highest overlap pair",
                f"{top_pair['store_a']} / {top_pair['store_b']}",
                str(top_pair["city"]),
            )
            pair_cols[1].metric(
                "Orders in both radii",
                f"{int(top_pair['orders_in_both_radii']):,}",
            )
            pair_cols[2].metric(
                "Order value in overlap",
                f"{float(top_pair['gross_revenue_in_overlap']):,.0f}",
            )
            chart_data = city_pairs.head(15).copy()
            chart_data["store_pair"] = (
                chart_data["city"].astype(str)
                + " · "
                + chart_data["store_a"].astype(str)
                + " / "
                + chart_data["store_b"].astype(str)
            )
            st.bar_chart(chart_data.set_index("store_pair")[["cannibalization_index"]])
            st.dataframe(city_pairs, width="stretch", hide_index=True)

    elif view == "Hotspots & service gaps":
        selected_city = st.selectbox("City", city_summary["city"].tolist())
        city_row = city_summary.loc[city_summary["city"] == selected_city].iloc[0]
        hotspot_cols = st.columns(4)
        hotspot_cols[0].metric("Orders", f"{int(city_row['order_count']):,}")
        hotspot_cols[1].metric("DBSCAN clusters", f"{int(city_row['dbscan_clusters']):,}")
        hotspot_cols[2].metric(
            "Fringe orders",
            f"{int(city_row['fringe_orders']):,}",
            f"{float(city_row['fringe_pct']):.1f}% of city orders",
        )
        hotspot_cols[3].metric(
            "Fringe order value",
            f"{float(city_row['fringe_revenue']):,.0f}",
        )
        city_zones = zone_summary.loc[zone_summary["city"] == selected_city]
        city_orders = enriched.loc[enriched["city"] == selected_city]
        city_fringe = city_orders.loc[city_orders["is_fringe"]]
        st.subheader("GMM demand zones")
        st.dataframe(city_zones, width="stretch", hide_index=True)
        st.subheader("Potential service gaps")
        st.caption(
            "Fringe orders are DBSCAN noise points farther from their nearest store than "
            "the selected threshold; they are candidates for review, not confirmed "
            "unserviceable demand."
        )
        st.dataframe(
            city_fringe[
                [
                    "order_id",
                    "timestamp",
                    "latitude",
                    "longitude",
                    "order_value",
                    "nearest_store_id",
                    "nearest_store_dist_km",
                ]
            ].head(1000),
            width="stretch",
            hide_index=True,
        )

    else:
        st.subheader("Analyzed orders")
        st.dataframe(enriched.head(1000), width="stretch", hide_index=True)
        st.download_button(
            "Download enriched orders",
            data=enriched.to_csv(index=False).encode("utf-8"),
            file_name="india_orders_analyzed.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download store overlap ranking",
            data=cannibalization.to_csv(index=False).encode("utf-8"),
            file_name="store_overlap_ranking.csv",
            mime="text/csv",
        )
        st.download_button(
            "Download city summary",
            data=city_summary.to_csv(index=False).encode("utf-8"),
            file_name="india_city_summary.csv",
            mime="text/csv",
        )

    st.divider()
    st.caption(
        "DBSCAN/GMM are exploratory spatial models. Service circles use straight-line "
        "distance, not road travel time. Validate results against operational data "
        "before making store decisions."
    )
