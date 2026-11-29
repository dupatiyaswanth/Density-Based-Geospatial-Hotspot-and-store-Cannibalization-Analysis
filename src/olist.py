"""Geospatial-only analysis for the Olist Brazilian geolocation reference data."""

from __future__ import annotations

from html import escape
from io import BytesIO

import folium
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from .metrics import EARTH_RADIUS_KM, latlon_to_radians

OLIST_REQUIRED_COLUMNS = {
    "geolocation_zip_code_prefix",
    "geolocation_lat",
    "geolocation_lng",
    "geolocation_city",
    "geolocation_state",
}

_WGS84_TO_ECEF = Transformer.from_crs("EPSG:4326", "EPSG:4978", always_xy=True)
_ECEF_TO_WGS84 = Transformer.from_crs("EPSG:4978", "EPSG:4326", always_xy=True)


def load_olist_csv(csv_bytes: bytes) -> pd.DataFrame:
    """Read an uploaded Olist geolocation CSV and validate its expected schema."""
    df = pd.read_csv(BytesIO(csv_bytes))
    missing_columns = OLIST_REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Olist file is missing required columns: {sorted(missing_columns)}")
    return df


def _to_ecef_km(latitudes: np.ndarray, longitudes: np.ndarray) -> np.ndarray:
    """Project WGS84 coordinates to global Earth-centered Cartesian kilometers."""
    altitude_m = np.zeros_like(latitudes, dtype=float)
    x_m, y_m, z_m = _WGS84_TO_ECEF.transform(longitudes, latitudes, altitude_m)
    return np.column_stack([x_m, y_m, z_m]) / 1000.0


def analyze_olist_geolocation(
    raw_df: pd.DataFrame,
    eps_km: float = 8.0,
    min_samples: int = 8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    """Aggregate ZIP-prefix locations, then fit Haversine DBSCAN and ECEF GMM.

    Olist's geolocation table is a postal-location reference, not order or store
    data. Duplicate rows are aggregated by ZIP prefix and state; their count is
    retained as a DBSCAN sample weight and reported separately.
    """
    missing_columns = OLIST_REQUIRED_COLUMNS - set(raw_df.columns)
    if missing_columns:
        raise ValueError(f"Olist data is missing columns: {sorted(missing_columns)}")
    if eps_km <= 0 or min_samples < 1:
        raise ValueError("eps_km must be positive and min_samples must be at least one.")

    df = raw_df[list(OLIST_REQUIRED_COLUMNS)].copy()
    df["geolocation_lat"] = pd.to_numeric(df["geolocation_lat"], errors="coerce")
    df["geolocation_lng"] = pd.to_numeric(df["geolocation_lng"], errors="coerce")
    df["geolocation_zip_code_prefix"] = pd.to_numeric(
        df["geolocation_zip_code_prefix"], errors="coerce"
    )
    valid_brazil_coordinates = (
        df["geolocation_lat"].between(-35.0, 6.0)
        & df["geolocation_lng"].between(-75.0, -33.0)
    )
    valid = (
        df["geolocation_zip_code_prefix"].between(0, 99999)
        & valid_brazil_coordinates
        & df["geolocation_state"].notna()
    )
    clean = df.loc[valid].copy()
    if clean.empty:
        raise ValueError("No valid Brazilian coordinates were found in the uploaded file.")

    clean["geolocation_zip_code_prefix"] = (
        clean["geolocation_zip_code_prefix"].astype("int64").astype(str).str.zfill(5)
    )
    clean["geolocation_state"] = clean["geolocation_state"].astype(str).str.strip().str.upper()
    clean["geolocation_city"] = (
        clean["geolocation_city"].fillna("Unknown").astype(str).str.strip()
    )
    locations = (
        clean.groupby(
            ["geolocation_zip_code_prefix", "geolocation_state"],
            as_index=False,
            sort=False,
        )
        .agg(
            latitude=("geolocation_lat", "mean"),
            longitude=("geolocation_lng", "mean"),
            city=("geolocation_city", "first"),
            source_records=("geolocation_lat", "size"),
        )
    )
    if len(locations) < 3:
        raise ValueError("At least three unique ZIP-prefix locations are required for GMM.")

    coordinates_rad = latlon_to_radians(locations[["latitude", "longitude"]].to_numpy())
    dbscan = DBSCAN(
        eps=float(eps_km) / EARTH_RADIUS_KM,
        min_samples=int(min_samples),
        metric="haversine",
        algorithm="ball_tree",
    )
    labels = dbscan.fit_predict(
        coordinates_rad,
        sample_weight=locations["source_records"].to_numpy(dtype=float),
    )
    core_mask = np.zeros(len(locations), dtype=bool)
    core_mask[dbscan.core_sample_indices_] = True
    locations["dbscan_label"] = labels
    locations["dbscan_role"] = np.where(labels == -1, "noise", np.where(core_mask, "core", "border"))

    ecef_km = _to_ecef_km(
        locations["latitude"].to_numpy(),
        locations["longitude"].to_numpy(),
    )
    locations[["x_ecef_km", "y_ecef_km", "z_ecef_km"]] = ecef_km
    sample_size = min(3000, len(locations))
    rng = np.random.default_rng(random_state)
    model_indices = (
        rng.choice(len(locations), size=sample_size, replace=False)
        if sample_size < len(locations)
        else np.arange(len(locations))
    )
    model_sample = ecef_km[model_indices]
    component_candidates = list(range(2, min(15, len(model_sample) - 1) + 1))
    selection_rows: list[dict[str, float | int | bool]] = []
    for component_count in component_candidates:
        with threadpool_limits(limits=1):
            model = GaussianMixture(
                n_components=component_count,
                covariance_type="full",
                n_init=1,
                init_params="k-means++",
                max_iter=120,
                reg_covar=1e-3,
                random_state=random_state,
            ).fit(model_sample)
        bic = float(model.bic(model_sample))
        selection_rows.append(
            {
                "n_components": component_count,
                "bic": bic,
                "aic": float(model.aic(model_sample)),
                "converged": bool(model.converged_),
                "n_iter": int(model.n_iter_),
            }
        )
    if not selection_rows:
        raise ValueError("Not enough unique locations to select a GMM.")

    best_components = int(min(selection_rows, key=lambda row: row["bic"])["n_components"])
    with threadpool_limits(limits=1):
        best_model = GaussianMixture(
            n_components=best_components,
            covariance_type="full",
            n_init=2,
            init_params="k-means++",
            max_iter=200,
            reg_covar=1e-3,
            random_state=random_state,
        ).fit(ecef_km)
        probabilities = best_model.predict_proba(ecef_km)
    for component in range(best_components):
        locations[f"p_zone_{component}"] = probabilities[:, component]
    ordered_probabilities = np.sort(probabilities, axis=1)
    locations["gmm_label"] = probabilities.argmax(axis=1)
    locations["max_prob"] = ordered_probabilities[:, -1]
    locations["second_prob"] = ordered_probabilities[:, -2]
    locations["is_ambiguous"] = (
        (locations["max_prob"] < 0.70) | (locations["second_prob"] > 0.20)
    )

    cluster_summary = (
        locations.groupby("dbscan_label", as_index=False)
        .agg(
            zip_prefixes=("geolocation_zip_code_prefix", "size"),
            source_records=("source_records", "sum"),
            centroid_lat=("latitude", "mean"),
            centroid_lon=("longitude", "mean"),
        )
        .sort_values("source_records", ascending=False)
    )
    component_summary = (
        locations.groupby("gmm_label", as_index=False)
        .agg(
            zip_prefixes=("geolocation_zip_code_prefix", "size"),
            source_records=("source_records", "sum"),
            mean_probability=("max_prob", "mean"),
            centroid_lat=("latitude", "mean"),
            centroid_lon=("longitude", "mean"),
        )
    )
    component_summary = component_summary.rename(columns={"gmm_label": "zone_id"})
    model_selection = pd.DataFrame(selection_rows).sort_values("bic").reset_index(drop=True)

    total_source_records = int(len(clean))
    noise_records = int(locations.loc[locations["dbscan_label"] == -1, "source_records"].sum())
    summary: dict[str, int | float] = {
        "raw_rows": int(len(raw_df)),
        "valid_rows": total_source_records,
        "invalid_rows": int(len(raw_df) - len(clean)),
        "unique_zip_locations": int(len(locations)),
        "state_count": int(locations["geolocation_state"].nunique()),
        "dbscan_clusters": int(len(set(labels) - {-1})),
        "noise_zip_locations": int((labels == -1).sum()),
        "noise_record_pct": float(noise_records / max(total_source_records, 1) * 100.0),
        "ambiguous_zip_pct": float(locations["is_ambiguous"].mean() * 100.0),
        "gmm_components": best_components,
    }
    assert np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-6)
    return locations, cluster_summary, component_summary, model_selection, summary


def build_olist_map(
    locations: pd.DataFrame,
    component_summary: pd.DataFrame,
    random_state: int = 42,
) -> str:
    """Create an interactive Brazil map with ZIP density, DBSCAN, and GMM zones."""
    center_lat = float(locations["latitude"].mean())
    center_lon = float(locations["longitude"].mean())
    map_view = folium.Map(
        location=[center_lat, center_lon],
        zoom_start=4,
        width="100%",
        height=680,
        tiles=None,
    )
    folium.TileLayer(
        "OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
        show=True,
    ).add_to(map_view)

    density_layer = folium.FeatureGroup(name="ZIP-prefix density", show=True)
    density_rows = locations
    if len(density_rows) > 12000:
        density_rows = density_rows.sample(12000, random_state=random_state)
    heat_rows = density_rows[["latitude", "longitude", "source_records"]].copy()
    heat_rows["weight"] = np.log1p(heat_rows["source_records"])
    HeatMap(
        heat_rows[["latitude", "longitude", "weight"]].values.tolist(),
        radius=13,
        blur=18,
        max_zoom=11,
    ).add_to(density_layer)
    density_layer.add_to(map_view)

    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#8C564B", "#17BECF"]
    cluster_layer = folium.FeatureGroup(name="DBSCAN ZIP locations", show=False)
    cluster_points = locations
    if len(cluster_points) > 5000:
        cluster_points = cluster_points.sample(5000, random_state=random_state)
    for row in cluster_points.itertuples(index=False):
        label = int(row.dbscan_label)
        color = "#555555" if label == -1 else palette[label % len(palette)]
        zip_prefix = escape(str(row.geolocation_zip_code_prefix))
        city = escape(str(row.city))
        state = escape(str(row.geolocation_state))
        role = escape(str(row.dbscan_role))
        folium.CircleMarker(
            [row.latitude, row.longitude],
            radius=2.5,
            color=color,
            fill=True,
            fill_opacity=0.7,
            weight=0,
            popup=(
                f"ZIP prefix: {zip_prefix}<br>"
                f"City/State: {city}, {state}<br>"
                f"DBSCAN: {label} ({role})<br>"
                f"Source records aggregated: {row.source_records}<br>"
                f"GMM zone: {row.gmm_label}<br>"
                f"Max zone probability: {row.max_prob:.2f}"
            ),
        ).add_to(cluster_layer)
    cluster_layer.add_to(map_view)

    zone_layer = folium.FeatureGroup(name="GMM soft zones", show=True)
    ecef_means = _to_ecef_km(
        component_summary["centroid_lat"].to_numpy(),
        component_summary["centroid_lon"].to_numpy(),
    )
    for row, xyz in zip(component_summary.itertuples(index=False), ecef_means):
        lon, lat, _ = _ECEF_TO_WGS84.transform(*(xyz * 1000.0))
        folium.CircleMarker(
            [lat, lon],
            radius=float(np.clip(8 + np.sqrt(row.zip_prefixes), 9, 22)),
            color=palette[int(row.zone_id) % len(palette)],
            fill=True,
            fill_opacity=0.75,
            tooltip=f"GMM zone {row.zone_id}: {row.zip_prefixes:,} ZIP locations",
            popup=(
                f"<b>GMM Zone {row.zone_id}</b><br>"
                f"ZIP-prefix locations: {row.zip_prefixes:,}<br>"
                f"Source rows represented: {row.source_records:,}<br>"
                f"Mean assigned probability: {row.mean_probability:.3f}"
            ),
        ).add_to(zone_layer)
    zone_layer.add_to(map_view)

    folium.LayerControl(collapsed=False).add_to(map_view)
    return map_view.get_root().render()


def analyze_olist_csv_bytes(
    csv_bytes: bytes,
    eps_km: float = 8.0,
    min_samples: int = 8,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    """Load, analyze, and return model outputs for uploaded Olist CSV bytes."""
    raw_df = load_olist_csv(csv_bytes)
    return analyze_olist_geolocation(
        raw_df,
        eps_km=eps_km,
        min_samples=min_samples,
        random_state=random_state,
    )
