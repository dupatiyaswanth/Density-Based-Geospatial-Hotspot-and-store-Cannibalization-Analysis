"""Synthetic multi-city Indian demand generation and local hotspot analysis."""

from __future__ import annotations

from pathlib import Path

import folium
from folium.plugins import HeatMap
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.mixture import GaussianMixture

from .metrics import EARTH_RADIUS_KM, haversine_distance_km, latlon_to_radians, project_to_utm_km

INDIAN_METROS: dict[str, dict[str, float | str]] = {
    "Ahmedabad": {"state": "Gujarat", "lat": 23.0225, "lon": 72.5714},
    "Bengaluru": {"state": "Karnataka", "lat": 12.9716, "lon": 77.5946},
    "Chennai": {"state": "Tamil Nadu", "lat": 13.0827, "lon": 80.2707},
    "Delhi NCR": {"state": "Delhi", "lat": 28.6139, "lon": 77.2090},
    "Dehradun": {"state": "Uttarakhand", "lat": 30.3165, "lon": 78.0322},
    "Hyderabad": {"state": "Telangana", "lat": 17.3850, "lon": 78.4867},
    "Jaipur": {"state": "Rajasthan", "lat": 26.9124, "lon": 75.7873},
    "Kolkata": {"state": "West Bengal", "lat": 22.5726, "lon": 88.3639},
    "Lucknow": {"state": "Uttar Pradesh", "lat": 26.8467, "lon": 80.9462},
    "Mumbai": {"state": "Maharashtra", "lat": 19.0760, "lon": 72.8777},
    "Pune": {"state": "Maharashtra", "lat": 18.5204, "lon": 73.8567},
}

_NEIGHBORHOOD_OFFSETS_KM = np.array(
    [
        [-8.0, -5.0],
        [-8.0, 4.5],
        [0.0, -8.5],
        [8.0, -4.5],
        [8.0, 4.5],
        [0.0, 8.5],
    ],
    dtype=float,
)
_NEIGHBORHOOD_WEIGHTS = np.array([0.20, 0.18, 0.17, 0.16, 0.15, 0.14])
_NEIGHBORHOOD_COVARIANCES = [
    [[0.55, 0.12], [0.12, 0.42]],
    [[0.48, -0.10], [-0.10, 0.62]],
    [[0.66, 0.16], [0.16, 0.48]],
    [[0.46, 0.08], [0.08, 0.55]],
    [[0.60, -0.14], [-0.14, 0.44]],
    [[0.50, 0.11], [0.11, 0.64]],
]


def _local_km_to_latlon(
    xy_km: np.ndarray,
    center_lat: float,
    center_lon: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert city-local east/north kilometer coordinates to WGS84."""
    latitudes = center_lat + xy_km[:, 1] / 110.574
    longitudes = center_lon + xy_km[:, 0] / (111.320 * np.cos(np.radians(center_lat)))
    return latitudes, longitudes


def _utm_epsg_for_longitude(longitude: float) -> str:
    """Select the northern UTM zone for a metro's local projection."""
    zone = int((longitude + 180.0) // 6.0) + 1
    return f"EPSG:{32600 + zone}"


def generate_india_synthetic_data(
    total_orders: int = 20000,
    noise_fraction: float = 0.065,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic quick-commerce orders and stores for ten Indian metros.

    The demand is synthetic and intended for a multi-city visualization demo,
    not as a substitute for observed Indian order or store data.
    """
    if total_orders < len(INDIAN_METROS) * 20:
        raise ValueError("total_orders must provide at least 20 orders per metro.")
    if not 0.0 <= noise_fraction < 1.0:
        raise ValueError("noise_fraction must be in [0, 1).")

    rng = np.random.default_rng(random_state)
    city_names = list(INDIAN_METROS)
    city_counts = np.full(len(city_names), total_orders // len(city_names), dtype=int)
    city_counts[: total_orders % len(city_names)] += 1
    order_frames: list[pd.DataFrame] = []
    store_frames: list[pd.DataFrame] = []

    hour_weights = np.array(
        [0.01, 0.006, 0.004, 0.004, 0.006, 0.012, 0.025, 0.052, 0.075, 0.08, 0.068, 0.055,
         0.05, 0.045, 0.038, 0.04, 0.05, 0.068, 0.088, 0.095, 0.068, 0.035, 0.016, 0.01]
    )
    hour_weights /= hour_weights.sum()
    start_date = pd.Timestamp("2026-10-01")

    for city_index, (city, city_count) in enumerate(zip(city_names, city_counts)):
        center = INDIAN_METROS[city]
        center_lat, center_lon = float(center["lat"]), float(center["lon"])
        n_noise = int(round(city_count * noise_fraction))
        n_clustered = city_count - n_noise
        cluster_counts = rng.multinomial(n_clustered, _NEIGHBORHOOD_WEIGHTS)

        angle = rng.uniform(-np.pi / 5.0, np.pi / 5.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]],
            dtype=float,
        )
        means = _NEIGHBORHOOD_OFFSETS_KM @ rotation.T
        coordinate_chunks: list[np.ndarray] = []
        value_chunks: list[np.ndarray] = []
        for component, count in enumerate(cluster_counts):
            covariance = np.asarray(_NEIGHBORHOOD_COVARIANCES[component], dtype=float)
            covariance = rotation @ covariance @ rotation.T
            coordinate_chunks.append(rng.multivariate_normal(means[component], covariance, size=count))
            avg_value = 420.0 + 25.0 * ((city_index + component) % 5)
            value_chunks.append(np.clip(rng.lognormal(np.log(avg_value), 0.42, count), 85.0, 3200.0))

        clustered_xy = np.vstack(coordinate_chunks)
        noise_xy = rng.uniform(-9.0, 9.0, size=(n_noise, 2))
        xy_km = np.vstack([clustered_xy, noise_xy])
        values = np.concatenate(value_chunks + [
            np.clip(rng.lognormal(np.log(390.0), 0.50, n_noise), 85.0, 3200.0)
        ])
        permutation = rng.permutation(city_count)
        xy_km, values = xy_km[permutation], values[permutation]
        latitudes, longitudes = _local_km_to_latlon(xy_km, center_lat, center_lon)

        store_xy = means[[0, 1, 3, 4]]
        store_lats, store_lons = _local_km_to_latlon(store_xy, center_lat, center_lon)
        stores = pd.DataFrame(
            {
                "store_id": [f"{city_index + 1:02d}_DS_{i + 1:02d}" for i in range(len(store_xy))],
                "name": [f"{city} Hub {i + 1}" for i in range(len(store_xy))],
                "city": city,
                "state": str(center["state"]),
                "lat": store_lats,
                "lon": store_lons,
                "service_radius_km": 3.2,
            }
        )
        store_frames.append(stores)

        order_store_distances = haversine_distance_km(
            np.column_stack([latitudes, longitudes]), stores[["lat", "lon"]].to_numpy()
        )
        nearest_store_indices = np.argmin(order_store_distances, axis=1)
        nearest_distances = order_store_distances[
            np.arange(city_count), nearest_store_indices
        ]
        base_minutes = rng.choice(24, size=city_count, p=hour_weights)
        timestamps = (
            start_date
            + pd.to_timedelta(rng.integers(0, 30, city_count), unit="D")
            + pd.to_timedelta(base_minutes, unit="h")
            + pd.to_timedelta(rng.integers(0, 60, city_count), unit="m")
        )
        orders = pd.DataFrame(
            {
                "order_id": [
                    f"IN{city_index + 1:02d}_{index + 1:06d}"
                    for index in range(city_count)
                ],
                "timestamp": timestamps,
                "latitude": latitudes,
                "longitude": longitudes,
                "order_value": np.round(values, 2),
                "delivery_time_min": np.round(
                    np.clip(7.0 + 3.2 * nearest_distances + rng.normal(0.0, 2.2, city_count), 5, 55),
                    1,
                ),
                "assigned_store_id": stores["store_id"].to_numpy()[nearest_store_indices],
                "city": city,
                "state": str(center["state"]),
            }
        )
        order_frames.append(orders)

    orders_df = pd.concat(order_frames, ignore_index=True)
    stores_df = pd.concat(store_frames, ignore_index=True)
    assert len(orders_df) == total_orders
    assert orders_df[["latitude", "longitude", "order_value"]].notna().all().all()
    assert orders_df["city"].nunique() == len(INDIAN_METROS)
    return orders_df, stores_df


def analyze_india_orders(
    orders_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    eps_km: float = 0.65,
    min_samples: int = 8,
    fringe_distance_km: float = 3.0,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run DBSCAN and GMM independently per city using city-local UTM coordinates."""
    enriched_frames: list[pd.DataFrame] = []
    city_rows: list[dict[str, object]] = []
    zone_rows: list[dict[str, object]] = []

    for city_index, city in enumerate(INDIAN_METROS):
        city_df = orders_df.loc[orders_df["city"] == city].copy().reset_index(drop=True)
        city_stores = stores_df.loc[stores_df["city"] == city].reset_index(drop=True)
        if len(city_df) < 20 or city_stores.empty:
            raise ValueError(f"{city} needs at least 20 orders and one store.")

        epsg = _utm_epsg_for_longitude(float(city_df["longitude"].mean()))
        xy_km, _ = project_to_utm_km(
            city_df["latitude"].to_numpy(),
            city_df["longitude"].to_numpy(),
            epsg=epsg,
        )
        city_df["x_km"], city_df["y_km"] = xy_km[:, 0], xy_km[:, 1]
        coords_rad = latlon_to_radians(city_df[["latitude", "longitude"]].to_numpy())
        dbscan = DBSCAN(
            eps=float(eps_km) / EARTH_RADIUS_KM,
            min_samples=int(min_samples),
            metric="haversine",
            algorithm="ball_tree",
        )
        labels = dbscan.fit_predict(coords_rad)
        core_mask = np.zeros(len(city_df), dtype=bool)
        core_mask[dbscan.core_sample_indices_] = True
        city_df["dbscan_label"] = labels
        city_df["dbscan_role"] = np.where(labels == -1, "noise", np.where(core_mask, "core", "border"))

        distances = haversine_distance_km(
            city_df[["latitude", "longitude"]].to_numpy(),
            city_stores[["lat", "lon"]].to_numpy(),
        )
        nearest_indices = np.argmin(distances, axis=1)
        nearest_distances = distances[np.arange(len(city_df)), nearest_indices]
        city_df["nearest_store_id"] = city_stores["store_id"].to_numpy()[nearest_indices]
        city_df["nearest_store_dist_km"] = nearest_distances
        city_df["is_fringe"] = (labels == -1) & (nearest_distances > fringe_distance_km)

        non_noise = labels != -1
        component_count = min(6, max(2, int(non_noise.sum() // 100)))
        features = city_df[["x_km", "y_km"]].to_numpy()
        gmm = GaussianMixture(
            n_components=component_count,
            covariance_type="full",
            n_init=3,
            init_params="k-means++",
            random_state=random_state + city_index,
            reg_covar=1e-5,
        ).fit(features[non_noise])
        probabilities = gmm.predict_proba(features)
        for component in range(component_count):
            city_df[f"p_zone_{component}"] = probabilities[:, component]
        sorted_probs = np.sort(probabilities, axis=1)
        city_df["gmm_label"] = probabilities.argmax(axis=1)
        city_df["max_prob"] = sorted_probs[:, -1]
        city_df["second_prob"] = sorted_probs[:, -2]
        city_df["is_ambiguous"] = (city_df["max_prob"] < 0.70) | (city_df["second_prob"] > 0.20)
        city_df["utm_epsg"] = epsg
        enriched_frames.append(city_df)

        n_noise = int((labels == -1).sum())
        n_fringe = int(city_df["is_fringe"].sum())
        city_rows.append(
            {
                "city": city,
                "state": str(INDIAN_METROS[city]["state"]),
                "order_count": int(len(city_df)),
                "dbscan_clusters": int(len(set(labels) - {-1})),
                "noise_orders": n_noise,
                "noise_pct": round(n_noise / len(city_df) * 100.0, 2),
                "fringe_orders": n_fringe,
                "fringe_pct": round(n_fringe / len(city_df) * 100.0, 2),
                "fringe_revenue": round(float(city_df.loc[city_df["is_fringe"], "order_value"].sum()), 2),
                "ambiguous_orders": int(city_df["is_ambiguous"].sum()),
                "ambiguous_pct": round(float(city_df["is_ambiguous"].mean() * 100.0), 2),
                "revenue": round(float(city_df["order_value"].sum()), 2),
                "utm_epsg": epsg,
            }
        )
        for component in range(component_count):
            component_mask = city_df["gmm_label"].to_numpy() == component
            zone_rows.append(
                {
                    "city": city,
                    "zone_id": component,
                    "orders": int(component_mask.sum()),
                    "centroid_lat": float(city_df.loc[component_mask, "latitude"].mean()),
                    "centroid_lon": float(city_df.loc[component_mask, "longitude"].mean()),
                    "mean_probability": float(probabilities[component_mask, component].mean()),
                }
            )

    enriched_df = pd.concat(enriched_frames, ignore_index=True)
    city_summary = pd.DataFrame(city_rows).sort_values("order_count", ascending=False)
    zone_summary = pd.DataFrame(zone_rows)
    probability_columns = [c for c in enriched_df if c.startswith("p_zone_")]
    assert enriched_df[probability_columns].notna().all().all()
    assert np.allclose(enriched_df[probability_columns].sum(axis=1), 1.0, atol=1e-5)
    return enriched_df, city_summary, zone_summary


def build_india_hotspot_map(
    orders_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    city_summary: pd.DataFrame,
    zone_summary: pd.DataFrame,
    out_html: str | Path,
    random_state: int = 42,
) -> Path:
    """Build a national Folium overview with metro heat, hotspots, and stores."""
    output = Path(out_html)
    output.parent.mkdir(parents=True, exist_ok=True)
    map_view = folium.Map(location=[22.8, 79.0], zoom_start=4, tiles=None)
    folium.TileLayer(
        "OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
        show=True,
    ).add_to(map_view)

    heat_group = folium.FeatureGroup(name="All-city order density", show=True)
    heat_orders = orders_df
    if len(heat_orders) > 12000:
        heat_orders = heat_orders.sample(12000, random_state=random_state)
    heat_data = heat_orders[["latitude", "longitude"]].values.tolist()
    HeatMap(heat_data, radius=14, blur=18, max_zoom=11, name="India demand density").add_to(heat_group)
    heat_group.add_to(map_view)

    metro_group = folium.FeatureGroup(name="Metro order volumes", show=True)
    for row in city_summary.to_dict("records"):
        metro = INDIAN_METROS[row["city"]]
        radius = float(np.clip(8 + np.sqrt(row["order_count"]) / 3.0, 10, 28))
        folium.CircleMarker(
            location=[float(metro["lat"]), float(metro["lon"])],
            radius=radius,
            color="#0072B2",
            fill=True,
            fill_color="#56B4E9",
            fill_opacity=0.65,
            tooltip=f"{row['city']}, {row['state']}: {row['order_count']:,} synthetic orders",
            popup=(
                f"<b>{row['city']}, {row['state']}</b><br>"
                f"Synthetic orders: {row['order_count']:,}<br>"
                f"DBSCAN clusters: {row['dbscan_clusters']}<br>"
                f"Noise: {row['noise_pct']:.2f}%<br>"
                f"Fringe: {row['fringe_orders']:,} ({row['fringe_pct']:.2f}%)<br>"
                f"Ambiguous GMM orders: {row['ambiguous_pct']:.2f}%"
            ),
        ).add_to(metro_group)
    metro_group.add_to(map_view)

    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for city in INDIAN_METROS:
        zone_group = folium.FeatureGroup(name=f"{city} GMM hotspots", show=False)
        city_zones = zone_summary.loc[zone_summary["city"] == city]
        for row in city_zones.to_dict("records"):
            folium.CircleMarker(
                location=[row["centroid_lat"], row["centroid_lon"]],
                radius=float(np.clip(5 + np.sqrt(row["orders"]) / 3.0, 7, 17)),
                color=palette[int(row["zone_id"]) % len(palette)],
                fill=True,
                fill_opacity=0.80,
                tooltip=f"{city} zone {row['zone_id']}: {row['orders']:,} orders",
                popup=(
                    f"<b>{city} — GMM Zone {row['zone_id']}</b><br>"
                    f"Orders: {row['orders']:,}<br>"
                    f"Mean assigned probability: {row['mean_probability']:.3f}"
                ),
            ).add_to(zone_group)
        city_stores = stores_df.loc[stores_df["city"] == city]
        for store in city_stores.to_dict("records"):
            folium.Marker(
                location=[store["lat"], store["lon"]],
                tooltip=f"{store['store_id']} — {store['name']}",
                popup=(
                    f"<b>{store['store_id']}: {store['name']}</b><br>"
                    f"{city}, {store['state']}<br>"
                    f"Service radius: {store['service_radius_km']} km"
                ),
                icon=folium.Icon(color="orange", icon="shopping-cart", prefix="fa"),
            ).add_to(zone_group)
        zone_group.add_to(map_view)

    folium.LayerControl(collapsed=False).add_to(map_view)
    map_view.save(str(output))
    return output
