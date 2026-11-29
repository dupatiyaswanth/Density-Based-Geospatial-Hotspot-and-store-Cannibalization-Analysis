"""Data acquisition, synthetic urban order generation, and cleaning utilities."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EARTH_RADIUS_KM = 6371.0088

DEFAULT_CONFIG: dict[str, Any] = {
    "city_name": "Bengaluru",
    "utm_epsg": "EPSG:32643",
    "random_state": 42,
    "bbox": {
        "lat_min": 12.83,
        "lat_max": 13.10,
        "lon_min": 77.47,
        "lon_max": 77.77,
    },
    "n_orders": 20000,
    "noise_fraction": 0.065,
    "fringe_distance_km": 3.0,
    "dbscan_eps_km_range": [0.25, 0.35, 0.45, 0.55, 0.70, 0.85, 1.00],
    "dbscan_min_samples_range": [10, 15, 20, 30, 40, 50],
    "gmm_n_components_range": list(range(2, 16)),
    "gmm_covariance_types": ["full", "tied", "diag", "spherical"],
    "ambiguous_top_prob_max": 0.70,
    "ambiguous_second_prob_min": 0.20,
}


@dataclass(frozen=True)
class ClusterSpec:
    """Specification for a synthetic neighborhood demand Gaussian blob."""

    name: str
    mean_lat: float
    mean_lon: float
    cov: tuple[tuple[float, float], tuple[float, float]]
    weight: float
    avg_order_value: float


# 7 realistic Bengaluru neighborhoods; Koramangala/HSR/Indiranagar/Bellandur have
# intentional spatial overlap to create realistic dark-store cannibalization.
DEFAULT_NEIGHBORHOODS: list[ClusterSpec] = [
    ClusterSpec(
        name="Koramangala",
        mean_lat=12.9352,
        mean_lon=77.6245,
        cov=((0.00018, 0.00005), (0.00005, 0.00022)),
        weight=0.18,
        avg_order_value=480.0,
    ),
    ClusterSpec(
        name="HSR Layout",
        mean_lat=12.9121,
        mean_lon=77.6446,
        cov=((0.00020, -0.00004), (-0.00004, 0.00024)),
        weight=0.16,
        avg_order_value=450.0,
    ),
    ClusterSpec(
        name="Indiranagar",
        mean_lat=12.9719,
        mean_lon=77.6412,
        cov=((0.00016, 0.00003), (0.00003, 0.00020)),
        weight=0.16,
        avg_order_value=520.0,
    ),
    ClusterSpec(
        name="Bellandur-Marathahalli",
        mean_lat=12.9420,
        mean_lon=77.6850,
        cov=((0.00028, 0.00009), (0.00009, 0.00026)),
        weight=0.15,
        avg_order_value=440.0,
    ),
    ClusterSpec(
        name="Jayanagar",
        mean_lat=12.9250,
        mean_lon=77.5838,
        cov=((0.00019, -0.00003), (-0.00003, 0.00018)),
        weight=0.13,
        avg_order_value=410.0,
    ),
    ClusterSpec(
        name="Malleswaram",
        mean_lat=13.0055,
        mean_lon=77.5692,
        cov=((0.00017, 0.00002), (0.00002, 0.00019)),
        weight=0.11,
        avg_order_value=395.0,
    ),
    ClusterSpec(
        name="Whitefield",
        mean_lat=12.9715,
        mean_lon=77.7420,
        cov=((0.00022, 0.00004), (0.00004, 0.00021)),
        weight=0.11,
        avg_order_value=470.0,
    ),
]


def build_default_dark_stores() -> pd.DataFrame:
    """Create the default 6 dark-store locations for Bengaluru.

    Noticeably, DS_01 (Koramangala), DS_02 (HSR), and DS_03 (Indiranagar/Domlur)
    sit close enough to overlap heavily, whereas Whitefield (far east) is
    intentionally left without a dedicated local store to reveal an expansion gap.
    """
    stores = [
        {
            "store_id": "DS_01",
            "name": "Koramangala Hub",
            "lat": 12.9335,
            "lon": 77.6260,
            "service_radius_km": 3.2,
        },
        {
            "store_id": "DS_02",
            "name": "HSR Sector 2 Hub",
            "lat": 12.9165,
            "lon": 77.6410,
            "service_radius_km": 3.2,
        },
        {
            "store_id": "DS_03",
            "name": "Indiranagar 100ft Hub",
            "lat": 12.9685,
            "lon": 77.6385,
            "service_radius_km": 3.0,
        },
        {
            "store_id": "DS_04",
            "name": "Bellandur ORR Hub",
            "lat": 12.9430,
            "lon": 77.6810,
            "service_radius_km": 3.5,
        },
        {
            "store_id": "DS_05",
            "name": "Jayanagar 4th Block Hub",
            "lat": 12.9270,
            "lon": 77.5845,
            "service_radius_km": 3.2,
        },
        {
            "store_id": "DS_06",
            "name": "Malleswaram West Hub",
            "lat": 13.0035,
            "lon": 77.5715,
            "service_radius_km": 3.2,
        },
    ]
    return pd.DataFrame(stores)


def _haversine_matrix_km(
    lats1: np.ndarray,
    lons1: np.ndarray,
    lats2: np.ndarray,
    lons2: np.ndarray,
) -> np.ndarray:
    """Vectorized pairwise haversine distance matrix (N x M) in kilometers."""
    lat1_r = np.radians(lats1)[:, None]
    lon1_r = np.radians(lons1)[:, None]
    lat2_r = np.radians(lats2)[None, :]
    lon2_r = np.radians(lons2)[None, :]
    dlat = lat2_r - lat1_r
    dlon = lon2_r - lon1_r
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_r) * np.cos(lat2_r) * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def generate_synthetic_orders(
    n_orders: int = 20000,
    noise_fraction: float = 0.065,
    bbox: dict[str, float] | None = None,
    stores_df: pd.DataFrame | None = None,
    random_state: int = 42,
    inject_dirty_rows: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate realistic quick-commerce urban orders and dark-store metadata.

    Includes 7 neighborhood Gaussian blobs (with varied sizes/covariances and
    intentional overlap), ~6.5% uniformly scattered fringe outliers, diurnal
    timestamps, log-normal order values, distance-correlated delivery times, and
    a small set of realistic data-quality anomalies for Step 2 cleaning.
    """
    rng = np.random.default_rng(random_state)
    bbox = bbox or DEFAULT_CONFIG["bbox"]
    stores_df = stores_df.copy() if stores_df is not None else build_default_dark_stores()

    n_noise = int(round(n_orders * noise_fraction))
    n_cluster = n_orders - n_noise

    weights = np.array([c.weight for c in DEFAULT_NEIGHBORHOODS], dtype=float)
    weights /= weights.sum()
    cluster_counts = rng.multinomial(n_cluster, weights)

    lat_chunks: list[np.ndarray] = []
    lon_chunks: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []

    for spec, count in zip(DEFAULT_NEIGHBORHOODS, cluster_counts):
        cov = np.array(spec.cov, dtype=float)
        pts = rng.multivariate_normal([spec.mean_lat, spec.mean_lon], cov, size=count)
        lat_chunks.append(pts[:, 0])
        lon_chunks.append(pts[:, 1])
        vals = rng.lognormal(mean=np.log(spec.avg_order_value), sigma=0.42, size=count)
        val_chunks.append(np.clip(vals, 85.0, 3200.0))

    # Uniformly scattered outliers on city extent + fringe
    noise_lats = rng.uniform(bbox["lat_min"] + 0.002, bbox["lat_max"] - 0.002, size=n_noise)
    noise_lons = rng.uniform(bbox["lon_min"] + 0.002, bbox["lon_max"] - 0.002, size=n_noise)
    noise_vals = np.clip(rng.lognormal(mean=np.log(390.0), sigma=0.50, size=n_noise), 85.0, 3200.0)

    lats = np.concatenate([*lat_chunks, noise_lats])
    lons = np.concatenate([*lon_chunks, noise_lons])
    order_values = np.round(np.concatenate([*val_chunks, noise_vals]), 2)

    # Shuffle order rows uniformly
    perm = rng.permutation(n_orders)
    lats = np.clip(lats[perm], bbox["lat_min"] + 0.0005, bbox["lat_max"] - 0.0005)
    lons = np.clip(lons[perm], bbox["lon_min"] + 0.0005, bbox["lon_max"] - 0.0005)
    order_values = order_values[perm]

    # Realistic 30-day timestamps with morning (8-11) & evening (18-22) peaks
    hour_probs = np.array(
        [
            0.010, 0.006, 0.004, 0.004, 0.006, 0.012,
            0.025, 0.052, 0.075, 0.080, 0.068, 0.055,
            0.050, 0.045, 0.038, 0.040, 0.050, 0.068,
            0.088, 0.095, 0.068, 0.035, 0.016, 0.010,
        ]
    )
    hour_probs /= hour_probs.sum()
    base_date = pd.Timestamp("2026-10-01 00:00:00")
    day_offsets = rng.integers(0, 30, size=n_orders)
    hours = rng.choice(24, size=n_orders, p=hour_probs)
    minutes = rng.integers(0, 60, size=n_orders)
    seconds = rng.integers(0, 60, size=n_orders)
    timestamps = (
        base_date
        + pd.to_timedelta(day_offsets, unit="D")
        + pd.to_timedelta(hours, unit="h")
        + pd.to_timedelta(minutes, unit="m")
        + pd.to_timedelta(seconds, unit="s")
    )

    # Assign nearest dark store and distance-correlated delivery time
    dist_mat = _haversine_matrix_km(
        lats, lons, stores_df["lat"].to_numpy(), stores_df["lon"].to_numpy()
    )
    nearest_idx = np.argmin(dist_mat, axis=1)
    nearest_dist = dist_mat[np.arange(n_orders), nearest_idx]
    assigned_store_id = stores_df["store_id"].to_numpy()[nearest_idx]

    delivery_time_min = np.round(
        np.clip(
            6.5 + 3.2 * nearest_dist + rng.normal(0.0, 2.2, size=n_orders),
            5.0,
            55.0,
        ),
        1,
    )

    df = pd.DataFrame(
        {
            "order_id": [f"ORD_{i + 1:06d}" for i in range(n_orders)],
            "timestamp": timestamps,
            "latitude": np.round(lats, 6),
            "longitude": np.round(lons, 6),
            "order_value": order_values,
            "delivery_time_min": delivery_time_min,
            "assigned_store_id": assigned_store_id,
        }
    )

    if inject_dirty_rows:
        # Inject ~95 realistic anomalies (missing values, duplicates, out-of-bounds)
        # so Step 2 cleaning demonstrably catches and repairs/drops them.
        missing_idx = rng.choice(len(df), size=30, replace=False)
        df.loc[missing_idx[:12], "latitude"] = np.nan
        df.loc[missing_idx[12:22], "order_value"] = np.nan
        df.loc[missing_idx[22:], "delivery_time_min"] = np.nan

        oob_rows = pd.DataFrame(
            {
                "order_id": [f"ORD_OOB_{i:03d}" for i in range(25)],
                "timestamp": timestamps[:25],
                "latitude": np.concatenate(
                    [
                        rng.uniform(13.15, 13.35, 10),
                        rng.uniform(12.60, 12.78, 10),
                        np.array([95.0, -91.2, 0.0, 12.95, 12.96]),
                    ]
                ),
                "longitude": np.concatenate(
                    [
                        rng.uniform(77.50, 77.70, 10),
                        rng.uniform(77.82, 77.95, 10),
                        np.array([77.60, 77.60, 0.0, 185.0, -190.0]),
                    ]
                ),
                "order_value": rng.uniform(150.0, 700.0, 25).round(2),
                "delivery_time_min": rng.uniform(15.0, 45.0, 25).round(1),
                "assigned_store_id": stores_df["store_id"].iloc[0],
            }
        )
        dup_rows = df.iloc[:35].copy()
        df = pd.concat([df, oob_rows, dup_rows], ignore_index=True)

    return df, stores_df


def load_or_generate_data(
    data_dir: str | Path = "data",
    config: dict[str, Any] | None = None,
    force_regenerate: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Load real or cached orders & dark-store CSVs, or generate synthetic data."""
    cfg = config or DEFAULT_CONFIG
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)
    orders_file = data_path / "orders.csv"
    stores_file = data_path / "dark_stores.csv"
    configured_stores = cfg.get("dark_stores")
    configured_stores_df = (
        pd.DataFrame(configured_stores) if configured_stores is not None else None
    )

    required_cols = {
        "order_id",
        "timestamp",
        "latitude",
        "longitude",
        "order_value",
        "delivery_time_min",
        "assigned_store_id",
    }

    if orders_file.exists() and not force_regenerate:
        orders_df = pd.read_csv(orders_file)
        missing_cols = required_cols - set(orders_df.columns)
        if missing_cols:
            raise ValueError(f"Existing {orders_file} is missing required columns: {missing_cols}")
        if stores_file.exists():
            stores_df = pd.read_csv(stores_file)
        else:
            stores_df = (
                configured_stores_df.copy()
                if configured_stores_df is not None
                else build_default_dark_stores()
            )
            stores_df.to_csv(stores_file, index=False)
        return orders_df, stores_df, "loaded"

    if stores_file.exists():
        configured_stores_df = pd.read_csv(stores_file)

    orders_df, stores_df = generate_synthetic_orders(
        n_orders=int(cfg["n_orders"]),
        noise_fraction=float(cfg["noise_fraction"]),
        bbox=cfg["bbox"],
        stores_df=configured_stores_df,
        random_state=int(cfg["random_state"]),
        inject_dirty_rows=True,
    )
    orders_df.to_csv(orders_file, index=False)
    stores_df.to_csv(stores_file, index=False)
    return orders_df, stores_df, "generated"


def clean_orders_data(
    orders_df: pd.DataFrame,
    bbox: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean orders dataset: parse timestamps, drop duplicates, handle nulls & invalid coords."""
    bbox = bbox or DEFAULT_CONFIG["bbox"]
    df = orders_df.copy()
    report: dict[str, int] = {"raw_rows": int(len(df))}

    # 1. Deduplicate by order_id (and exact duplicate rows)
    before = len(df)
    df = df.drop_duplicates(subset=["order_id"], keep="first")
    report["duplicates_dropped"] = int(before - len(df))

    # 2. Drop rows missing essential coordinates or timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["order_id", "timestamp", "latitude", "longitude"])
    report["missing_coords_or_ts_dropped"] = int(before - len(df))

    # 3. Filter invalid geographic coordinates and out-of-bounding-box coordinates
    valid_global = df["latitude"].between(-90.0, 90.0) & df["longitude"].between(-180.0, 180.0)
    in_bbox = (
        df["latitude"].between(bbox["lat_min"], bbox["lat_max"])
        & df["longitude"].between(bbox["lon_min"], bbox["lon_max"])
    )
    before = len(df)
    df = df[valid_global & in_bbox].copy()
    report["out_of_bounds_dropped"] = int(before - len(df))

    # 4. Impute remaining missing numeric values (order_value, delivery_time_min) with median
    imputed_vals = 0
    for col in ("order_value", "delivery_time_min"):
        n_na = int(df[col].isna().sum())
        if n_na > 0:
            df[col] = df[col].fillna(df[col].median())
            imputed_vals += n_na
    report["numeric_values_imputed"] = imputed_vals

    # 5. Drop non-positive order values or delivery times if any
    before = len(df)
    df = df[(df["order_value"] > 0) & (df["delivery_time_min"] > 0)].copy()
    report["non_positive_dropped"] = int(before - len(df))

    # 6. Temporal helper columns
    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.day_name()
    df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5
    df = df.reset_index(drop=True)
    report["clean_rows"] = int(len(df))

    # Sanity assertions
    assert df[["order_id", "timestamp", "latitude", "longitude", "order_value", "delivery_time_min"]].isna().sum().sum() == 0
    assert df["order_id"].is_unique

    return df, report
