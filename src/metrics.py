"""Spatial similarity, coordinate projection, and distance distortion metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from pyproj import Transformer
from sklearn.metrics.pairwise import haversine_distances

EARTH_RADIUS_KM = 6371.0088


def latlon_to_radians(coords_deg: np.ndarray) -> np.ndarray:
    """Convert (N, 2) array of [lat, lon] in degrees to radians."""
    return np.radians(np.asarray(coords_deg, dtype=float))


def project_to_utm_km(
    lats: np.ndarray,
    lons: np.ndarray,
    epsg: str = "EPSG:32643",
    origin: tuple[float, float] | None = None,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Project WGS84 (lat, lon) to UTM coordinates in kilometers relative to origin.

    Returns (xy_km, (origin_easting_km, origin_northing_km)) so downstream
    clustering operates on centered, interpretable kilometer coordinates.
    """
    transformer = Transformer.from_crs("EPSG:4326", epsg, always_xy=True)
    easting_m, northing_m = transformer.transform(np.asarray(lons, dtype=float), np.asarray(lats, dtype=float))
    easting_km = np.asarray(easting_m, dtype=float) / 1000.0
    northing_km = np.asarray(northing_m, dtype=float) / 1000.0

    if origin is None:
        origin = (float(np.mean(easting_km)), float(np.mean(northing_km)))

    x_km = easting_km - origin[0]
    y_km = northing_km - origin[1]
    return np.column_stack([x_km, y_km]), origin


def haversine_distance_km(
    coords_a_deg: np.ndarray,
    coords_b_deg: np.ndarray | None = None,
) -> np.ndarray:
    """Compute pairwise Haversine great-circle distances in km using sklearn."""
    a_rad = latlon_to_radians(coords_a_deg)
    b_rad = a_rad if coords_b_deg is None else latlon_to_radians(coords_b_deg)
    return haversine_distances(a_rad, b_rad) * EARTH_RADIUS_KM


def euclidean_deg_distance(
    coords_a_deg: np.ndarray,
    coords_b_deg: np.ndarray | None = None,
) -> np.ndarray:
    """Compute raw Euclidean distance directly in lat/lon degrees (distorted!)."""
    a = np.asarray(coords_a_deg, dtype=float)
    b = a if coords_b_deg is None else np.asarray(coords_b_deg, dtype=float)
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def euclidean_projected_km(
    xy_a_km: np.ndarray,
    xy_b_km: np.ndarray | None = None,
) -> np.ndarray:
    """Compute pairwise Euclidean distance in projected UTM kilometers."""
    a = np.asarray(xy_a_km, dtype=float)
    b = a if xy_b_km is None else np.asarray(xy_b_km, dtype=float)
    diff = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diff ** 2, axis=-1))


def quantify_metric_distortion(
    df: pd.DataFrame,
    epsg: str = "EPSG:32643",
    sample_size: int = 800,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Compare raw degree Euclidean, Haversine, and UTM Euclidean on sampled pairs.

    Returns pair-level DataFrame (upper-triangular sample pairs) and summary stats
    quantifying naive degree-scaling error (~111.32 km/deg isotropic assumption).
    """
    rng = np.random.default_rng(random_state)
    n = min(sample_size, len(df))
    idx = rng.choice(len(df), size=n, replace=False)
    sample = df.iloc[idx]

    coords_deg = sample[["latitude", "longitude"]].to_numpy()
    xy_km, _ = project_to_utm_km(sample["latitude"].to_numpy(), sample["longitude"].to_numpy(), epsg=epsg)

    d_hav = haversine_distance_km(coords_deg)
    d_utm = euclidean_projected_km(xy_km)
    d_deg = euclidean_deg_distance(coords_deg)
    # Naive isotropic conversion (111.32 km/deg ignores cos(lat) meridian convergence)
    d_deg_naive_km = d_deg * 111.32

    tri_i, tri_j = np.triu_indices(n, k=1)
    hav_vals = d_hav[tri_i, tri_j]
    utm_vals = d_utm[tri_i, tri_j]
    deg_vals = d_deg[tri_i, tri_j]
    naive_vals = d_deg_naive_km[tri_i, tri_j]

    valid = hav_vals > 0.05  # avoid division blow-up for near-identical points
    naive_rel_err_pct = np.abs(naive_vals[valid] - hav_vals[valid]) / hav_vals[valid] * 100.0
    utm_rel_err_pct = np.abs(utm_vals[valid] - hav_vals[valid]) / hav_vals[valid] * 100.0

    # Purely East-West vs North-South directional distortion ratio at sample latitude
    mean_lat_rad = np.radians(float(sample["latitude"].mean()))
    theoretical_lon_shrink = float(np.cos(mean_lat_rad))

    pairs_df = pd.DataFrame(
        {
            "haversine_km": hav_vals,
            "utm_km": utm_vals,
            "raw_deg": deg_vals,
            "naive_deg_km": naive_vals,
            "naive_abs_err_km": np.abs(naive_vals - hav_vals),
            "utm_abs_err_km": np.abs(utm_vals - hav_vals),
        }
    )

    summary = {
        "n_pairs": int(len(hav_vals)),
        "mean_haversine_km": float(np.mean(hav_vals)),
        "median_haversine_km": float(np.median(hav_vals)),
        "p90_haversine_km": float(np.percentile(hav_vals, 90)),
        "max_haversine_km": float(np.max(hav_vals)),
        "naive_deg_mean_rel_err_pct": float(np.mean(naive_rel_err_pct)),
        "naive_deg_max_rel_err_pct": float(np.max(naive_rel_err_pct)),
        "utm_mean_rel_err_pct": float(np.mean(utm_rel_err_pct)),
        "utm_max_rel_err_pct": float(np.max(utm_rel_err_pct)),
        "cos_lat_shrink_factor": theoretical_lon_shrink,
    }
    return pairs_df, summary
