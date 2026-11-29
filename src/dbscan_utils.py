"""DBSCAN density-based hotspot discovery, k-distance elbow detection, and fringe flagging."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial import ConvexHull
from sklearn.cluster import DBSCAN
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.neighbors import NearestNeighbors

from .metrics import EARTH_RADIUS_KM, haversine_distance_km

try:
    from kneed import KneeLocator
except ImportError:
    KneeLocator = None


def compute_k_distances(
    coords_rad: np.ndarray,
    k: int = 20,
) -> tuple[np.ndarray, float]:
    """Compute sorted k-th nearest-neighbor distances (km) and detect elbow eps.

    Uses NearestNeighbors with metric='haversine' on [lat, lon] in radians.
    """
    nn = NearestNeighbors(n_neighbors=k, metric="haversine", algorithm="ball_tree")
    nn.fit(coords_rad)
    distances_rad, _ = nn.kneighbors(coords_rad)
    kth_dist_km = np.sort(distances_rad[:, -1] * EARTH_RADIUS_KM)

    x_idx = np.arange(len(kth_dist_km))
    elbow_km: float | None = None
    if KneeLocator is not None:
        try:
            kl = KneeLocator(x_idx, kth_dist_km, curve="convex", direction="increasing", S=1.0)
            if kl.knee is not None:
                elbow_km = float(kth_dist_km[kl.knee])
        except (ValueError, RuntimeError):
            elbow_km = None

    if elbow_km is None or elbow_km <= 0.0:
        # Geometric fallback: point farthest from the chord connecting endpoints
        p0 = np.array([0.0, kth_dist_km[0]])
        p1 = np.array([float(len(kth_dist_km) - 1), kth_dist_km[-1]])
        vec = p1 - p0
        vec_norm = vec / (np.linalg.norm(vec) + 1e-12)
        pts = np.column_stack([x_idx.astype(float), kth_dist_km])
        proj = (pts - p0) @ vec_norm
        perp = pts - (p0 + np.outer(proj, vec_norm))
        knee_idx = int(np.argmax(np.linalg.norm(perp, axis=1)))
        elbow_km = float(kth_dist_km[knee_idx])

    return kth_dist_km, round(elbow_km, 4)


def grid_search_dbscan(
    coords_rad: np.ndarray,
    xy_km: np.ndarray,
    eps_km_list: list[float],
    min_samples_list: list[int],
    sample_size: int = 4000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Grid search DBSCAN over eps (km) and min_samples using haversine metric."""
    rng = np.random.default_rng(random_state)
    rows: list[dict[str, float | int]] = []

    for eps_km in eps_km_list:
        eps_rad = float(eps_km) / EARTH_RADIUS_KM
        for min_samples in min_samples_list:
            model = DBSCAN(
                eps=eps_rad,
                min_samples=int(min_samples),
                metric="haversine",
                algorithm="ball_tree",
            )
            labels = model.fit_predict(coords_rad)
            non_noise_mask = labels != -1
            unique_clusters = set(labels[non_noise_mask])
            n_clusters = len(unique_clusters)
            noise_pct = float((~non_noise_mask).mean() * 100.0)

            sil = np.nan
            dbi = np.nan
            if n_clusters >= 2 and non_noise_mask.sum() >= 50:
                valid_idx = np.flatnonzero(non_noise_mask)
                if len(valid_idx) > sample_size:
                    sel = rng.choice(valid_idx, size=sample_size, replace=False)
                else:
                    sel = valid_idx
                sel_labels = labels[sel]
                if len(set(sel_labels)) >= 2:
                    sil = float(silhouette_score(xy_km[sel], sel_labels, metric="euclidean"))
                    dbi = float(davies_bouldin_score(xy_km[sel], sel_labels))

            rows.append(
                {
                    "eps_km": float(eps_km),
                    "min_samples": int(min_samples),
                    "n_clusters": int(n_clusters),
                    "noise_pct": round(noise_pct, 2),
                    "silhouette": round(sil, 4) if not np.isnan(sil) else np.nan,
                    "davies_bouldin": round(dbi, 4) if not np.isnan(dbi) else np.nan,
                }
            )

    return pd.DataFrame(rows)


def fit_final_dbscan(
    df: pd.DataFrame,
    coords_rad: np.ndarray,
    xy_km: np.ndarray,
    eps_km: float,
    min_samples: int,
) -> tuple[pd.DataFrame, pd.DataFrame, DBSCAN]:
    """Fit final DBSCAN model, assign core/border/noise roles, and summarize clusters."""
    model = DBSCAN(
        eps=float(eps_km) / EARTH_RADIUS_KM,
        min_samples=int(min_samples),
        metric="haversine",
        algorithm="ball_tree",
    )
    labels = model.fit_predict(coords_rad)
    core_mask = np.zeros(len(df), dtype=bool)
    core_mask[model.core_sample_indices_] = True

    roles = np.where(labels == -1, "noise", np.where(core_mask, "core", "border"))

    out_df = df.copy()
    out_df["dbscan_label"] = labels
    out_df["dbscan_role"] = roles

    cluster_rows: list[dict[str, float | int]] = []
    for cid in sorted(c for c in np.unique(labels) if c != -1):
        mask = labels == cid
        pts_xy = xy_km[mask]
        count = int(mask.sum())
        centroid_lat = float(out_df.loc[mask, "latitude"].mean())
        centroid_lon = float(out_df.loc[mask, "longitude"].mean())
        if count >= 4:
            try:
                area_km2 = float(ConvexHull(pts_xy).volume)  # 2D ConvexHull .volume is area
            except Exception:
                area_km2 = float(np.pi * np.std(pts_xy[:, 0]) * np.std(pts_xy[:, 1]))
        else:
            area_km2 = 0.01
        area_km2 = max(area_km2, 0.01)
        cluster_rows.append(
            {
                "cluster_id": int(cid),
                "order_count": count,
                "share_pct": round(count / len(df) * 100.0, 2),
                "core_count": int((mask & core_mask).sum()),
                "border_count": int((mask & ~core_mask).sum()),
                "centroid_lat": round(centroid_lat, 6),
                "centroid_lon": round(centroid_lon, 6),
                "area_km2": round(area_km2, 3),
                "density_orders_per_km2": round(count / area_km2, 2),
                "total_revenue": round(float(out_df.loc[mask, "order_value"].sum()), 2),
            }
        )

    summary_df = pd.DataFrame(cluster_rows).sort_values("order_count", ascending=False).reset_index(drop=True)
    return out_df, summary_df, model


def flag_fringe_orders(
    df: pd.DataFrame,
    stores_df: pd.DataFrame,
    fringe_distance_km: float = 3.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag unserviceable fringe orders: DBSCAN noise AND > X km from any dark store."""
    out_df = df.copy()
    order_coords = out_df[["latitude", "longitude"]].to_numpy()
    store_coords = stores_df[["lat", "lon"]].to_numpy()

    dist_to_stores = haversine_distance_km(order_coords, store_coords)
    nearest_idx = np.argmin(dist_to_stores, axis=1)
    nearest_dist = dist_to_stores[np.arange(len(out_df)), nearest_idx]

    out_df["nearest_store_id"] = stores_df["store_id"].to_numpy()[nearest_idx]
    out_df["nearest_store_dist_km"] = np.round(nearest_dist, 3)

    radii = stores_df["service_radius_km"].to_numpy()[None, :]
    outside_all_radii = np.all(dist_to_stores > radii, axis=1)
    out_df["outside_all_store_radii"] = outside_all_radii

    is_noise = out_df["dbscan_label"] == -1
    out_df["is_fringe"] = is_noise & (out_df["nearest_store_dist_km"] > float(fringe_distance_km))

    fringe_df = out_df[out_df["is_fringe"]].copy().reset_index(drop=True)
    return out_df, fringe_df
