"""Gaussian Mixture Model (from-scratch EM + sklearn) & dark-store cannibalization analytics."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.cluster import kmeans_plusplus
from sklearn.mixture import GaussianMixture

from .metrics import project_to_utm_km


class ScratchGMM2D:
    """Minimal from-scratch 2D Gaussian Mixture Model trained with EM in log-space."""

    def __init__(
        self,
        n_components: int = 7,
        max_iter: int = 20,
        tol: float = 1e-4,
        reg_covar: float = 1e-5,
        random_state: int = 42,
    ) -> None:
        self.n_components = int(n_components)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.reg_covar = float(reg_covar)
        self.random_state = int(random_state)

        self.weights_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.covariances_: np.ndarray | None = None
        self.log_likelihood_history_: list[float] = []
        self.converged_: bool = False

    def _initialize(self, X: np.ndarray) -> None:
        n_samples, n_features = X.shape
        centers, _ = kmeans_plusplus(X, n_clusters=self.n_components, random_state=self.random_state)
        self.means_ = centers.copy()
        self.weights_ = np.full(self.n_components, 1.0 / self.n_components, dtype=float)
        emp_var = np.var(X, axis=0) + self.reg_covar
        self.covariances_ = np.array([np.diag(emp_var) for _ in range(self.n_components)], dtype=float)

    def _estimate_weighted_log_prob(self, X: np.ndarray) -> np.ndarray:
        n_samples, n_features = X.shape
        weighted_log_prob = np.empty((n_samples, self.n_components), dtype=float)
        eye = np.eye(n_features, dtype=float)

        for k in range(self.n_components):
            cov = self.covariances_[k] + self.reg_covar * eye
            sign, logdet = np.linalg.slogdet(cov)
            if sign <= 0:
                cov = cov + 1e-3 * eye
                _, logdet = np.linalg.slogdet(cov)
            inv_cov = np.linalg.inv(cov)
            diff = X - self.means_[k]
            mahal = np.einsum("ni,ij,nj->n", diff, inv_cov, diff)
            log_gauss = -0.5 * (n_features * np.log(2.0 * np.pi) + logdet + mahal)
            weighted_log_prob[:, k] = np.log(self.weights_[k] + 1e-16) + log_gauss
        return weighted_log_prob

    def fit(self, X: np.ndarray) -> "ScratchGMM2D":
        X = np.asarray(X, dtype=float)
        n_samples, n_features = X.shape
        self._initialize(X)
        self.log_likelihood_history_ = []
        self.converged_ = False
        eye = np.eye(n_features, dtype=float)

        prev_ll = -np.inf
        for _ in range(self.max_iter):
            # E-step: compute log-responsibilities via log-sum-exp
            weighted_log_prob = self._estimate_weighted_log_prob(X)
            log_prob_norm = logsumexp(weighted_log_prob, axis=1)
            avg_ll = float(np.mean(log_prob_norm))
            self.log_likelihood_history_.append(avg_ll)

            log_resp = weighted_log_prob - log_prob_norm[:, None]
            resp = np.exp(log_resp)

            # M-step: update weights, means, and covariances
            nk = resp.sum(axis=0) + 1e-12
            self.weights_ = nk / n_samples
            self.means_ = (resp.T @ X) / nk[:, None]

            new_covs = np.empty((self.n_components, n_features, n_features), dtype=float)
            for k in range(self.n_components):
                diff = X - self.means_[k]
                weighted_diff = diff * resp[:, k : k + 1]
                new_covs[k] = (weighted_diff.T @ diff) / nk[k] + self.reg_covar * eye
            self.covariances_ = new_covs

            if abs(avg_ll - prev_ll) < self.tol:
                self.converged_ = True
                break
            prev_ll = avg_ll

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        weighted_log_prob = self._estimate_weighted_log_prob(np.asarray(X, dtype=float))
        log_prob_norm = logsumexp(weighted_log_prob, axis=1, keepdims=True)
        return np.exp(weighted_log_prob - log_prob_norm)


def select_gmm_model(
    X: np.ndarray,
    n_components_range: list[int],
    covariance_types: list[str],
    n_init: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, dict[tuple[int, str], GaussianMixture]]:
    """Grid search GMM over n_components and covariance_type, tracking BIC and AIC."""
    rows: list[dict[str, float | int | str | bool]] = []
    models: dict[tuple[int, str], GaussianMixture] = {}

    for cov_type in covariance_types:
        for k in n_components_range:
            gmm = GaussianMixture(
                n_components=int(k),
                covariance_type=cov_type,
                n_init=int(n_init),
                init_params="k-means++",
                max_iter=300,
                reg_covar=1e-5,
                random_state=int(random_state),
            )
            gmm.fit(X)
            models[(int(k), cov_type)] = gmm
            rows.append(
                {
                    "n_components": int(k),
                    "covariance_type": cov_type,
                    "bic": round(float(gmm.bic(X)), 2),
                    "aic": round(float(gmm.aic(X)), 2),
                    "lower_bound": round(float(gmm.lower_bound_), 6),
                    "n_iter": int(gmm.n_iter_),
                    "converged": bool(gmm.converged_),
                }
            )

    results_df = pd.DataFrame(rows).sort_values("bic", ascending=True).reset_index(drop=True)
    return results_df, models


def extract_full_covariances(gmm: GaussianMixture) -> np.ndarray:
    """Return (K, D, D) full covariance matrices regardless of GMM covariance_type."""
    k = gmm.n_components
    d = gmm.means_.shape[1]
    ctype = gmm.covariance_type
    if ctype == "full":
        return gmm.covariances_.copy()
    if ctype == "tied":
        return np.broadcast_to(gmm.covariances_[None, :, :], (k, d, d)).copy()
    if ctype == "diag":
        return np.array([np.diag(gmm.covariances_[i]) for i in range(k)], dtype=float)
    if ctype == "spherical":
        return np.array([gmm.covariances_[i] * np.eye(d) for i in range(k)], dtype=float)
    raise ValueError(f"Unsupported covariance_type: {ctype}")


def compute_soft_assignments(
    df: pd.DataFrame,
    gmm: GaussianMixture,
    X: np.ndarray,
    top_prob_max: float = 0.70,
    second_prob_min: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute GMM posterior probabilities, entropy, and ambiguous overlap zone pairs."""
    proba = gmm.predict_proba(X)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6), "GMM probabilities must sum to 1"

    n_comp = proba.shape[1]
    out_df = df.copy()
    for k in range(n_comp):
        out_df[f"p_zone_{k}"] = np.round(proba[:, k], 6)

    order_idx = np.argsort(proba, axis=1)[:, ::-1]
    top1_zone = order_idx[:, 0]
    top2_zone = order_idx[:, 1] if n_comp >= 2 else np.zeros(len(out_df), dtype=int)

    rows = np.arange(len(out_df))
    max_prob = proba[rows, top1_zone]
    second_prob = proba[rows, top2_zone] if n_comp >= 2 else np.zeros(len(out_df))
    entropy = -np.sum(proba * np.log(np.clip(proba, 1e-12, 1.0)), axis=1)

    is_ambiguous = (max_prob < float(top_prob_max)) | (second_prob > float(second_prob_min))

    out_df["gmm_label"] = top1_zone
    out_df["top1_zone"] = top1_zone
    out_df["top2_zone"] = top2_zone
    out_df["max_prob"] = np.round(max_prob, 6)
    out_df["second_prob"] = np.round(second_prob, 6)
    out_df["assignment_entropy"] = np.round(entropy, 6)
    out_df["is_ambiguous"] = is_ambiguous

    # Ambiguous order breakdown per unordered zone pair
    pair_rows: list[dict[str, float | int | str]] = []
    amb_df = out_df[out_df["is_ambiguous"]].copy()
    if len(amb_df) > 0 and n_comp >= 2:
        z_a = np.minimum(amb_df["top1_zone"], amb_df["top2_zone"])
        z_b = np.maximum(amb_df["top1_zone"], amb_df["top2_zone"])
        amb_df["pair_key"] = [f"Zone {a} - Zone {b}" for a, b in zip(z_a, z_b)]
        total_orders = len(out_df)
        for pair_key, grp in amb_df.groupby("pair_key"):
            pair_rows.append(
                {
                    "zone_pair": pair_key,
                    "ambiguous_orders": int(len(grp)),
                    "pct_of_all_orders": round(len(grp) / total_orders * 100.0, 3),
                    "pct_of_ambiguous_orders": round(len(grp) / len(amb_df) * 100.0, 2),
                    "revenue_in_overlap": round(float(grp["order_value"].sum()), 2),
                }
            )
    pair_ambiguity_df = (
        pd.DataFrame(pair_rows).sort_values("ambiguous_orders", ascending=False).reset_index(drop=True)
        if pair_rows
        else pd.DataFrame(columns=["zone_pair", "ambiguous_orders", "pct_of_all_orders", "pct_of_ambiguous_orders", "revenue_in_overlap"])
    )
    return out_df, pair_ambiguity_df


def compute_bhattacharyya_matrix(means: np.ndarray, covs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute pairwise Bhattacharyya distance and overlap coefficient exp(-D_B) in [0, 1]."""
    k = means.shape[0]
    db = np.zeros((k, k), dtype=float)
    for i in range(k):
        for j in range(i + 1, k):
            diff = means[i] - means[j]
            sigma = 0.5 * (covs[i] + covs[j])
            inv_sigma = np.linalg.inv(sigma)
            _, logdet_s = np.linalg.slogdet(sigma)
            _, logdet_i = np.linalg.slogdet(covs[i])
            _, logdet_j = np.linalg.slogdet(covs[j])
            term1 = 0.125 * float(diff.T @ inv_sigma @ diff)
            term2 = 0.5 * (logdet_s - 0.5 * (logdet_i + logdet_j))
            val = max(0.0, term1 + term2)
            db[i, j] = db[j, i] = val
    bc = np.exp(-db)
    return db, bc


def compute_kl_divergence_matrix(means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    """Compute symmetric KL divergence between all pairs of multivariate Gaussians."""
    k, d = means.shape
    kl_sym = np.zeros((k, k), dtype=float)

    def _kl(m1: np.ndarray, c1: np.ndarray, m2: np.ndarray, c2: np.ndarray) -> float:
        inv_c2 = np.linalg.inv(c2)
        _, ld1 = np.linalg.slogdet(c1)
        _, ld2 = np.linalg.slogdet(c2)
        diff = m2 - m1
        return max(0.0, 0.5 * (np.trace(inv_c2 @ c1) + float(diff.T @ inv_c2 @ diff) - d + (ld2 - ld1)))

    for i in range(k):
        for j in range(i + 1, k):
            val = 0.5 * (_kl(means[i], covs[i], means[j], covs[j]) + _kl(means[j], covs[j], means[i], covs[i]))
            kl_sym[i, j] = kl_sym[j, i] = val
    return kl_sym


def map_stores_to_zones(
    stores_df: pd.DataFrame,
    gmm: GaussianMixture,
    origin_km: tuple[float, float],
    epsg: str = "EPSG:32643",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Evaluate GMM responsibilities & log-density at dark-store coordinates."""
    store_xy_km, _ = project_to_utm_km(
        stores_df["lat"].to_numpy(),
        stores_df["lon"].to_numpy(),
        epsg=epsg,
        origin=origin_km,
    )
    store_proba = gmm.predict_proba(store_xy_km)
    store_log_density = gmm.score_samples(store_xy_km)

    dist_to_means = np.linalg.norm(store_xy_km[:, None, :] - gmm.means_[None, :, :], axis=2)

    rows: list[dict[str, object]] = []
    for idx, row in stores_df.iterrows():
        p_vec = store_proba[idx]
        d_vec = dist_to_means[idx]
        primary_zone = int(np.argmax(p_vec))
        nearest_mean_zone = int(np.argmin(d_vec))
        secondary = [f"Zone {z} ({p_vec[z]:.2f})" for z in np.argsort(p_vec)[::-1] if z != primary_zone and p_vec[z] >= 0.10]
        rows.append(
            {
                "store_id": row["store_id"],
                "name": row["name"],
                "x_km": round(float(store_xy_km[idx, 0]), 3),
                "y_km": round(float(store_xy_km[idx, 1]), 3),
                "primary_zone": primary_zone,
                "primary_zone_prob": round(float(p_vec[primary_zone]), 4),
                "nearest_mean_zone": nearest_mean_zone,
                "dist_to_primary_mean_km": round(float(d_vec[primary_zone]), 3),
                "dist_to_nearest_mean_km": round(float(d_vec[nearest_mean_zone]), 3),
                "log_density": round(float(store_log_density[idx]), 4),
                "secondary_zones": ", ".join(secondary) if secondary else "None",
            }
        )

    return pd.DataFrame(rows), store_proba


def compute_overlap_and_cannibalization(
    assigned_df: pd.DataFrame,
    gmm: GaussianMixture,
    stores_df: pd.DataFrame,
    store_zone_df: pd.DataFrame,
    store_proba: np.ndarray,
    origin_km: tuple[float, float],
    epsg: str = "EPSG:32643",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Quantify zone overlap and dark-store pair cannibalization metrics."""
    k = gmm.n_components
    p_cols = [f"p_zone_{i}" for i in range(k)]
    P = assigned_df[p_cols].to_numpy()
    values = assigned_df["order_value"].to_numpy()

    # Zone x Zone expected shared orders matrix: O_ij = sum_n p_{ni} * p_{nj}
    overlap_mat = P.T @ P
    overlap_df = pd.DataFrame(
        np.round(overlap_mat, 2),
        index=[f"Zone_{i}" for i in range(k)],
        columns=[f"Zone_{i}" for i in range(k)],
    )

    covs = extract_full_covariances(gmm)
    db_mat, bc_mat = compute_bhattacharyya_matrix(gmm.means_, covs)
    kl_mat = compute_kl_divergence_matrix(gmm.means_, covs)

    # Map order zone probabilities onto stores via a soft store-affinity kernel
    # Combine GMM component overlap with store physical proximity (Gaussian kernel over service radius)
    store_xy_km, _ = project_to_utm_km(
        stores_df["lat"].to_numpy(),
        stores_df["lon"].to_numpy(),
        epsg=epsg,
        origin=origin_km,
    )
    order_xy_km, _ = project_to_utm_km(
        assigned_df["latitude"].to_numpy(),
        assigned_df["longitude"].to_numpy(),
        epsg=epsg,
        origin=origin_km,
    )

    # Order-to-store effective catchment weight based on service radius & GMM store affinity
    dist_os = np.linalg.norm(order_xy_km[:, None, :] - store_xy_km[None, :, :], axis=2)
    radii = stores_df["service_radius_km"].to_numpy()[None, :]
    # Soft spatial reach within/around service radius + GMM zone responsibility affinity
    spatial_reach = np.exp(-0.5 * (dist_os / (0.65 * radii)) ** 2)
    zone_reach = P @ store_proba.T
    store_affinity = 0.5 * spatial_reach + 0.5 * zone_reach
    store_affinity_norm = store_affinity / np.clip(store_affinity.sum(axis=1, keepdims=True), 1e-12, None)

    n_stores = len(stores_df)
    store_pairs: list[dict[str, object]] = []
    for i in range(n_stores):
        for j in range(i + 1, n_stores):
            zi = int(store_zone_df.loc[i, "primary_zone"])
            zj = int(store_zone_df.loc[j, "primary_zone"])
            inter_store_dist = float(np.linalg.norm(store_xy_km[i] - store_xy_km[j]))
            sum_radii = float(stores_df.loc[i, "service_radius_km"] + stores_df.loc[j, "service_radius_km"])

            # Expected shared orders: orders with strong dual affinity to both stores i and j
            # Weight = 2 * min(w_i, w_j) or geometric/product overlap scaled by dual coverage
            dual_weight = 2.0 * np.sqrt(store_affinity_norm[:, i] * store_affinity_norm[:, j])
            # Also count ambiguous orders whose assigned_store or nearest zones map to these stores
            in_both_radii = (dist_os[:, i] <= stores_df.loc[i, "service_radius_km"]) & (
                dist_os[:, j] <= stores_df.loc[j, "service_radius_km"]
            )
            shared_orders = float(np.sum(dual_weight * in_both_radii + 0.35 * dual_weight * (~in_both_radii)))
            vol_at_risk = float(np.sum(2.0 * np.minimum(store_affinity_norm[:, i], store_affinity_norm[:, j])))
            rev_at_risk = float(np.sum(2.0 * np.minimum(store_affinity_norm[:, i], store_affinity_norm[:, j]) * values))

            store_orders_i = float((assigned_df["assigned_store_id"] == stores_df.loc[i, "store_id"]).sum())
            store_orders_j = float((assigned_df["assigned_store_id"] == stores_df.loc[j, "store_id"]).sum())
            min_store_orders = max(min(store_orders_i, store_orders_j), 1.0)
            overlap_share_pct = min(100.0, vol_at_risk / min_store_orders * 100.0)

            bhatt_overlap = float(bc_mat[zi, zj])
            kl_sym = float(kl_mat[zi, zj])

            # Normalized Cannibalization Index in [0, 1] combining:
            # 1) radius overlap ratio, 2) order-volume overlap share, 3) analytical Bhattacharyya overlap
            radius_overlap_ratio = max(0.0, min(1.0, (sum_radii - inter_store_dist) / sum_radii))
            vol_ratio = min(1.0, vol_at_risk / min_store_orders)
            cannib_index = float(np.clip(0.45 * vol_ratio + 0.35 * radius_overlap_ratio + 0.20 * bhatt_overlap, 0.0, 1.0))

            if cannib_index >= 0.45:
                rec = "High Cannibalization — Merge or Relocate"
            elif cannib_index >= 0.25:
                rec = "Moderate Overlap — Resize Radius / Rebalance"
            else:
                rec = "Low Overlap — Healthy Separation"

            store_pairs.append(
                {
                    "store_a": stores_df.loc[i, "store_id"],
                    "store_a_name": stores_df.loc[i, "name"],
                    "store_b": stores_df.loc[j, "store_id"],
                    "store_b_name": stores_df.loc[j, "name"],
                    "zone_a": zi,
                    "zone_b": zj,
                    "inter_store_dist_km": round(inter_store_dist, 3),
                    "orders_in_both_radii": int(in_both_radii.sum()),
                    "overlap_order_share_pct": round(overlap_share_pct, 2),
                    "order_volume_at_risk": round(vol_at_risk, 1),
                    "revenue_at_risk": round(rev_at_risk, 2),
                    "bhattacharyya_overlap": round(bhatt_overlap, 4),
                    "symmetric_kl": round(kl_sym, 4),
                    "cannibalization_index": round(cannib_index, 4),
                    "recommendation": rec,
                }
            )

    cannib_df = (
        pd.DataFrame(store_pairs)
        .sort_values("cannibalization_index", ascending=False)
        .reset_index(drop=True)
    )

    # Identify under-served high-density GMM zones (expansion candidates)
    zone_rows: list[dict[str, object]] = []
    for z in range(k):
        z_mask = assigned_df["gmm_label"] == z
        z_mean = gmm.means_[z]
        dists = np.linalg.norm(store_xy_km - z_mean[None, :], axis=1)
        nearest_s_idx = int(np.argmin(dists))
        nearest_s_dist = float(dists[nearest_s_idx])
        zone_orders = int(z_mask.sum())
        zone_rev = float(assigned_df.loc[z_mask, "order_value"].sum())
        avg_deliv = float(assigned_df.loc[z_mask, "delivery_time_min"].mean()) if zone_orders > 0 else np.nan
        expansion_flag = nearest_s_dist > float(stores_df.loc[nearest_s_idx, "service_radius_km"]) and zone_orders >= 800
        zone_rows.append(
            {
                "zone_id": z,
                "assigned_orders": zone_orders,
                "expected_orders": round(float(P[:, z].sum()), 1),
                "zone_revenue": round(zone_rev, 2),
                "avg_delivery_time_min": round(avg_deliv, 2) if not np.isnan(avg_deliv) else np.nan,
                "nearest_store_id": stores_df.loc[nearest_s_idx, "store_id"],
                "dist_to_nearest_store_km": round(nearest_s_dist, 3),
                "expansion_candidate": bool(expansion_flag),
            }
        )
    zone_coverage_df = pd.DataFrame(zone_rows).sort_values("dist_to_nearest_store_km", ascending=False).reset_index(drop=True)

    return overlap_df, cannib_df, zone_coverage_df, pd.DataFrame(np.round(bc_mat, 4), index=overlap_df.index, columns=overlap_df.columns)
