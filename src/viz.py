"""Visualization suite (matplotlib/seaborn 300-dpi figures and interactive Folium maps)."""

from __future__ import annotations

from pathlib import Path

import folium
from folium.plugins import HeatMap
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from pyproj import Transformer
import seaborn as sns
from sklearn.mixture import GaussianMixture

from .gmm_utils import extract_full_covariances
from .metrics import project_to_utm_km

sns.set_theme(style="whitegrid", context="notebook")

# Colorblind-safe Okabe-Ito + extended qualitative palette
COLORBLIND_PALETTE = [
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#8C564B",  # brown
    "#17BECF",  # cyan
    "#7F7F7F",  # gray
    "#BCBD22",  # olive
    "#393B79",  # indigo
]


def _get_palette(n: int) -> list[str]:
    if n <= len(COLORBLIND_PALETTE):
        return COLORBLIND_PALETTE[:n]
    return [plt.cm.tab20(i / max(n, 1)) for i in range(n)]


def _ellipse_params_from_cov(cov_2d: np.ndarray, n_std: float) -> tuple[float, float, float]:
    """Return (width, height, angle_deg) for a 2D covariance matrix at n_std."""
    vals, vecs = np.linalg.eigh(cov_2d)
    order = vals.argsort()[::-1]
    vals, vecs = vals[order], vecs[:, order]
    angle_deg = float(np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0])))
    width, height = 2.0 * n_std * np.sqrt(np.maximum(vals, 1e-9))
    return float(width), float(height), angle_deg


def _ellipse_latlon_ring(
    mean_xy_km: np.ndarray,
    cov_2d: np.ndarray,
    n_std: float,
    origin_km: tuple[float, float],
    epsg: str,
    n_points: int = 80,
) -> list[list[float]]:
    """Generate WGS84 [lat, lon] ring for a GMM n_std covariance ellipse."""
    vals, vecs = np.linalg.eigh(cov_2d)
    vals = np.maximum(vals, 1e-9)
    theta = np.linspace(0.0, 2.0 * np.pi, n_points)
    circle = np.column_stack([np.cos(theta), np.sin(theta)])
    ell_xy_km = mean_xy_km[None, :] + (circle * (n_std * np.sqrt(vals))[None, :]) @ vecs.T
    easting_m = (ell_xy_km[:, 0] + origin_km[0]) * 1000.0
    northing_m = (ell_xy_km[:, 1] + origin_km[1]) * 1000.0
    inv_tf = Transformer.from_crs(epsg, "EPSG:4326", always_xy=True)
    lons, lats = inv_tf.transform(easting_m, northing_m)
    return [[float(la), float(lo)] for la, lo in zip(lats, lons)]


def plot_eda_overview(df: pd.DataFrame, stores_df: pd.DataFrame, fig_dir: str | Path) -> list[Path]:
    """Generate temporal/value EDA and raw spatial scatter + hexbin plots."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Temporal & Order Value distributions
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    hourly = df.groupby("hour").size()
    axes[0].bar(hourly.index, hourly.values, color="#0072B2", edgecolor="white")
    axes[0].set_title("Order Volume by Hour of Day")
    axes[0].set_xlabel("Hour of Day (0-23)")
    axes[0].set_ylabel("Order Count")
    axes[0].set_xticks(range(0, 24, 2))

    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    daily = df["day_of_week"].value_counts().reindex(day_order)
    axes[1].bar(range(7), daily.values, color="#009E73", edgecolor="white")
    axes[1].set_title("Order Volume by Day of Week")
    axes[1].set_xlabel("Day of Week")
    axes[1].set_ylabel("Order Count")
    axes[1].set_xticks(range(7))
    axes[1].set_xticklabels([d[:3] for d in day_order])

    sns.histplot(df["order_value"], bins=45, kde=True, ax=axes[2], color="#D55E00")
    axes[2].axvline(df["order_value"].median(), color="black", linestyle="--", label=f"Median: {df['order_value'].median():.0f}")
    axes[2].set_title("Order Value Distribution")
    axes[2].set_xlabel("Order Value (INR)")
    axes[2].set_ylabel("Frequency")
    axes[2].legend()

    plt.tight_layout()
    p1 = fig_dir / "eda_temporal_value.png"
    fig.savefig(p1, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p1)

    # 2. Spatial scatter & hexbin density
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
    axes[0].scatter(df["longitude"], df["latitude"], s=3, alpha=0.25, color="#0072B2", label="Orders")
    axes[0].scatter(
        stores_df["lon"],
        stores_df["lat"],
        marker="*",
        s=240,
        color="#E69F00",
        edgecolor="black",
        linewidth=1.0,
        zorder=5,
        label="Dark Stores",
    )
    for _, row in stores_df.iterrows():
        axes[0].annotate(row["store_id"], (row["lon"], row["lat"]), xytext=(4, 4), textcoords="offset points", fontsize=8, fontweight="bold")
    axes[0].set_title("Raw Urban Order Coordinates & Dark Stores")
    axes[0].set_xlabel("Longitude (deg)")
    axes[0].set_ylabel("Latitude (deg)")
    axes[0].legend(loc="upper left")

    hb = axes[1].hexbin(df["longitude"], df["latitude"], gridsize=55, cmap="viridis", mincnt=1)
    cb = fig.colorbar(hb, ax=axes[1])
    cb.set_label("Orders per Hexbin")
    axes[1].scatter(
        stores_df["lon"],
        stores_df["lat"],
        marker="*",
        s=240,
        color="#E69F00",
        edgecolor="white",
        linewidth=1.0,
        zorder=5,
        label="Dark Stores",
    )
    axes[1].set_title("Order Spatial Density (Hexbin)")
    axes[1].set_xlabel("Longitude (deg)")
    axes[1].set_ylabel("Latitude (deg)")
    axes[1].legend(loc="upper left")

    plt.tight_layout()
    p2 = fig_dir / "eda_spatial_density.png"
    fig.savefig(p2, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)
    return saved


def build_eda_heatmap(df: pd.DataFrame, stores_df: pd.DataFrame, out_html: str | Path) -> Path:
    """Create initial Folium HeatMap of raw order demand with dark store markers."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    center = [float(df["latitude"].mean()), float(df["longitude"].mean())]
    m = folium.Map(location=center, zoom_start=12, tiles="CartoDB positron")

    heat_data = df[["latitude", "longitude"]].values.tolist()
    HeatMap(heat_data, radius=11, blur=15, max_zoom=14, name="Order Density HeatMap").add_to(m)

    store_group = folium.FeatureGroup(name="Dark Stores")
    for _, s in stores_df.iterrows():
        folium.Marker(
            location=[s["lat"], s["lon"]],
            popup=f"<b>{s['store_id']}: {s['name']}</b><br>Radius: {s['service_radius_km']} km",
            icon=folium.Icon(color="darkred", icon="shopping-cart", prefix="fa"),
        ).add_to(store_group)
    store_group.add_to(m)
    folium.LayerControl().add_to(m)
    m.save(str(out_html))
    return out_html


def plot_spatial_metrics(pairs_df: pd.DataFrame, summary: dict[str, float], fig_dir: str | Path) -> Path:
    """Plot pairwise Haversine distance distribution and degree-vs-Haversine distortion."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.2))
    sns.histplot(pairs_df["haversine_km"], bins=50, kde=True, ax=axes[0], color="#0072B2")
    axes[0].axvline(summary["median_haversine_km"], color="#D55E00", linestyle="--", label=f"Median: {summary['median_haversine_km']:.2f} km")
    axes[0].axvline(summary["p90_haversine_km"], color="#009E73", linestyle=":", label=f"90th pct: {summary['p90_haversine_km']:.2f} km")
    axes[0].set_title("Pairwise Haversine Distance Distribution (Sample)")
    axes[0].set_xlabel("Great-Circle Distance (km)")
    axes[0].set_ylabel("Pair Count")
    axes[0].legend()

    sample_plot = pairs_df.sample(min(4000, len(pairs_df)), random_state=42)
    axes[1].scatter(
        sample_plot["haversine_km"],
        sample_plot["naive_abs_err_km"],
        s=8,
        alpha=0.35,
        color="#D55E00",
        label=f"Naive Degree Euclidean (mean rel err: {summary['naive_deg_mean_rel_err_pct']:.2f}%)",
    )
    axes[1].scatter(
        sample_plot["haversine_km"],
        sample_plot["utm_abs_err_km"],
        s=8,
        alpha=0.45,
        color="#009E73",
        label=f"Projected UTM EPSG:32643 (mean rel err: {summary['utm_mean_rel_err_pct']:.3f}%)",
    )
    axes[1].set_title("Distance Distortion vs True Haversine Distance")
    axes[1].set_xlabel("True Haversine Distance (km)")
    axes[1].set_ylabel("Absolute Error (km)")
    axes[1].legend()

    plt.tight_layout()
    out_path = fig_dir / "spatial_distance_metrics.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dbscan_tuning(
    kth_dist_km: np.ndarray,
    elbow_km: float,
    k: int,
    grid_df: pd.DataFrame,
    fig_dir: str | Path,
) -> Path:
    """Plot k-distance elbow curve and DBSCAN grid-search silhouette heatmap."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.5))
    axes[0].plot(np.arange(len(kth_dist_km)), kth_dist_km, color="#0072B2", linewidth=1.8, label=f"{k}-NN sorted distance")
    axes[0].axhline(elbow_km, color="#D55E00", linestyle="--", linewidth=1.6, label=f"Detected Elbow eps = {elbow_km:.3f} km")
    axes[0].set_title(f"k-Distance Graph (k = {k}, Haversine Metric)")
    axes[0].set_xlabel("Points Sorted by k-NN Distance")
    axes[0].set_ylabel("Distance to k-th Neighbor (km)")
    axes[0].set_ylim(0, min(float(np.percentile(kth_dist_km, 99.5)) * 1.4, float(kth_dist_km.max())))
    axes[0].legend()

    pivot_sil = grid_df.pivot(index="min_samples", columns="eps_km", values="silhouette")
    pivot_cl = grid_df.pivot(index="min_samples", columns="eps_km", values="n_clusters")
    annot_df = pivot_sil.copy().astype(object)
    for r in pivot_sil.index:
        for c in pivot_sil.columns:
            s_val = pivot_sil.loc[r, c]
            k_val = pivot_cl.loc[r, c]
            annot_df.loc[r, c] = f"{s_val:.2f}\n({int(k_val)}c)" if pd.notna(s_val) else f"NA\n({int(k_val)}c)"

    sns.heatmap(pivot_sil, annot=annot_df, fmt="", cmap="YlGnBu", ax=axes[1], cbar_kws={"label": "Silhouette Score (Non-Noise)"})
    axes[1].set_title("DBSCAN Grid Search: Silhouette & Cluster Count")
    axes[1].set_xlabel("eps (km)")
    axes[1].set_ylabel("min_samples")

    plt.tight_layout()
    out_path = fig_dir / "dbscan_tuning_kdist_grid.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dbscan_clusters(df: pd.DataFrame, stores_df: pd.DataFrame, fig_dir: str | Path) -> Path:
    """Plot DBSCAN clusters, noise, unserviceable fringe orders, and dark stores."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10.5, 8.2))
    noise_non_fringe = df[(df["dbscan_label"] == -1) & (~df["is_fringe"])]
    fringe = df[df["is_fringe"]]

    cids = sorted(c for c in df["dbscan_label"].unique() if c != -1)
    palette = _get_palette(len(cids))

    for cid, col in zip(cids, palette):
        sub = df[df["dbscan_label"] == cid]
        ax.scatter(sub["longitude"], sub["latitude"], s=7, alpha=0.55, color=col, label=f"Cluster {cid} (n={len(sub)})")

    if len(noise_non_fringe) > 0:
        ax.scatter(
            noise_non_fringe["longitude"],
            noise_non_fringe["latitude"],
            s=10,
            alpha=0.45,
            color="#7F7F7F",
            marker="o",
            label=f"DBSCAN Noise <= X km (n={len(noise_non_fringe)})",
        )
    if len(fringe) > 0:
        ax.scatter(
            fringe["longitude"],
            fringe["latitude"],
            s=22,
            alpha=0.80,
            color="black",
            marker="x",
            label=f"Unserviceable Fringe Orders (n={len(fringe)})",
        )

    ax.scatter(
        stores_df["lon"],
        stores_df["lat"],
        marker="*",
        s=320,
        color="#F0E442",
        edgecolor="black",
        linewidth=1.2,
        zorder=6,
        label="Dark Stores",
    )
    for _, row in stores_df.iterrows():
        ax.annotate(row["store_id"], (row["lon"], row["lat"]), xytext=(5, 5), textcoords="offset points", fontsize=9, fontweight="bold")

    ax.set_title("DBSCAN Density-Based Hotspots, Noise & Unserviceable Fringe Orders")
    ax.set_xlabel("Longitude (deg)")
    ax.set_ylabel("Latitude (deg)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=8.5, frameon=True)

    plt.tight_layout()
    out_path = fig_dir / "dbscan_hotspots_fringe.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_gmm_em_and_selection(
    scratch_ll: list[float],
    sklearn_ll: float,
    bic_df: pd.DataFrame,
    best_k: int,
    best_cov: str,
    fig_dir: str | Path,
) -> Path:
    """Plot EM log-likelihood convergence and BIC/AIC model selection curves."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2))
    iters = np.arange(1, len(scratch_ll) + 1)
    axes[0].plot(iters, scratch_ll, marker="o", color="#0072B2", linewidth=2.0, label="ScratchGMM2D EM Log-Likelihood")
    axes[0].axhline(sklearn_ll, color="#D55E00", linestyle="--", linewidth=1.8, label=f"sklearn GaussianMixture Lower Bound ({sklearn_ll:.4f})")
    axes[0].set_title("EM Algorithm Convergence (2D GMM)")
    axes[0].set_xlabel("EM Iteration")
    axes[0].set_ylabel("Average Log-Likelihood")
    axes[0].legend()

    palette = _get_palette(bic_df["covariance_type"].nunique())
    for ctype, col in zip(bic_df["covariance_type"].unique(), palette):
        sub = bic_df[bic_df["covariance_type"] == ctype].sort_values("n_components")
        axes[1].plot(sub["n_components"], sub["bic"], marker="o", color=col, linewidth=1.8, label=f"BIC ({ctype})")
        axes[1].plot(sub["n_components"], sub["aic"], linestyle="--", color=col, alpha=0.55, linewidth=1.2, label=f"AIC ({ctype})")

    best_row = bic_df[(bic_df["n_components"] == best_k) & (bic_df["covariance_type"] == best_cov)].iloc[0]
    axes[1].scatter([best_k], [best_row["bic"]], s=140, color="black", zorder=6, label=f"Selected: K={best_k}, {best_cov}")
    axes[1].set_title("GMM Model Selection: BIC & AIC by Components & Covariance")
    axes[1].set_xlabel("Number of Components (K)")
    axes[1].set_ylabel("Information Criterion (Lower is Better)")
    axes[1].legend(fontsize=8, ncol=2)

    plt.tight_layout()
    out_path = fig_dir / "gmm_em_bic_aic.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_dbscan_vs_gmm(
    df_all: pd.DataFrame,
    assigned_non_noise: pd.DataFrame,
    ari: float,
    nmi: float,
    fig_dir: str | Path,
) -> Path:
    """Side-by-side comparison of hard DBSCAN clusters vs GMM hard-labeled zones."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), sharex=True, sharey=True)

    # Left: DBSCAN
    noise = df_all[df_all["dbscan_label"] == -1]
    cids = sorted(c for c in df_all["dbscan_label"].unique() if c != -1)
    for cid, col in zip(cids, _get_palette(len(cids))):
        sub = df_all[df_all["dbscan_label"] == cid]
        axes[0].scatter(sub["longitude"], sub["latitude"], s=6, alpha=0.55, color=col, label=f"DBSCAN {cid}")
    if len(noise) > 0:
        axes[0].scatter(noise["longitude"], noise["latitude"], s=8, alpha=0.35, color="#7F7F7F", label="Noise (-1)")
    axes[0].set_title("Hard Density Clustering: DBSCAN")
    axes[0].set_xlabel("Longitude (deg)")
    axes[0].set_ylabel("Latitude (deg)")
    axes[0].legend(fontsize=8, loc="upper left")

    # Right: GMM hard labels (on non-noise points)
    gids = sorted(assigned_non_noise["gmm_label"].unique())
    for gid, col in zip(gids, _get_palette(len(gids))):
        sub = assigned_non_noise[assigned_non_noise["gmm_label"] == gid]
        axes[1].scatter(sub["longitude"], sub["latitude"], s=6, alpha=0.55, color=col, label=f"GMM Zone {gid}")
    axes[1].set_title(f"Probabilistic Hard Labels: GMM (ARI={ari:.3f}, NMI={nmi:.3f})")
    axes[1].set_xlabel("Longitude (deg)")
    axes[1].legend(fontsize=8, loc="upper left")

    plt.tight_layout()
    out_path = fig_dir / "dbscan_vs_gmm_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_soft_clustering_deliverable(
    assigned_df: pd.DataFrame,
    noise_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    gmm: GaussianMixture,
    origin_km: tuple[float, float],
    epsg: str,
    fig_dir: str | Path,
) -> Path:
    """Key Deliverable 1: Soft-blended GMM responsibility map with 1/2/3 sigma ellipses."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    k = gmm.n_components
    p_cols = [f"p_zone_{i}" for i in range(k)]
    P = assigned_df[p_cols].to_numpy()
    order_xy, _ = project_to_utm_km(assigned_df["latitude"].to_numpy(), assigned_df["longitude"].to_numpy(), epsg=epsg, origin=origin_km)
    noise_xy, _ = project_to_utm_km(noise_df["latitude"].to_numpy(), noise_df["longitude"].to_numpy(), epsg=epsg, origin=origin_km)
    store_xy, _ = project_to_utm_km(stores_df["lat"].to_numpy(), stores_df["lon"].to_numpy(), epsg=epsg, origin=origin_km)

    # Blend RGB colors from colorblind palette weighted by component responsibilities
    import matplotlib.colors as mcolors

    palette = _get_palette(k)
    rgb_palette = np.array([mcolors.to_rgb(c) for c in palette])
    blended_rgb = np.clip(P @ rgb_palette, 0.0, 1.0)
    alphas = np.clip(0.25 + 0.70 * assigned_df["max_prob"].to_numpy(), 0.25, 0.95)
    rgba = np.column_stack([blended_rgb, alphas])

    fig, ax = plt.subplots(figsize=(11.5, 9.0))
    ax.scatter(order_xy[:, 0], order_xy[:, 1], c=rgba, s=9, linewidths=0)

    if len(noise_xy) > 0:
        ax.scatter(noise_xy[:, 0], noise_xy[:, 1], marker="x", s=16, color="#333333", alpha=0.55, label=f"DBSCAN Noise (n={len(noise_xy)})")

    covs = extract_full_covariances(gmm)
    for idx in range(k):
        mean = gmm.means_[idx]
        col = palette[idx]
        for n_std, ls, lw in [(1.0, "-", 1.9), (2.0, "--", 1.3), (3.0, ":", 1.0)]:
            w, h, ang = _ellipse_params_from_cov(covs[idx], n_std=n_std)
            ell = Ellipse(
                xy=(mean[0], mean[1]),
                width=w,
                height=h,
                angle=ang,
                edgecolor=col,
                facecolor="none",
                linestyle=ls,
                linewidth=lw,
                alpha=0.90,
            )
            ax.add_patch(ell)
        ax.scatter([mean[0]], [mean[1]], marker="o", s=65, color=col, edgecolor="white", linewidth=1.2, zorder=5)
        ax.annotate(f"Z{idx}", (mean[0], mean[1]), xytext=(5, 5), textcoords="offset points", fontsize=9.5, fontweight="bold", color="black")

    ax.scatter(store_xy[:, 0], store_xy[:, 1], marker="*", s=340, color="#F0E442", edgecolor="black", linewidth=1.3, zorder=7, label="Dark Stores")
    for s_idx, row in stores_df.iterrows():
        ax.annotate(row["store_id"], (store_xy[s_idx, 0], store_xy[s_idx, 1]), xytext=(-12, -14), textcoords="offset points", fontsize=8.5, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.75, ec="none"))

    # Custom legend entries for ellipse sigma levels & zones
    from matplotlib.lines import Line2D

    handles, labels = ax.get_legend_handles_labels()
    handles.extend(
        [
            Line2D([0], [0], color="black", linestyle="-", lw=1.8, label="1σ Covariance Ellipse"),
            Line2D([0], [0], color="black", linestyle="--", lw=1.3, label="2σ Covariance Ellipse"),
            Line2D([0], [0], color="black", linestyle=":", lw=1.0, label="3σ Covariance Ellipse"),
        ]
    )
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9)
    ax.set_title("GMM Soft-Clustering Responsibility Map (Blended Probabilities, 1σ/2σ/3σ Ellipses & Noise)")
    ax.set_xlabel("Projected Easting Relative to City Center (km)")
    ax.set_ylabel("Projected Northing Relative to City Center (km)")
    ax.set_aspect("equal", adjustable="box")

    plt.tight_layout()
    out_path = fig_dir / "gmm_soft_clustering_ellipses.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_probability_surfaces(
    assigned_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    gmm: GaussianMixture,
    origin_km: tuple[float, float],
    epsg: str,
    fig_dir: str | Path,
) -> Path:
    """Key Deliverable 2: Posterior probability contours & max-probability overlap surface."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    order_xy, _ = project_to_utm_km(assigned_df["latitude"].to_numpy(), assigned_df["longitude"].to_numpy(), epsg=epsg, origin=origin_km)
    store_xy, _ = project_to_utm_km(stores_df["lat"].to_numpy(), stores_df["lon"].to_numpy(), epsg=epsg, origin=origin_km)

    pad = 1.5
    x_min, x_max = order_xy[:, 0].min() - pad, order_xy[:, 0].max() + pad
    y_min, y_max = order_xy[:, 1].min() - pad, order_xy[:, 1].max() + pad
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()])
    grid_proba = gmm.predict_proba(grid_pts)
    max_prob_grid = grid_proba.max(axis=1).reshape(xx.shape)

    # Show top 3 highest-weight components + max-probability uncertainty surface
    top_comps = np.argsort(gmm.weights_)[::-1][:3]
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 11.5), sharex=True, sharey=True)
    ax_list = axes.ravel()

    for idx_ax, comp_id in enumerate(top_comps):
        ax = ax_list[idx_ax]
        zz = grid_proba[:, comp_id].reshape(xx.shape)
        cf = ax.contourf(xx, yy, zz, levels=np.linspace(0, 1, 11), cmap="Blues")
        fig.colorbar(cf, ax=ax, label="Posterior P(Zone | x)")
        ax.scatter(store_xy[:, 0], store_xy[:, 1], marker="*", s=180, color="#E69F00", edgecolor="black", zorder=5)
        ax.set_title(f"Posterior Probability Surface: Zone {comp_id} (weight={gmm.weights_[comp_id]:.2f})")
        ax.set_xlabel("X (km)")
        ax.set_ylabel("Y (km)")

    # 4th panel: Max posterior probability surface highlighting low-confidence overlap zones
    ax_max = ax_list[3]
    cf4 = ax_max.contourf(xx, yy, max_prob_grid, levels=np.linspace(0.2, 1.0, 17), cmap="cividis")
    cs4 = ax_max.contour(xx, yy, max_prob_grid, levels=[0.50, 0.70], colors=["#D55E00", "white"], linewidths=[1.8, 1.4], linestyles=["--", "-"])
    ax_max.clabel(cs4, fmt="%.2f", fontsize=8.5)
    fig.colorbar(cf4, ax=ax_max, label="Max Posterior Probability")
    ax_max.scatter(store_xy[:, 0], store_xy[:, 1], marker="*", s=200, color="#F0E442", edgecolor="black", zorder=5, label="Dark Stores")
    for s_idx, row in stores_df.iterrows():
        ax_max.annotate(row["store_id"], (store_xy[s_idx, 0], store_xy[s_idx, 1]), xytext=(4, 4), textcoords="offset points", fontsize=8, fontweight="bold", color="white")
    ax_max.set_title("Max Posterior Probability Surface (Low = Overlap Corridors)")
    ax_max.set_xlabel("X (km)")
    ax_max.set_ylabel("Y (km)")
    ax_max.legend(loc="upper left")

    plt.tight_layout()
    out_path = fig_dir / "gmm_probability_surfaces.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_overlap_and_cannibalization(
    overlap_df: pd.DataFrame,
    bc_df: pd.DataFrame,
    cannib_df: pd.DataFrame,
    fig_dir: str | Path,
) -> Path:
    """Key Deliverable 4: Overlap matrix heatmap and store cannibalization ranking chart."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(19.0, 6.2), gridspec_kw={"wspace": 0.92})
    sns.heatmap(overlap_df, annot=True, fmt=".0f", cmap="YlOrRd", ax=axes[0], cbar_kws={"label": "Expected Shared Orders"})
    axes[0].set_title("Zone-by-Zone Expected Shared Orders Matrix (P^T P)")
    axes[0].set_xlabel("GMM Zone")
    axes[0].set_ylabel("GMM Zone")

    top_pairs = cannib_df.head(10).iloc[::-1].copy()
    labels = [f"{r['store_a']} ({r['store_a_name'].split()[0]}) ↔ {r['store_b']} ({r['store_b_name'].split()[0]})" for _, r in top_pairs.iterrows()]
    colors = [
        "#D55E00" if v >= 0.45 else ("#E69F00" if v >= 0.25 else "#009E73")
        for v in top_pairs["cannibalization_index"]
    ]
    bars = axes[1].barh(labels, top_pairs["cannibalization_index"], color=colors, edgecolor="black", linewidth=0.5)
    for bar, (_, r) in zip(bars, top_pairs.iterrows()):
        axes[1].text(
            bar.get_width() + 0.012,
            bar.get_y() + bar.get_height() / 2.0,
            f"{r['cannibalization_index']:.2f} (₹{r['revenue_at_risk']/1000:.0f}k)",
            va="center",
            fontsize=8.5,
        )
    axes[1].axvline(0.45, color="#D55E00", linestyle="--", linewidth=1.2, label="High Cannibalization Threshold (0.45)")
    axes[1].set_xlim(0, min(1.05, float(top_pairs["cannibalization_index"].max()) + 0.25))
    axes[1].set_title("Top Store Pairs by Cannibalization Index & Revenue at Risk")
    axes[1].set_xlabel("Cannibalization Index (0-1)")
    axes[1].set_ylabel("")
    axes[1].legend(loc="lower right", fontsize=8.5)

    fig.savefig(out_path := fig_dir / "overlap_and_cannibalization.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_validation_robustness(
    seed_df: pd.DataFrame,
    thresh_df: pd.DataFrame,
    peak_df: pd.DataFrame,
    offpeak_df: pd.DataFrame,
    fig_dir: str | Path,
) -> Path:
    """Plot seed stability, overlap threshold sensitivity, and peak vs off-peak hotspots."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0))
    axes[0].plot(seed_df["seed"].astype(str), seed_df["mean_centroid_shift_km"], marker="o", color="#0072B2", linewidth=1.8)
    axes[0].set_title("GMM Stability Across Seeds & Bootstrap")
    axes[0].set_xlabel("Seed / Run")
    axes[0].set_ylabel("Mean Centroid Shift vs Reference (km)")

    axes[1].plot(thresh_df["top_prob_max"], thresh_df["ambiguous_pct"], marker="s", color="#D55E00", linewidth=1.8, label="% Ambiguous Orders")
    axes[1].set_title("Sensitivity of Overlap Share to Threshold")
    axes[1].set_xlabel("Max-Prob Ambiguity Threshold")
    axes[1].set_ylabel("Ambiguous Orders (%)")
    axes[1].legend()

    axes[2].scatter(offpeak_df["longitude"], offpeak_df["latitude"], s=5, alpha=0.25, color="#56B4E9", label=f"Off-Peak (n={len(offpeak_df)})")
    axes[2].scatter(peak_df["longitude"], peak_df["latitude"], s=5, alpha=0.25, color="#D55E00", label=f"Peak Hours (n={len(peak_df)})")
    axes[2].set_title("Peak (8-11, 18-22) vs Off-Peak Spatial Demand")
    axes[2].set_xlabel("Longitude (deg)")
    axes[2].set_ylabel("Latitude (deg)")
    axes[2].legend(markerscale=3)

    plt.tight_layout()
    out_path = fig_dir / "validation_robustness.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def build_interactive_soft_clustering_map(
    df_all: pd.DataFrame,
    assigned_df: pd.DataFrame,
    stores_df: pd.DataFrame,
    store_zone_df: pd.DataFrame,
    cannib_df: pd.DataFrame,
    gmm: GaussianMixture,
    origin_km: tuple[float, float],
    epsg: str,
    out_html: str | Path,
    sample_points: int = 3500,
    random_state: int = 42,
) -> Path:
    """Key Deliverable 3: Interactive 6-layer Folium soft-clustering & cannibalization map."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    center = [float(df_all["latitude"].mean()), float(df_all["longitude"].mean())]
    m = folium.Map(location=center, zoom_start=12, tiles=None)
    folium.TileLayer(
        tiles="OpenStreetMap",
        name="OpenStreetMap",
        overlay=False,
        control=True,
        show=True,
    ).add_to(m)

    rng = np.random.default_rng(random_state)
    k = gmm.n_components
    palette = _get_palette(max(k, df_all["dbscan_label"].nunique()))
    covs = extract_full_covariances(gmm)

    # Layer (a): DBSCAN Clusters (sampled for smooth interactive rendering)
    db_group = folium.FeatureGroup(name="(a) DBSCAN Clusters", show=False)
    non_noise = df_all[df_all["dbscan_label"] != -1]
    if len(non_noise) > sample_points:
        non_noise_sample = non_noise.sample(sample_points, random_state=random_state)
    else:
        non_noise_sample = non_noise
    for _, row in non_noise_sample.iterrows():
        cid = int(row["dbscan_label"])
        col = palette[cid % len(palette)]
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=3,
            color=col,
            fill=True,
            fill_opacity=0.65,
            weight=0,
            popup=f"Order {row['order_id']}<br>DBSCAN Cluster: {cid} ({row['dbscan_role']})<br>Value: ₹{row['order_value']:.0f}",
        ).add_to(db_group)
    db_group.add_to(m)

    # Layer (b): Noise & Unserviceable Fringe Orders
    fringe_group = folium.FeatureGroup(name="(b) Noise & Fringe Orders", show=True)
    noise_pts = df_all[df_all["dbscan_label"] == -1]
    if len(noise_pts) > 1500:
        noise_pts = noise_pts.sample(1500, random_state=random_state)
    for _, row in noise_pts.iterrows():
        is_f = bool(row["is_fringe"])
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=4 if is_f else 2.5,
            color="#111111" if is_f else "#7F7F7F",
            fill=True,
            fill_opacity=0.80 if is_f else 0.45,
            weight=1 if is_f else 0,
            popup=(
                f"Order {row['order_id']}<br>"
                f"Status: {'Unserviceable Fringe' if is_f else 'DBSCAN Noise'}<br>"
                f"Nearest Store: {row['nearest_store_id']} ({row['nearest_store_dist_km']:.2f} km)<br>"
                f"Value: ₹{row['order_value']:.0f}"
            ),
        ).add_to(fringe_group)
    fringe_group.add_to(m)

    # Layer (c): GMM Component 1-sigma & 2-sigma Ellipses
    ell_group = folium.FeatureGroup(name="(c) GMM Zone Ellipses (1σ & 2σ)", show=True)
    for z in range(k):
        col = palette[z % len(palette)]
        for n_std, dash, weight, fill_op in [(1.0, None, 2.5, 0.14), (2.0, "6, 4", 1.8, 0.05)]:
            ring = _ellipse_latlon_ring(gmm.means_[z], covs[z], n_std, origin_km=origin_km, epsg=epsg)
            folium.Polygon(
                locations=ring,
                color=col,
                weight=weight,
                dash_array=dash,
                fill=True,
                fill_color=col,
                fill_opacity=fill_op,
                popup=f"<b>GMM Zone {z}</b> ({n_std:.0f}σ ellipse)<br>Mixture Weight: {gmm.weights_[z]:.3f}",
            ).add_to(ell_group)
    ell_group.add_to(m)

    # Layer (d): Overlap Zones (Ambiguous Orders)
    overlap_group = folium.FeatureGroup(name="(d) Overlap Zones (Ambiguous Orders)", show=True)
    amb_pts = assigned_df[assigned_df["is_ambiguous"]]
    if len(amb_pts) > 2000:
        amb_pts = amb_pts.sample(2000, random_state=random_state)
    for _, row in amb_pts.iterrows():
        z1, z2 = int(row["top1_zone"]), int(row["top2_zone"])
        p1, p2 = float(row["max_prob"]), float(row["second_prob"])
        folium.CircleMarker(
            location=[row["latitude"], row["longitude"]],
            radius=3.5,
            color="#CC79A7",
            fill=True,
            fill_opacity=0.65,
            weight=0,
            popup=(
                f"<b>Ambiguous Overlap Order</b> ({row['order_id']})<br>"
                f"Top Zone: Z{z1} (p={p1:.2f})<br>"
                f"2nd Zone: Z{z2} (p={p2:.2f})<br>"
                f"Entropy: {row['assignment_entropy']:.3f}"
            ),
        ).add_to(overlap_group)
    overlap_group.add_to(m)

    # Layer (e): Dark Stores + Service Radii + Cannibalization Popups
    store_group = folium.FeatureGroup(name="(e) Dark Stores & Service Radii", show=True)
    for idx, s in stores_df.iterrows():
        sid = s["store_id"]
        sz = store_zone_df[store_zone_df["store_id"] == sid].iloc[0]
        rel_pairs = cannib_df[(cannib_df["store_a"] == sid) | (cannib_df["store_b"] == sid)]
        max_ci = float(rel_pairs["cannibalization_index"].max()) if len(rel_pairs) > 0 else 0.0
        top_partner = ""
        if len(rel_pairs) > 0:
            top_r = rel_pairs.iloc[0]
            partner = top_r["store_b"] if top_r["store_a"] == sid else top_r["store_a"]
            top_partner = f"{partner} (CI={top_r['cannibalization_index']:.2f})"

        folium.Circle(
            location=[s["lat"], s["lon"]],
            radius=float(s["service_radius_km"]) * 1000.0,
            color="#0072B2",
            weight=2,
            dash_array="5, 5",
            fill=True,
            fill_opacity=0.06,
        ).add_to(store_group)

        folium.Marker(
            location=[s["lat"], s["lon"]],
            popup=(
                f"<b>{sid}: {s['name']}</b><br>"
                f"Service Radius: {s['service_radius_km']} km<br>"
                f"Primary GMM Zone: Z{sz['primary_zone']} (p={sz['primary_zone_prob']:.2f})<br>"
                f"Max Cannibalization Index: {max_ci:.3f}<br>"
                f"Top Overlapping Store: {top_partner}"
            ),
            icon=folium.Icon(color="orange", icon="star", prefix="fa"),
        ).add_to(store_group)
    store_group.add_to(m)

    # Layer (f): HeatMap Layer
    heat_group = folium.FeatureGroup(name="(f) Demand HeatMap", show=False)
    heat_coords = df_all[["latitude", "longitude"]].values.tolist()
    HeatMap(heat_coords, radius=10, blur=14, max_zoom=14).add_to(heat_group)
    heat_group.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    m.save(str(out_html))
    return out_html
