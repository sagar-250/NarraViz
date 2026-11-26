"""Cluster quality metrics.

Computes and saves the following for every (algorithm, variant) result:

  intra_cluster_dist     mean pairwise combined-distance within each cluster
  inter_cluster_dist     mean pairwise combined-distance between clusters
  cluster_sizes          distribution statistics (min/max/mean/std)
  silhouette_score       [-1, 1] higher is better; precomputed distance
  dbcv_score             density-based cluster validity; requires hdbscan pkg
  davies_bouldin_score   [0, inf) lower is better; uses feature matrix
  calinski_harabasz_score[0, inf) higher is better; uses feature matrix

All metrics gracefully handle:
  - HDBSCAN noise points (label = -1): excluded before computation
  - Single-sample clusters: silhouette undefined, intra = 0
  - Fewer than 2 valid clusters: scalar metrics return None
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from .cluster.base import ClusterResult

try:
    from hdbscan import validity as _hdbscan_validity
    _DBCV_AVAILABLE = True
except ImportError:
    _DBCV_AVAILABLE = False


# ── helpers ───────────────────────────────────────────────────────────────────

def _clean_labels(
    labels: list[int],
    combined_dist: np.ndarray,
    feature_matrix: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Strip noise points (label == -1) and return clean arrays.

    Returns:
        labels_clean    (M,) int array, no -1 values
        dist_clean      (M, M) subset of combined_dist for non-noise points
        feat_clean      (M, F) subset of feature_matrix for non-noise points
        n_noise         number of noise points removed
    """
    labels_arr = np.array(labels, dtype=int)
    mask       = labels_arr >= 0
    n_noise    = int((~mask).sum())
    labels_clean = labels_arr[mask]
    dist_clean   = combined_dist[np.ix_(mask, mask)]
    feat_clean   = feature_matrix[mask]
    return labels_clean, dist_clean, feat_clean, n_noise


def _intra_distances(
    labels_clean: np.ndarray,
    dist_clean:   np.ndarray,
) -> tuple[dict[str, float], float, float]:
    """Per-cluster mean intra-distance + global mean/std.

    Clusters with a single sample contribute 0 to per-cluster dict but are
    excluded from the global mean/std (no pairs to average over).
    """
    per_cluster: dict[str, float] = {}
    all_vals:   list[float]       = []

    for lbl in np.unique(labels_clean):
        idx = np.where(labels_clean == lbl)[0]
        if len(idx) < 2:
            per_cluster[str(lbl)] = 0.0
            continue
        sub      = dist_clean[np.ix_(idx, idx)]
        triu     = np.triu_indices(len(idx), k=1)
        vals     = sub[triu].tolist()
        per_cluster[str(lbl)] = round(float(np.mean(vals)), 6)
        all_vals.extend(vals)

    if all_vals:
        g_mean = round(float(np.mean(all_vals)), 6)
        g_std  = round(float(np.std(all_vals)),  6)
    else:
        g_mean = g_std = 0.0

    return per_cluster, g_mean, g_std


def _inter_distances(
    labels_clean: np.ndarray,
    dist_clean:   np.ndarray,
) -> tuple[float, float]:
    """Global mean/std of pairwise distances between different clusters."""
    unique = np.unique(labels_clean)
    if len(unique) < 2:
        return 0.0, 0.0

    all_vals: list[float] = []
    for ii in range(len(unique)):
        for jj in range(ii + 1, len(unique)):
            idx1 = np.where(labels_clean == unique[ii])[0]
            idx2 = np.where(labels_clean == unique[jj])[0]
            block = dist_clean[np.ix_(idx1, idx2)]
            all_vals.extend(block.ravel().tolist())

    if all_vals:
        return round(float(np.mean(all_vals)), 6), round(float(np.std(all_vals)), 6)
    return 0.0, 0.0


def _cluster_size_stats(
    labels_clean: np.ndarray,
) -> dict:
    unique, counts = np.unique(labels_clean, return_counts=True)
    sizes = counts.tolist()
    distribution = {str(int(u)): int(c) for u, c in zip(unique, counts)}
    return {
        "distribution": distribution,
        "min":  int(min(sizes)),
        "max":  int(max(sizes)),
        "mean": round(float(np.mean(sizes)), 3),
        "std":  round(float(np.std(sizes)),  3),
    }


def _silhouette(
    labels_clean: np.ndarray,
    dist_clean:   np.ndarray,
) -> tuple[float | None, dict[str, float]]:
    """Global silhouette score + per-cluster mean silhouette."""
    unique = np.unique(labels_clean)
    if len(unique) < 2 or len(labels_clean) < 2:
        return None, {}

    # Some clusters may have only 1 sample — sklearn handles these by assigning
    # silhouette = 0 for that sample; we include them in per-cluster average.
    try:
        score   = float(silhouette_score(dist_clean, labels_clean, metric="precomputed"))
        samples = silhouette_samples(dist_clean, labels_clean, metric="precomputed")
    except Exception:
        return None, {}

    per_cluster: dict[str, float] = {}
    for lbl in unique:
        idx = np.where(labels_clean == lbl)[0]
        per_cluster[str(lbl)] = round(float(samples[idx].mean()), 6)

    return round(score, 6), per_cluster


def _dbcv(
    labels_full: list[int],
    dist_full:   np.ndarray,
) -> float | None:
    """Density-Based Cluster Validity index (requires hdbscan package).

    Unlike the other metrics, DBCV is evaluated on the full label array
    including -1 noise (the original DBCV definition treats noise as valid).
    Returns None if hdbscan package is not installed or computation fails.
    """
    if not _DBCV_AVAILABLE:
        return None
    unique_non_noise = set(labels_full) - {-1}
    if len(unique_non_noise) < 2:
        return None
    try:
        score = _hdbscan_validity.validity_index(
            dist_full.astype(np.float64),
            np.array(labels_full, dtype=int),
            metric="precomputed",
            d=dist_full.shape[0],
        )
        return None if np.isnan(score) else round(float(score), 6)
    except Exception:
        return None


def _davies_bouldin(
    labels_clean: np.ndarray,
    feat_clean:   np.ndarray,
) -> float | None:
    if len(np.unique(labels_clean)) < 2 or len(labels_clean) < 2:
        return None
    try:
        return round(float(davies_bouldin_score(feat_clean, labels_clean)), 6)
    except Exception:
        return None


def _calinski_harabasz(
    labels_clean: np.ndarray,
    feat_clean:   np.ndarray,
) -> float | None:
    if len(np.unique(labels_clean)) < 2 or len(labels_clean) < 2:
        return None
    try:
        return round(float(calinski_harabasz_score(feat_clean, labels_clean)), 6)
    except Exception:
        return None


# ── main API ──────────────────────────────────────────────────────────────────

def compute_metrics(
    result:         ClusterResult,
    combined_dist:  np.ndarray,
    feature_matrix: np.ndarray,
) -> dict:
    """Compute all quality metrics for one ClusterResult.

    Args:
        result:         the clustering result (labels + communities).
        combined_dist:  (N, N) precomputed combined distance matrix (1 - combined_sim).
        feature_matrix: (N, F) weighted-concat UMAP + position feature matrix.

    Returns:
        Metrics dict ready to be written as JSON.
    """
    labels_clean, dist_clean, feat_clean, n_noise = _clean_labels(
        result.labels, combined_dist, feature_matrix
    )
    n_total     = len(result.labels)
    n_clustered = int(len(labels_clean))
    n_valid_clusters = int(len(np.unique(labels_clean))) if n_clustered > 0 else 0

    # ── cluster sizes ─────────────────────────────────────────────────────────
    size_stats = _cluster_size_stats(labels_clean) if n_clustered > 0 else {}

    # ── intra / inter distances ───────────────────────────────────────────────
    intra_per, intra_mean, intra_std = _intra_distances(labels_clean, dist_clean)
    inter_mean, inter_std            = _inter_distances(labels_clean, dist_clean)
    ratio = round(intra_mean / inter_mean, 6) if inter_mean > 0 else None

    # ── silhouette ────────────────────────────────────────────────────────────
    sil_score, sil_per = _silhouette(labels_clean, dist_clean)

    # ── DBCV (full label array including -1) ──────────────────────────────────
    dbcv_val = _dbcv(result.labels, combined_dist)

    # ── Davies-Bouldin / Calinski-Harabasz ───────────────────────────────────
    db_val = _davies_bouldin(labels_clean, feat_clean)
    ch_val = _calinski_harabasz(labels_clean, feat_clean)

    return {
        "algorithm":         result.algorithm,
        "params":            result.params,
        "n_clusters":        result.n_clusters,
        "n_noise":           n_noise,
        "n_samples_total":   n_total,
        "n_samples_clustered": n_clustered,
        "cluster_sizes":     size_stats,
        "intra_cluster_dist": {
            "per_cluster": intra_per,
            "mean":        intra_mean,
            "std":         intra_std,
        },
        "inter_cluster_dist": {
            "mean": inter_mean,
            "std":  inter_std,
        },
        "intra_inter_ratio":  ratio,
        "silhouette": {
            "score":       sil_score,
            "per_cluster": sil_per,
            "note":        "precomputed combined distance; range [-1,1]; higher is better",
        },
        "dbcv": {
            "score":     dbcv_val,
            "available": _DBCV_AVAILABLE,
            "note":      "density-based cluster validity; range [-1,1]; higher is better",
        },
        "davies_bouldin": {
            "score": db_val,
            "note":  "uses feature matrix (Euclidean); range [0,inf); lower is better",
        },
        "calinski_harabasz": {
            "score": ch_val,
            "note":  "uses feature matrix (Euclidean); range [0,inf); higher is better",
        },
    }


def save_metrics(
    m:            dict,
    out_dir:      Path,
    variant_stem: str,
) -> Path:
    """Write {variant_stem}_metrics.json to out_dir."""
    path = out_dir / f"{variant_stem}_metrics.json"
    path.write_text(json.dumps(m, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
