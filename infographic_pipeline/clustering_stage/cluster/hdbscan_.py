"""HDBSCAN clustering on the precomputed combined distance matrix.

Uses sklearn.cluster.HDBSCAN (available in scikit-learn >= 1.3) with
metric="precomputed". Input is the combined distance matrix (diagonal=0).
Label -1 means noise (chunk not assigned to any cluster).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN

from .base import ClusterResult


def run(combined_dist: np.ndarray, params: dict) -> list[ClusterResult]:
    """One ClusterResult per variant in params['variants'].

    Args:
        combined_dist: (N, N) float32 precomputed distance matrix, diagonal=0.
        params:        the "hdbscan" block from hyperparams.json.
    """
    results: list[ClusterResult] = []
    for variant in params["variants"]:
        mcs = variant["min_cluster_size"]
        ms  = variant["min_samples"]
        hdb = HDBSCAN(
            min_cluster_size=mcs,
            min_samples=ms,
            metric="precomputed",
            cluster_selection_method=params["cluster_selection_method"],
        ).fit(combined_dist)
        labels = hdb.labels_.tolist()
        communities: dict[str, list[int]] = {}
        for node, lbl in enumerate(labels):
            communities.setdefault(str(lbl), []).append(node)
        n_found = len(set(labels) - {-1})
        n_noise = labels.count(-1)
        results.append(
            ClusterResult(
                algorithm="hdbscan",
                params={"min_cluster_size": mcs, "min_samples": ms},
                n_clusters=n_found,
                labels=labels,
                communities=communities,
            )
        )
        print(
            f"  [hdbscan] min_cluster_size={mcs} min_samples={ms}: "
            f"{n_found} clusters ({n_noise} noise)"
        )
    return results
