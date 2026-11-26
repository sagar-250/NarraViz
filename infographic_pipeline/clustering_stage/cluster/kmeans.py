"""KMeans clustering on the weighted-concatenated UMAP feature matrix."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans

from .base import ClusterResult


def run(feature_matrix: np.ndarray, params: dict) -> list[ClusterResult]:
    """One ClusterResult per variant in params['variants'].

    Args:
        feature_matrix: (N, F) weighted-concat of UMAP embeddings + position.
        params:         the "kmeans" block from hyperparams.json.
    """
    results: list[ClusterResult] = []
    for variant in params["variants"]:
        k = variant["k"]
        # Guard: can't have more clusters than samples
        k_eff = min(k, feature_matrix.shape[0])
        km = KMeans(
            n_clusters=k_eff,
            max_iter=params["max_iter"],
            n_init=params["n_init"],
            random_state=params["random_state"],
        ).fit(feature_matrix)
        labels = km.labels_.tolist()
        communities: dict[str, list[int]] = {}
        for node, lbl in enumerate(labels):
            communities.setdefault(str(lbl), []).append(node)
        results.append(
            ClusterResult(
                algorithm="kmeans",
                params={"k": k},
                n_clusters=len(communities),
                labels=labels,
                communities=communities,
            )
        )
        print(f"  [kmeans] k={k}: {len(communities)} clusters")
    return results
