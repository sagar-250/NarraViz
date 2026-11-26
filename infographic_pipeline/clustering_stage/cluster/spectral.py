"""Spectral clustering on the precomputed combined similarity matrix (as affinity).

SpectralClustering treats the combined similarity matrix as a kernel/affinity
matrix, builds the normalised graph Laplacian, embeds nodes into the top-k
eigenvectors, then runs k-means in that spectral embedding space.

Because it uses the same combined_sim matrix as Leiden (adjacency weights),
it captures the same structural proximity but partitions it via algebraic
graph structure rather than modularity optimisation.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import SpectralClustering

from .base import ClusterResult


def run(combined_sim: np.ndarray, params: dict) -> list[ClusterResult]:
    """One ClusterResult per variant in params['variants'].

    Args:
        combined_sim: (N, N) float32 weighted similarity matrix (affinity).
                      Must be non-negative and symmetric.
        params:       the "spectral" block from hyperparams.json.
    """
    # SpectralClustering requires float64
    affinity = combined_sim.astype(np.float64)

    results: list[ClusterResult] = []
    for variant in params["variants"]:
        k     = variant["k"]
        k_eff = min(k, affinity.shape[0])
        sc = SpectralClustering(
            n_clusters=k_eff,
            affinity="precomputed",
            n_init=params.get("n_init", 10),
            random_state=params.get("random_state", 42),
            assign_labels=params.get("assign_labels", "kmeans"),
        ).fit(affinity)
        labels = sc.labels_.tolist()
        communities: dict[str, list[int]] = {}
        for node, lbl in enumerate(labels):
            communities.setdefault(str(lbl), []).append(node)
        results.append(
            ClusterResult(
                algorithm="spectral",
                params={"k": k},
                n_clusters=len(communities),
                labels=labels,
                communities=communities,
            )
        )
        print(f"  [spectral] k={k}: {len(communities)} clusters")
    return results
