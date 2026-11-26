"""Agglomerative (hierarchical) clustering.

Two input modes depending on linkage criterion:

  ward     — minimises within-cluster variance; requires Euclidean distance.
             Uses the weighted-concat feature matrix (same as KMeans/GMM).

  average  — uses mean pairwise distance between clusters.
  complete — uses maximum pairwise distance between clusters.
  single   — uses minimum pairwise distance between clusters (can produce
             chain-like clusters; rarely the right choice for text).

  average / complete / single receive the precomputed combined distance matrix
  (1 - combined_sim) so they use the same weighted multi-metric distance as
  HDBSCAN.

The linkage method is part of each variant definition in hyperparams.json,
allowing comparison across linkage criteria at the same k.
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .base import ClusterResult

_EUCLIDEAN_LINKAGES  = {"ward"}
_PRECOMPUTED_LINKAGES = {"average", "complete", "single"}


def run(
    feature_matrix: np.ndarray,
    combined_dist:  np.ndarray,
    params: dict,
) -> list[ClusterResult]:
    """One ClusterResult per variant in params['variants'].

    Args:
        feature_matrix: (N, F) weighted-concat UMAP + position (for ward).
        combined_dist:  (N, N) float32 precomputed distance matrix (for others).
        params:         the "agglomerative" block from hyperparams.json.
    """
    results: list[ClusterResult] = []
    for variant in params["variants"]:
        k       = variant["k"]
        linkage = variant["linkage"]

        if linkage in _EUCLIDEAN_LINKAGES:
            k_eff = min(k, feature_matrix.shape[0])
            X     = feature_matrix.astype(np.float64)
            agg   = AgglomerativeClustering(
                n_clusters=k_eff,
                linkage=linkage,
                metric="euclidean",
            ).fit(X)
        elif linkage in _PRECOMPUTED_LINKAGES:
            k_eff = min(k, combined_dist.shape[0])
            D     = combined_dist.astype(np.float64)
            agg   = AgglomerativeClustering(
                n_clusters=k_eff,
                linkage=linkage,
                metric="precomputed",
            ).fit(D)
        else:
            raise ValueError(
                f"Unknown linkage '{linkage}'. "
                f"Supported: {_EUCLIDEAN_LINKAGES | _PRECOMPUTED_LINKAGES}"
            )

        labels = agg.labels_.tolist()
        communities: dict[str, list[int]] = {}
        for node, lbl in enumerate(labels):
            communities.setdefault(str(lbl), []).append(node)
        results.append(
            ClusterResult(
                algorithm="agglomerative",
                params={"k": k, "linkage": linkage},
                n_clusters=len(communities),
                labels=labels,
                communities=communities,
            )
        )
        print(f"  [agglomerative] k={k} linkage={linkage}: {len(communities)} clusters")
    return results
