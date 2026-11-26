"""Leiden community detection on the combined similarity matrix (as adjacency).

Each resolution variant produces one ClusterResult. Uses
leidenalg.RBConfigurationVertexPartition (resolution-parameter Leiden),
the same approach as pipeline/clustering.py.
"""

from __future__ import annotations

import igraph as ig
import leidenalg as la
import numpy as np

from .base import ClusterResult


def _to_igraph(sim: np.ndarray, threshold: float = 0.0) -> ig.Graph:
    """Convert dense similarity matrix to undirected weighted igraph."""
    n = sim.shape[0]
    iu, ju = np.triu_indices(n, k=1)
    w = sim[iu, ju]
    mask = w > threshold
    g = ig.Graph(
        n=n,
        edges=list(zip(iu[mask].tolist(), ju[mask].tolist())),
        directed=False,
    )
    g.es["weight"] = w[mask].astype(float).tolist()
    return g


def _communities(membership: list[int]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for node, c in enumerate(membership):
        out.setdefault(str(c), []).append(node)
    return out


def run(combined_sim: np.ndarray, params: dict) -> list[ClusterResult]:
    """One ClusterResult per resolution variant.

    Args:
        combined_sim: (N, N) float32 weighted similarity matrix (adjacency).
        params:       the "leiden" block from hyperparams.json.
    """
    g = _to_igraph(combined_sim)
    results: list[ClusterResult] = []
    for variant in params["variants"]:
        r = variant["resolution"]
        part = la.find_partition(
            g,
            la.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=r,
            seed=42,
        )
        mem = list(part.membership)
        communities = _communities(mem)
        n_c = len(communities)
        results.append(
            ClusterResult(
                algorithm="leiden",
                params={"resolution": r},
                n_clusters=n_c,
                labels=mem,
                communities=communities,
            )
        )
        print(
            f"  [leiden] resolution={r}: {n_c} communities"
            f"  modularity={part.modularity:.4f}"
        )
    return results
