"""Gaussian Mixture Model clustering on the weighted-concatenated UMAP feature matrix."""

from __future__ import annotations

import numpy as np
from sklearn.mixture import GaussianMixture

from .base import ClusterResult


def run(feature_matrix: np.ndarray, params: dict) -> list[ClusterResult]:
    """One ClusterResult per variant in params['variants'].

    Args:
        feature_matrix: (N, F) weighted-concat of UMAP embeddings + position.
        params:         the "gmm" block from hyperparams.json.
    """
    # GMM requires float64 — float32 causes ill-conditioned covariance errors.
    X64 = feature_matrix.astype(np.float64)
    results: list[ClusterResult] = []
    for variant in params["variants"]:
        nc  = variant["n_components"]
        cov = variant["covariance_type"]
        nc_eff = min(nc, X64.shape[0])
        gm = GaussianMixture(
            n_components=nc_eff,
            covariance_type=cov,
            max_iter=params["max_iter"],
            random_state=params["random_state"],
            # Regularise covariance to avoid positive-definite failures on
            # high-dimensional or near-collinear data.
            reg_covar=params.get("reg_covar", 1e-3),
        ).fit(X64)
        labels = gm.predict(X64).tolist()
        communities: dict[str, list[int]] = {}
        for node, lbl in enumerate(labels):
            communities.setdefault(str(lbl), []).append(node)
        n_found = len(communities)
        results.append(
            ClusterResult(
                algorithm="gmm",
                params={"n_components": nc, "covariance_type": cov},
                n_clusters=n_found,
                labels=labels,
                communities=communities,
            )
        )
        print(f"  [gmm] n_components={nc} covariance_type={cov}: {n_found} clusters")
    return results
