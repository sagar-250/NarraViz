"""Cluster subpackage: dispatches all 6 algorithms and builds the shared feature matrix."""

from __future__ import annotations

import math
import time

import numpy as np

from ..chunker import Chunk
from ..distance import (
    tfidf_lsa,
    weighted_combined_sim,
    sim_to_dist,
    intra_doc_positions,
    position_feature_block,
    derive_doc_separation,
    resolve_position_params,
)
from .base import ClusterResult
from . import agglomerative, gmm, hdbscan_, kmeans, leiden, spectral


def _build_feature_matrix(
    reduced_embs: dict[str, np.ndarray],
    chunks: list[Chunk],
    weights: dict[str, float],
    tfidf_mat=None,
    position_params: dict | None = None,
) -> np.ndarray:
    """Build the weighted-concatenation feature matrix used by KMeans, GMM,
    Spectral, and Agglomerative (ward linkage) clustering.

    Each embedding block is scaled by sqrt(weight) so that Euclidean distance
    in this space approximates the weighted cosine distance defined by
    distance_weights.  The TF-IDF block uses LSA-reduced (TruncatedSVD)
    vectors instead of UMAP because TF-IDF is sparse and LSA is the standard
    deterministic dimensionality reduction for such data.

    Position is the feature-space twin of the two-tier `position_sim` metric:
    an orthogonal-document block [ p , sqrt(doc_separation)*onehot(doc) ] of
    width (1 + D) where D = number of distinct documents.  Within a document
    only the rank-normalised position p separates two chunks; between any two
    distinct documents the squared distance gains a constant 2*doc_separation,
    with doc_separation derived from cross_doc_sim (see derive_doc_separation).

    Block layout (n_components = UMAP n_components, default 64):
        body          (N, n_components)  × sqrt(w_body)
        neighborhood  (N, n_components)  × sqrt(w_neighborhood)
        heading       (N, n_components)  × sqrt(w_heading)
        tfidf LSA     (N, n_components)  × sqrt(w_tfidf)        [if weight > 0]
        position      (N, 1 + D)         × sqrt(w_position)
    """
    n_components = reduced_embs["body"].shape[1]
    parts: list[np.ndarray] = []

    for key in ("body", "neighborhood", "heading"):
        scale = math.sqrt(weights.get(key, 0.0))
        parts.append(scale * reduced_embs[key])

    w_tfidf = weights.get("tfidf", 0.0)
    if w_tfidf > 0.0 and tfidf_mat is not None:
        lsa = tfidf_lsa(tfidf_mat, n_components)
        parts.append(math.sqrt(w_tfidf) * lsa)

    doc_ids   = np.array([c.doc_id for c in chunks], dtype=np.int64)
    positions = intra_doc_positions(chunks, doc_ids)
    _, x_sim  = resolve_position_params(position_params)
    doc_sep   = derive_doc_separation(x_sim)
    block     = position_feature_block(positions, doc_ids, doc_sep)   # (N, 1+D)
    parts.append(math.sqrt(weights.get("position", 0.0)) * block)

    return np.hstack(parts).astype(np.float32)


def run_all(
    reduced_embs:  dict[str, np.ndarray],
    sim_matrices:  dict[str, np.ndarray],
    chunks:        list[Chunk],
    hyperparams:   dict,
) -> dict[str, list[ClusterResult]]:
    """Run all 6 clustering algorithms and return results keyed by algorithm name.

    Args:
        reduced_embs:  UMAP-reduced embeddings {"body", "neighborhood", "heading"}
        sim_matrices:  individual similarity matrices from distance.py;
                       may contain private key "_tfidf_mat" (sparse) which is
                       extracted here and used to build the feature matrix.
        chunks:        list of Chunk objects (for position feature)
        hyperparams:   full hyperparams dict (uses "distance_weights" + per-algo blocks)
    """
    # weighted_combined_sim iterates over `weights` keys, so "_tfidf_mat" is
    # never accessed there.  report_metric_stats filters "_"-prefix keys.
    # We use .get() (not .pop()) to leave the dict unmodified for callers.
    tfidf_mat = sim_matrices.get("_tfidf_mat", None)

    weights       = hyperparams["distance_weights"]
    timings: dict[str, float] = {}

    _t = time.perf_counter()
    combined_sim  = weighted_combined_sim(sim_matrices, weights)
    combined_dist = sim_to_dist(combined_sim)
    feature_mat   = _build_feature_matrix(
        reduced_embs, chunks, weights, tfidf_mat,
        position_params=hyperparams.get("position", {}),
    )
    timings["feature_build"] = time.perf_counter() - _t

    def _timed(name: str, fn):
        print(f"[cluster] {name}")
        t0 = time.perf_counter()
        res = fn()
        timings[name.lower()] = time.perf_counter() - t0
        return res

    km_results  = _timed("KMeans",        lambda: kmeans.run(feature_mat, hyperparams["kmeans"]))
    gm_results  = _timed("GMM",           lambda: gmm.run(feature_mat, hyperparams["gmm"]))
    hdb_results = _timed("HDBSCAN",       lambda: hdbscan_.run(combined_dist, hyperparams["hdbscan"]))
    ld_results  = _timed("Leiden",        lambda: leiden.run(combined_sim, hyperparams["leiden"]))
    sp_results  = _timed("Spectral",      lambda: spectral.run(combined_sim, hyperparams["spectral"]))
    ag_results  = _timed("Agglomerative", lambda: agglomerative.run(feature_mat, combined_dist, hyperparams["agglomerative"]))

    return {
        "kmeans":        km_results,
        "gmm":           gm_results,
        "hdbscan":       hdb_results,
        "leiden":        ld_results,
        "spectral":      sp_results,
        "agglomerative": ag_results,
        "_combined_sim":  combined_sim,    # passed through for extractor
        "_combined_dist": combined_dist,   # passed through for metrics
        "_feature_mat":   feature_mat,     # passed through for metrics
        "_timings":       timings,         # per-algorithm + feature-build seconds
    }
