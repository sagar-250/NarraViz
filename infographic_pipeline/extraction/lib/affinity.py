"""Module 2 — distance candidates -> RBF affinity, kNN sparsification, eps floor.

Two distance candidates share ONE RBF/sigma code path (they differ only in the
geometry that produces the distance matrix):
    cosine        : d = 1 - cosine(E_i, E_j)              (on E)
    umap16_euclid : d = || U16_i - U16_j ||_2  (un-normalized, on U16)

sigma = per-graph median of the pairwise distances of the current item set,
recomputed per graph; floored to a small constant if it is 0.
"""

from __future__ import annotations

import numpy as np


# ── distance candidates ─────────────────────────────────────────────────────

def cosine_distance(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = np.divide(X, norms, out=np.zeros_like(X), where=norms > 0)
    sim = np.clip(Xn @ Xn.T, -1.0, 1.0)
    d = 1.0 - sim
    np.fill_diagonal(d, 0.0)
    return d.astype(np.float64)


def euclidean_distance(X: np.ndarray) -> np.ndarray:
    sq = np.sum(X * X, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (X @ X.T)
    d2 = np.maximum(d2, 0.0)
    d = np.sqrt(d2)
    np.fill_diagonal(d, 0.0)
    return d.astype(np.float64)


def distance_matrix(X: np.ndarray, candidate: str) -> np.ndarray:
    if candidate == "cosine":
        return cosine_distance(X)
    if candidate == "umap16_euclid":
        return euclidean_distance(X)
    raise ValueError(f"unknown distance candidate: {candidate}")


# ── RBF ──────────────────────────────────────────────────────────────────────

def per_graph_sigma(D: np.ndarray, floor: float = 1e-6) -> float:
    n = D.shape[0]
    if n < 2:
        return floor
    iu = np.triu_indices(n, k=1)
    med = float(np.median(D[iu]))
    return med if med > floor else floor


def rbf(D: np.ndarray, sigma: float) -> np.ndarray:
    return np.exp(-(D ** 2) / (2.0 * sigma * sigma))


# ── graph post-processing ─────────────────────────────────────────────────────

def knn_or_mask(S: np.ndarray, k: int) -> np.ndarray:
    """OR-symmetric kNN mask (keep edge if i in topk(j) OR j in topk(i))."""
    n = S.shape[0]
    k = min(k, n - 1)
    mask = np.zeros((n, n), dtype=bool)
    if k <= 0:
        return mask
    Snd = S.copy()
    np.fill_diagonal(Snd, -np.inf)
    for i in range(n):
        nbrs = np.argpartition(Snd[i], -k)[-k:]
        mask[i, nbrs] = True
    return mask | mask.T


def build_graph_affinity(D: np.ndarray, sigma: float, *, knn: bool, k: int,
                         eps: float) -> np.ndarray:
    """Affinity for graph rankers + sum-based submodular: zero diagonal,
    optional OR-kNN sparsification, epsilon floor on retained edges."""
    S = rbf(D, sigma)
    np.fill_diagonal(S, 0.0)
    if knn:
        mask = knn_or_mask(S, k)
        S = np.where(mask, S, 0.0)
        retained = mask
    else:
        retained = ~np.eye(S.shape[0], dtype=bool)
    # epsilon floor on retained edges keeps PageRank/DivRank connected
    S = S + eps * retained.astype(np.float64)
    np.fill_diagonal(S, 0.0)
    return S


def build_dense_affinity(D: np.ndarray, sigma: float) -> np.ndarray:
    """Full PSD-ish affinity for DPP (NEVER sparsified). Diagonal = 1."""
    S = rbf(D, sigma)
    np.fill_diagonal(S, 1.0)
    return S


def psd_repair(L: np.ndarray, mode: str = "clip", eps: float = 1e-9) -> np.ndarray:
    """Clip negative eigenvalues to 0 and add eps*I so log det is well-defined."""
    Ls = (L + L.T) / 2.0
    w, V = np.linalg.eigh(Ls)
    w = np.clip(w, 0.0, None)
    R = (V * w) @ V.T
    R = R + eps * np.eye(R.shape[0])
    return R
