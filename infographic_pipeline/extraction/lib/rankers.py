"""Module 4 — rankers. Each returns a FULL ranking (ordered list of node indices).

Determinism: power iteration to a fixed tolerance; score ties broken by ascending
id (handled by ``order_from_scores`` / greedy lexsort on the id key).
"""

from __future__ import annotations

import numpy as np


# ── ordering helpers ─────────────────────────────────────────────────────────

def id_keys(ids: list) -> np.ndarray:
    """Numeric sort key for tie-break (ascending id)."""
    def k(x):
        try:
            return float(x)
        except (TypeError, ValueError):
            return float(hash(str(x)) % (10 ** 9))
    return np.array([k(x) for x in ids], dtype=float)


def order_from_scores(scores: np.ndarray, ids: list) -> list[int]:
    """Return node indices ordered by score desc, ties broken by ascending id."""
    keys = id_keys(ids)
    return list(np.lexsort((keys, -scores)))


# ── edge transform (LexRank / LexRank+MMR) ──────────────────────────────────

def apply_edge(S: np.ndarray, edge: str) -> np.ndarray:
    if edge == "continuous":
        return S
    thr = {"thr0.1": 0.1, "thr0.3": 0.3, "thr0.5": 0.5}[edge]
    out = np.where(S >= thr, S, 0.0)
    np.fill_diagonal(out, 0.0)
    return out


# ── LexRank (weighted PageRank stationary dist) ──────────────────────────────

def lexrank_scores(S: np.ndarray, damping: float = 0.85, tol: float = 1e-10,
                   max_iter: int = 1000, teleport: np.ndarray | None = None) -> np.ndarray:
    """Weighted PageRank stationary distribution. `teleport` is an optional
    personalization prior (the quality hook); None reproduces uniform teleport
    (vanilla) exactly."""
    n = S.shape[0]
    if n == 1:
        return np.array([1.0])
    u = np.full(n, 1.0 / n) if teleport is None else teleport / teleport.sum()
    rowsum = S.sum(axis=1)
    dangling = rowsum == 0
    T = np.zeros_like(S)
    nz = ~dangling
    T[nz] = S[nz] / rowsum[nz, None]
    r = np.full(n, 1.0 / n)
    for _ in range(max_iter):
        dangling_mass = r[dangling].sum()
        r_new = (1 - damping) * u + damping * (T.T @ r + dangling_mass * u)
        s = r_new.sum()
        if s > 0:
            r_new /= s
        if np.abs(r_new - r).sum() < tol:
            r = r_new
            break
        r = r_new
    return r


def lexrank(S: np.ndarray, edge: str, ids: list, damping=0.85, teleport=None,
            **kw) -> list[int]:
    scores = lexrank_scores(apply_edge(S, edge), damping=damping, teleport=teleport, **kw)
    return order_from_scores(scores, ids)


# ── DivRank (vertex-reinforced random walk, continuous graph only) ───────────

def divrank_scores(S: np.ndarray, damping: float = 0.85, tol: float = 1e-10,
                   max_iter: int = 1000, prior: np.ndarray | None = None) -> np.ndarray:
    """Vertex-reinforced random walk. `prior` is the optional quality teleport
    prior; None reproduces the uniform prior (vanilla) exactly."""
    n = S.shape[0]
    if n == 1:
        return np.array([1.0])
    W = S.copy()
    np.fill_diagonal(W, 0.0)
    prior = np.full(n, 1.0 / n) if prior is None else prior / prior.sum()
    pi = np.full(n, 1.0 / n)
    lam = damping
    for _ in range(max_iter):
        Z = W @ pi                                  # Z_i = sum_k w_ik pi_k
        # P_t(i,j) = (1-lam) prior_j + lam * w_ij pi_j / Z_i  (rows with Z_i=0 -> teleport)
        reinforced = (W * pi[None, :])
        with np.errstate(divide="ignore", invalid="ignore"):
            reinforced = np.where(Z[:, None] > 0, reinforced / Z[:, None], 0.0)
        # next pi_j = sum_i pi_i [ (1-lam) prior_j + lam reinforced_ij ]
        teleport = (1 - lam) * prior * pi.sum()
        pi_new = teleport + lam * (reinforced.T @ pi)
        s = pi_new.sum()
        if s > 0:
            pi_new /= s
        if np.abs(pi_new - pi).sum() < tol:
            pi = pi_new
            break
        pi = pi_new
    return pi


def divrank(S: np.ndarray, ids: list, damping=0.85, prior=None, **kw) -> list[int]:
    return order_from_scores(divrank_scores(S, damping=damping, prior=prior, **kw), ids)


# ── MMR (pure) and LexRank+MMR ───────────────────────────────────────────────

def mmr_order(relevance: np.ndarray, S_pair: np.ndarray, lam: float,
              ids: list) -> list[int]:
    """Greedy full ordering. relevance[i] = sim(item_i, query);
    redundancy = max sim (S_pair) to already-selected."""
    n = len(relevance)
    keys = id_keys(ids)
    selected: list[int] = []
    remaining = set(range(n))
    maxsim = np.full(n, -np.inf)                    # max sim to selected set
    while remaining:
        rem = np.array(sorted(remaining))
        red = np.where(np.isneginf(maxsim[rem]), 0.0, maxsim[rem])
        mmr = lam * relevance[rem] - (1 - lam) * red
        # tie-break ascending id
        pick = rem[np.lexsort((keys[rem], -mmr))[0]]
        selected.append(int(pick))
        remaining.discard(int(pick))
        maxsim = np.maximum(maxsim, S_pair[pick])
    return selected


def lexrank_mmr_order(S_graph: np.ndarray, edge: str, S_pair: np.ndarray,
                      lam: float, ids: list, damping=0.85, teleport=None, **kw) -> list[int]:
    importance = lexrank_scores(apply_edge(S_graph, edge), damping=damping,
                                teleport=teleport, **kw)
    # normalize importance to [0,1] as relevance
    rng = importance.max() - importance.min()
    rel = (importance - importance.min()) / rng if rng > 0 else np.ones_like(importance)
    return mmr_order(rel, S_pair, lam, ids)
