"""Module 5 — submodular methods. Greedy-MAP insertion order = full ranking.

All select ALL items (full permutation), continuing past the point of zero/negative
marginal gain. Plain (non-lazy) greedy throughout — correct for both the monotone
objectives and the non-submodular Dasgupta dispersion term. DPP uses the fast
incremental (Cholesky/Schur) greedy MAP for log det.
"""

from __future__ import annotations

import numpy as np

from .affinity import psd_repair
from .rankers import id_keys, lexrank_scores


def _pick(gains: np.ndarray, remaining: np.ndarray, keys: np.ndarray) -> int:
    """argmax gain over remaining indices, ties broken by ascending id key."""
    g = gains[remaining]
    return int(remaining[np.lexsort((keys[remaining], -g))[0]])


def _l1norm(X: np.ndarray) -> np.ndarray:
    l1 = np.abs(X).sum(axis=1, keepdims=True)
    return X / np.where(l1 > 0, l1, 1.0)


def postdoc_scores(X: np.ndarray) -> np.ndarray:
    """PostDoc modular per-item score (coverage + magnitude, no diversity):
    x·S_D + |D|·Σ_u x_u  on L1-normalized embeddings."""
    Xn = _l1norm(X)
    S_D = Xn.sum(axis=0)
    return Xn @ S_D + X.shape[0] * Xn.sum(axis=1)


def postdoc(X: np.ndarray, ids: list, penalty: bool = True) -> list[int]:
    """PostDoc deep-submodular content selection (text-only: coverage − diversity
    + |D| magnitude; alignment term N/A). Greedy (1−1/e) when penalty on; a pure
    coverage sort when off. Uniform feature weights, L1-normalized embeddings.
    Returns a FULL ranking (greedy insertion order / score order)."""
    n = X.shape[0]
    keys = id_keys(ids)
    Xn = _l1norm(X)
    S_D = Xn.sum(axis=0)
    rowsum = Xn.sum(axis=1)
    sq = (Xn * Xn).sum(axis=1)
    coverage = Xn @ S_D + n * rowsum            # modular part (per item)
    if not penalty:
        return list(np.lexsort((keys, -coverage)))
    base = coverage - sq                         # includes the -||e||^2 self term
    S_A = np.zeros(X.shape[1])
    order, remaining = [], list(range(n))
    while remaining:
        rem = np.array(remaining)
        gains = base[rem] - 2.0 * (Xn[rem] @ S_A)
        e = int(rem[np.lexsort((keys[rem], -gains))[0]])
        order.append(e); remaining.remove(e)
        S_A += Xn[e]
    return order


def _pagerank_from_X(X: np.ndarray, damping: float = 0.85, iters: int = 200,
                     tol: float = 1e-10) -> np.ndarray:
    """Lin-Bilmes chunk PageRank: non-negative cosine sim -> row-stochastic ->
    damped power iteration (self-loops zeroed)."""
    n = X.shape[0]
    if n == 1:
        return np.array([1.0])
    norm = np.linalg.norm(X, axis=1, keepdims=True)
    Xn = X / np.where(norm > 0, norm, 1.0)
    S = np.clip(Xn @ Xn.T, 0.0, None)
    np.fill_diagonal(S, 0.0)
    W = S / (S.sum(axis=1, keepdims=True) + 1e-12)
    pr = np.full(n, 1.0 / n)
    for _ in range(iters):
        new = (1 - damping) / n + damping * (W.T @ pr)
        new /= new.sum()
        if np.max(np.abs(new - pr)) < tol:
            return new
        pr = new
    return pr


def lin_bilmes_scores(X: np.ndarray) -> np.ndarray:
    """Native per-item score = the L (PageRank / coverage) term."""
    return _pagerank_from_X(X)


def lin_bilmes(X: np.ndarray, ids: list, lam: float = 0.5) -> list[int]:
    """Lin & Bilmes (2011): greedy max of F(S)=L(S)+lambda*R(S), with
    L = sum of chunk PageRank (coverage) and R = sqrt of accumulated
    distance-to-centroid reward (concave -> diversity). At intra the item set is
    one cluster; at inter the items are clusters (single sqrt-group either way).
    Returns a FULL ranking (greedy insertion order)."""
    n = X.shape[0]
    keys = id_keys(ids)
    pr = _pagerank_from_X(X)
    d = np.linalg.norm(X - X.mean(axis=0, keepdims=True), axis=1)
    if d.max() > 0:
        d = d / d.max()
    A = 0.0
    order, remaining = [], list(range(n))
    while remaining:
        rem = np.array(remaining)
        dR = np.sqrt(A + d[rem]) - np.sqrt(A)
        gains = pr[rem] + lam * dR
        e = int(rem[np.lexsort((keys[rem], -gains))[0]])
        order.append(e); remaining.remove(e); A += d[e]
    return order


def _mod(gains: np.ndarray, prior, lam_q: float) -> np.ndarray:
    """Add an optional modular quality prior to marginal gains (lam_q=0 -> vanilla)."""
    if prior is None or lam_q == 0.0:
        return gains
    return gains + lam_q * np.asarray(prior, dtype=float)


# ── facility location ────────────────────────────────────────────────────────

def facility_location(S: np.ndarray, ids: list, prior=None, lam_q=0.0) -> list[int]:
    n = S.shape[0]
    keys = id_keys(ids)
    cur_max = np.zeros(n)
    order, remaining = [], list(range(n))
    while remaining:
        rem = np.array(remaining)
        gains = _mod(np.maximum(S - cur_max[:, None], 0.0).sum(axis=0), prior, lam_q)
        e = _pick(gains, rem, keys)
        order.append(e); remaining.remove(e)
        cur_max = np.maximum(cur_max, S[:, e])
    return order


# ── saturated coverage ───────────────────────────────────────────────────────

def saturated_coverage(S: np.ndarray, alpha: float, ids: list, prior=None, lam_q=0.0) -> list[int]:
    n = S.shape[0]
    keys = id_keys(ids)
    cap = alpha * S.sum(axis=1)
    cov = np.zeros(n)
    order, remaining = [], list(range(n))
    while remaining:
        rem = np.array(remaining)
        cur = np.minimum(cov, cap)
        newcov = np.minimum(cov[:, None] + S, cap[:, None])
        gains = _mod((newcov - cur[:, None]).sum(axis=0), prior, lam_q)
        e = _pick(gains, rem, keys)
        order.append(e); remaining.remove(e)
        cov = cov + S[:, e]
    return order


# ── graph cut ─────────────────────────────────────────────────────────────────

def graph_cut(S: np.ndarray, lam: float, ids: list, prior=None, lam_q=0.0) -> list[int]:
    n = S.shape[0]
    keys = id_keys(ids)
    to_S = np.zeros(n)
    member = np.zeros(n, dtype=bool)
    f_cur = 0.0
    order, remaining = [], list(range(n))
    while remaining:
        gains = np.full(n, -np.inf)
        for e in remaining:
            toS_new = to_S + S[:, e]
            out_mask = ~member.copy(); out_mask[e] = False
            in_mask = member.copy(); in_mask[e] = True
            f_e = toS_new[out_mask].sum() - lam * toS_new[in_mask].sum()
            gains[e] = f_e - f_cur
        gains = _mod(gains, prior, lam_q)
        rem = np.array(remaining)
        e = _pick(gains, rem, keys)
        # recompute f at chosen e
        toS_new = to_S + S[:, e]
        out_mask = ~member.copy(); out_mask[e] = False
        in_mask = member.copy(); in_mask[e] = True
        f_cur = toS_new[out_mask].sum() - lam * toS_new[in_mask].sum()
        to_S = toS_new; member[e] = True
        order.append(e); remaining.remove(e)
    return order


# ── DPP (log det greedy MAP) ─────────────────────────────────────────────────

def dpp_quality(S_graph_for_lexrank: np.ndarray | None, q_mode: str, beta: float,
                n: int, custom_q=None) -> np.ndarray:
    """Base quality vector q (before exponent). lexrank_centrality uses LexRank on
    the SAME graph. custom is a flagged hook (defaults to uniform with a note)."""
    if q_mode == "uniform":
        base = np.ones(n)
    elif q_mode == "lexrank_centrality":
        c = lexrank_scores(S_graph_for_lexrank)
        rng = c.max() - c.min()
        base = (c - c.min()) / rng + 1e-6 if rng > 0 else np.ones(n)
    elif q_mode == "custom":
        base = np.ones(n) if custom_q is None else np.asarray(custom_q, dtype=float)
    else:
        raise ValueError(q_mode)
    return np.power(np.clip(base, 1e-12, None), beta)


def dpp_logdet(S_dense: np.ndarray, q: np.ndarray, ids: list,
               psd_mode: str = "clip") -> tuple[list[int], bool]:
    """Greedy MAP for log det(L_S), L = diag(q) S diag(q). Returns (order, degenerate)."""
    n = S_dense.shape[0]
    keys = id_keys(ids)
    L = (q[:, None] * S_dense) * q[None, :]
    L = psd_repair(L, mode=psd_mode)
    d2 = np.diag(L).astype(np.float64).copy()
    c = np.zeros((n, 0))
    order, remaining = [], list(range(n))
    degenerate = False
    while remaining:
        rem = np.array(remaining)
        if np.nanmax(d2[rem]) <= 1e-12:
            degenerate = True
            # append the rest by descending residual gain then id
            rest = list(rem[np.lexsort((keys[rem], -d2[rem]))])
            order.extend(int(x) for x in rest)
            break
        j = _pick(np.where(d2 > 0, np.log(np.clip(d2, 1e-300, None)), -np.inf), rem, keys)
        order.append(j); remaining.remove(j)
        if remaining:
            cj = c[j]
            denom = np.sqrt(d2[j])
            e = (L[:, j] - c @ cj) / denom
            c = np.concatenate([c, e[:, None]], axis=1)
            d2 = d2 - e ** 2
            d2[j] = 0.0
    return order, degenerate


# ── Dasgupta (g + d_w * h dispersion) ─────────────────────────────────────────

def dasgupta(S: np.ndarray, d_w: float, h_mode: str, ids: list, prior=None, lam_q=0.0) -> list[int]:
    """g = facility_location; h dispersion uses distance (1 - RBF_sim). PLAIN greedy.
    min_dispersion seeds the first pick by g alone; sum_dispersion needs no seed."""
    n = S.shape[0]
    keys = id_keys(ids)
    Ddisp = 1.0 - S
    np.fill_diagonal(Ddisp, 0.0)

    cur_max = np.zeros(n)                 # facility-location (g) state
    sumdisp_to_S = np.zeros(n)           # sum-dispersion state
    h_S = 0.0                            # current h(S) for min-dispersion (0 if |S|<2)
    order, remaining = [], list(range(n))

    while remaining:
        rem = np.array(remaining)
        g_gain = np.maximum(S - cur_max[:, None], 0.0).sum(axis=0)

        if h_mode == "sum":
            gains = g_gain + d_w * sumdisp_to_S
        else:  # min dispersion
            if len(order) == 0:
                gains = g_gain                                  # g-only seed
            else:
                min_to_S = Ddisp[:, order].min(axis=1)
                if len(order) == 1:
                    new_h = min_to_S                            # first pair
                else:
                    new_h = np.minimum(h_S, min_to_S)
                gains = g_gain + d_w * (new_h - h_S)

        gains = _mod(gains, prior, lam_q)
        e = _pick(gains, rem, keys)

        # update states
        prev_len = len(order)
        if h_mode == "min" and prev_len >= 1:
            cand_min = Ddisp[e, order].min()
            h_S = cand_min if prev_len == 1 else min(h_S, cand_min)
        sumdisp_to_S = sumdisp_to_S + Ddisp[:, e]
        cur_max = np.maximum(cur_max, S[:, e])
        order.append(e); remaining.remove(e)
    return order
