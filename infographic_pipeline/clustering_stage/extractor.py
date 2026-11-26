"""Importance extraction from clusters using two graph-based methods.

For each community produced by any clustering algorithm, we extract the
most important, non-redundant chunks using:

  1. LexRank + MMR
     a. Build a KNN similarity graph from the cluster's combined sim sub-matrix.
     b. Weighted PageRank (LexRank) → semantic centrality scores.
     c. Betweenness centrality (on distance-weighted edges) → bridge/dependency scores.
     d. importance = 0.7 * lexrank_norm + 0.3 * betweenness_norm
     e. Greedy MMR selection: MMR(i) = λ*importance(i) − (1−λ)*max_sim(i, selected)

  2. DivRank
     a. Same KNN graph + LexRank to identify the query node (highest centrality).
     b. DivRank random walk with prior concentrated on the query node.
        r_new(v) ∝ [(1−d)*q(v) + d*∑_u r(u)*A(u,v)/W(u)] / r(v)
        The denominator r(v) is the diversity penalty.
     c. Select top-k by final DivRank score (diversity is already embedded).

Both methods use the SAME combined similarity matrix that was used during
clustering (the exact weighted sum of body/neighborhood/heading/position sims).

top_k default: max(1, round(sqrt(N))) where N = cluster size.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import networkx as nx
import numpy as np

from .chunker import Chunk


# ── result types ──────────────────────────────────────────────────────────────

@dataclass
class ChunkScore:
    chunk_id:    int
    lexrank:     float
    betweenness: float
    importance:  float
    mmr_score:   float | None = None
    divrank:     float | None = None


@dataclass
class ExtractionResult:
    method:            str
    n_selected:        int
    selected_chunk_ids: list[int]
    selected_chunks:   list[dict]
    scores:            list[ChunkScore]
    graph_stats:       dict


# ── shared helpers ─────────────────────────────────────────────────────────────

def _chunk_dict(c: Chunk) -> dict:
    return {
        "id":                       c.id,
        "text":                     c.text,
        "heading":                  c.heading,
        "section_idx":              c.section_idx,
        "subsection_idx":           c.subsection_idx,
        "chunk_idx_within_section": c.chunk_idx_within_section,
        "position":                 c.position,
        "token_count":              c.token_count,
        "doc_id":                   c.doc_id,
        "doc_name":                 c.doc_name,
    }


def _normalize_0_1(arr: np.ndarray) -> np.ndarray:
    mn, mx = float(arr.min()), float(arr.max())
    if mx == mn:
        return np.ones_like(arr, dtype=np.float32)
    return ((arr - mn) / (mx - mn)).astype(np.float32)


def _build_knn_graph(sim_matrix: np.ndarray, k: int) -> nx.Graph:
    """Build a weighted undirected KNN graph from a similarity matrix.

    For each node, only the top-k neighbours (by similarity) are kept.
    Edge attributes: weight = similarity, distance = 1 - similarity.
    """
    n = sim_matrix.shape[0]
    k = min(k, n - 1)
    G = nx.Graph()
    G.add_nodes_from(range(n))

    for i in range(n):
        row = sim_matrix[i].copy()
        row[i] = -1.0               # exclude self
        top_k = np.argsort(row)[-k:]
        for j in top_k:
            if row[j] > 0 and not G.has_edge(i, j):
                w = float(row[j])
                G.add_edge(i, j, weight=w, distance=1.0 - w)
    return G


def _lexrank_betweenness(
    G: nx.Graph, n: int, alpha: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return (lexrank_scores, betweenness_scores), both shape (n,), unnormalised."""
    if G.number_of_edges() == 0:
        return np.full(n, 1.0 / n, dtype=np.float32), np.zeros(n, dtype=np.float32)

    lr_raw = nx.pagerank(G, alpha=alpha, weight="weight")
    bt_raw = nx.betweenness_centrality(G, weight="distance")

    lr = np.array([lr_raw.get(i, 0.0) for i in range(n)], dtype=np.float32)
    bt = np.array([bt_raw.get(i, 0.0) for i in range(n)], dtype=np.float32)
    return lr, bt


def _graph_stats(G: nx.Graph, n: int) -> dict:
    edges = G.number_of_edges()
    max_edges = n * (n - 1) / 2
    weights = [d["weight"] for _, _, d in G.edges(data=True)]
    return {
        "cluster_size":    n,
        "graph_edges":     edges,
        "graph_density":   round(edges / max_edges, 4) if max_edges > 0 else 0.0,
        "avg_similarity":  round(float(np.mean(weights)), 4) if weights else 0.0,
    }


# ── LexRank + MMR ─────────────────────────────────────────────────────────────

def extract_lexrank_mmr(
    cluster_chunks: list[Chunk],
    cluster_sim: np.ndarray,
    params: dict,
) -> ExtractionResult:
    """Select important, diverse chunks via LexRank + betweenness + MMR.

    Args:
        cluster_chunks: Chunk objects for this community (in index order).
        cluster_sim:    (N, N) sub-matrix of combined_sim for this community.
        params:         the "extraction" block from hyperparams.json.
    """
    n   = len(cluster_chunks)
    k   = params.get("knn_k", 10)
    G   = _build_knn_graph(cluster_sim, k)

    lr_raw, bt_raw = _lexrank_betweenness(G, n, params.get("pagerank_alpha", 0.85))
    lr_norm = _normalize_0_1(lr_raw)
    bt_norm = _normalize_0_1(bt_raw)

    lw = params.get("lexrank_weight", 0.7)
    bw = params.get("betweenness_weight", 0.3)
    importance = lw * lr_norm + bw * bt_norm

    top_k = params.get("top_k") or max(1, round(math.sqrt(n)))
    top_k = min(top_k, n)
    lam   = params.get("mmr_lambda", 0.7)

    # Greedy MMR selection
    selected: list[int] = [int(np.argmax(importance))]
    candidates = [i for i in range(n) if i != selected[0]]

    while len(selected) < top_k and candidates:
        best_i, best_score = -1, float("-inf")
        for c in candidates:
            redundancy = max(float(cluster_sim[c, s]) for s in selected)
            score = lam * float(importance[c]) - (1.0 - lam) * redundancy
            if score > best_score:
                best_score, best_i = score, c
        selected.append(best_i)
        candidates.remove(best_i)

    # Build per-node score records
    scores: list[ChunkScore] = []
    for i in range(n):
        mmr_val: float | None = None
        if i in selected:
            prev = [s for s in selected if s != i]
            red  = max((float(cluster_sim[i, s]) for s in prev), default=0.0)
            mmr_val = lam * float(importance[i]) - (1.0 - lam) * red
        scores.append(ChunkScore(
            chunk_id=cluster_chunks[i].id,
            lexrank=float(lr_raw[i]),
            betweenness=float(bt_raw[i]),
            importance=float(importance[i]),
            mmr_score=mmr_val,
        ))

    return ExtractionResult(
        method="lexrank_mmr",
        n_selected=len(selected),
        selected_chunk_ids=[cluster_chunks[i].id for i in selected],
        selected_chunks=[_chunk_dict(cluster_chunks[i]) for i in selected],
        scores=scores,
        graph_stats=_graph_stats(G, n),
    )


# ── DivRank ───────────────────────────────────────────────────────────────────

def _divrank_iterate(
    G: nx.Graph,
    n: int,
    query_node: int,
    d: float = 0.85,
    max_iter: int = 100,
    tol: float = 1e-6,
) -> np.ndarray:
    """DivRank random walk with prior concentrated on query_node.

    Update rule:
        r_new(v) ∝ [(1−d)*q(v) + d * Σ_u r(u)*A(u,v)/W(u)] / r(v)

    The division by r(v) is the diversity penalty: already-popular nodes
    receive diminishing increments, forcing the walk to explore other regions.

    Returns normalised score vector of shape (n,).
    """
    # Prior: all mass on query_node
    q = np.zeros(n, dtype=np.float64)
    q[query_node] = 1.0

    # Initialise with uniform distribution
    r = np.full(n, 1.0 / n, dtype=np.float64)

    # Precompute out-degree weights (sum of edge weights leaving each node)
    out_w = np.array(
        [sum(G[u][v].get("weight", 1.0) for v in G.neighbors(u)) for u in range(n)],
        dtype=np.float64,
    )

    for _ in range(max_iter):
        r_new = np.zeros(n, dtype=np.float64)
        for v in range(n):
            rw = 0.0
            for u in G.neighbors(v):
                w_uv = G[u][v].get("weight", 1.0)
                if out_w[u] > 0:
                    rw += r[u] * w_uv / out_w[u]
            numerator = (1.0 - d) * q[v] + d * rw
            # Diversity penalty: divide by current score (clamped away from 0)
            r_new[v] = numerator / max(r[v], 1e-12)

        total = r_new.sum()
        if total > 0:
            r_new /= total

        diff = float(np.abs(r_new - r).sum())
        r = r_new
        if diff < tol:
            break

    return r.astype(np.float32)


def extract_divrank(
    cluster_chunks: list[Chunk],
    cluster_sim: np.ndarray,
    params: dict,
) -> ExtractionResult:
    """Select important, diverse chunks via DivRank.

    The prior for the random walk is the highest-LexRank node (most central),
    which seeds the walk towards the dominant semantic region while the
    diversity penalty ensures coverage across the rest of the cluster.

    Args:
        cluster_chunks: Chunk objects for this community (in index order).
        cluster_sim:    (N, N) sub-matrix of combined_sim for this community.
        params:         the "extraction" block from hyperparams.json.
    """
    n = len(cluster_chunks)
    k = params.get("knn_k", 10)
    G = _build_knn_graph(cluster_sim, k)

    # LexRank to find query node and to populate score records
    lr_raw, bt_raw = _lexrank_betweenness(G, n, params.get("pagerank_alpha", 0.85))
    query_node = int(np.argmax(lr_raw))

    lr_norm = _normalize_0_1(lr_raw)
    bt_norm = _normalize_0_1(bt_raw)
    lw = params.get("lexrank_weight", 0.7)
    bw = params.get("betweenness_weight", 0.3)
    importance = lw * lr_norm + bw * bt_norm

    dr_scores = _divrank_iterate(
        G,
        n,
        query_node,
        d=params.get("divrank_d", 0.85),
    )

    top_k = params.get("top_k") or max(1, round(math.sqrt(n)))
    top_k = min(top_k, n)

    # Select top-k by DivRank score (diversity is built in via penalty)
    selected = np.argsort(dr_scores)[-top_k:][::-1].tolist()

    stats = _graph_stats(G, n)
    stats["query_node"]     = query_node
    stats["query_chunk_id"] = cluster_chunks[query_node].id

    scores: list[ChunkScore] = [
        ChunkScore(
            chunk_id=cluster_chunks[i].id,
            lexrank=float(lr_raw[i]),
            betweenness=float(bt_raw[i]),
            importance=float(importance[i]),
            divrank=float(dr_scores[i]),
        )
        for i in range(n)
    ]

    return ExtractionResult(
        method="divrank",
        n_selected=len(selected),
        selected_chunk_ids=[cluster_chunks[i].id for i in selected],
        selected_chunks=[_chunk_dict(cluster_chunks[i]) for i in selected],
        scores=scores,
        graph_stats=stats,
    )


# ── community-level dispatcher ─────────────────────────────────────────────────

def extract_community(
    node_ids: list[int],
    all_chunks: list[Chunk],
    combined_sim: np.ndarray,
    params: dict,
) -> dict:
    """Run both extraction methods on a single community.

    Args:
        node_ids:     chunk indices (into all_chunks) belonging to this community.
        all_chunks:   full chunk list from the document.
        combined_sim: (N_total, N_total) combined similarity matrix.
        params:       the "extraction" block from hyperparams.json.

    Returns a dict with "n_chunks", "lexrank_mmr", and "divrank" keys.
    """
    if len(node_ids) == 0:
        return {"n_chunks": 0, "lexrank_mmr": None, "divrank": None}

    cluster_chunks = [all_chunks[i] for i in node_ids]
    idx            = np.array(node_ids, dtype=int)
    cluster_sim    = combined_sim[np.ix_(idx, idx)]

    lm_result  = extract_lexrank_mmr(cluster_chunks, cluster_sim, params)
    dr_result  = extract_divrank(cluster_chunks, cluster_sim, params)

    def _serialise(res: ExtractionResult) -> dict:
        return {
            "n_selected":        res.n_selected,
            "selected_chunk_ids": res.selected_chunk_ids,
            "selected_chunks":   res.selected_chunks,
            "scores": [
                {
                    "chunk_id":    s.chunk_id,
                    "lexrank":     round(s.lexrank, 6),
                    "betweenness": round(s.betweenness, 6),
                    "importance":  round(s.importance, 6),
                    **({"mmr_score": round(s.mmr_score, 6)} if s.mmr_score is not None else {}),
                    **({"divrank":   round(s.divrank,   6)} if s.divrank   is not None else {}),
                }
                for s in res.scores
            ],
            "graph_stats": res.graph_stats,
        }

    return {
        "n_chunks":    len(node_ids),
        "lexrank_mmr": _serialise(lm_result),
        "divrank":     _serialise(dr_result),
    }
