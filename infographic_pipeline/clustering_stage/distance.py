"""Pairwise similarity/distance matrices and unweighted metric reporting.

Five individual similarity metrics:
  body         : cosine similarity of UMAP-reduced body embeddings
  neighborhood : cosine similarity of UMAP-reduced neighborhood embeddings
  heading      : cosine similarity of UMAP-reduced heading embeddings
  position     : two-tier positional similarity — a fine-grained proximity
                 gradient WITHIN a document and a single constant baseline
                 BETWEEN any two distinct documents
  tfidf        : TF-IDF cosine similarity; captures exact-term and rare-term
                 overlap that dense embeddings smooth over

All matrices are float32, symmetric, diagonal = 0, values in [0, 1].

The combined similarity is the weighted sum of the five individual matrices
using the weights from hyperparams["distance_weights"].
The corresponding distance matrix (for HDBSCAN) is 1 - combined_sim with
the diagonal explicitly zeroed.

Position metric notes (two-tier)
--------------------------------
`position_sim` is a TWO-TIER kernel over rank-normalised intra-document
positions p in [0, 1]:
  * WITHIN a document  : s_in[i,j] = 1 / (1 + scale * |p_i - p_j|),
                         a smooth proximity gradient in [1/(1+scale), 1].
  * BETWEEN documents  : a single constant `cross_doc_sim`, identical for
                         every pair of distinct documents and required to be
                         <= 1/(1+scale) so cross-doc pairs are never closer
                         than the farthest within-doc pair.
There is no rotary cos/sin encoding and the cross-document term does not vary
by document content.

The same structure has a feature-space twin used by the feature-matrix
clustering path (`position_feature_block`): each chunk becomes
  [ p , sqrt(doc_separation) * onehot(doc_index) ]
so that ||f_i - f_j||^2 = (p_i - p_j)^2 within a document and
(p_i - p_j)^2 + 2*doc_separation between any two distinct documents.
`doc_separation` is DERIVED from `cross_doc_sim` (not configured separately)
via `derive_doc_separation` so the two paths encode the same cross-document
magnitude: 2*doc_separation == 1 - cross_doc_sim (the sim→distance value).

TF-IDF implementation notes
----------------------------
TfidfVectorizer is fit on chunk body texts with sublinear_tf=True (log scaling)
and optional bigrams.  The same sparse TF-IDF matrix is reused by
`tfidf_lsa()` (called from cluster/__init__.py) to build LSA-reduced feature
vectors for KMeans/GMM/Spectral/Agglomerative — the vectorizer is fit once and
passed through via `compute_similarity_matrices` return dict key "_tfidf_mat".
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .chunker import Chunk


# ── individual similarity helpers ─────────────────────────────────────────────

def _cosine_sim(emb: np.ndarray) -> np.ndarray:
    """(N, D) float32 → (N, N) cosine similarity, diagonal=0, clamped [0, 1]."""
    norms = np.linalg.norm(emb, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    unit  = emb / norms
    sim   = (unit @ unit.T).astype(np.float32)
    sim   = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim


def _euclidean_sim(emb: np.ndarray) -> np.ndarray:
    """(N, D) float32 → (N, N) similarity from Euclidean distance, diag=0, in [0, 1].

    The pairwise Euclidean distance is scaled by its maximum so that it lands in
    [0, 1] and converted to a similarity (1 − scaled distance).  This lets the
    Euclidean metric slot into the existing weighted-sum / sim_to_dist machinery
    unchanged (same [0,1] convention, same diagonal handling as _cosine_sim).

    The scaling is linear, so the resulting combined distance (1 − sim) is a
    monotone rescaling of the raw Euclidean distance — density-based clustering
    (HDBSCAN) on it is equivalent to clustering on raw Euclidean distance.
    """
    sq   = np.einsum("ij,ij->i", emb, emb)
    d2   = sq[:, None] + sq[None, :] - 2.0 * (emb @ emb.T)
    dist = np.sqrt(np.maximum(d2, 0.0))
    dmax = float(dist.max())
    if dmax <= 0.0:
        dmax = 1.0
    sim = (1.0 - dist / dmax).astype(np.float32)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim


def intra_doc_positions(
    chunks: list[Chunk],
    doc_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Rank-normalised intra-document position p in [0, 1] for each chunk.

    For each document, chunks are ranked in document order (by chunk.position,
    which is monotonic in reading order) and the rank is divided by
    (n_chunks_in_that_doc - 1).  The first chunk of a document gets p = 0.0 and
    the last gets p = 1.0.  A document with a single chunk gets p = 0.0.

    Args:
        chunks:  list of Chunk objects (uses chunk.position and chunk.doc_id).
        doc_ids: optional precomputed (N,) doc id array; derived from chunks
                 if not supplied.

    Returns:
        (N,) float64 array of rank-normalised positions in [0, 1].
    """
    if doc_ids is None:
        doc_ids = np.array([c.doc_id for c in chunks], dtype=np.int64)
    raw = np.array([c.position for c in chunks], dtype=np.float64)
    out = np.zeros(len(chunks), dtype=np.float64)
    for d in np.unique(doc_ids):
        idx = np.where(doc_ids == d)[0]
        order = np.argsort(raw[idx], kind="stable")     # positions of ascending rank
        ranks = np.empty(len(idx), dtype=np.float64)
        ranks[order] = np.arange(len(idx), dtype=np.float64)
        denom = max(len(idx) - 1, 1)                     # single-chunk doc → /1 → 0.0
        out[idx] = ranks / denom
    return out


def position_sim(
    positions,
    doc_ids,
    cross_doc_sim: float = 0.0,
    scale: float = 10.0,
) -> np.ndarray:
    """Two-tier positional similarity matrix (N, N) in [0, 1].

    Within a document the kernel is a smooth proximity gradient
      s_in[i,j] = 1 / (1 + scale * |p_i - p_j|)        in [1/(1+scale), 1]
    Between any two distinct documents the similarity is the single constant
    `cross_doc_sim`, identical for every cross-document pair.

    The diagonal is set to 1.0 by convention (self-proximity); it is zeroed
    later by weighted_combined_sim, consistent with the rest of the pipeline.

    Args:
        positions:     (N,) rank-normalised intra-document position in [0, 1]
        doc_ids:       (N,) integer document ID per chunk
        cross_doc_sim: constant similarity for ALL cross-document pairs; should
                       be <= 1/(1+scale) so cross-doc never beats within-doc
        scale:         within-document proximity steepness (larger = sharper)
    """
    positions = np.asarray(positions, dtype=np.float64)
    doc_ids   = np.asarray(doc_ids)
    n = positions.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)

    diff  = np.abs(positions[:, None] - positions[None, :])      # (N, N)
    s_in  = 1.0 / (1.0 + scale * diff)                            # within-doc gradient
    same  = (doc_ids[:, None] == doc_ids[None, :])
    S     = np.where(same, s_in, cross_doc_sim).astype(np.float32)
    np.fill_diagonal(S, 1.0)     # diagonal convention; zeroed in weighted_combined_sim
    return S


def derive_doc_separation(cross_doc_sim: float) -> float:
    """Derive the feature-space document separation from `cross_doc_sim`.

    The similarity-matrix path turns a cross-document pair into a distance of
    (1 - cross_doc_sim).  The feature-matrix path adds 2*doc_separation to the
    squared distance of any cross-document pair.  Equating the two magnitudes
      2 * doc_separation == 1 - cross_doc_sim
    keeps both representations encoding the same cross-document gap, so the two
    knobs never drift apart.  doc_separation is therefore not configured
    independently — it is always derived here.
    """
    return (1.0 - float(cross_doc_sim)) / 2.0


def position_feature_block(
    positions,
    doc_ids,
    doc_separation: float,
) -> np.ndarray:
    """Feature-space twin of `position_sim`: (N, 1 + D) orthogonal-doc block.

    Each chunk row is [ p , sqrt(doc_separation) * onehot(doc_index) ] where
    doc_index is a CONTIGUOUS remap of doc_ids to 0..D-1.  Consequently
      ||f_i - f_j||^2 = (p_i - p_j)^2                      (same document)
      ||f_i - f_j||^2 = (p_i - p_j)^2 + 2*doc_separation   (distinct documents)
    and the cross-document term is identical for every pair of distinct docs.

    The caller scales the whole block by sqrt(w_position) before concatenating
    it into the global feature matrix.

    Args:
        positions:      (N,) rank-normalised intra-document position in [0, 1]
        doc_ids:        (N,) integer document ID per chunk
        doc_separation: derived via derive_doc_separation(cross_doc_sim)

    Returns:
        (N, 1 + D) float32 array, where D = number of distinct documents.
    """
    positions = np.asarray(positions, dtype=np.float32)
    doc_ids   = np.asarray(doc_ids)
    n = positions.shape[0]
    if n == 0:
        return np.zeros((0, 1), dtype=np.float32)

    _, inv = np.unique(doc_ids, return_inverse=True)     # contiguous 0..D-1
    D = int(inv.max()) + 1
    onehot = np.zeros((n, D), dtype=np.float32)
    onehot[np.arange(n), inv] = 1.0
    block = np.concatenate(
        [positions[:, None], np.sqrt(max(doc_separation, 0.0)) * onehot],
        axis=1,
    )
    return block.astype(np.float32)


def _make_tfidf_matrix(chunks: list[Chunk], params: dict):
    """Fit a TF-IDF vectorizer on chunk body texts and return the sparse matrix.

    Args:
        chunks: list of Chunk objects; only chunk.text is used.
        params: the "tfidf" block from hyperparams.json.

    Returns:
        sparse (N, vocab) TF-IDF matrix (scipy csr_matrix).
    """
    texts = [c.text if c.text.strip() else " " for c in chunks]
    ngram = params.get("ngram_range", [1, 2])
    vect  = TfidfVectorizer(
        ngram_range=tuple(ngram),
        min_df=params.get("min_df", 1),
        max_df=params.get("max_df", 0.90),
        sublinear_tf=params.get("sublinear_tf", True),
        stop_words=params.get("stop_words", "english") or None,
        analyzer="word",
    )
    return vect.fit_transform(texts)


def _tfidf_sim_from_mat(tfidf_mat) -> np.ndarray:
    """(N, N) TF-IDF cosine similarity from a sparse TF-IDF matrix.

    Rows are already L2-normalised by TfidfVectorizer (default norm='l2'),
    so dot product == cosine similarity.  We re-normalise explicitly to be
    safe, then materialise the dense (N, N) result.
    """
    mat_norm = normalize(tfidf_mat, norm="l2")
    sim = (mat_norm @ mat_norm.T).toarray().astype(np.float32)
    sim = np.clip(sim, 0.0, 1.0)
    np.fill_diagonal(sim, 0.0)
    return sim


# ── public: LSA-reduced TF-IDF vectors for the feature matrix ─────────────────

def tfidf_lsa(tfidf_mat, n_components: int) -> np.ndarray:
    """Reduce a sparse TF-IDF matrix to dense (N, n_components) via LSA.

    TruncatedSVD (Latent Semantic Analysis) is the standard dimensionality
    reduction for sparse TF-IDF; it is deterministic and does not require
    UMAP's stochastic optimisation.  Rows are L2-normalised before return so
    that Euclidean distance in the feature matrix approximates cosine distance.

    If the vocabulary is smaller than n_components the output is zero-padded
    to exactly (N, n_components) so that feature matrix shapes stay consistent.

    Args:
        tfidf_mat:    sparse (N, vocab) TF-IDF matrix from _make_tfidf_matrix.
        n_components: target column count (should match UMAP n_components).

    Returns:
        (N, n_components) float32 array, L2-normalised rows.
    """
    n_samples, n_features = tfidf_mat.shape
    max_comp = max(1, min(n_components, n_features - 1, n_samples - 1))

    svd = TruncatedSVD(n_components=max_comp, random_state=42)
    lsa = svd.fit_transform(tfidf_mat)          # (N, max_comp), dense

    if lsa.shape[1] < n_components:
        padding = np.zeros((lsa.shape[0], n_components - lsa.shape[1]), dtype=np.float32)
        lsa     = np.hstack([lsa.astype(np.float32), padding])

    return normalize(lsa, norm="l2").astype(np.float32)


# ── main API ──────────────────────────────────────────────────────────────────

def resolve_position_params(position_params: dict | None) -> tuple[float, float]:
    """Read and validate the (scale, cross_doc_sim) position config.

    Enforces the constraint cross_doc_sim <= 1/(1+scale): a cross-document pair
    must never be more similar than the farthest within-document pair.  Values
    that violate it are clamped (with a printed warning) rather than rejected.
    """
    position_params = position_params or {}
    scale         = float(position_params.get("scale", 10.0))
    cross_doc_sim = float(position_params.get("cross_doc_sim", 0.0))
    ceiling = 1.0 / (1.0 + scale)
    if cross_doc_sim > ceiling:
        print(
            f"  [position] cross_doc_sim={cross_doc_sim:.4f} exceeds the "
            f"within-doc floor 1/(1+scale)={ceiling:.4f}; clamping."
        )
        cross_doc_sim = ceiling
    return scale, cross_doc_sim


_DENSE_SIM_FUNCS = {"cosine": _cosine_sim, "euclidean": _euclidean_sim}


def _dense_sim(emb: np.ndarray, metric: str | None) -> np.ndarray:
    """Dispatch a dense embedding block to its similarity function.

    Defaults to cosine (the original behaviour) for None / unknown values, so
    callers that omit `embedding_metrics` get exactly the previous output.
    """
    func = _DENSE_SIM_FUNCS.get((metric or "cosine").lower(), _cosine_sim)
    return func(emb)


def compute_similarity_matrices(
    chunks:            list[Chunk],
    reduced_embs:      dict[str, np.ndarray],
    tfidf_params:      dict | None = None,
    position_params:   dict | None = None,
    embedding_metrics: dict | None = None,
) -> dict[str, np.ndarray]:
    """Return the 5 individual similarity matrices (N, N), diagonal=0.

    The returned dict also contains the private key "_tfidf_mat" which holds
    the raw sparse TF-IDF matrix (not a similarity matrix).  It is used by
    cluster/__init__.py to build the LSA feature vectors for KMeans/GMM, and
    is skipped by report_metric_stats (keys starting with "_" are ignored).

    Args:
        chunks:            list of Chunk objects (doc_id, position, body text)
        reduced_embs:      {"body": (N,d), "neighborhood": (N,d), "heading": (N,d)}
        tfidf_params:      the "tfidf" block from hyperparams.json (optional)
        position_params:   the "position" block from hyperparams.json (optional);
                           keys "scale" and "cross_doc_sim"
        embedding_metrics: per-embedding distance choice for the three dense
                           views, e.g. {"body": "euclidean", "neighborhood":
                           "cosine", "heading": "cosine"}.  Each value is
                           "cosine" (default) or "euclidean".  Omitted/None →
                           all cosine, i.e. identical to the original behaviour.

    Returns:
        dict with keys: "body", "neighborhood", "heading", "position", "tfidf",
        and private key "_tfidf_mat".
    """
    if tfidf_params is None:
        tfidf_params = {}
    if embedding_metrics is None:
        embedding_metrics = {}

    tfidf_mat = _make_tfidf_matrix(chunks, tfidf_params)

    doc_ids       = np.array([c.doc_id for c in chunks], dtype=np.int32)
    positions     = intra_doc_positions(chunks, doc_ids)
    scale, x_sim  = resolve_position_params(position_params)
    pos_sim       = position_sim(
        positions=positions,
        doc_ids=doc_ids,
        cross_doc_sim=x_sim,
        scale=scale,
    )

    return {
        "body":         _dense_sim(reduced_embs["body"],         embedding_metrics.get("body")),
        "neighborhood": _dense_sim(reduced_embs["neighborhood"], embedding_metrics.get("neighborhood")),
        "heading":      _dense_sim(reduced_embs["heading"],      embedding_metrics.get("heading")),
        "position":     pos_sim,
        "tfidf":        _tfidf_sim_from_mat(tfidf_mat),
        "_tfidf_mat":   tfidf_mat,
    }


def weighted_combined_sim(
    sim_matrices: dict[str, np.ndarray],
    weights: dict[str, float],
) -> np.ndarray:
    """Weighted sum of individual similarity matrices → combined_sim.

    Only keys present in `weights` are summed, so private "_tfidf_mat" is
    naturally ignored. Diagonal is explicitly zeroed after the weighted sum.
    """
    combined = sum(weights[k] * sim_matrices[k] for k in weights if k in sim_matrices)
    np.fill_diagonal(combined, 0.0)
    return combined.astype(np.float32)


def sim_to_dist(sim: np.ndarray) -> np.ndarray:
    """Convert a similarity matrix to a distance matrix.

    dist = 1 - sim, clamped to [0, 1], diagonal set to 0.
    (The diagonal of sim is 0 so 1-sim gives 1 on the diagonal; we
    re-zero it because distance(i, i) must be 0 for HDBSCAN.)
    """
    dist = np.clip(1.0 - sim, 0.0, 1.0).astype(np.float32)
    np.fill_diagonal(dist, 0.0)
    return dist


def report_metric_stats(
    sim_matrices: dict[str, np.ndarray],
) -> dict[str, dict]:
    """Compute and print unweighted upper-triangle stats for each metric.

    Reports both similarity (0=dissimilar, 1=identical) and its complement
    distance (0=identical, 1=maximally different) so the output is unambiguous.
    Skips any key starting with "_" (e.g. "_tfidf_mat").
    """
    public = {k: v for k, v in sim_matrices.items() if not k.startswith("_")}
    n   = next(iter(public.values())).shape[0]
    idx = np.triu_indices(n, k=1)
    stats: dict[str, dict] = {}

    for key, mat in public.items():
        sim_vals  = mat[idx]
        dist_vals = 1.0 - sim_vals
        s = {
            "similarity": {
                "mean": round(float(sim_vals.mean()),              6),
                "std":  round(float(sim_vals.std()),               6),
                "p25":  round(float(np.percentile(sim_vals, 25)), 6),
                "p50":  round(float(np.percentile(sim_vals, 50)), 6),
                "p75":  round(float(np.percentile(sim_vals, 75)), 6),
                "p90":  round(float(np.percentile(sim_vals, 90)), 6),
            },
            "distance": {
                "mean": round(float(dist_vals.mean()),              6),
                "std":  round(float(dist_vals.std()),               6),
                "p25":  round(float(np.percentile(dist_vals, 25)), 6),
                "p50":  round(float(np.percentile(dist_vals, 50)), 6),
                "p75":  round(float(np.percentile(dist_vals, 75)), 6),
                "p90":  round(float(np.percentile(dist_vals, 90)), 6),
            },
        }
        stats[key] = s
        print(
            f"  {key:<20s}  sim_mean={s['similarity']['mean']:.3f}"
            f"  dist_mean={s['distance']['mean']:.3f}"
            f"  sim_p50={s['similarity']['p50']:.3f}"
        )
    return stats


def save_distance_stats(stats: dict, out_path: Path) -> Path:
    out_path.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return out_path
