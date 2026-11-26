"""Sentence x fact cosine similarity — raw and multi-scale sliding window.

raw:   S[i, j] = cos(sentence_i, fact_j)            shape (n_sent, n_fact)

windowed: for each window size w, build window vectors by mean-pooling the
(L2-normalised) sentence embeddings over every contiguous run of w sentences
and re-normalising, then cosine against facts. The mean-pooled + renormalised
vector approximates the embedding of the concatenated span closely enough for
cosine *ranking*, so we get every span's support score without any extra API
calls. We keep, per (fact, sentence-position), the best score across all window
sizes whose window covers that position — i.e. the strongest contiguous span of
text that supports the fact and touches that sentence.
"""

from __future__ import annotations

import numpy as np


def _l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return x / n


def raw_similarity(sent_emb: np.ndarray, fact_emb: np.ndarray) -> np.ndarray:
    """(n_sent, n_fact) cosine similarity."""
    return _l2norm(sent_emb) @ _l2norm(fact_emb).T


def window_similarity(
    sent_emb: np.ndarray, fact_emb: np.ndarray, window_sizes: list[int]
):
    """Return dict[w] -> (n_windows_w, n_fact) cosine matrix for each window size.

    Window k of size w covers sentences [k, k+w-1]; there are n_sent-w+1 windows.
    """
    sn = _l2norm(sent_emb)          # normalise before pooling
    fn = _l2norm(fact_emb)
    n = sn.shape[0]
    # prefix sums for O(1) window means
    csum = np.vstack([np.zeros((1, sn.shape[1]), dtype=sn.dtype), np.cumsum(sn, axis=0)])
    out = {}
    for w in window_sizes:
        if w < 1 or w > n:
            continue
        # window sums: csum[k+w] - csum[k]  for k in 0..n-w
        wsum = csum[w:] - csum[:n - w + 1]        # (n-w+1, D)
        wvec = _l2norm(wsum / w)                   # mean-pool + renormalise
        out[w] = wvec @ fn.T                       # (n-w+1, n_fact)
    return out


def best_span_per_fact(
    sent_emb: np.ndarray, fact_emb: np.ndarray, window_sizes: list[int]
):
    """For each fact, the single best-supporting contiguous span across all sizes.

    Returns list of dicts: {fact_index, best_sim, window_size, start, end}
    (start/end inclusive sentence indices). Also returns `coverage`, an
    (n_sent, n_fact) array giving, per sentence position, the max window score of
    any window (any size) that covers that sentence — useful for plotting where a
    fact is grounded.
    """
    wins = window_similarity(sent_emb, fact_emb, window_sizes)
    n_sent, n_fact = sent_emb.shape[0], fact_emb.shape[0]
    coverage = np.zeros((n_sent, n_fact), dtype=np.float32)

    best = [
        {"fact_index": j, "best_sim": -1.0, "window_size": 1, "start": 0, "end": 0}
        for j in range(n_fact)
    ]

    for w, mat in wins.items():                    # mat: (n_windows, n_fact)
        # update coverage: window k contributes to sentences k..k+w-1
        for k in range(mat.shape[0]):
            seg = coverage[k:k + w]
            np.maximum(seg, mat[k][None, :], out=seg)
        # update per-fact best span
        kbest = mat.argmax(axis=0)                 # (n_fact,)
        vbest = mat[kbest, np.arange(n_fact)]
        for j in range(n_fact):
            if vbest[j] > best[j]["best_sim"]:
                k = int(kbest[j])
                best[j] = {
                    "fact_index": j,
                    "best_sim": float(vbest[j]),
                    "window_size": int(w),
                    "start": k,
                    "end": k + w - 1,
                }
    return best, coverage
