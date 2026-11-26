"""Part B — INTRA quality (per chunk, ranking chunks within a cluster).

Heuristics (each individually toggleable):
  IF1 numeric_saliency    = D1                              [+]
  IF2 propositional_claim = D2                              [+]
  IF6 self_containment    = D6                              [+]
  IF3 boilerplate_meta    = D3                              [- near-veto]
  IF4 machinery           = effective_machinery (gated)     [-]
  IF5 redundancy(c|sel)   = 1 - max_sel max(cos, jaccard)   [- contextual/greedy]
  IF8 centrality          = centroid proximity prior        [+ small]

q = w1*IF1 + w2*IF2 + w4*IF6 - w3*IF3 - w5*IF4 - w6*IF5 + w7*IF8
Static part = everything except IF5 (contextual). Pooling: D1/D2 pooled by MAX
(done inside the detectors).
"""

from __future__ import annotations

import numpy as np

from . import detectors as D

WEIGHTS = {"w1": 1.0, "w2": 0.8, "w4": 0.5, "w3": 2.5, "w5": 1.0, "w6": 0.7, "w7": 0.2}
HEURISTICS = ["IF1", "IF2", "IF6", "IF3", "IF4", "IF5", "IF8"]
SIGN = {"IF1": +1, "IF2": +1, "IF6": +1, "IF3": -1, "IF4": -1, "IF5": -1, "IF8": +1}
WKEY = {"IF1": "w1", "IF2": "w2", "IF6": "w4", "IF3": "w3", "IF4": "w5",
        "IF5": "w6", "IF8": "w7"}


def _cos_to_centroid(emb: np.ndarray) -> np.ndarray:
    c = emb.mean(0, keepdims=True)
    en = emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-9, None)
    cn = c / np.clip(np.linalg.norm(c), 1e-9, None)
    return _clip01((en @ cn.T)[:, 0])


def _clip01(a):
    return np.clip(a, 0.0, 1.0)


def intra_features(chunk_ids: list[int], emb: np.ndarray, texts: dict) -> dict:
    """Per-chunk static detector arrays (aligned to chunk_ids) + redundancy material."""
    IF1, IF2, IF6, IF3, IF4 = [], [], [], [], []
    tokens = []
    for cid in chunk_ids:
        t = texts.get(cid, {}).get("text", "")
        h = texts.get(cid, {}).get("heading", "")
        IF1.append(D.numeric_value_density(t))
        IF2.append(D.propositional_claim_density(t))
        IF6.append(D.self_containment(t))
        IF3.append(D.boilerplate_meta(t, h)[0])
        IF4.append(D.effective_machinery(t))
        tokens.append(D.entity_number_tokens(t))
    return {"IF1": np.array(IF1), "IF2": np.array(IF2), "IF6": np.array(IF6),
            "IF3": np.array(IF3), "IF4": np.array(IF4),
            "IF8": _cos_to_centroid(emb), "tokens": tokens, "emb": emb,
            "ids": list(chunk_ids)}


def static_q(feat: dict, weights: dict = None, enabled: set | None = None) -> np.ndarray:
    """Static q (everything except contextual IF5). enabled=None -> all static on."""
    w = {**WEIGHTS, **(weights or {})}
    on = set(HEURISTICS) if enabled is None else set(enabled)
    n = len(feat["ids"])
    q = np.zeros(n)
    for h in ("IF1", "IF2", "IF6", "IF3", "IF4", "IF8"):
        if h in on:
            q += SIGN[h] * w[WKEY[h]] * feat[h]
    return q


def redundancy(feat: dict, cand_idx: int, selected_idx: list[int]) -> float:
    """IF5 contextual: 1 - max_{s in selected} max(cosine(emb), jaccard(tokens))."""
    if not selected_idx:
        return 1.0
    emb = feat["emb"]
    cv = emb[cand_idx] / max(np.linalg.norm(emb[cand_idx]), 1e-9)
    best = 0.0
    for s in selected_idx:
        sv = emb[s] / max(np.linalg.norm(emb[s]), 1e-9)
        cos = float(cv @ sv)
        jac = D.jaccard(feat["tokens"][cand_idx], feat["tokens"][s])
        best = max(best, max(cos, jac))
    return 1.0 - _clip01(np.array([best]))[0]
