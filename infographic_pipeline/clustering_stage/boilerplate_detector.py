"""
boilerplate_detector.py — post-hoc cluster boilerplate detection.

Four signals per cluster, each normalised to [0, 1]:
  structural_density  : ratio of short alphanumeric tokens (codes/dates/IDs) to total words
  numeric_ratio       : ratio of numeric/date tokens to total words
  vocab_uniformity    : mean within-cluster TF-IDF cosine sim (high = repetitive vocab)
  low_distinctness    : 1 - (own_centroid_sim - nearest_other_centroid_sim), clamped [0,1]

Composite boilerplate_score = weighted sum of the four signals.
Clusters above `threshold` are flagged as boilerplate.
"""

from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from .chunker import Chunk

# ── regex patterns ─────────────────────────────────────────────────────────────

# structural tokens: SEC file numbers, exhibit numbers, form types, dates, codes
_STRUCTURAL_RE = re.compile(
    r"\b("
    r"\d{3}-\d{4,}"           # SEC file numbers: 000-15175
    r"|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}"  # dates: 1/27/22
    r"|[A-Z]\d+[A-Z]?"        # form/exhibit codes: 8-K, 10-Q, S-8
    r"|[A-Z]{2,}-\d+"         # hyphenated codes: ASC-606
    r"|\d+\.\d+[A-Z]"         # exhibit refs: 10.3F
    r")\b"
)

_NUMERIC_RE = re.compile(r"\b\d[\d,.\-/]*\b")


# ── per-cluster signal computation ────────────────────────────────────────────

def _token_signals(texts: list[str]) -> tuple[float, float]:
    """Returns (structural_density, numeric_ratio) averaged across texts."""
    struct_scores, num_scores = [], []
    for t in texts:
        words = t.split()
        n = max(len(words), 1)
        struct_scores.append(len(_STRUCTURAL_RE.findall(t)) / n)
        num_scores.append(len(_NUMERIC_RE.findall(t)) / n)
    return float(np.mean(struct_scores)), float(np.mean(num_scores))


def _vocab_uniformity(texts: list[str]) -> float:
    """Mean pairwise TF-IDF cosine similarity within the cluster.

    High (→1) = all chunks use the same vocabulary = repetitive / boilerplate.
    Low (→0) = diverse vocabulary = substantive content.
    Single-chunk clusters return 1.0 (trivially uniform).
    """
    if len(texts) <= 1:
        return 1.0
    safe = [t if t.strip() else " " for t in texts]
    try:
        vect = TfidfVectorizer(max_features=500, sublinear_tf=True, stop_words="english")
        mat = vect.fit_transform(safe)
        mat_norm = normalize(mat, norm="l2")
        sim = (mat_norm @ mat_norm.T).toarray()
        n = sim.shape[0]
        idx = np.triu_indices(n, k=1)
        return float(sim[idx].mean()) if len(idx[0]) else 1.0
    except Exception:
        return 1.0


_BOILERPLATE_HEADING_WORDS = {
    # earnings call ceremony — "conference call" removed (FP on transcript headings)
    "operator", "q&a", "question and answer", "question-and-answer", "participant",
    # SEC filing structure
    "exhibit", "part iv", "part iii", "signature", "cover page",
    "index to", "incorporated by reference",
    "sarbanes-oxley", "pursuant to rule",
    "item 1a",
    # contact / team pages
    "contacts", "contact us", "contact information",
    "media contact", "investor contact", "investor relations",
    "our team", "meet the", "about the author", "authors",
    "author information", "author details",
    "appendix",
    "about us", "who we are", "our people", "leadership team",
    # legal / disclaimers
    "disclaimer", "legal notice", "terms of use", "copyright",
    "forward-looking statements", "safe harbor",
    # document structure
    "table of contents", "bibliography", "glossary",
    "endnotes", "footnotes", "references",
    # report instructions
    "how to use this", "how to read this",
    "about this report", "about this study",
    # financial filing boilerplate
    "reconcili", "unaudited",
}

# matches "about accenture", "about hilton", "about this handbook" etc.
_ABOUT_RE = re.compile(r'^about\s+\w', re.IGNORECASE)
# matches "certifications" / "certification of principal executive officer" as standalone heading
# but NOT "organizational certifications" or "standards and certification"
_CERTIF_RE = re.compile(r'^\s*certif', re.IGNORECASE)


def _heading_boilerplate_score(headings: list[str]) -> float:
    """Fraction of cluster chunks whose heading matches a known boilerplate pattern."""
    if not headings:
        return 0.0
    hits = 0
    for h in headings:
        hl = h.lower()
        if (any(kw in hl for kw in _BOILERPLATE_HEADING_WORDS)
                or _ABOUT_RE.match(h)
                or _CERTIF_RE.match(h)):
            hits += 1
    return hits / len(headings)


def _low_distinctness(
    cid: int,
    communities: dict[int, list[int]],
    reduced_emb: np.ndarray,
) -> float:
    """1 - (own_chunk_sim - nearest_other_centroid_sim), clamped [0,1].

    Uses UMAP-reduced (low-dim) embeddings so centroid distances have real spread.
    High (→1) = cluster barely distinguishable from its nearest neighbour.
    Low (→0) = cluster occupies a clear region of embedding space.
    """
    cids = [c for c in communities if c != -1]
    if len(cids) <= 1:
        return 0.0

    centroids = {}
    for c in cids:
        idxs = communities[c]
        if idxs:
            centroids[c] = reduced_emb[idxs].mean(axis=0)

    if cid not in centroids or len(centroids) <= 1:
        return 0.0

    own_vec   = centroids[cid].reshape(1, -1)
    other_ids = [c for c in centroids if c != cid]
    other_mat = np.array([centroids[c] for c in other_ids])

    cross_sim     = cosine_similarity(own_vec, other_mat)[0]
    nearest       = float(cross_sim.max())
    own_chunk_sim = float(cosine_similarity(reduced_emb[communities[cid]], own_vec).mean())
    distinct      = own_chunk_sim - nearest
    # distinct > 0 → well separated; distinct ≤ 0 → overlapping with neighbour
    return float(np.clip(1.0 - distinct / 0.3, 0.0, 1.0))  # normalise: 0.3 → score=0


_ENTITY_LABELS = {"PERSON", "ORG", "GPE", "LOC", "DATE", "MONEY", "PERCENT"}


@lru_cache(maxsize=1)
def _nlp():
    import spacy
    return spacy.load("en_core_web_sm", disable=["parser", "lemmatizer"])


def _named_entity_density(texts: list[str]) -> float:
    """Mean named-entity density across cluster texts (entities per word).

    Counts PERSON, ORG, GPE, LOC, DATE, MONEY, PERCENT entities.
    High → substantive content.  Low → ceremonial / structural.
    """
    nlp = _nlp()
    densities = []
    for t in texts:
        words = max(len(t.split()), 1)
        doc   = nlp(t[:1000])  # cap at 1000 chars to keep it fast
        count = sum(1 for e in doc.ents if e.label_ in _ENTITY_LABELS)
        densities.append(count / words)
    return float(np.mean(densities))


# ── public API ────────────────────────────────────────────────────────────────

class ClusterBoilerplateResult(NamedTuple):
    cluster_id:           int
    boilerplate_score:    float
    is_boilerplate:       bool
    action:               str    # "drop" | "deduplicate" | "keep"
    structural_density:   float
    numeric_ratio:        float
    vocab_uniformity:     float
    low_distinctness:     float
    heading_signal:       float
    named_entity_density: float
    n_chunks:             int
    sample_heading:       str


def detect_boilerplate_clusters(
    chunks:       list[Chunk],
    labels:       list[int] | np.ndarray,
    reduced_emb:  np.ndarray,          # UMAP-reduced body embeddings (N, n_components)
    threshold:    float = 0.41,
    weights:      dict[str, float] | None = None,
) -> list[ClusterBoilerplateResult]:
    """Score every non-noise cluster for boilerplate likelihood.

    Args:
        chunks:       list of Chunk objects
        labels:       HDBSCAN label per chunk (-1 = noise)
        reduced_emb:  UMAP-reduced body embeddings — use low-dim so centroid
                      distances have real spread (pass reduced["body"])
        threshold:    flag clusters with boilerplate_score >= threshold
        weights:      signal weights (default below)
    """
    if weights is None:
        weights = {
            "structural_density": 0.25,
            "numeric_ratio":      0.15,
            "vocab_uniformity":   0.20,
            "low_distinctness":   0.20,
            "heading_signal":     0.20,
        }

    labels = np.asarray(labels)
    cluster_ids = sorted(set(labels.tolist()) - {-1})

    communities: dict[int, list[int]] = defaultdict(list)
    for i, lbl in enumerate(labels):
        if lbl != -1:
            communities[int(lbl)].append(i)

    # Corpus-level doc count — used for single-doc cluster guard (Fix 1)
    corpus_doc_ids = {chunks[i].doc_id for i in range(len(chunks))}
    corpus_has_multiple_docs = len(corpus_doc_ids) > 1

    results = []
    for cid in cluster_ids:
        idxs     = communities[cid]
        texts    = [chunks[i].text    for i in idxs]
        headings = [chunks[i].heading for i in idxs]
        heading  = headings[0] if headings else ""

        struct, num = _token_signals(texts)
        uniformity  = _vocab_uniformity(texts)
        low_dist    = _low_distinctness(cid, dict(communities), reduced_emb)
        head_sig    = _heading_boilerplate_score(headings)
        ent_density = _named_entity_density(texts)

        score = (
            weights["structural_density"] * min(struct * 3, 1.0)
            + weights["numeric_ratio"]    * min(num   * 5, 1.0)
            + weights["vocab_uniformity"] * uniformity
            + weights["low_distinctness"] * low_dist
            + weights["heading_signal"]   * head_sig
        )
        score   = float(np.clip(score, 0.0, 1.0))
        flagged = score >= threshold

        # Fix 1: boilerplate means repeated ACROSS documents. A cluster whose
        # chunks all originate from a single source document is just a topic
        # within that document — the cross-doc repetition assumption is invalid.
        # Guard only when head_sig is low (< 0.75): a cluster where most chunks
        # have boilerplate headings is still boilerplate even if single-doc
        # (e.g. per-filing risk factors, TOC pages). A cluster where only a
        # minority of chunks have boilerplate headings is likely genuine content
        # dragged over threshold by one or two metadata chunks.
        if flagged and corpus_has_multiple_docs:
            cluster_doc_ids = {chunks[i].doc_id for i in idxs}
            if len(cluster_doc_ids) == 1 and head_sig < 0.75:
                flagged = False

        # action: drop (no real entities = ceremonial), deduplicate (has entities = real repeated content)
        # Fix 2: table detection uses both the is_table flag and a text-marker
        # fallback ("[TABLE:") to catch tables that weren't parsed via the HTML path.
        has_table = any(chunks[i].is_table or "[TABLE:" in chunks[i].text for i in idxs)
        if flagged:
            action = "deduplicate" if (has_table or ent_density >= 0.05) else "drop"
        else:
            action = "keep"

        results.append(ClusterBoilerplateResult(
            cluster_id           = cid,
            boilerplate_score    = round(score,       3),
            is_boilerplate       = flagged,
            action               = action,
            structural_density   = round(struct,      3),
            numeric_ratio        = round(num,         3),
            vocab_uniformity     = round(uniformity,  3),
            low_distinctness     = round(low_dist,    3),
            heading_signal       = round(head_sig,    3),
            named_entity_density = round(ent_density, 4),
            n_chunks             = len(idxs),
            sample_heading       = heading[:60],
        ))

    results.sort(key=lambda r: -r.boilerplate_score)
    return results


def print_boilerplate_report(results: list[ClusterBoilerplateResult]) -> None:
    flagged = [r for r in results if r.is_boilerplate]

    print(f"\n{'Cl':>4}  {'Score':>6}  {'Action':>11}  {'Struct':>6}  {'Num':>5}  "
          f"{'VocabU':>6}  {'Head':>5}  {'EntD':>6}  {'N':>4}  Heading")
    print("─" * 120)
    for r in results:
        action = f"🚩 {r.action}" if r.is_boilerplate else "    keep"
        print(f"{r.cluster_id:>4}  {r.boilerplate_score:>6.3f}  {action:>11}  "
              f"{r.structural_density:>6.3f}  {r.numeric_ratio:>5.3f}  "
              f"{r.vocab_uniformity:>6.3f}  {r.heading_signal:>5.3f}  "
              f"{r.named_entity_density:>6.4f}  {r.n_chunks:>4}  {r.sample_heading}")

    print(f"\nFlagged {len(flagged)}/{len(results)} clusters as boilerplate")
    if flagged:
        drops = [r.cluster_id for r in flagged if r.action == "drop"]
        dedups = [r.cluster_id for r in flagged if r.action == "deduplicate"]
        if drops:  print(f"  DROP:        {drops}")
        if dedups: print(f"  DEDUPLICATE: {dedups}")
