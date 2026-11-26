"""Planner stages (self-contained). Two LLM calls (card design + fact extraction)
via the proxy chat model; query embeddings via the SAME embedding model used for
the chunk embeddings in the clustering stage, so cosine is dimensionally valid."""

from __future__ import annotations

import json
import math
import re

import numpy as np

from .lib import affinity, rankers
from .lib.llm import chat, parse_json as _parse_json


def parse_json(raw: str) -> dict:
    """Tolerant JSON parse: fall back to escaping raw control chars inside
    strings (gpt-5.2 occasionally emits unescaped newlines/controls in facts)."""
    try:
        return _parse_json(raw)
    except Exception:
        pass
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s).strip()
    start, end = s.find("{"), s.rfind("}")
    if start != -1 and end > start:
        s = s[start:end + 1]
    # escape bare control chars (0x00-0x1f) that break json.loads
    s = re.sub(r"[\x00-\x1f]", lambda m: {"\n": "\\n", "\t": "\\t",
               "\r": "\\r"}.get(m.group(), " "), s)
    try:
        return json.loads(s)
    except Exception:
        return {}

CHAT_MODEL = "gpt-5.2"
# Embedding model for queries/facts. MUST match the model used for chunk embeddings
# in the clustering stage (set by pipeline config so cosine is in the same space).
EMBED_MODEL = "text-embedding-3-small"

BRIEF_FRAC = 0.5
MAX_CARDS = 5
TOP_K = 25
PER_QUERY_K = 10
N_SEED = 2
K_NEIGHBORS = 2
MAX_HOPS = 1
DEDUP_SIM = 0.85


def _clip(t, n):
    t = (t or "").replace("\n", " ").strip()
    return t[:n] + (" …" if len(t) > n else "")


def embed(client, strings: list[str]) -> np.ndarray:
    resp = client.embeddings.create(model=EMBED_MODEL, input=strings)
    V = np.array([d.embedding for d in resp.data], dtype=np.float64)
    return V / np.clip(np.linalg.norm(V, axis=1, keepdims=True), 1e-12, None)


# ── Stage 1: LexRank briefs + card design ────────────────────────────────────

def lexrank_brief(doc, cl, texts, frac=BRIEF_FRAC) -> list[int]:
    """Representative chunk ids of a cluster: top-`frac` by LexRank (cosine graph)."""
    members = doc.intra[cl].chunk_ids if cl in doc.intra else doc.clusters[cl]
    X = doc.E_of(members)
    if len(members) == 1:
        return list(members)
    D = affinity.distance_matrix(X, "cosine")
    sigma = affinity.per_graph_sigma(D, 1e-6)
    S = affinity.build_graph_affinity(D, sigma, knn=False, k=5, eps=1e-6)
    pr = rankers.lexrank_scores(S)
    order = rankers.order_from_scores(pr, members)      # indices into members, desc
    k = max(1, math.ceil(frac * len(members)))
    return [members[i] for i in order[:k]]


def design_cards(doc, texts, client, sid: str) -> list[dict]:
    """One gpt-5.2 call: brief of every non-noise cluster -> <=MAX_CARDS cards."""
    blocks = []
    for cl in doc.cluster_order:
        rep = lexrank_brief(doc, cl, texts)
        label = texts.get(rep[0], {}).get("heading", "") or f"cluster {cl}"
        body = "\n".join(f"    - {_clip(texts.get(m,{}).get('text',''), 320)}" for m in rep)
        blocks.append(f"CLUSTER {cl} [{_clip(label,60)}]:\n{body}")
    system = (
        "You are an infographic planner. Given briefs of a document's topic clusters "
        "(each shown by its most central passages), DESIGN a small deck of infographic "
        "cards that together cover the document's most important, distinct ideas. "
        f"Design AT MOST {MAX_CARDS} cards. Cards are NOT owned by clusters — invent the "
        "best angles, and you may merge or split themes. Each card needs: a short "
        "`topic` (theme title), a 1-2 sentence `summary` of what the card conveys, a "
        "primary `query` (a natural question the card answers), and 2-3 `sub_queries` "
        "(specific facets to retrieve). Output STRICT JSON only.")
    user = ("DOCUMENT CLUSTER BRIEFS:\n\n" + "\n\n".join(blocks) +
            f"\n\nDesign at most {MAX_CARDS} infographic cards. Return JSON: "
            "{\"cards\":[{\"topic\":\"...\",\"summary\":\"...\",\"query\":\"...\","
            "\"sub_queries\":[\"...\",\"...\"]}]}")
    out = parse_json(chat(client, CHAT_MODEL, system, user, sid)) or {}
    cards = out.get("cards", [])[:MAX_CARDS]
    for i, c in enumerate(cards):
        c["card_id"] = i
        c.setdefault("sub_queries", [])
        c.setdefault("summary", "")
    return cards


# ── Stage 2: retrieval ────────────────────────────────────────────────────────

def _query_emb(client, card) -> np.ndarray:
    strings = [card.get("query", "")] + list(card.get("sub_queries", []))
    strings = [s for s in strings if s]
    return embed(client, strings) if strings else np.zeros((1, 1))


def rag_v1(qE: np.ndarray, En: np.ndarray, ids: list, top_k=TOP_K) -> list[int]:
    """V1 cosine: per-query top-per_query_k union, rerank by max cosine, top_k."""
    sims = qE @ En.T                       # (nq, N)
    cand = set()
    for q in range(sims.shape[0]):
        cand.update(np.argsort(-sims[q])[:PER_QUERY_K].tolist())
    cand = sorted(cand)
    best = sims[:, cand].max(axis=0)       # max cosine across queries
    order = [cand[i] for i in np.argsort(-best)]
    return [ids[i] for i in order[:top_k]]


def _v3_order(qE, En, ids, doc, n_seed=N_SEED, k_nb=K_NEIGHBORS, max_hops=MAX_HOPS):
    """V3 neighborhood pool, fully ranked by relevance. Returns [chunk_id,...]."""
    order_cl = doc.cluster_order
    rowid = {cid: i for i, cid in enumerate(ids)}
    cents = np.vstack([En[[rowid[m] for m in doc.clusters[c]]].mean(0) for c in order_cl])
    cents = cents / np.clip(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12, None)
    qc = qE @ cents.T                       # (nq, C) query-centroid cosine
    seed = list(np.argsort(-qc.max(axis=0))[:n_seed])
    adj = cents @ cents.T; np.fill_diagonal(adj, -np.inf)
    selected = set(seed); frontier = set(seed)
    for _ in range(max_hops):
        nxt = set()
        for c in frontier:
            nxt.update(np.argsort(-adj[c])[:k_nb].tolist())
        nxt -= selected; selected |= nxt; frontier = nxt
        if not frontier:
            break
    pool_ids = [m for ci in selected for m in doc.clusters[order_cl[ci]]]
    rows = [rowid[m] for m in pool_ids]
    rel = (qE @ En[rows].T).max(axis=0)     # relevance per pooled chunk
    return [pool_ids[i] for i in np.argsort(-rel)]


def rag_v3(qE, En, ids, doc, top_k=TOP_K) -> list[int]:
    """V3 neighborhood: seed clusters by query-centroid match, BFS expand, rank pool."""
    return _v3_order(qE, En, ids, doc)[:top_k]


def _rrf_ranks(order: list[int], all_ids: list) -> dict:
    """Map chunk_id -> rank (0-based) from a ranked id list; unranked = len(all_ids)."""
    r = {cid: len(all_ids) for cid in all_ids}
    for rank, cid in enumerate(order):
        r[cid] = rank
    return r


def rag_v4(qE, En, ids, doc, mmr_lambda=1.0, top_k=TOP_K) -> list[int]:
    """V4 hybrid: RRF-fuse V1 cosine ranking + V3 neighborhood ranking. Optional
    MMR rerank of the fused candidates (relevance=RRF score, redundancy=cosine)."""
    sims = qE @ En.T
    cos_order = [ids[i] for i in np.argsort(-sims.max(axis=0))]      # full-corpus cosine
    nbr_order = _v3_order(qE, En, ids, doc)                          # neighborhood pool
    rc, rn = _rrf_ranks(cos_order, ids), _rrf_ranks(nbr_order, ids)
    rrf = {cid: 1.0 / (RRF_K + rc[cid]) + 1.0 / (RRF_K + rn[cid]) for cid in ids}
    cand = sorted(ids, key=lambda c: -rrf[c])[:max(top_k * 3, 60)]   # fuse pool
    if mmr_lambda < 1.0 and len(cand) > 1:
        rowid = {cid: i for i, cid in enumerate(ids)}
        C = En[[rowid[c] for c in cand]]
        rel = np.array([rrf[c] for c in cand])
        order = rankers.mmr_order(rel, C @ C.T, mmr_lambda, cand)
        return [cand[i] for i in order[:top_k]]
    return cand[:top_k]


# ── V5: cluster-first (hard cluster gate, then chunk filtering) ──────────────

RRF_K = 60
# Tuned default (see RESULTS_ADAPTIVE_GATE.md): loose doc-level gate — top-25 clusters
# (bounds Stage-3 token cost; only the 4 largest docs of 21 have >25 clusters, so this
# is ~no-gate on topic coverage) + quality-aware Stage B (frac budget), MMR off.
# Precision comes from Stage B; the gate only bounds tokens. n_clusters=999 ≈ no gate.
V5_DEFAULT = dict(gate_level="doc", cluster_agg="centroid", select="topn", n_clusters=25,
                  top_p=0.7, chunk_fuse="maxcos", mmr_lambda=1.0, rel_thresh=0.0,
                  chunk_signal="qual", chunk_budget="frac", frac=0.6,
                  card_specific=False)   # True -> per-card chunk sets (blend query relevance)


def _z(a):
    s = a.std()
    return (a - a.mean()) / s if s > 1e-9 else a * 0.0


def _lexrank_scores(emb):
    if len(emb) < 2:
        return np.ones(len(emb))
    D = affinity.distance_matrix(emb, "cosine")
    S = affinity.build_graph_affinity(D, affinity.per_graph_sigma(D, 1e-6),
                                      knn=False, k=5, eps=1e-6)
    return rankers.lexrank_scores(S)


def _cluster_relevance(qE, En, ids, doc, agg: str) -> np.ndarray:
    """R[q, c]: relevance of each query to each non-noise cluster (order = cluster_order)."""
    order_cl = doc.cluster_order
    rowid = {cid: i for i, cid in enumerate(ids)}
    if agg in ("maxsim", "hybrid"):
        Rmax = np.vstack([
            (qE @ En[[rowid[m] for m in doc.clusters[c]]].T).max(axis=1)
            for c in order_cl]).T                       # (nq, C)
    if agg in ("centroid", "hybrid"):
        cents = np.vstack([En[[rowid[m] for m in doc.clusters[c]]].mean(0)
                           for c in order_cl])
        cents = cents / np.clip(np.linalg.norm(cents, axis=1, keepdims=True), 1e-12, None)
        Rcen = qE @ cents.T
    if agg == "maxsim":
        return Rmax
    if agg == "centroid":
        return Rcen
    return 0.5 * (Rmax + Rcen)


def _centroids(En, ids, doc) -> np.ndarray:
    rowid = {cid: i for i, cid in enumerate(ids)}
    c = np.vstack([En[[rowid[m] for m in doc.clusters[cl]]].mean(0)
                   for cl in doc.cluster_order])
    return c / np.clip(np.linalg.norm(c, axis=1, keepdims=True), 1e-12, None)


def _select_clusters(R: np.ndarray, cfg: dict, Csim: np.ndarray | None = None) -> list[int]:
    """Return selected cluster indices (into cluster_order) per selection rule."""
    C = R.shape[1]
    cap = min(cfg["n_clusters"], C)
    if cfg["select"] == "mmr":                          # Stage-A MMR (relevance-diversity)
        lam = cfg.get("a_mmr_lambda", 0.7)
        rel = R.mean(axis=0)
        picked, maxsim = [], np.full(C, -np.inf)
        while len(picked) < cap:
            red = np.where(np.isneginf(maxsim), 0.0, maxsim)
            score = lam * rel - (1 - lam) * red
            for p in picked:
                score[p] = -np.inf
            c = int(np.argmax(score)); picked.append(c)
            maxsim = np.maximum(maxsim, Csim[c])
        return picked
    if cfg["select"] == "all":                          # no gate: keep every cluster
        return list(range(C))                           # miss no topic; Stage-B does selection
    if cfg["select"] == "adaptive":                     # relative-relevance threshold + coverage
        smax = R.max(axis=0)                            # best query-match per cluster
        thr = cfg.get("rel_tau", 0.85) * float(smax.max())
        picked = {c for c in range(C) if smax[c] >= thr}
        for q in range(R.shape[0]):                     # guarantee each query's top cluster
            picked.add(int(np.argmax(R[q])))
        return sorted(picked)
    if cfg["select"] == "coverage":                     # facility-location greedy
        best = np.zeros(R.shape[0]); picked = []
        while len(picked) < cap:
            gains = [(np.maximum(best, R[:, c]).sum() if c not in picked else -np.inf)
                     for c in range(C)]
            c = int(np.argmax(gains))
            if gains[c] <= best.sum() + 1e-9 and picked:
                break
            picked.append(c); best = np.maximum(best, R[:, c])
        return picked
    score = R.mean(axis=0)
    if cfg["select"] == "topp":                          # nucleus over softmax mass
        p = np.exp(score - score.max()); p /= p.sum()
        order = np.argsort(-p); cum = np.cumsum(p[order])
        k = min(cap, max(1, int(np.searchsorted(cum, cfg["top_p"]) + 1)))
        return list(order[:k])
    return list(np.argsort(-score)[:cap])                # topn


def gate_clusters(qEs, En, ids, doc, cfg) -> list[int]:
    """Doc-level cluster gate: aggregate relevance over ALL cards' queries, select once."""
    cfg = {**V5_DEFAULT, **(cfg or {})}
    R = _cluster_relevance(np.vstack(qEs), En, ids, doc, cfg["cluster_agg"])
    Csim = None
    if cfg["select"] == "mmr":
        cents = _centroids(En, ids, doc); Csim = cents @ cents.T
    return _select_clusters(R, cfg, Csim)


def pool_quality(pool, Pe, texts) -> np.ndarray:
    """quality_plugin static_q over a pooled chunk set (aligned to `pool`)."""
    from .lib.quality import intra_features, static_q
    return static_q(intra_features(pool, Pe, texts))


def rag_v5(qE, En, ids, doc, cfg=None, top_k=TOP_K, texts=None, picked=None,
           qual_by_id=None) -> list[int]:
    """Cluster-first: hard-gate to selected clusters, then filter chunks within.
    `picked` (cluster indices) skips Stage-A — used for doc-level gating.
    `qual_by_id` (chunk_id -> static_q) skips recomputing the quality signal — used
    to cache it once per doc across cards (valid because the doc-level pool is fixed)."""
    cfg = {**V5_DEFAULT, **(cfg or {})}
    order_cl = doc.cluster_order
    rowid = {cid: i for i, cid in enumerate(ids)}
    if picked is None:
        R = _cluster_relevance(qE, En, ids, doc, cfg["cluster_agg"])
        Csim = None
        if cfg["select"] == "mmr":
            cents = _centroids(En, ids, doc); Csim = cents @ cents.T
        picked = _select_clusters(R, cfg, Csim)
    pool = [m for ci in picked for m in doc.clusters[order_cl[ci]]]
    if cfg.get("chunk_budget") == "all":                 # no Stage-2B filter: whole clusters
        return pool
    rows = [rowid[m] for m in pool]
    Pe = En[rows]                                        # (P, d) pooled chunk embeds
    sims = qE @ Pe.T                                     # (nq, P)
    if cfg["chunk_fuse"] == "rrf":
        rel = np.zeros(len(pool))
        for q in range(sims.shape[0]):
            rank = np.empty(len(pool), int)
            rank[np.argsort(-sims[q])] = np.arange(len(pool))
            rel += 1.0 / (RRF_K + rank)
    else:                                                # maxcos
        rel = sims.max(axis=0)
    # Stage-B DPP: MAP for L = diag(q) S diag(q); q = prompt-relevance, S = chunk cosine
    if cfg.get("chunk_select") == "dpp" and len(pool) > 1:
        from .lib.submodular import dpp_logdet
        if cfg.get("dpp_q") == "qual" and (qual_by_id is not None or texts is not None):
            qv = (np.array([qual_by_id[m] for m in pool]) if qual_by_id is not None
                  else pool_quality(pool, Pe, texts))
            rng = qv.max() - qv.min()
            q = (qv - qv.min()) / rng + 1e-6 if rng > 0 else np.ones(len(pool))
        else:                                            # q = prompt relevance
            q = np.clip(rel, 1e-9, None)
        order, _ = dpp_logdet(Pe @ Pe.T, q, pool)
        k = max(1, math.ceil(cfg.get("frac", 0.6) * len(pool)))
        return [pool[i] for i in order[:k]]
    # Stage-B ranking signal: relevance / quality / lexrank / combination
    sig = cfg.get("chunk_signal", "rel")
    if sig in ("qual", "rel+q"):
        if qual_by_id is not None:
            qual = np.array([qual_by_id[m] for m in pool])
        elif texts is not None:
            qual = pool_quality(pool, Pe, texts)
    if sig == "qual":
        score = qual
    elif sig == "rel+q":
        score = _z(rel) + _z(qual)
    elif sig == "lex":
        score = np.concatenate([_lexrank_scores(En[[rowid[m] for m in doc.clusters[order_cl[ci]]]])
                                for ci in picked]) if picked else rel
    else:
        score = rel
    # OPTIONAL card differentiation: blend this card's query relevance into the
    # (otherwise card-independent) score so each prompt selects a different chunk set.
    if cfg.get("card_specific"):
        score = _z(score) + _z(rel)
    if cfg["mmr_lambda"] < 1.0 and len(pool) > 1:
        order = rankers.mmr_order(score, Pe @ Pe.T, cfg["mmr_lambda"], pool)
    elif cfg.get("chunk_budget") == "frac":              # per-cluster fractional budget
        out, base = [], 0
        for ci in picked:
            sz = len(doc.clusters[order_cl[ci]])
            loc = np.argsort(-score[base:base + sz])[:max(1, math.ceil(cfg["frac"] * sz))]
            out += [pool[base + j] for j in loc]
            base += sz
        return sorted(out, key=lambda m: -score[pool.index(m)])[:max(top_k, len(out))]
    else:
        order = list(np.argsort(-score))
    if cfg["rel_thresh"] > 0:
        thr = cfg["rel_thresh"] * float(score.max())
        order = [i for i in order if score[i] >= thr]
    return [pool[i] for i in order[:top_k]]


def retrieve(cards, doc, client, mode: str, cfg=None, texts=None) -> None:
    """Fill each card['retrieved_chunk_ids'] (mode: 'cosine'|'neighborhood'|'cluster_first')."""
    En = doc.E / np.clip(np.linalg.norm(doc.E, axis=1, keepdims=True), 1e-12, None)
    ids = doc.ids
    cfgm = {**V5_DEFAULT, **(cfg or {})}
    qEs = [_query_emb(client, c) for c in cards]
    picked = qual_by_id = None
    if mode == "cluster_first" and cfgm.get("gate_level") == "doc":
        picked = gate_clusters(qEs, En, ids, doc, cfgm)   # gate once per doc
        if cfgm.get("chunk_signal") in ("qual", "rel+q") and texts is not None:
            rowid = {c: i for i, c in enumerate(ids)}      # quality once per doc pool
            pool = [m for ci in picked for m in doc.clusters[doc.cluster_order[ci]]]
            qv = pool_quality(pool, En[[rowid[m] for m in pool]], texts)
            qual_by_id = dict(zip(pool, qv))
    for card, qE in zip(cards, qEs):
        if mode == "cosine":
            rid = rag_v1(qE, En, ids)
        elif mode == "neighborhood":
            rid = rag_v3(qE, En, ids, doc)
        else:
            rid = rag_v5(qE, En, ids, doc, cfg, texts=texts, picked=picked,
                         qual_by_id=qual_by_id)
        card["retrieved_chunk_ids"] = rid


# ── Stage 3: fact extraction + grounding + dedup ─────────────────────────────

FACTS_MIN, FACTS_MAX = 10, 10         # target facts PER CARD (even distribution)

# One-of-N lightweight-generation template per card (matches the folders under
# schnell_gpu_handoff/template/). "hub" is the fallback when none of the more
# specific shapes (timeline/seq/tree/comparison/dashboard) clearly fits.
CARD_TEMPLATES = {
    "timeline": "facts anchored to distinct points/periods in time — history, "
                "roadmap, sequence of dated milestones or quarter-over-quarter progression.",
    "comparison": "facts naturally split into two contrasting groups — before/after, "
                  "this-vs-that, risk-vs-mitigation, us-vs-competitor.",
    "dashboard": "facts are dominated by hard quantitative metrics/KPIs — percentages, "
                 "growth rates, counts over time — enough of them to support a small "
                 "chart (donut/bar/growth line) plus a few big-number stat callouts; "
                 "use hub instead when the facts are more descriptive/qualitative even "
                 "if a few numbers appear.",
    "hub": "a single concept/entity with several roughly co-equal, non-sequential "
           "facets or components (default when nothing else clearly fits).",
    "seq": "facts form an ordered PROCESS or step-by-step progression — a "
           "how-it-works flow, lifecycle, or narrative sequence of stages, "
           "NOT tied to specific dates like timeline; best with 6-8 steps.",
    "tree": "facts form a few main milestones/stages that each BRANCH into "
            "supporting sub-points — a branching roadmap or hierarchy, rather "
            "than a flat linear list; best with 2-3 branches of 2-3 sub-points.",
}
_TEMPLATE_KEY = "\n".join(f'  - "{k}": {v}' for k, v in CARD_TEMPLATES.items())
# used in both planner.py's and planner_fast.py's JSON-shape example so the
# example never drifts out of sync with the actual CARD_TEMPLATES choices.
TEMPLATE_CHOICES_STR = "|".join(CARD_TEMPLATES)

# Keep in sync with STYLES / COLOR_WORDS in
# template/common/klein_bg.py.
BG_STYLES = ["confetti_sparkle", "constellation_mesh", "translucent_ribbon",
             "studio_gradient", "dashboard_panel"]
# the 8 colors the banner assets are cut in (template/*/assets) + which
# accent_color.ACCENT_COLORS defines -- the LLM picks one per card and it
# drives the heading shade + closing-banner color, not just the (currently
# unused) diffused background. Keep in sync with klein_bg.COLOR_WORDS.
BG_COLORS = ["navy", "forest", "burgundy", "charcoal", "bronze", "plum", "rust", "teal"]
_STYLE_KEY = ", ".join(f'"{s}"' for s in BG_STYLES)
_COLOR_KEY = ", ".join(f'"{c}"' for c in BG_COLORS)


def generate_facts(cards, texts, client, sid: str) -> None:
    """Stage 3: extract a fixed target of grounded facts per card (even across cards).
    Each fact carries source_chunk_ids = the real chunk ids it came from."""
    blocks = []
    for card in cards:
        src = "\n".join(
            f"    [id {cid}] {_clip(texts.get(cid,{}).get('text',''), 400)}"
            for cid in card["retrieved_chunk_ids"])
        blocks.append(f"CARD {card['card_id']} — {card.get('topic','')}\n"
                      f"  angle: {card.get('summary') or card.get('query','')}\n"
                      f"  allowed source chunk ids: {card['retrieved_chunk_ids']}\n"
                      f"  sources:\n{src}")
        card["_allowed"] = set(card["retrieved_chunk_ids"])
    system = (
        "You build the FACT SHEET for an infographic deck: one set of facts per card. "
        "Follow EVERY rule exactly:\n"
        f"1. COUNT: produce EXACTLY {FACTS_MAX} facts for EACH AND EVERY card — always a "
        f"full {FACTS_MAX}, never fewer, for every card without exception. If a card's "
        "sources look thin, extract finer-grained / additional distinct facts from them "
        f"to still reach {FACTS_MAX}. Do not starve any card.\n"
        "2. GROUNDING: each fact is a JSON object {\"fact\": \"...\", "
        "\"source_chunk_ids\": [<ids>]}. source_chunk_ids MUST be real ids drawn ONLY "
        "from that card's 'allowed source chunk ids'. Never invent an id.\n"
        "3. SELF-CONTAINED & SPECIFIC: each fact is one standalone sentence with concrete "
        "substance — numbers, named entities, results, definitions. Do NOT append the id "
        "tag inside the fact text. Keep taglines/slogans verbatim.\n"
        "4. NO REPEATS: a given fact appears on exactly one card; don't paraphrase the "
        "same point across cards.\n"
        "5. Also give one headline `key_stat` per card.\n"
        "6. TEMPLATE: also pick exactly one lightweight-generation template per card, "
        "the one whose shape best fits that card's facts:\n"
        f"{_TEMPLATE_KEY}\n"
        "7. BACKGROUND: also pick exactly one `bg_design` per card -- the background "
        f"style whose mood best fits that card's facts ({_STYLE_KEY}: "
        "confetti_sparkle/constellation_mesh suit celebratory or network/connection "
        "topics, translucent_ribbon suits softer or narrative topics, studio_gradient "
        "is a safe premium default, dashboard_panel suits dense technical/data-heavy "
        f"topics) -- and exactly one `bg_color` ({_COLOR_KEY}) that best complements "
        "that card's topic.\n"
        "Output STRICT JSON only.")
    user = ("CARDS AND THEIR RETRIEVED SOURCES:\n\n" + "\n\n".join(blocks) +
            f"\n\nReturn JSON: {{\"cards\":[{{\"card_id\":<id>,\"key_stat\":\"...\","
            f"\"template\":\"{TEMPLATE_CHOICES_STR}\",\"bg_design\":\"...\","
            "\"bg_color\":\"...\","
            "\"facts\":[{\"fact\":\"...\",\"source_chunk_ids\":[<ids>]}, ...]}]}} "
            f"with EXACTLY {FACTS_MAX} facts for every card.")
    out = parse_json(chat(client, CHAT_MODEL, system, user, sid, temperature=0.0)) or {}
    byid = {c["card_id"]: c for c in cards}
    for e in out.get("cards", []):
        card = byid.get(e.get("card_id"))
        if not card:
            continue
        facts, srcs = [], []
        for f in e.get("facts", []):
            if isinstance(f, dict):
                facts.append(f.get("fact", "")); srcs.append(f.get("source_chunk_ids", []))
            else:                                        # tolerate plain strings
                facts.append(f); srcs.append([])
        card["facts"] = facts
        card["_srcids"] = srcs
        card["key_stat"] = e.get("key_stat", "")
        template = e.get("template")
        card["template"] = template if template in CARD_TEMPLATES else "hub"
        bg_design = e.get("bg_design")
        card["bg_design"] = bg_design if bg_design in BG_STYLES else "studio_gradient"
        bg_color = e.get("bg_color")
        card["bg_color"] = bg_color if bg_color in BG_COLORS else "navy"


def apply_grounding(cards) -> None:
    """Stage 3.5: keep only source ids that are in the card's retrieved set; drop a
    fact only if it cites NO valid id (keeps the fact when at least one id is valid)."""
    for card in cards:
        allowed = card.get("_allowed", set())
        kept_f, kept_s = [], []
        for f, sids in zip(card.get("facts", []), card.get("_srcids", [])):
            valid = [s for s in (sids or []) if s in allowed]
            if valid:
                kept_f.append(f); kept_s.append(valid)
        card["facts"] = kept_f
        card["fact_sources"] = kept_s
        card.pop("_srcids", None); card.pop("_allowed", None)


def dedup_facts(cards, client, sim=DEDUP_SIM) -> None:
    """Stage 3b: drop only near-DUPLICATE facts across cards (embedding cosine)."""
    allf = [(c["card_id"], i, f) for c in cards for i, f in enumerate(c.get("facts", []))]
    if len(allf) < 2:
        return
    V = embed(client, [f for _, _, f in allf])
    drop = set()
    for a in range(len(allf)):
        if a in drop:
            continue
        for b in range(a + 1, len(allf)):
            if b not in drop and float(V[a] @ V[b]) >= sim:
                drop.add(b)
    keep = {}
    for k, (cid, i, f) in enumerate(allf):
        keep.setdefault(cid, []).append(k not in drop)
    for c in cards:
        mask = keep.get(c["card_id"], [])
        c["facts"] = [f for f, m in zip(c.get("facts", []), mask) if m]
        c["fact_sources"] = [s for s, m in zip(c.get("fact_sources", []), mask) if m]
