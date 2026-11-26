"""Source-topic coverage & diversity.

Unlike the judged-fact-derived topic diversity in llm_evals.py, here the topic
taxonomy is induced from the SOURCE (gpt-nano fact units) — an independent
reference space — so we can measure (a) which source TOPICS the infographic
MISSES and (b) how the judged facts spread over the source topics.

Pipeline (isolated in fact_eval/topic_eval/):
  1. MMR-select source facts: relevance = LexRank importance, low-weight
     redundancy penalty, greedy, up to `budget` (as many as fit one call).
        next = argmax_f [ λ·lexrank(f) − (1−λ)·max_{s∈sel} cos(f,s) ],  λ=0.8
  2. Induce an 8–16 topic taxonomy from the selected facts (one gpt-4.1 call):
     each topic = descriptive name + scope (what's in/out) + example facts.
  3. Topic SUPPORT (source side, cheap): assign every source unit to its nearest
     topic by embedding; support = count → how much source content each topic holds.
  4. Assign each JUDGED fact to a topic (gpt-4.1, one call), or OTHER.
  5. Metrics:
       - topic coverage: missing (0 judged) / under-covered topics; support-WEIGHTED
         and unweighted coverage.
       - topic diversity: entropy / effective_topics of judged facts over topics;
         compared with the current (judged-derived) effective_themes for agreement.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import uuid
from datetime import datetime
from pathlib import Path

import numpy as np

from . import embed
from .coherence import _chat
from .config import load_config, make_client

PKG_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PKG_ROOT / "topic_eval"
TAX_DIR = OUT_ROOT / "taxonomies"          # frozen taxonomies, keyed on source+params
JUDGE_MODEL = "gpt-4.1"
EMBED_MODEL = "text-embedding-3-small"


def _taxonomy_key(units, budget, lam, min_k, max_k):
    """Hash of the SOURCE units + induction params — so the taxonomy is frozen per
    source and reused across different judged-fact sets over that same source."""
    h = hashlib.sha256()
    for u in units:
        h.update(u.encode("utf-8")); h.update(b"\x00")
    h.update(f"{budget}|{lam}|{min_k}|{max_k}|robust-v1".encode())   # robust = consensus+anchor+stratified+validate
    return h.hexdigest()[:16]


def _normed(E):
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


# ── 1. MMR selection (LexRank relevance, low-weight redundancy) ───────────────

def select_mmr(En, rel, budget, lam=0.8):
    n = len(En)
    budget = min(budget, n)
    rel = rel.astype(np.float64)
    rel = rel / (rel.max() + 1e-12)
    first = int(np.argmax(rel))
    selected = [first]
    sim_to_sel = En @ En[first]                     # max cos to selected set
    while len(selected) < budget:
        score = lam * rel - (1.0 - lam) * sim_to_sel
        score[selected] = -np.inf
        nxt = int(np.argmax(score))
        if not np.isfinite(score[nxt]):
            break
        selected.append(nxt)
        sim_to_sel = np.maximum(sim_to_sel, En @ En[nxt])
    return selected


# ── #5 stratified MMR + #4 structure anchors ─────────────────────────────────

def _load_strata(run_dir, n_units):
    """Return (strata labels per unit, structure anchors). Stratify by document
    (multi-doc) else by section (single-doc)."""
    p = run_dir / "units.jsonl"
    if not p.exists():
        return None, []
    docs, secs = [], []
    for line in p.read_text().splitlines():
        r = json.loads(line)
        docs.append(str(r.get("doc_name", ""))); secs.append(int(r.get("section", 0)))
    if len(docs) != n_units:
        return None, []
    multi = len(set(docs)) > 1
    strata = docs if multi else [f"sec{s}" for s in secs]
    anchors = _structure_anchors(run_dir, docs, multi)
    return strata, anchors


def _structure_anchors(run_dir, docs, multi):
    if multi:
        return list(dict.fromkeys(docs))[:40]                 # the document names
    summ = run_dir / "fact_grounding_summary.json"            # single-doc: markdown headings
    if summ.exists():
        src = json.loads(summ.read_text()).get("doc")
        if src and Path(src).is_file():
            heads = [re.sub(r"^#{1,6}\s*", "", l).strip()
                     for l in Path(src).read_text(encoding="utf-8").splitlines()
                     if re.match(r"^#{1,3}\s", l)]
            return [h for h in heads if h][:40]
    return []


def select_mmr_stratified(En, lex, strata, budget, lam=0.8, floor=8):
    """MMR within each stratum so every document/section is represented (#5)."""
    if strata is None:
        return select_mmr(En, lex, budget, lam)
    strata = np.array(strata, dtype=object)
    labels = list(dict.fromkeys(strata.tolist()))
    n = len(strata)
    picks = []
    for lab in labels:
        idx = np.where(strata == lab)[0]
        share = round(budget * len(idx) / n)
        alloc = min(len(idx), max(share, min(floor, len(idx))))
        sub = select_mmr(En[idx], lex[idx], alloc, lam)
        picks += [int(idx[s]) for s in sub]
    if len(picks) > budget:                                   # trim by importance if over
        picks = sorted(picks, key=lambda i: -lex[i])[:budget]
    return picks


# ── 2. Topic induction ───────────────────────────────────────────────────────

TOPIC_SYS = (
    "You are an expert information architect. Given atomic facts extracted from a source "
    "document/corpus, induce a clean, comprehensive TOPIC TAXONOMY — the distinct information "
    "areas the source covers — that a later step can use to file each fact unambiguously.")


def induce_topics(client, facts, model, sid, anchors=None, min_k=8, max_k=16, min_support=3):
    listing = "\n".join(f"{i}. {f}" for i, f in enumerate(facts))
    anchor_txt = ""
    if anchors:                                              # #4 structure anchoring
        anchor_txt = ("\nThe source is organized around these documents/sections — use them ONLY "
                      "as hints for what topic areas likely exist; still induce topics from the "
                      "facts themselves:\n- " + "\n- ".join(anchors) + "\n")
    user = (
        f"Below are {len(facts)} atomic facts from a source corpus.\n\n{listing}\n{anchor_txt}\n"
        f"Induce a topic taxonomy with these rules:\n"
        f"1. Produce between {min_k} and {max_k} topics. Merge near-duplicate topics; split any "
        f"topic that lumps two clearly different areas.\n"
        f"2. Each topic is a DISTINCT, non-overlapping information area grouping at least "
        f"~{min_support} of the facts above — never a single fact, never boilerplate.\n"
        f"3. The set must be collectively exhaustive (covers the important content) and mutually "
        f"exclusive (any fact clearly belongs to exactly one).\n"
        f"4. For each topic give: 'name' = a DESCRIPTIVE, SPECIFIC heading (not a generic bucket; "
        f"bad: 'Financials', good: 'FY2023 Revenue by Segment & Subscription Mix') so a reader "
        f"knows exactly what belongs; 'scope' = 1-2 sentences stating what falls under it AND what "
        f"does not (the boundary), so later fact-assignment is unambiguous; 'example_facts' = 1-3 "
        f"short representative facts.\n"
        f"5. Granularity: 'a section a reader would expect' — coarse enough that each topic groups "
        f"many facts, fine enough that missing one is meaningful. Avoid mega-topics and micro-topics.\n"
        f"6. Do not invent topics unsupported by the facts; don't elevate trivia to a topic.\n"
        f"7. Order topics from most to least prominent (by how much content each covers).\n\n"
        f'Return JSON {{"topics":[{{"name":"...","scope":"...","example_facts":["..."]}}]}}.')
    r = _chat(client, TOPIC_SYS, user, model, sid, max_tokens=16000)
    topics = [t for t in r.get("topics", []) if t.get("name")]
    return topics


# ── #1 consensus + #6 validation ─────────────────────────────────────────────

CONSOL_SYS = ("You merge several independently-induced topic taxonomies of the SAME source into one "
              "consensus taxonomy, keeping what is stable across them.")
VALID_SYS = ("You audit and improve a topic taxonomy so it is mutually exclusive, collectively "
             "exhaustive, and correctly granular.")


def consolidate_topics(client, taxonomies, model, sid, min_k, max_k):
    blocks = []
    for ti, tax in enumerate(taxonomies):
        blocks.append(f"TAXONOMY {ti + 1}:\n" +
                      "\n".join(f"- {t['name']}: {t.get('scope','')}" for t in tax))
    user = (f"{len(taxonomies)} independently-induced taxonomies of the SAME source:\n\n"
            + "\n\n".join(blocks) +
            f"\n\nProduce ONE consensus taxonomy of {min_k}-{max_k} topics: keep topics that recur "
            f"(possibly reworded) across taxonomies, merge overlapping ones, and drop one-offs that "
            f"appear in only one taxonomy unless clearly important. Keep DESCRIPTIVE names + a scope "
            f"line (what's in / out) + 1-3 example_facts.\n"
            f'Return JSON {{"topics":[{{"name":"...","scope":"...","example_facts":["..."]}}]}}.')
    r = _chat(client, CONSOL_SYS, user, model, sid, max_tokens=16000)
    return [t for t in r.get("topics", []) if t.get("name")]


def validate_topics(client, topics, model, sid, min_k, max_k):
    tlist = "\n".join(f"- {t['name']}: {t.get('scope','')}" for t in topics)
    user = (f"Taxonomy:\n{tlist}\n\nAudit it: (1) mutually exclusive (no two topics overlap)? "
            f"(2) collectively exhaustive? (3) each a distinct, non-trivial area covering multiple "
            f"facts? (4) count within {min_k}-{max_k}? Fix any problems — merge overlaps, split a "
            f"topic that lumps two areas, drop trivial ones, sharpen scope boundaries — and return "
            f"the IMPROVED taxonomy in the SAME JSON format "
            f'{{"topics":[{{"name":"...","scope":"...","example_facts":["..."]}}]}}.')
    r = _chat(client, VALID_SYS, user, model, sid, max_tokens=16000)
    out = [t for t in r.get("topics", []) if t.get("name")]
    return out or topics


def robust_induce(client, facts, anchors, model, sid, n_consensus=3, min_k=8, max_k=16):
    """#1 consensus over N inductions (with #4 anchors) → #6 validation pass."""
    taxes = []
    for _ in range(n_consensus):
        tx = induce_topics(client, facts, model, sid, anchors, min_k, max_k)
        if tx:
            taxes.append(tx)
    if not taxes:
        return []
    consensus = taxes[0] if len(taxes) == 1 else (
        consolidate_topics(client, taxes, model, sid, min_k, max_k) or taxes[0])
    return validate_topics(client, consensus, model, sid, min_k, max_k)


# ── 3. Topic support (source side, embedding nearest-topic) ──────────────────

def topic_support(client, topics, unit_emb, sid, cache_dir):
    texts = [f"{t['name']}. {t.get('scope','')}" for t in topics]
    T = _normed(embed.embed_cached(client, texts, EMBED_MODEL, sid, cache_dir, tag="topic"))
    U = _normed(unit_emb.astype(np.float64))
    nearest = (U @ T.T).argmax(axis=1)               # each source unit → nearest topic
    return np.array([int((nearest == k).sum()) for k in range(len(topics))])


# ── 4. Assign judged facts to topics ─────────────────────────────────────────

ASSIGN_SYS = (
    "You file each JUDGED fact under exactly one of the given TOPICS, using the topic scope lines. "
    "If a fact fits none of the topics, assign -1 (OTHER).")


def assign_judged(client, judged, topics, model, sid):
    tlist = "\n".join(f"[{k}] {t['name']} — {t.get('scope','')}" for k, t in enumerate(topics))
    flist = "\n".join(f"{i}. {f}" for i, f in enumerate(judged))
    user = (f"TOPICS:\n{tlist}\n\nJUDGED FACTS:\n{flist}\n\n"
            f"Assign each judged fact to exactly one topic index (or -1 for OTHER).\n"
            f'Return JSON {{"assignments":[{{"fact_index":<int>,"topic":<int or -1>}}]}}.')
    r = _chat(client, ASSIGN_SYS, user, model, sid, max_tokens=1500)
    assign = {}
    for a in r.get("assignments", []):
        try:
            assign[int(a["fact_index"])] = int(a["topic"])
        except (TypeError, ValueError, KeyError):
            pass
    return [assign.get(i, -1) for i in range(len(judged))]


def _entropy(counts):
    p = np.array([c for c in counts if c > 0], dtype=float)
    if p.sum() == 0:
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


# ── driver ────────────────────────────────────────────────────────────────────

def process(run_dir, client, model, sid, budget=500, lam=0.8, min_k=8, max_k=16,
            refresh=False, n_consensus=3):
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    units = [str(s) for s in npz["sentences"]]
    judged = [str(f) for f in npz["facts"]]
    unit_emb = npz["unit_emb"]

    # ── FROZEN taxonomy: induce once per source, cache, reuse ──
    key = _taxonomy_key(units, budget, lam, min_k, max_k)
    tax_path = TAX_DIR / f"{key}.json"
    if tax_path.exists() and not refresh:
        tax = json.loads(tax_path.read_text())
        topics = tax["topics"]
        support = np.array(tax["support"], dtype=int)
        n_sel = tax.get("n_selected")
        print(f"[topic] {run_dir.name}: reusing frozen taxonomy {tax_path.name} "
              f"({len(topics)} topics, induced {tax.get('induced_at','?')})")
    else:
        imp_path = run_dir / "importance.npz"
        lex = np.load(imp_path)["lexrank"].astype(float) if imp_path.exists() else np.ones(len(units))
        En = _normed(unit_emb.astype(np.float64))
        strata, anchors = _load_strata(run_dir, len(units))          # #5 + #4
        sel = select_mmr_stratified(En, lex, strata, budget, lam)     # #5 stratified MMR
        topics = robust_induce(client, [units[i] for i in sel], anchors, model, sid,
                               n_consensus, min_k, max_k)             # #1 consensus + #6 validate
        if not topics:
            raise SystemExit("topic induction returned no topics")
        support = topic_support(client, topics, unit_emb, sid, OUT_ROOT / "cache")
        n_sel = len(sel)
        TAX_DIR.mkdir(parents=True, exist_ok=True)
        tax_path.write_text(json.dumps({
            "source_key": key, "induced_at": datetime.now().isoformat(timespec="seconds"),
            "method": "robust: stratified-MMR + anchored + consensus(N={}) + validation".format(n_consensus),
            "params": {"budget": budget, "lambda": lam, "min_k": min_k, "max_k": max_k,
                       "n_consensus": n_consensus},
            "n_source_units": len(units), "n_selected": n_sel,
            "n_strata": (len(set(strata)) if strata else 1), "n_anchors": len(anchors),
            "topics": topics, "support": [int(x) for x in support],
        }, indent=2, ensure_ascii=False))
        print(f"[topic] {run_dir.name}: induced + FROZE taxonomy → {tax_path.name} "
              f"({len(topics)} topics | {len(set(strata)) if strata else 1} strata, "
              f"{len(anchors)} anchors, consensus N={n_consensus}+validation)")

    assign = assign_judged(client, judged, topics, model, sid)

    K = len(topics)
    judged_counts = np.array([sum(1 for a in assign if a == k) for k in range(K)])
    n_other = sum(1 for a in assign if a == -1)
    hit = judged_counts > 0

    unweighted_cov = float(hit.mean())
    weighted_cov = float(support[hit].sum() / support.sum()) if support.sum() else 0.0
    missing = [{"topic": topics[k]["name"], "support": int(support[k])}
               for k in range(K) if not hit[k]]

    H = _entropy(judged_counts)
    eff_topics = math.exp(H) if judged_counts.sum() else 0.0
    norm_ent = H / math.log(hit.sum()) if hit.sum() > 1 else 0.0

    # agreement with the current (judged-derived) topic diversity, if present
    cur = PKG_ROOT / "llm_evals" / f"{run_dir.name}_diversity.json"
    eff_themes = json.loads(cur.read_text())["effective_themes"] if cur.exists() else None

    result = {
        "case": run_dir.name, "n_source_units": len(units), "n_judged_facts": len(judged),
        "taxonomy_key": key, "taxonomy_frozen": True,
        "mmr": {"budget": budget, "selected": n_sel, "lambda": lam},
        "n_topics": K, "granularity_range": [min_k, max_k],
        "topics": [{"name": topics[k]["name"], "scope": topics[k].get("scope", ""),
                    "source_support": int(support[k]), "judged_facts": int(judged_counts[k])}
                   for k in range(K)],
        "topic_coverage_unweighted": round(unweighted_cov, 4),
        "topic_coverage_support_weighted": round(weighted_cov, 4),
        "missing_topics": missing,
        "n_judged_OTHER": n_other,
        "topic_diversity_effective_topics": round(eff_topics, 3),
        "topic_diversity_normalized_entropy": round(norm_ent, 4),
        "agreement_current_effective_themes": eff_themes,
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"{run_dir.name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[topic] {run_dir.name}: {K} topics (frozen)\n"
          f"    COVERAGE : weighted={weighted_cov:.3f} unweighted={unweighted_cov:.3f} | "
          f"missing={len(missing)} | OTHER={n_other}\n"
          f"    DIVERSITY: effective_topics={eff_topics:.2f}  normalized_entropy={norm_ent:.3f}  "
          f"(judged-axis effective_themes={eff_themes})")
    if missing:
        print("   missing topics: " + "; ".join(f"{m['topic']}(sup{m['support']})" for m in missing))
    return result


def main():
    ap = argparse.ArgumentParser(description="source-topic coverage & diversity")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "llm" / "runs"))
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--budget", type=int, default=500)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--min-k", type=int, default=8)
    ap.add_argument("--max-k", type=int, default=16)
    ap.add_argument("--refresh-taxonomy", action="store_true",
                    help="force re-induction (overwrite the frozen taxonomy)")
    ap.add_argument("--n-consensus", type=int, default=3, help="# inductions to consolidate")
    ap.add_argument("--env-file", default=str(PKG_ROOT / ".env"))
    args = ap.parse_args()
    cfg = load_config(Path(args.env_file) if args.env_file else None)
    client = make_client(cfg)
    sid = f"topic-{uuid.uuid4().hex[:12]}"
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        process(d, client, args.judge_model, sid, args.budget, args.lam, args.min_k, args.max_k,
                refresh=args.refresh_taxonomy, n_consensus=args.n_consensus)


if __name__ == "__main__":
    main()
