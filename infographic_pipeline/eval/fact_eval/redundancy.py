"""Fact-vs-fact REDUNDANCY metrics (are judged facts repeated / redundant?).

Isolated in fact_eval/redundancy/. Operates on a flat list of fact strings.

Finalized suite (A2 mean-pairwise dropped — too weak / diluted a signal):
  A4  DPP log-det volume         — eigenvalue log-volume of the fact Gram matrix;
                                    LOWER = vectors more parallel = more redundant
  D9  self-BLEU                  — lexical repetition across facts (higher = more)
  C6  LLM pairwise labelling     — for high-cosine candidate pairs, label each
                                    DUPLICATE / SUBSUMES / OVERLAPS / DISTINCT (primary)

Validation (`--validate-adobe`): take the ADBE fact set and add 3 each of
redundant / semi-overlapping / similar-but-distinct facts; a good metric should
rise for redundant/overlap and NOT for the distinct (same-topic, new-info) set.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import uuid
from collections import Counter
from pathlib import Path

import numpy as np

from . import embed
from .coherence import _chat, _map
from .config import load_config, make_client

PKG_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PKG_ROOT / "redundancy"
EMBED_MODEL = "text-embedding-3-small"
JUDGE_MODEL = "gpt-4.1"
C6_LABELS = ["DUPLICATE", "SUBSUMES", "OVERLAPS", "DISTINCT"]


# ── embedding helpers ────────────────────────────────────────────────────────

def embed_map(client, texts, sid, cache_dir):
    uniq = list(dict.fromkeys(texts))
    E = embed.embed_cached(client, uniq, EMBED_MODEL, sid, cache_dir, tag="redun")
    return {t: E[i] for i, t in enumerate(uniq)}


def _normed(facts, emap):
    E = np.array([emap[f] for f in facts], dtype=np.float64)
    return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)


# ── A2 / A4 (embedding) ──────────────────────────────────────────────────────

def metric_A4_logdet(En, eps=1e-2):
    # DPP log-volume via eigenvalues (stable): S=En Enᵀ is PSD but near-singular when
    # facts are redundant, so slogdet under/overflows — clamp eigenvalues + eps floor.
    S = En @ En.T
    w = np.clip(np.linalg.eigvalsh(S), 0.0, None) + eps
    ld = float(np.sum(np.log(w)))
    return {"logdet": round(ld, 3), "logdet_per_fact": round(ld / len(En), 4)}


# ── D9 self-BLEU ─────────────────────────────────────────────────────────────

def _ngrams(toks, n):
    return Counter(tuple(toks[i:i + n]) for i in range(len(toks) - n + 1))


def metric_D9_self_bleu(facts, max_n=4):
    toks = [re.findall(r"\w+", f.lower()) for f in facts]
    scores = []
    for i, h in enumerate(toks):
        if len(h) < 1:
            continue
        refs = [toks[j] for j in range(len(toks)) if j != i]
        precs = []
        for n in range(1, max_n + 1):
            hg = _ngrams(h, n)
            if not hg:
                precs.append(1e-9); continue
            maxref = Counter()
            for r in refs:
                for g, c in _ngrams(r, n).items():
                    if c > maxref[g]:
                        maxref[g] = c
            clip = sum(min(c, maxref[g]) for g, c in hg.items())
            precs.append(max(clip / sum(hg.values()), 1e-9))
        geo = math.exp(sum(math.log(p) for p in precs) / max_n)
        reflen = min((len(r) for r in refs), key=lambda rl: (abs(rl - len(h)), rl)) if refs else len(h)
        bp = 1.0 if len(h) > reflen else math.exp(1 - reflen / max(len(h), 1))
        scores.append(bp * geo)
    return round(float(np.mean(scores)), 4) if scores else 0.0


# ── C6 LLM pairwise labelling ────────────────────────────────────────────────

C6_SYS = ("You label how REDUNDANT two facts are with respect to each other. Use only the two "
          "facts. Labels: DUPLICATE (same information, possibly reworded); SUBSUMES (one fact fully "
          "contains the other's information plus more); OVERLAPS (partial overlap, but each fact "
          "adds something the other lacks); DISTINCT (different information, even if the same topic "
          "or entity).")


def metric_C6_pairwise(client, facts, En, model, sid, tau=0.70, cap=40):
    S = En @ En.T
    np.fill_diagonal(S, -1.0)
    cand = [(i, j, float(S[i, j])) for i in range(len(facts)) for j in range(i + 1, len(facts))
            if S[i, j] >= tau]
    cand.sort(key=lambda x: -x[2])
    cand = cand[:cap]

    def one(p):
        i, j, s = p
        user = (f"Fact A: {facts[i]}\nFact B: {facts[j]}\n\n"
                f"Return JSON {{\"reasoning\":\"...\",\"label\":\"DUPLICATE|SUBSUMES|OVERLAPS|DISTINCT\"}}.")
        r = _chat(client, C6_SYS, user, model, sid)
        lab = str(r.get("label", "")).strip().upper()
        return {"i": i, "j": j, "sim": round(s, 3),
                "label": lab if lab in C6_LABELS else "DISTINCT"}

    res = _map(one, cand) if cand else []
    counts = Counter(r["label"] for r in res)
    strong = counts["DUPLICATE"] + counts["SUBSUMES"]
    return {"n_candidate_pairs": len(cand), "tau": tau,
            "label_counts": dict(counts),
            "strong_redundant_pairs": strong,
            "redundant_pairs": strong + counts["OVERLAPS"],
            "detail": res}


# ── compute all ──────────────────────────────────────────────────────────────

def compute(client, facts, emap, model, sid, run_c6=True):
    En = _normed(facts, emap)
    out = {
        "n_facts": len(facts),
        "A4_dpp": metric_A4_logdet(En),
        "D9_self_bleu": metric_D9_self_bleu(facts),
    }
    if run_c6:
        out["C6_pairwise"] = metric_C6_pairwise(client, facts, En, model, sid)
    return out


# ── ADBE validation ──────────────────────────────────────────────────────────

ADBE_JSON = ("clustering/infographic/out_512/Set 28 ADBE 10Q and 10K/none.json")

# hand-crafted perturbations (grounded in the real ADBE facts)
PERTURB = {
    "redundant": [   # near-duplicates / paraphrases of existing base facts
        "In fiscal year 2023, Adobe's subscription revenue was $18,284 million, about 94% of total "
        "revenue of $19,409 million.",
        "As of December 1, 2023, Adobe's total Digital Media Annual Recurring Revenue (ARR) was "
        "roughly $15.17 billion, up 14%.",
        "Adobe organizes its business into three reportable segments: Digital Media, Digital "
        "Experience, and Publishing and Advertising.",
    ],
    "overlap": [     # partial overlap with base facts (share some info, add/drop some)
        "Adobe's fiscal 2023 subscription revenue of $18,284 million was driven mainly by the "
        "Digital Media segment.",
        "Digital Media ARR grew 14% year over year, an increase of about $1.91 billion.",
        "Creative Cloud, the core of Adobe's Digital Media segment, generated $11,517 million in "
        "fiscal 2023.",
    ],
    "distinct": [    # same domain (Adobe financials) but genuinely NEW information
        "Adobe's effective tax rate for fiscal 2023 was approximately 20%.",
        "Adobe had approximately 30,000 employees worldwide at the end of fiscal 2023.",
        "Adobe's research and development expense was about $3.47 billion in fiscal 2023.",
    ],
}


def validate_adobe(client, model, sid, cache_dir):
    data = json.loads(Path(ADBE_JSON).read_text())
    base = [f["fact"] for i in data["infographics"] for f in i["facts"]]
    variants = {"base": base,
                "+redundant": base + PERTURB["redundant"],
                "+overlap": base + PERTURB["overlap"],
                "+distinct": base + PERTURB["distinct"]}
    all_texts = base + sum(PERTURB.values(), [])
    emap = embed_map(client, all_texts, sid, cache_dir)

    results = {}
    for name, facts in variants.items():
        r = compute(client, facts, emap, model, sid, run_c6=True)
        results[name] = r
        c6 = r["C6_pairwise"]
        print(f"[redun] {name:12s} n={r['n_facts']:3d} | "
              f"A4 logdet={r['A4_dpp']['logdet']} (per-fact {r['A4_dpp']['logdet_per_fact']}) | "
              f"D9 self-BLEU={r['D9_self_bleu']} | C6 cand={c6['n_candidate_pairs']} "
              f"strong-redundant={c6['strong_redundant_pairs']} redundant={c6['redundant_pairs']} "
              f"labels={c6['label_counts']}")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / "validate_adobe.json").write_text(json.dumps(
        {"perturbations": PERTURB, "results": results}, indent=2, ensure_ascii=False))
    # focused: what did C6 label the NEW candidate pairs involving added facts?
    print("\n[redun] C6 labels on pairs involving the ADDED facts:")
    for name in ["+redundant", "+overlap", "+distinct"]:
        n_base = len(base)
        added = [d for d in results[name]["C6_pairwise"]["detail"]
                 if d["i"] >= n_base or d["j"] >= n_base]
        print(f"  {name}: " + ", ".join(f"{d['label']}(sim{d['sim']})" for d in added[:8])
              + (f"  [{len(added)} pairs]" if added else "  (no added fact hit the cosine gate)"))
    return results


def main():
    ap = argparse.ArgumentParser(description="fact redundancy metrics (A2/A4/D9/C6)")
    ap.add_argument("--facts", help="infographic JSON to score")
    ap.add_argument("--name", default="facts")
    ap.add_argument("--validate-adobe", action="store_true")
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--env-file", default=str(PKG_ROOT / ".env"))
    args = ap.parse_args()
    cfg = load_config(Path(args.env_file) if args.env_file else None)
    client = make_client(cfg)
    sid = f"redun-{uuid.uuid4().hex[:12]}"
    cache = OUT_ROOT / "cache"

    if args.validate_adobe:
        validate_adobe(client, args.judge_model, sid, cache)
        return
    data = json.loads(Path(args.facts).read_text())
    facts = [f["fact"] for i in data["infographics"] for f in i["facts"]]
    emap = embed_map(client, facts, sid, cache)
    r = compute(client, facts, emap, args.judge_model, sid)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"{args.name}.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in r.items() if k != "C6_pairwise"}, indent=2))


if __name__ == "__main__":
    main()
