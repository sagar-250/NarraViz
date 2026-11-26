"""No-GT extraction evaluation: intrinsic quality of the fact sheet + retrieval,
computed structurally from the extraction outputs (no ground truth, no LLM).

Metrics per set:
  facts: total, per-card distribution (min/mean/max/std) — evenness
  grounding: fraction of facts with >=1 source chunk id; avg sources/fact
  retrieval: avg chunks/card fed to Stage 3, distinct clusters covered
"""

from __future__ import annotations

import json
import math
from pathlib import Path


def _stats(xs: list[int]) -> dict:
    if not xs:
        return {"min": 0, "mean": 0.0, "max": 0, "std": 0.0}
    mu = sum(xs) / len(xs)
    return {"min": min(xs), "mean": round(mu, 2), "max": max(xs),
            "std": round(math.sqrt(sum((x - mu) ** 2 for x in xs) / len(xs)), 2)}


def evaluate_one(facts_json: Path, retrieval_json: Path | None) -> dict:
    d = json.loads(Path(facts_json).read_text())
    cards = d.get("infographics", [])
    per_card = [c.get("n_facts", len(c.get("facts", []))) for c in cards]
    all_facts = [f for c in cards for f in c.get("facts", [])]
    grounded = sum(1 for f in all_facts if f.get("source_chunk_ids"))
    n_src = [len(f.get("source_chunk_ids", [])) for f in all_facts]
    row = {
        "set": d.get("set"), "n_cards": len(cards),
        "n_facts_total": sum(per_card), "facts_per_card": per_card,
        "facts_distribution": _stats(per_card),
        "grounding_rate": round(grounded / len(all_facts), 3) if all_facts else 0.0,
        "avg_sources_per_fact": round(sum(n_src) / len(n_src), 2) if n_src else 0.0,
    }
    if retrieval_json and Path(retrieval_json).exists():
        r = json.loads(Path(retrieval_json).read_text())
        rc = r.get("cards", [])
        row["retrieval"] = {
            "avg_chunks_per_card": round(sum(c["n_chunks"] for c in rc) / len(rc), 1) if rc else 0,
            "clusters_covered": len(r.get("doc_cluster_ids", [])),
        }
    return row


def evaluate(facts_dir: Path) -> dict:
    """Pair every *_facts.json with its *_retrieval.json under facts_dir."""
    facts_dir = Path(facts_dir)
    rows = []
    for fj in sorted(facts_dir.glob("*_facts.json")):
        stem = fj.name.replace("_facts.json", "")
        rows.append(evaluate_one(fj, facts_dir / f"{stem}_retrieval.json"))
    return {"n_sets": len(rows), "sets": rows}


def to_lines(res: dict) -> list[str]:
    out = [f"EXTRACTION (intrinsic, no GT) — {res['n_sets']} set(s)",
           f"{'set':<22}{'cards':>6}{'facts':>6}{'per-card(min/mean/max/std)':>28}"
           f"{'ground':>8}{'chunks/card':>12}{'clusters':>9}"]
    for r in res["sets"]:
        d = r["facts_distribution"]
        rt = r.get("retrieval", {})
        dist = f"{d['min']}/{d['mean']}/{d['max']}/{d['std']}"
        out.append(f"{str(r['set'])[:21]:<22}{r['n_cards']:>6}{r['n_facts_total']:>6}"
                   f"{dist:>28}{r['grounding_rate']:>8}"
                   f"{str(rt.get('avg_chunks_per_card','-')):>12}"
                   f"{str(rt.get('clusters_covered','-')):>9}")
    return out
