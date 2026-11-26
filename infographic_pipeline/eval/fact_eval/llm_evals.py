"""LLM-based coverage (atomic source-claim recall) and diversity (topic-spread),
complementing the embedding metrics. Isolated in fact_eval/llm_evals/.

COVERAGE — recall of the source by the fact sheet, optimized to ~tens of LLM calls:
  1. dedup source units into K distinct info-units (KMeans, weighted by size);
  2. embedding pre-filter each representative (max cosine to any fact): auto-covered
     if > hi, auto-uncovered if < lo, only the AMBIGUOUS band goes to the LLM;
  3. batch the ambiguous reps (B per call, each with its top-k candidate facts).
  coverage = weighted fraction of distinct source info-units covered.

DIVERSITY — topic-spread of the fact sheet:
  one LLM call partitions the facts into themes (+ assignment); diversity =
  normalised entropy and effective #themes (exp(entropy)); cross-checked against
  embedding KMeans-cluster entropy.

Runs on the LLM-unit runs (fact_eval/llm/runs), which carry unit_emb + raw
(unit×fact cosine) + facts.
"""

from __future__ import annotations

import argparse
import json
import math
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .coherence import _chat
from .config import load_config, make_client

PKG_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PKG_ROOT / "llm_evals"
JUDGE_MODEL = "gpt-4.1"


# ── COVERAGE: optimized atomic source-claim recall ───────────────────────────

def _select_important(run_dir, n_units, budget):
    """Select the top-`budget` most IMPORTANT source claims (LexRank importance we
    already compute), weighted by importance. Deterministic; no clustering. This
    makes coverage a Pyramid-style importance-weighted recall — we measure whether
    the fact sheet captures the important source content, not trivia."""
    imp_path = run_dir / "importance.npz"
    if imp_path.exists():
        imp = np.load(imp_path)["importance"].astype(float)
    else:                                    # fallback: LexRank scores, else uniform
        lp = run_dir / "lexrank.json"
        imp = np.zeros(n_units)
        if lp.exists():
            for rec in json.loads(lp.read_text())["scores"]:
                imp[int(rec["idx"])] = float(rec["score"])
        else:
            imp = np.ones(n_units)
    order = np.argsort(-imp)[:budget]
    return [int(i) for i in order], imp[order].astype(float)


COV_SYS = ("You check whether each SOURCE CLAIM is COVERED — its information stated or directly "
           "entailed — by at least one of its CANDIDATE summary facts. Use only the given text; "
           "be strict about specific numbers/entities.")


def _judge_batch(client, batch, model, sid):
    lines = []
    for item in batch:
        cands = "  ".join(f"({chr(97+ci)}) {c}" for ci, c in enumerate(item["cands"]))
        lines.append(f"[{item['id']}] SOURCE CLAIM: {item['claim']}\n    CANDIDATES: {cands}")
    user = ("For each source claim, is it COVERED by any of its candidate facts?\n\n"
            + "\n".join(lines) +
            '\n\nReturn JSON {"results":[{"id":<int>,"covered":true|false}, ...]}.')
    r = _chat(client, COV_SYS, user, model, sid, max_tokens=900)
    out = {}
    for rec in r.get("results", []):
        try:
            out[int(rec["id"])] = bool(rec["covered"])
        except (TypeError, ValueError, KeyError):
            pass
    return out


def coverage_recall(client, run_dir, model, sid, budget=250, hi=0.72, lo=0.45,
                    k_cand=3, batch=15, workers=8):
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    units = [str(s) for s in npz["sentences"]]
    facts = [str(f) for f in npz["facts"]]
    raw = npz["raw"]                       # (n_units, n_facts) cosine

    reps, weights = _select_important(run_dir, len(units), budget)
    maxsim = raw[reps].max(axis=1)
    topcand = np.argsort(-raw[reps], axis=1)[:, :k_cand]

    covered = {}                            # rep local-index -> bool
    ambiguous = []
    for r_i, ridx in enumerate(reps):
        if maxsim[r_i] >= hi:
            covered[r_i] = True
        elif maxsim[r_i] < lo:
            covered[r_i] = False
        else:
            ambiguous.append(r_i)

    # batch the ambiguous ones through the LLM
    batches = []
    for s in range(0, len(ambiguous), batch):
        grp = ambiguous[s:s + batch]
        batches.append([{"id": r_i, "claim": units[reps[r_i]],
                         "cands": [facts[j] for j in topcand[r_i]]} for r_i in grp])

    def run(b):
        return _judge_batch(client, b, model, sid)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(run, batches):
            for r_i, cov in res.items():
                covered[r_i] = cov
    for r_i in ambiguous:                   # any dropped by parse errors → not covered
        covered.setdefault(r_i, False)

    w = np.array(weights, dtype=float)
    cov_arr = np.array([covered[i] for i in range(len(reps))], dtype=float)
    weighted = float((w * cov_arr).sum() / w.sum())
    unweighted = float(cov_arr.mean())
    emb_only = float((maxsim >= hi).mean())   # pure-embedding coverage at hi

    result = {
        "case": run_dir.name, "metric": "importance_weighted_source_claim_recall",
        "selection": "top-K source claims by LexRank importance (no clustering)",
        "n_source_units": len(units), "n_selected_important": len(reps),
        "budget": budget, "hi": hi, "lo": lo,
        "n_auto_covered": int(sum(1 for i in range(len(reps)) if maxsim[i] >= hi)),
        "n_auto_uncovered": int(sum(1 for i in range(len(reps)) if maxsim[i] < lo)),
        "n_llm_judged": len(ambiguous), "n_llm_calls": len(batches),
        "coverage_importance_weighted": round(weighted, 4),
        "coverage_unweighted": round(unweighted, 4),
        "embedding_only_coverage_at_hi": round(emb_only, 4),
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"{run_dir.name}_coverage.json").write_text(json.dumps(result, indent=2))
    print(f"[cov] {run_dir.name}: top-{len(reps)} important of {len(units)} units | "
          f"auto+{result['n_auto_covered']}/-{result['n_auto_uncovered']} "
          f"llm={len(ambiguous)} in {len(batches)} calls | "
          f"coverage(imp-weighted)={weighted:.3f} unweighted={unweighted:.3f} "
          f"(emb-only={emb_only:.3f})")
    return result


# ── DIVERSITY: topic-spread ──────────────────────────────────────────────────

DIV_SYS = ("You organize a list of facts into distinct THEMES (topics). Every fact belongs to "
           "exactly one theme. Group facts that are about the same topic; keep themes genuinely "
           "distinct.")


def _entropy(sizes):
    p = np.array(sizes, dtype=float); p = p / p.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def topic_diversity(client, run_dir, model, sid):
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    facts = [str(f) for f in npz["facts"]]
    n = len(facts)
    listing = "\n".join(f"{i}. {f}" for i, f in enumerate(facts))
    user = (f"Partition these {n} facts into distinct themes (each fact in exactly one theme):\n\n"
            f"{listing}\n\nReturn JSON {{\"themes\":[{{\"name\":\"...\",\"fact_indices\":[...]}}, ...]}}.")
    r = _chat(client, DIV_SYS, user, model, sid, max_tokens=1200)
    themes = r.get("themes", [])
    sizes = [len(t.get("fact_indices", [])) for t in themes if t.get("fact_indices")]
    names = [t.get("name", "") for t in themes if t.get("fact_indices")]
    ent = _entropy(sizes) if sizes else 0.0
    norm_ent = ent / math.log(len(sizes)) if len(sizes) > 1 else 0.0
    eff_themes = math.exp(ent) if sizes else 0.0

    result = {
        "case": run_dir.name, "metric": "topic_spread_diversity",
        "driver": "llm_theme_partition", "n_facts": n,
        "n_themes": len(sizes), "theme_names": names, "theme_sizes": sizes,
        "theme_assignments": [{"name": t.get("name", ""), "fact_indices": t.get("fact_indices", [])}
                              for t in themes if t.get("fact_indices")],
        "normalized_entropy": round(norm_ent, 4),
        "effective_themes": round(eff_themes, 3),
        "effective_themes_per_fact": round(eff_themes / n, 4) if n else 0.0,
    }
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    (OUT_ROOT / f"{run_dir.name}_diversity.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[div] {run_dir.name}: {n} facts → {len(sizes)} themes | "
          f"norm_entropy={norm_ent:.3f} effective_themes={eff_themes:.2f}")
    return result


def main():
    ap = argparse.ArgumentParser(description="LLM coverage-recall + topic-spread diversity")
    ap.add_argument("--metric", choices=["coverage", "diversity", "both"], default="both")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "llm" / "runs"))
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--budget", type=int, default=250)
    ap.add_argument("--env-file", default=str(PKG_ROOT / ".env"))
    args = ap.parse_args()
    cfg = load_config(Path(args.env_file) if args.env_file else None)
    client = make_client(cfg)
    sid = f"llmeval-{uuid.uuid4().hex[:12]}"
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        if args.metric in ("coverage", "both"):
            coverage_recall(client, d, args.judge_model, sid, budget=args.budget)
        if args.metric in ("diversity", "both"):
            topic_diversity(client, d, args.judge_model, sid)


if __name__ == "__main__":
    main()
