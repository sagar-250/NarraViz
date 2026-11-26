"""Batch orchestrator: run the FULL eval suite on a fact-sheet (ours or baseline)
for many sets, isolating all outputs under fact_eval/evaluation/.

For each (set, method):
  * build the LLM-unit run (extraction is cached per source, reused across methods)
    and the sentence run (for faithfulness) under evaluation/<method>/<set>/;
  * run every metric, writing each metric's outputs + plots under that folder
    (module OUT_ROOTs are redirected in-process, so nothing leaks to the shared
    metric dirs); the source-topic taxonomy is frozen in a SHARED per-source cache
    so ours and baseline are judged against the SAME topics;
  * collect a compact scorecard.json.
Finally writes evaluation/comparison.{json,md} — ours vs baseline, per set/metric.

Resumable: skip a (set,method) whose scorecard.json exists (unless --refresh).

  python -m fact_eval.eval_all                       # all sets, both methods
  python -m fact_eval.eval_all --sets "Journal" "Saas"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
import uuid
from pathlib import Path

import numpy as np

from . import (coherence, coverage, diversity, doc_order, faithfulness, importance,
               llm_evals, redundancy, signals, topic_eval)
from .config import load_config, make_client

PKG = Path(__file__).resolve().parent
EVAL_ROOT = PKG / "evaluation"
TAX_SHARED = EVAL_ROOT / "_taxonomies"                       # frozen taxonomy per source (shared)
EXAMPLES = PKG.parent / "clustering" / "examples_md"
OURS_DIR = PKG.parent / "clustering" / "infographic" / "out_512"
BASELINE_DIR = PKG / "baseline" / "fact_sheets"
JUDGE = "gpt-4.1"


def _facts_json(method: str, set_name: str) -> Path:
    return (OURS_DIR / set_name / "none.json") if method == "ours" else (BASELINE_DIR / f"{set_name}.json")


def _build_runs(source: str, facts_json: Path, inst: Path) -> bool:
    """LLM-unit run + sentence run (subprocess). Returns True on success."""
    for mod, name in (("fact_eval.run_llm", "llm_run"), ("fact_eval.run", "sent_run")):
        rd = inst / name
        if (rd / "sim_matrix.npz").exists():
            continue
        cmd = [sys.executable, "-m", mod, "--doc", source, "--facts", str(facts_json),
               "--name", name, "--out-root", str(inst), "--no-plots"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not (rd / "sim_matrix.npz").exists():
            print(f"    build {name} FAILED: {r.stderr.strip()[-300:]}")
            return False
    return True


def _safe(label, fn, log):
    try:
        fn(); log[label] = "ok"
    except Exception as e:
        log[label] = f"ERR {type(e).__name__}: {str(e)[:120]}"
        print(f"    {label}: {log[label]}")
        traceback.print_exc()


def _scorecard(inst: Path, llm_run: Path, sent_run: Path, facts_json: Path) -> dict:
    def j(p):
        p = Path(p)
        return json.loads(p.read_text()) if p.exists() else {}
    sc = {}
    f = j(sent_run / "faithfulness.json")
    sc["faithfulness"] = {"score": f.get("faithfulness_score"), "labels": f.get("label_counts")}
    ur = j(llm_run / "underrep_regions.json")
    sc["coverage_underrep_flagged_frac"] = ur.get("flagged_frac")
    sc["coverage_llm_weighted"] = j(inst / f"{llm_run.name}_coverage.json").get("coverage_importance_weighted")
    te = j(inst / f"{llm_run.name}.json")
    sc["topic_coverage_weighted"] = te.get("topic_coverage_support_weighted")
    sc["topic_missing"] = len(te.get("missing_topics", []))
    sc["topic_effective_topics"] = te.get("topic_diversity_effective_topics")
    dv = j(llm_run / "diversity_signal.json")
    sc["diversity_final_frac_redundant"] = dv.get("final", {}).get("frac_below_0.3")
    sc["diversity_llm_effective_themes"] = j(inst / f"{llm_run.name}_diversity.json").get("effective_themes")
    ch = j(inst / "coherence" / "coherence.json")
    sc["coherence_A1"] = ch.get("A1_reinsertion", {}).get("accuracy")
    sc["coherence_A3"] = ch.get("A3_adjacent_swap", {}).get("orig_win_rate")
    sc["coherence_C6"] = ch.get("C6_transition_rubric", {}).get("score")
    fo = j(inst / "doc_order" / f"{facts_json.stem}_F.json")
    sc["coherence_F_pairwise"] = fo.get("F_pairwise_win_rate")
    rd = j(inst / "redundancy.json")
    sc["redundancy_strong_pairs"] = rd.get("C6_pairwise", {}).get("strong_redundant_pairs")
    sc["redundancy_A4_logdet_per_fact"] = rd.get("A4_dpp", {}).get("logdet_per_fact")
    sc["redundancy_D9_self_bleu"] = rd.get("D9_self_bleu")
    return sc


def eval_instance(set_name, method, client, sid, refresh=False) -> dict | None:
    inst = EVAL_ROOT / method / set_name
    if (inst / "scorecard.json").exists() and not refresh:
        print(f"[eval] {method}/{set_name}: done, skip")
        return json.loads((inst / "scorecard.json").read_text())["scorecard"]
    facts_json = _facts_json(method, set_name)
    source = str(EXAMPLES / set_name)
    if not facts_json.exists():
        print(f"[eval] {method}/{set_name}: SKIP (no facts json {facts_json.name})"); return None
    inst.mkdir(parents=True, exist_ok=True)
    print(f"[eval] {method}/{set_name}: building runs…")
    if not _build_runs(source, facts_json, inst):
        return None
    llm_run, sent_run = inst / "llm_run", inst / "sent_run"
    (llm_run / "plots").mkdir(parents=True, exist_ok=True)   # runs built with --no-plots
    (sent_run / "plots").mkdir(parents=True, exist_ok=True)
    n_docs = len(list((EXAMPLES / set_name).rglob("*.md")))
    log = {}

    # redirect module output roots into this instance (shared taxonomy per source)
    llm_evals.OUT_ROOT = inst
    topic_eval.OUT_ROOT = inst; topic_eval.TAX_DIR = TAX_SHARED
    coherence.OUT_ROOT = inst
    doc_order.OUT_ROOT = inst / "doc_order"
    redundancy.OUT_ROOT = inst

    facts = [x["fact"] for i in json.loads(facts_json.read_text())["infographics"] for x in i["facts"]]

    print(f"    metrics… ({n_docs} source docs)")
    _safe("signals",    lambda: signals.process_run(llm_run), log)          # lexrank + aggregate
    _safe("coverage",   lambda: coverage.process_run(llm_run), log)
    _safe("underrep",   lambda: underrep_run(llm_run), log)
    _safe("diversity",  lambda: diversity.process_run(llm_run), log)        # writes diversity_signal.npz
    _safe("importance", lambda: importance.process_run(llm_run), log)       # needs diversity's output
    _safe("faithfulness", lambda: faithfulness.process_run(sent_run, client, JUDGE, sid), log)
    _safe("llm_coverage", lambda: llm_evals.coverage_recall(client, llm_run, JUDGE, sid), log)
    _safe("llm_diversity", lambda: llm_evals.topic_diversity(client, llm_run, JUDGE, sid), log)
    _safe("topic_eval", lambda: topic_eval.process(llm_run, client, JUDGE, sid), log)
    _safe("coherence",  lambda: coherence.process(facts_json, "coherence", client, JUDGE, sid,
                                                  inst / "cache"), log)
    if n_docs > 1:
        _safe("doc_order_F", lambda: doc_order.process(EXAMPLES / set_name, facts_json,
                                                       f"{facts_json.stem}_F", client, JUDGE, sid,
                                                       inst / "cache"), log)
    else:
        log["doc_order_F"] = "skip (single-doc source)"
    _safe("redundancy", lambda: _redundancy(client, facts, sid, inst), log)

    sc = _scorecard(inst, llm_run, sent_run, facts_json)
    (inst / "scorecard.json").write_text(json.dumps(
        {"set": set_name, "method": method, "n_source_docs": n_docs,
         "status": log, "scorecard": sc}, indent=2, ensure_ascii=False))
    print(f"[eval] {method}/{set_name}: DONE  faith={sc['faithfulness']['score']} "
          f"topic_cov={sc['topic_coverage_weighted']} A3={sc['coherence_A3']}")
    return sc


def underrep_run(run_dir):
    from . import underrep
    underrep.process_run(run_dir)


def _redundancy(client, facts, sid, inst):
    emap = redundancy.embed_map(client, facts, sid, inst / "cache")
    r = redundancy.compute(client, facts, emap, JUDGE, sid, run_c6=True)
    (inst / "redundancy.json").write_text(json.dumps(r, indent=2, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description="batch full-suite eval: ours vs baseline")
    ap.add_argument("--sets", nargs="*", help="set names (default: all)")
    ap.add_argument("--methods", nargs="*", default=["ours", "baseline"])
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--env-file", default=str(PKG / ".env"))
    args = ap.parse_args()
    cfg = load_config(Path(args.env_file) if args.env_file else None)
    client = make_client(cfg)
    sid = f"evalall-{uuid.uuid4().hex[:12]}"
    sets = args.sets or sorted(d.name for d in EXAMPLES.iterdir() if d.is_dir())

    results = {}
    for s in sets:
        results[s] = {}
        for m in args.methods:
            try:
                results[s][m] = eval_instance(s, m, client, sid, args.refresh)
            except Exception as e:
                print(f"[eval] {m}/{s}: FATAL {type(e).__name__}: {str(e)[:150]}")
                results[s][m] = None
    _write_comparison(results)


def _write_comparison(results):
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)
    (EVAL_ROOT / "comparison.json").write_text(json.dumps(results, indent=2, ensure_ascii=False))
    keys = ["faithfulness", "coverage_llm_weighted", "topic_coverage_weighted", "topic_missing",
            "diversity_llm_effective_themes", "coherence_A1", "coherence_A3", "coherence_F_pairwise",
            "redundancy_strong_pairs"]
    lines = ["# Ours vs Baseline — full eval suite\n"]
    for s, mm in results.items():
        lines.append(f"## {s}")
        for k in keys:
            o = (mm.get("ours") or {}).get(k) if mm.get("ours") else None
            b = (mm.get("baseline") or {}).get(k) if mm.get("baseline") else None
            if isinstance(o, dict): o = o.get("score")
            if isinstance(b, dict): b = b.get("score")
            lines.append(f"- {k}: ours={o}  baseline={b}")
        lines.append("")
    (EVAL_ROOT / "comparison.md").write_text("\n".join(lines))
    print(f"[eval] comparison → {EVAL_ROOT/'comparison.md'}")


if __name__ == "__main__":
    main()
