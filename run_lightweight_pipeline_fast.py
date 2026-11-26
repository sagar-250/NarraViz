"""FAST end-to-end: single-call card design+layout + RAG cluster assignment
(no fact-generation step) -> render the WHOLE deck (hero cover + every content
card) on the white-canvas schnell pipeline, one subprocess per card (parallel
across GPUs via CUDA_VISIBLE_DEVICES, sequential on a single GPU), shipped to
<output-dir>/render/. Rendering reuses run_lightweight_pipeline._render_jobs;
the ONLY thing that differs from the normal pipeline is the extraction path
(fast single-call design + RAG, below). Each card subprocess loads its own
FLUX.1-schnell -- there is no shared in-process preload.

This is a separate, parallel pipeline: it does NOT touch run_lightweight_pipeline.py
or anything it imports. It differs from that script in exactly two ways, both in
infographic_pipeline.run_pipeline_fast / extraction.run_fast / extraction.planner_fast:

  1. The LLM call that designs each card (topic/summary/query/sub_queries) ALSO
     picks that card's lightweight-generation template (hub/comparison/timeline)
     in the SAME call, instead of a second LLM call deciding it later.
  2. After RAG cluster-first retrieval assigns chunks to a card, those chunks are
     passed straight to the template pipeline as the card's facts (one fact per
     retrieved chunk, verbatim) -- there is no separate "extract atomic facts"
     LLM call, no grounding filter, no cross-card dedup pass.

  python run_lightweight_pipeline_fast.py \\
      --input data/markdown --output-dir infographic_pipeline/runs/Set23_hdbscan_mcs5_ms3 \\
      --run-rel clustering/hdbscan/mcs5_ms3.json --skip-clustering \\
      --facts-index 1 --design confetti_sparkle --color navy
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).parent
TEMPLATE_DIR = REPO_ROOT / "template"

sys.path.insert(0, str(REPO_ROOT))
# Reuse the normal orchestrator's deck-render machinery: subprocess-per-card
# pinned to a GPU (parallel across GPUs, sequential on one) + ship to render/.
# These helpers are template- and extraction-agnostic -- they just drive each
# template's generate_card_full.py -- so the fast path feeds them its own facts.
from run_lightweight_pipeline import _gpu_count, _render_jobs  # noqa: E402


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _load_dotenv_into_environ() -> None:
    """Must run BEFORE `infographic_pipeline.config.settings` is imported --
    that module reads OPENAI_EMBEDDING_MODEL etc. from os.environ at import
    time with no dotenv fallback of its own."""
    from dotenv import dotenv_values
    env_path = REPO_ROOT / "infographic_pipeline" / ".env"
    for k, v in dotenv_values(env_path).items():
        if v is not None:
            os.environ.setdefault(k, v)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--run-rel", default=None)
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--card-specific", action="store_true")
    ap.add_argument("--skip-clustering", action="store_true",
                     help="reuse an existing clustering output under <output-dir>/cluster/")
    ap.add_argument("--hero-index", type=int, default=None,
                     help="1-based infographics[].index whose facts headline the HERO "
                          "cover (default: lowest index). Every content card renders regardless.")
    ap.add_argument("--gpus", type=int, default=None,
                     help="cap render parallelism; default = number of visible GPUs "
                          "(>1 -> one card per GPU concurrently; 1 -> sequential)")
    ap.add_argument("--template", default=None,
                     choices=["hero", "timeline", "comparison", "hub", "dashboard", "seq", "tree"],
                     help="force this template for every CONTENT card (hero cover stays hero)")
    ap.add_argument("--design", default=None,
                     help="overrides the LLM-picked bg_design from facts.json (all cards)")
    ap.add_argument("--color", default=None,
                     help="overrides the LLM-picked bg_color from facts.json (all cards)")

    args = ap.parse_args(argv)

    _load_dotenv_into_environ()

    t_all = time.time()

    # ---- fast clustering + single-call design/extraction (in-process) -> facts.json ----
    from infographic_pipeline import run_pipeline_fast as RP

    t0 = time.time()
    RP.main([
        "--input", str(args.input),
        "--output-dir", str(args.output_dir),
        *(["--run-rel", args.run_rel] if args.run_rel else []),
        *(["--skip-vlm"] if args.skip_vlm else []),
        *(["--refine"] if args.refine else []),
        *(["--card-specific"] if args.card_specific else []),
        *(["--skip-clustering"] if args.skip_clustering else []),
    ])
    extraction_s = time.time() - t0
    _log(f"[orchestrator-fast] clustering+fast-extraction done in {extraction_s:.1f}s")

    out_dir = args.output_dir.resolve()
    facts_json = out_dir / "facts" / f"{out_dir.name}_facts.json"
    data = json.loads(facts_json.read_text())
    entries = sorted(data["infographics"], key=lambda e: e["index"])

    # ---- build the render job list: HERO cover + every content card (same shape
    # as run_lightweight_pipeline). Hero is the first job, forced onto the hero
    # template; each content card keeps the template fast-extraction picked
    # (unless --template forces one). --design/--color override per card. ----
    hero_index = args.hero_index if args.hero_index is not None else entries[0]["index"]
    hero_entry = next(e for e in entries if e["index"] == hero_index)

    def _job(tag, template, card_id, entry, facts_index):
        return {
            "tag": tag, "template": template, "card_id": card_id,
            "facts_index": facts_index,
            "design": args.design or entry.get("design", "studio_gradient"),
            "color": args.color or entry.get("color", "navy"),
        }

    jobs = [_job("hero cover", "hero", 0, hero_entry, hero_index)]
    for e in entries:
        jobs.append(_job(f"card {e['index']}", args.template or e.get("template", "hub"),
                         e["index"], e, e["index"]))
    for j in jobs:
        _log(f"  job {j['tag']:12s} template={j['template']:10s} card_id={j['card_id']} "
             f"facts_index={j['facts_index']} design={j['design']!r} color={j['color']!r}")

    # ---- dispatch: one subprocess per card, min(gpus, n_cards) at a time, each
    # pinned to its own GPU (each subprocess loads its own schnell). >1 GPU ->
    # concurrent; 1 GPU -> sequential. Same machinery as the normal pipeline. ----
    n_gpus = args.gpus if args.gpus is not None else _gpu_count()
    n_workers = max(1, min(n_gpus, len(jobs)))
    mode = f"{n_workers} in parallel (one per GPU)" if n_workers > 1 else "sequential (single GPU)"
    _log(f"[orchestrator-fast] rendering {len(jobs)} cards (hero + {len(entries)} content), "
         f"{n_gpus} GPU(s) detected -> {mode}")

    render_dir = out_dir / "render"
    render_dir.mkdir(parents=True, exist_ok=True)
    t_render = time.time()
    results = _render_jobs(jobs, facts_json, n_workers, render_dir)
    render_s = time.time() - t_render

    ok = sum(1 for r in results if r["returncode"] == 0)
    _log("ORCHESTRATOR-FAST DONE")
    _log(f"  clustering+fast-extraction = {extraction_s:.1f}s")
    _log(f"  render {len(jobs)} cards        = {render_s:.1f}s wall ({mode})")
    for r in sorted(results, key=lambda r: r["card_id"]):
        _log(f"    [{'ok  ' if r['returncode'] == 0 else 'FAIL'}] {r['tag']:12s} "
             f"template={r['template']:10s} gpu={r['gpu']} {r['dt']:.1f}s")
    _log(f"  shipped {ok} cards -> {render_dir}")
    _log(f"  total = {time.time() - t_all:.1f}s  ({ok}/{len(jobs)} cards ok)")
    if ok != len(jobs):
        raise SystemExit(1)
 

if __name__ == "__main__":
    main()
