"""End-to-end: clustering + extraction -> render the WHOLE deck (the hero
COVER plus every content card extraction produced) with the lightweight
per-template pipeline.

Template selection: extraction assigns each content card one of hub/comparison/
timeline/dashboard (its CARD_TEMPLATES vocabulary). The `hero` template is the
deck COVER -- it overlaps hub and isn't a content-cluster shape, so extraction
never picks it; instead this orchestrator ALWAYS renders one hero cover as the
first render job, sourcing the headline card's facts (--hero-index, default the
lowest index). Hero generation is folded into the single render step below, not
a separate stage.

Rendering is one SUBPROCESS PER CARD (a call to that template's
generate_card_full.py). Separate processes are required for two
reasons: every template ships a module literally named
`generate_card_full`, so importing several in one process would collide
in sys.modules; and a separate process is what lets each card pin its own CUDA
device. When more than one GPU is visible the cards render CONCURRENTLY, one per
GPU (round-robin when there are more cards than GPUs, via CUDA_VISIBLE_DEVICES);
with a single GPU they render sequentially. `--gpus` overrides the auto-detected
count.

Each template's generate_card_full.py defaults to --bg blank: the card
is composed on a plain WHITE canvas with schnell-generated icons/decor -- no
FLUX.2-klein background diffusion -- so the only GPU model any card loads is
FLUX.1-schnell (each subprocess loads its own onto its pinned GPU).

  # render the full deck (hero cover + every content card):
  python run_lightweight_pipeline.py \\
      --input data/markdown --output-dir infographic_pipeline/runs/Set23_hdbscan_mcs5_ms3 \\
      --run-rel clustering/hdbscan/mcs5_ms3.json --skip-clustering

  # same, but force a global color and cap parallelism at 2 GPUs:
  python run_lightweight_pipeline.py ... --color navy --gpus 2
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

REPO_ROOT = Path(__file__).parent
TEMPLATE_DIR = REPO_ROOT / "template"


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def _gpu_count() -> int:
    """Number of visible GPUs. Uses `nvidia-smi -L` (doesn't initialize a CUDA
    context in this parent process, which would then be inherited oddly by the
    render subprocesses); falls back to torch, then to 1."""
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=10)
        n = len([ln for ln in out.stdout.splitlines() if ln.strip().startswith("GPU ")])
        if n > 0:
            return n
    except Exception:
        pass
    try:
        import torch
        return max(1, torch.cuda.device_count())
    except Exception:
        return 1


def _render_jobs(jobs: list[dict], facts_json: Path, n_workers: int,
                 render_dir: Path) -> list[dict]:
    """Run each card's generate_card_full.py as its own subprocess,
    n_workers at a time, each pinned to a distinct GPU pulled from a pool (so a
    worker holds one GPU for the life of its card, then returns it). n_workers=1
    is the sequential case. Returns per-job results (returncode + wall time)."""
    gpu_pool: "Queue[int]" = Queue()
    for g in range(n_workers):
        gpu_pool.put(g)
    results: list[dict] = []
    lock = threading.Lock()

    def run(job: dict) -> None:
        gpu = gpu_pool.get()
        t0 = time.time()
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        script = TEMPLATE_DIR / job["template"] / "generate_card_full.py"
        cmd = [sys.executable, str(script),
               "--card-id", str(job["card_id"]),
               "--design", str(job["design"]),
               "--color", str(job["color"]),
               "--facts-json", str(facts_json),
               "--facts-index", str(job["facts_index"])]
        _log(f"[render] start {job['tag']} (template={job['template']}) on GPU {gpu}")
        try:
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
            rc = proc.returncode
            if rc != 0:
                _log(f"[render] FAIL {job['tag']} (GPU {gpu}) rc={rc}\n"
                     f"--- stdout tail ---\n{proc.stdout[-1500:]}\n"
                     f"--- stderr tail ---\n{proc.stderr[-1500:]}")
        finally:
            gpu_pool.put(gpu)
        shipped = None
        if rc == 0:
            # drivers write the card to the repo root as
            # card_<NN>_<template>_final_full_*.png -- copy it into the run's
            # render dir under a clean name.
            matches = sorted(REPO_ROOT.glob(
                f"card_{job['card_id']:02d}_{job['template']}_final_full_*.png"),
                key=lambda p: p.stat().st_mtime)
            if matches:
                shipped = render_dir / f"card_{job['card_id']:02d}_{job['template']}.png"
                shutil.copy2(matches[-1], shipped)
        dt = time.time() - t0
        with lock:
            results.append({**job, "gpu": gpu, "returncode": rc, "dt": dt})
        _log(f"[render] done  {job['tag']} (GPU {gpu}) in {dt:.1f}s rc={rc}"
             + (f" -> {shipped.name}" if shipped else ""))

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        list(ex.map(run, jobs))
    return results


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
                          "cover (default: the lowest index). Every content card is "
                          "rendered regardless of this.")
    ap.add_argument("--design", default=None,
                     help="overrides the LLM-picked bg_design from facts.json (applied to "
                          "every card) if given")
    ap.add_argument("--color", default=None,
                     help="overrides the LLM-picked bg_color from facts.json (applied to "
                          "every card) if given")
    ap.add_argument("--template", default=None,
                     choices=["hero", "timeline", "comparison", "hub", "dashboard", "seq", "tree"],
                     help="force this template for every CONTENT card instead of the one "
                          "extraction assigned (the hero cover is always the hero "
                          "template). Rarely needed.")
    ap.add_argument("--gpus", type=int, default=None,
                     help="override the auto-detected visible-GPU count. Cards render "
                          "min(gpus, n_cards) at a time, one per GPU; 1 = fully sequential.")
    args = ap.parse_args(argv)

    _load_dotenv_into_environ()
    sys.path.insert(0, str(REPO_ROOT))

    t_all = time.time()

    # ---- clustering + extraction (in-process, once) -> facts.json ----
    from infographic_pipeline import run_pipeline as RP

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
    _log(f"[orchestrator] clustering+extraction done in {extraction_s:.1f}s")

    out_dir = args.output_dir.resolve()
    facts_json = out_dir / "facts" / f"{out_dir.name}_facts.json"
    data = json.loads(facts_json.read_text())
    entries = sorted(data["infographics"], key=lambda e: e["index"])

    # ---- build the render job list: the HERO cover + every content card.
    # Hero is folded into this same render step (not a separate stage): it is
    # just the first job, forced onto the hero template, sourcing the headline
    # card's facts. Each content card keeps the template extraction assigned it
    # (unless --template forces one). --design/--color override per card. ----
    hero_index = args.hero_index if args.hero_index is not None else entries[0]["index"]
    hero_entry = next(e for e in entries if e["index"] == hero_index)

    def _job(tag, template, card_id, entry, facts_index):
        return {
            "tag": tag,
            "template": template,
            "card_id": card_id,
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

    # ---- dispatch: one subprocess per card, min(gpus, n_cards) at a time,
    # each pinned to its own GPU. >1 GPU -> concurrent; 1 GPU -> sequential. ----
    n_gpus = args.gpus if args.gpus is not None else _gpu_count()
    n_workers = max(1, min(n_gpus, len(jobs)))
    mode = f"{n_workers} in parallel (one per GPU)" if n_workers > 1 else "sequential (single GPU)"
    _log(f"[orchestrator] rendering {len(jobs)} cards (hero + {len(entries)} content), "
         f"{n_gpus} GPU(s) detected -> {mode}")

    render_dir = out_dir / "render"
    render_dir.mkdir(parents=True, exist_ok=True)
    t_render = time.time()
    results = _render_jobs(jobs, facts_json, n_workers, render_dir)
    render_s = time.time() - t_render

    ok = sum(1 for r in results if r["returncode"] == 0)
    _log("ORCHESTRATOR DONE")
    _log(f"  clustering+extraction = {extraction_s:.1f}s")
    _log(f"  render {len(jobs)} cards    = {render_s:.1f}s wall ({mode})")
    for r in sorted(results, key=lambda r: r["card_id"]):
        _log(f"    [{'ok  ' if r['returncode'] == 0 else 'FAIL'}] {r['tag']:12s} "
             f"template={r['template']:10s} gpu={r['gpu']} {r['dt']:.1f}s")
    _log(f"  total                 = {time.time() - t_all:.1f}s  ({ok}/{len(jobs)} cards ok)")
    _log(f"  shipped {ok} cards -> {render_dir}")

    if ok != len(jobs):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
