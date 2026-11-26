"""Fast end-to-end pipeline: raw document(s) -> clustering -> infographic fact
sheet, with the fact-extraction LLM call removed.

Stage 1 (clustering): unchanged -- same clustering_stage package as run_pipeline.py.
Stage 2 (fast extraction): ONE LLM call designs each card AND picks its template
  (extraction.planner_fast.design_cards_with_template); RAG cluster-first
  retrieval (extraction.planner.retrieve, unchanged) then assigns chunks to
  cards, and those retrieved chunks become the card's facts directly -- no
  second "extract atomic facts" LLM call. See extraction/run_fast.py.

  python -m infographic_pipeline.run_pipeline_fast \\
      --input path/to/docs_or_file --output-dir path/to/run \\
      [--run-rel clustering/hdbscan/mcs5_ms3.json] [--skip-vlm] [--refine]
      [--card-specific] [--skip-clustering]

Defaults are taken from clustering_stage/hyperparams.json and planner.V5_DEFAULT.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from .config import settings
from .extraction import planner as P
from .extraction.run import _write
from .extraction.run_fast import extract_one_fast
from .run_pipeline import run_clustering


def main(argv=None):
    ap = argparse.ArgumentParser(description="Fast end-to-end infographic pipeline "
                                              "(no fact-generation LLM call).")
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--run-rel", default=settings.DEFAULT_RUN_REL,
                    help="clustering variant that feeds extraction")
    ap.add_argument("--skip-vlm", action="store_true")
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--card-specific", action="store_true")
    ap.add_argument("--skip-clustering", action="store_true",
                    help="reuse an existing clustering output under <output>/cluster/")
    args, extra = ap.parse_known_args(argv)

    out = args.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    cluster_dir = out / "cluster"
    facts_dir = out / "facts"

    if not args.skip_clustering:
        run_clustering(args.input, cluster_dir, args.skip_vlm, args.refine, extra)
    else:
        print(f"[pipeline-fast] reusing clustering output at {cluster_dir}")

    settings.apply_to_planner(P)
    client = settings.build_client()
    cfg = {**P.V5_DEFAULT, "card_specific": args.card_specific}
    print("[pipeline-fast] extraction (direct-chunk, no fact-gen LLM call) over",
          cluster_dir, flush=True)
    payload = extract_one_fast(cluster_dir, client, cfg, args.run_rel, name=out.name)
    _write(payload, facts_dir, out.name)
    print(f"[pipeline-fast] done: {payload['num_infographics']} cards, "
          f"{payload['n_facts_total']} facts -> {facts_dir}/{out.name}_facts.json")


if __name__ == "__main__":
    main()
