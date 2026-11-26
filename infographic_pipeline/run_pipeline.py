"""End-to-end pipeline: raw document(s) -> clustering -> infographic fact sheet.

Stage 1 (clustering): VLM -> chunk -> embed -> reduce -> distance -> cluster
  (the clustering_stage package; artifacts written under <output>/cluster/).
Stage 2 (extraction): tuned V5 fact pipeline over the chosen clustering run
  (design cards -> gate clusters -> quality-filter chunks -> extract grounded
  facts), writing the fact sheet + retrieval snapshot under <output>/facts/.

  python -m infographic_pipeline.run_pipeline \\
      --input path/to/docs_or_file --output-dir path/to/run \\
      [--run-rel clustering/hdbscan/mcs5_ms3.json] [--skip-vlm] [--refine]
      [--card-specific] [--skip-clustering]

Defaults are taken from clustering_stage/hyperparams.json and planner.V5_DEFAULT.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from .config import settings
from .extraction import planner as P
from .extraction.run import extract_one, _write


def run_clustering(input_path: Path, cluster_dir: Path, skip_vlm: bool,
                   refine: bool, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", "infographic_pipeline.clustering_stage.run",
           "--input", str(input_path), "--output-dir", str(cluster_dir),
           "--hyperparams", str(settings.HYPERPARAMS_PATH)]
    if skip_vlm:
        cmd.append("--skip-vlm")
    if refine:
        cmd.append("--refine")
    cmd += extra
    print("[pipeline] clustering:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="End-to-end infographic pipeline.")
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
        print(f"[pipeline] reusing clustering output at {cluster_dir}")

    settings.apply_to_planner(P)
    client = settings.build_client()
    cfg = {**P.V5_DEFAULT, "card_specific": args.card_specific}
    print("[pipeline] extraction (V5) over", cluster_dir, flush=True)
    payload = extract_one(cluster_dir, client, cfg, args.run_rel, name=out.name)
    _write(payload, facts_dir, out.name)
    print(f"[pipeline] done: {payload['num_infographics']} cards, "
          f"{payload['n_facts_total']} facts -> {facts_dir}/{out.name}_facts.json")


if __name__ == "__main__":
    main()
