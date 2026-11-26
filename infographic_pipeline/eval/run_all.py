"""Combined no-GT evaluation suite — one command, all results.

Runs the clustering internal-metrics eval and the extraction intrinsic eval over a
pipeline run directory (produced by run_pipeline: <run>/cluster and <run>/facts),
prints a single report, and writes eval_results.json. Deliberately excludes any
jury-GT comparison so it works on brand-new documents with no ground truth.

  python -m infographic_pipeline.eval.run_all --run-dir path/to/run
  # or point at the sub-dirs directly:
  python -m infographic_pipeline.eval.run_all --cluster-dir <d>/cluster --facts-dir <d>/facts
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import clustering_eval, extraction_eval


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", type=Path, default=None,
                    help="pipeline run dir containing cluster/ and facts/")
    ap.add_argument("--cluster-dir", type=Path, default=None)
    ap.add_argument("--facts-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None, help="eval_results.json path")
    args = ap.parse_args(argv)

    cluster_dir = args.cluster_dir or (args.run_dir / "cluster" if args.run_dir else None)
    facts_dir = args.facts_dir or (args.run_dir / "facts" if args.run_dir else None)

    results, lines = {}, []
    if cluster_dir and Path(cluster_dir).exists():
        results["clustering"] = clustering_eval.evaluate(cluster_dir)
        lines += clustering_eval.to_lines(results["clustering"]) + [""]
    if facts_dir and Path(facts_dir).exists():
        results["extraction"] = extraction_eval.evaluate(facts_dir)
        lines += extraction_eval.to_lines(results["extraction"]) + [""]

    report = "\n".join(lines) if lines else "(nothing to evaluate — no cluster/ or facts/ found)"
    print(report)

    out = args.out or (args.run_dir / "eval_results.json" if args.run_dir else Path("eval_results.json"))
    Path(out).write_text(json.dumps(results, indent=2))
    print(f"\n-> {out}")


if __name__ == "__main__":
    main()
