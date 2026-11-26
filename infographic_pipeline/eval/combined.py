"""Combined evaluation suite — ONE command, both halves, one merged report.

  A) prompt -> infographic  (vendored eval_suite): LLM-judged deck eval always;
     bbox-based per-card eval attempted and SKIPPED gracefully if its deps
     (Gemini box-detection / tesseract) are unavailable.
  B) doc -> fact sheet      (vendored fact_eval): full 6-metric suite via eval_all
     (coverage, diversity, importance, faithfulness, coherence, redundancy). If no
     fact sheet exists (Path 2 / prompt-only), one is derived from the layout via
     an LLM call (derive_facts) first.

Neither suite's metric logic is modified; this only orchestrates their public
entry points and merges results.

  python -m infographic_pipeline.eval.combined \\
      --run-dir infographic_pipeline/runs/Set23 \\
      --source "clustering/examples_md/Set 23 Sales Professional Hilton General Docs" \\
      [--variant design|design_combined] [--set-name Set23]
      [--skip-image] [--skip-doc] [--image-model gpt-4.1] [--refresh]
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import traceback
from pathlib import Path

from . import derive_facts

EVAL_DIR = Path(__file__).resolve().parent
FACT_EVAL_DIR = EVAL_DIR                       # fact_eval package lives directly under here
EVAL_SUITE_DIR = EVAL_DIR / "eval_suite"


def _ensure_path(p: Path):
    sp = str(p)
    if sp not in sys.path:
        sys.path.insert(0, sp)
    # subprocesses launched by eval_all inherit PYTHONPATH so `-m fact_eval.*` resolves
    os.environ["PYTHONPATH"] = sp + os.pathsep + os.environ.get("PYTHONPATH", "")


# ── B) doc -> fact sheet (fact_eval full suite via eval_all, unchanged) ────────

def run_doc_to_fact(source: str, facts_json: Path, set_name: str, out_root: Path,
                    refresh: bool) -> dict:
    _ensure_path(FACT_EVAL_DIR)
    import fact_eval.eval_all as ea
    from fact_eval.config import load_config, make_client

    # Stage the source docs + facts into the tree eval_all expects, then point its
    # path constants there (rebinding config paths, not touching metric logic).
    ex, od = out_root / "_source" / set_name, out_root / "_facts" / set_name
    ex.mkdir(parents=True, exist_ok=True); od.mkdir(parents=True, exist_ok=True)
    src = Path(source)
    mds = [src] if src.is_file() else sorted(src.rglob("*.md"))
    if not mds:
        raise FileNotFoundError(f"no .md source under {source}")
    for m in mds:
        shutil.copy(m, ex / m.name)
    shutil.copy(facts_json, od / "none.json")

    ea.EXAMPLES = ex.parent
    ea.OURS_DIR = od.parent
    ea.EVAL_ROOT = out_root / "doc_to_fact"
    ea.TAX_SHARED = ea.EVAL_ROOT / "_taxonomies"
    ea.EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    client = make_client(cfg)
    sid = f"combined-eval-{set_name}"
    return ea.eval_instance(set_name, "ours", client, sid, refresh=refresh)


# ── A) prompt -> infographic (eval_suite; LLM always, bbox guarded) ────────────

def run_prompt_to_image(images_dir: Path, layout_json: Path, model: str,
                        workers: int) -> dict:
    _ensure_path(EVAL_SUITE_DIR)
    from card_deck_eval.loader import build_card_deck
    from card_deck_eval.suite import CardDeckEvalSuite
    from infographic_eval.llm_client import _ENDPOINT, load_api_key
    from openai import OpenAI

    deck = build_card_deck(str(images_dir), str(layout_json))
    client = OpenAI(base_url=_ENDPOINT, api_key="Bearer " + load_api_key())
    results = CardDeckEvalSuite(deck=deck, client=client, model=model,
                                card_workers=workers).run()          # LLM-judged (always)
    try:                                                             # bbox: skip if deps missing
        from card_deck_eval.bbox_eval import run_bbox_eval_suite
        results["bbox_eval"] = run_bbox_eval_suite(deck, False, workers)
    except Exception as e:
        results["bbox_eval"] = {"skipped": f"{type(e).__name__}: {str(e)[:200]}"}
        print(f"  [prompt->image] bbox eval skipped: {results['bbox_eval']['skipped']}")
    return results


def _layout_json(variant_dir: Path) -> Path:
    cands = sorted(variant_dir.glob("layout_design*.json"))
    if not cands:
        raise FileNotFoundError(f"no layout_design*.json in {variant_dir}")
    return cands[0]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--source", required=True, help="source doc file or folder (for doc->fact)")
    ap.add_argument("--variant", default="design", choices=["design", "design_combined"])
    ap.add_argument("--set-name", default=None)
    ap.add_argument("--image-model", default="gpt-4.1")
    ap.add_argument("--card-workers", type=int, default=4)
    ap.add_argument("--skip-image", action="store_true")
    ap.add_argument("--skip-doc", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args(argv)

    run_dir = args.run_dir.resolve()
    set_name = args.set_name or run_dir.name
    variant_dir = run_dir / args.variant
    out = run_dir / "eval"; out.mkdir(parents=True, exist_ok=True)
    combined = {"set": set_name, "run_dir": str(run_dir), "variant": args.variant}

    facts_json = derive_facts.ensure_fact_sheet(run_dir, variant_dir, set_name)
    combined["facts_json"] = str(facts_json)

    if not args.skip_doc:
        try:
            combined["doc_to_fact"] = run_doc_to_fact(
                args.source, facts_json, set_name, out, args.refresh)
        except Exception as e:
            combined["doc_to_fact"] = {"error": f"{type(e).__name__}: {e}"}
            traceback.print_exc()

    if not args.skip_image:
        try:
            combined["prompt_to_image"] = run_prompt_to_image(
                variant_dir, _layout_json(variant_dir), args.image_model, args.card_workers)
        except Exception as e:
            combined["prompt_to_image"] = {"error": f"{type(e).__name__}: {e}"}
            traceback.print_exc()

    (out / "combined_eval.json").write_text(json.dumps(combined, indent=2, default=str))
    print(f"\n[combined-eval] {set_name}: doc->fact "
          f"{'ok' if 'doc_to_fact' in combined and 'error' not in combined['doc_to_fact'] else 'FAILED/skipped'}, "
          f"prompt->image "
          f"{'ok' if 'prompt_to_image' in combined and 'error' not in combined['prompt_to_image'] else 'FAILED/skipped'}"
          f" -> {out}/combined_eval.json")


if __name__ == "__main__":
    main()
