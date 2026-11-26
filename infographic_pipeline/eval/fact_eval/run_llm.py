"""fact_eval stage-1 driver — LLM-extracted-fact units variant.

Same as run.py but the units we score the reference infographic-facts against are
NOT raw sentences: they are facts the LLM (gpt-4.1-nano) extracts from the corpus
(see corpus_facts.py). Everything downstream is identical, so the artifacts it
writes (sim_matrix.npz, facts.json, fact_grounding_summary.json, plots/) are the
same shape run.py writes — signals.py and ablation.py run on them unchanged.

Outputs go to a SEPARATE root (fact_eval/llm/) so the sentence-based results are
untouched.

  python -m fact_eval.run_llm \
     --doc  "clustering/cluster-collection-512/Set 28 ADBE 10Q and 10K/vlm" \
     --facts "clustering/infographic/out_512/Set 28 ADBE 10Q and 10K/none.json" \
     --name Set28_ADBE_none
"""

from __future__ import annotations

import argparse
import json
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np

from . import embed, plots, similarity
from .config import load_config, make_client
from .corpus_facts import extract_corpus_facts
from .run import DEFAULT_WINDOWS, _save_csv
from .sentencize import load_facts

PKG_ROOT = Path(__file__).resolve().parent
LLM_ROOT = PKG_ROOT / "llm"
DEFAULT_EXTRACT_MODEL = "gpt-4.1-nano"


def main() -> None:
    ap = argparse.ArgumentParser(description="fact_eval stage 1 over LLM-extracted fact units")
    ap.add_argument("--doc", required=True)
    ap.add_argument("--facts", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out-root", default=str(LLM_ROOT / "runs"))
    ap.add_argument("--cache-dir", default=str(LLM_ROOT / "cache"))
    ap.add_argument("--extract-model", default=DEFAULT_EXTRACT_MODEL)
    ap.add_argument("--embed-model", default=None, help="default text-embedding-3-small")
    ap.add_argument("--env-file", default=str(PKG_ROOT / ".env"))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--windows", default=",".join(map(str, DEFAULT_WINDOWS)))
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    doc_path = Path(args.doc)
    facts_path = Path(args.facts)
    window_sizes = [int(w) for w in args.windows.split(",") if w.strip()]

    cfg = load_config(Path(args.env_file) if args.env_file else None, args.embed_model)
    client = make_client(cfg)
    session_id = f"facteval-llm-{uuid.uuid4().hex[:12]}"
    print(f"[init] endpoint={cfg.endpoint}  extract={args.extract_model}  embed={cfg.embedding_model}")

    name = args.name or f"{doc_path.stem}__{facts_path.stem}"
    run_dir = Path(args.out_root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    print(f"[init] run dir → {run_dir}")

    # 1) LLM-extracted fact units (cached, reusable across reference-fact JSONs)
    units, chunks = extract_corpus_facts(
        client, doc_path, args.extract_model, session_id, cache_dir,
        max_workers=args.workers,
    )
    unit_texts = [u.fact for u in units]
    with (run_dir / "units.jsonl").open("w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(asdict(u), ensure_ascii=False) + "\n")
    print(f"[units] {len(unit_texts)} extracted-fact units from {len(chunks)} chunks")

    # 2) reference facts (the infographic facts we're evaluating)
    facts = load_facts(facts_path)
    fact_texts = [f["fact"] for f in facts]
    (run_dir / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False))
    print(f"[facts] {len(fact_texts)} reference facts")

    # 3) embed (units cached & reusable; reference facts cached)
    unit_emb = embed.embed_cached(client, unit_texts, cfg.embedding_model,
                                  session_id, cache_dir, tag="unit")
    fact_emb = embed.embed_cached(client, fact_texts, cfg.embedding_model,
                                  session_id, cache_dir, tag="fact")

    # 4) similarity (units take the place of sentences)
    raw = similarity.raw_similarity(unit_emb, fact_emb)
    best, coverage = similarity.best_span_per_fact(unit_emb, fact_emb, window_sizes)

    np.savez_compressed(run_dir / "sim_matrix.npz",
                        raw=raw, coverage=coverage,
                        sentences=np.array(unit_texts, dtype=object),
                        facts=np.array(fact_texts, dtype=object),
                        unit_emb=unit_emb)   # for embedding-cosine LexRank
    _save_csv(run_dir / "sim_matrix.csv", raw)

    summary = []
    for j, fct in enumerate(facts):
        bi = int(raw[:, j].argmax())
        summary.append({
            "fact_index": j, "fact": fct["fact"],
            "infographic_index": fct.get("infographic_index"),
            "raw_best_unit_idx": bi, "raw_best_sim": float(raw[bi, j]),
            "raw_best_unit": unit_texts[bi], "raw_mean_sim": float(raw[:, j].mean()),
            "span_best_sim": best[j]["best_sim"], "span_window_size": best[j]["window_size"],
            "span_start": best[j]["start"], "span_end": best[j]["end"],
            "span_units": unit_texts[best[j]["start"]: best[j]["end"] + 1],
        })
    (run_dir / "fact_grounding_summary.json").write_text(json.dumps({
        "doc": str(doc_path), "facts_json": str(facts_path),
        "mode": "llm_extracted_units", "extract_model": args.extract_model,
        "embedding_model": cfg.embedding_model,
        "n_units": len(unit_texts), "n_facts": len(fact_texts),
        "n_chunks": len(chunks), "window_sizes": window_sizes,
        "facts": summary,
    }, indent=2, ensure_ascii=False))

    if not args.no_plots:
        pdir = run_dir / "plots"; pdir.mkdir(exist_ok=True)
        plots.plot_heatmap(raw, pdir / "_heatmap.png")
        for j, fct in enumerate(facts):
            plots.plot_fact(j, fct["fact"], raw[:, j], coverage[:, j], best[j],
                            pdir / f"fact_{j:03d}.png")
        print(f"[plot] {len(facts)} per-fact plots + heatmap → {pdir}")

    print("\n[report] fact grounding vs LLM-extracted units (raw | best-span):")
    for s in summary:
        print(f"  fact {s['fact_index']:>2}: raw={s['raw_best_sim']:.3f} "
              f"span={s['span_best_sim']:.3f}(w{s['span_window_size']}) | {s['fact'][:66]}")
    print(f"\n[done] → {run_dir}")


if __name__ == "__main__":
    main()
