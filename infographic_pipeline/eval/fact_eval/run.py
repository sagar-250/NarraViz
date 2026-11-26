"""fact_eval stage-1 driver.

Given one markdown doc (or a folder, concatenated) + a facts JSON:
  1. sentence-chunk + de-noise the doc
  2. embed sentences (cached, reused across different fact JSONs) + facts
     with text-embedding-3-small via the LLM proxy
  3. compute sentence x fact cosine — raw + multi-scale sliding window
  4. save matrices + per-fact plots into a fresh run folder

Example:
  python -m fact_eval.run \
      --doc  clustering/cluster-collection-512/Cropa/vlm_replaced.md \
      --facts clustering/infographic/out_512/Cropa/both.json \
      --name Cropa_both
"""

from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path

import numpy as np

from . import embed, plots, similarity
from .config import load_config, make_client
from .sentencize import (
    load_facts,
    read_and_concat,
    save_sentences_jsonl,
    sentences_from_markdown,
)

PKG_ROOT = Path(__file__).resolve().parent
DEFAULT_WINDOWS = [1, 2, 3, 4, 5]


def main() -> None:
    ap = argparse.ArgumentParser(description="fact_eval stage 1: sentence↔fact grounding similarity")
    ap.add_argument("--doc", required=True, help="markdown file OR folder of .md files")
    ap.add_argument("--facts", required=True, help="facts JSON (both.json-style or list)")
    ap.add_argument("--name", default=None, help="run folder name (default: auto)")
    ap.add_argument("--out-root", default=str(PKG_ROOT / "runs"))
    ap.add_argument("--cache-dir", default=str(PKG_ROOT / "cache"))
    ap.add_argument("--model", default=None, help="embedding model (default text-embedding-3-small)")
    ap.add_argument("--env-file", default=None)
    ap.add_argument("--min-words", type=int, default=5, help="min words for a prose sentence (numeric lines exempt)")
    ap.add_argument("--windows", default=",".join(map(str, DEFAULT_WINDOWS)),
                    help="comma-separated sliding-window sizes")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    doc_path = Path(args.doc)
    facts_path = Path(args.facts)
    window_sizes = [int(w) for w in args.windows.split(",") if w.strip()]

    cfg = load_config(Path(args.env_file) if args.env_file else None, args.model)
    client = make_client(cfg)
    session_id = f"facteval-{uuid.uuid4().hex[:12]}"
    print(f"[init] endpoint={cfg.endpoint}  model={cfg.embedding_model}  session={session_id}")

    # run folder
    name = args.name or f"{doc_path.stem}__{facts_path.stem}"
    run_dir = Path(args.out_root) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(args.cache_dir)
    print(f"[init] run dir → {run_dir}")

    # 1) sentences
    md, src_files = read_and_concat(doc_path)
    sents = sentences_from_markdown(md, min_words=args.min_words)
    save_sentences_jsonl(sents, run_dir / "sentences.jsonl")
    sent_texts = [s.text for s in sents]
    print(f"[chunk] {len(sent_texts)} clean sentences from {len(src_files)} file(s) "
          f"({sum(1 for s in sents if s.kind=='table')} table rows)")

    # 2) facts
    facts = load_facts(facts_path)
    fact_texts = [f["fact"] for f in facts]
    (run_dir / "facts.json").write_text(json.dumps(facts, indent=2, ensure_ascii=False))
    print(f"[facts] {len(fact_texts)} facts")

    # 3) embed (sentences cached & reusable across fact JSONs; facts cached too)
    sent_emb = embed.embed_cached(client, sent_texts, cfg.embedding_model,
                                  session_id, cache_dir, tag="sent")
    fact_emb = embed.embed_cached(client, fact_texts, cfg.embedding_model,
                                  session_id, cache_dir, tag="fact")

    # 4) similarity
    raw = similarity.raw_similarity(sent_emb, fact_emb)          # (n_sent, n_fact)
    best, coverage = similarity.best_span_per_fact(sent_emb, fact_emb, window_sizes)

    np.savez_compressed(run_dir / "sim_matrix.npz",
                        raw=raw, coverage=coverage,
                        sentences=np.array(sent_texts, dtype=object),
                        facts=np.array(fact_texts, dtype=object))
    # human-readable CSV of the raw matrix (rows=sentences, cols=facts)
    _save_csv(run_dir / "sim_matrix.csv", raw)

    # per-fact summary
    summary = []
    for j, f in enumerate(facts):
        bi = int(raw[:, j].argmax())
        summary.append({
            "fact_index": j,
            "fact": f["fact"],
            "infographic_index": f.get("infographic_index"),
            "raw_best_sentence_idx": bi,
            "raw_best_sim": float(raw[bi, j]),
            "raw_best_sentence": sent_texts[bi],
            "raw_mean_sim": float(raw[:, j].mean()),
            "span_best_sim": best[j]["best_sim"],
            "span_window_size": best[j]["window_size"],
            "span_start": best[j]["start"],
            "span_end": best[j]["end"],
            "span_sentences": sent_texts[best[j]["start"]: best[j]["end"] + 1],
        })
    (run_dir / "fact_grounding_summary.json").write_text(
        json.dumps({
            "doc": str(doc_path), "source_files": src_files,
            "facts_json": str(facts_path),
            "embedding_model": cfg.embedding_model,
            "n_sentences": len(sent_texts), "n_facts": len(fact_texts),
            "window_sizes": window_sizes,
            "facts": summary,
        }, indent=2, ensure_ascii=False)
    )

    # 5) plots
    if not args.no_plots:
        pdir = run_dir / "plots"
        pdir.mkdir(exist_ok=True)
        plots.plot_heatmap(raw, pdir / "_heatmap.png")
        for j, f in enumerate(facts):
            plots.plot_fact(j, f["fact"], raw[:, j], coverage[:, j], best[j],
                            pdir / f"fact_{j:03d}.png")
        print(f"[plot] {len(facts)} per-fact plots + heatmap → {pdir}")

    # concise console report
    print("\n[report] fact grounding (raw best sentence sim | best-span sim):")
    for s in summary:
        print(f"  fact {s['fact_index']:>2}: raw={s['raw_best_sim']:.3f}  "
              f"span={s['span_best_sim']:.3f} (w{s['span_window_size']}) "
              f"| {s['fact'][:70]}")
    print(f"\n[done] → {run_dir}")


def _save_csv(path: Path, mat: np.ndarray) -> None:
    header = "sentence_idx," + ",".join(f"fact_{j}" for j in range(mat.shape[1]))
    lines = [header]
    for i in range(mat.shape[0]):
        lines.append(str(i) + "," + ",".join(f"{v:.4f}" for v in mat[i]))
    path.write_text("\n".join(lines))


if __name__ == "__main__":
    main()
