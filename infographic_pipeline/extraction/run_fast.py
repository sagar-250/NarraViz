"""Fast extraction stage: skip the fact-generation LLM call entirely.

Card design (topic/query/sub_queries) AND that card's template choice come from
ONE LLM call (`planner_fast.design_cards_with_template`). RAG cluster-first
retrieval (`planner.retrieve`, unchanged) then assigns chunks to each card, and
those retrieved chunks become the card's facts VERBATIM -- there is no second
"extract atomic facts" LLM call, no grounding filter (every id is already one
the card retrieved itself, so nothing to drop), and no cross-card dedup pass.

  python -m infographic_pipeline.extraction.run_fast \\
      --clustered-dir path/to/clustering_output --out path/to/facts_out \\
      [--run-rel clustering/hdbscan/mcs5_ms3.json] [--card-specific]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from ..config import settings
from . import loader, planner as P
from .planner_fast import design_cards_with_template
from .run import _write


def _log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def extract_one_fast(out_dir: Path, client, cfg, run_rel: str, name: str | None = None) -> dict:
    """Fast V-direct pipeline over one clustered doc dir. Returns the fact-sheet
    payload (same schema as extraction.run.extract_one, so the template stage's
    card_facts.load_card_from_facts_json needs no changes); also stashes a
    retrieval snapshot under ._retrieval."""
    t0 = time.time()
    doc = loader.load_doc(out_dir, run_rel=run_rel, name=name)
    t1 = time.time()
    texts = loader.load_chunk_texts(out_dir)
    t2 = time.time()
    _log(f"[extract-fast] load_doc={t1 - t0:.1f}s load_chunk_texts={t2 - t1:.1f}s")
    sid = f"extract-fast-{doc.name}"

    cards = design_cards_with_template(doc, texts, client, sid)
    t3 = time.time()
    _log(f"[extract-fast] design_cards_with_template={t3 - t2:.1f}s "
         f"({len(cards)} cards)")
    P.retrieve(cards, doc, client, "cluster_first", cfg=cfg, texts=texts)
    t4 = time.time()
    _log(f"[extract-fast] retrieve={t4 - t3:.1f}s")

    # snapshot + direct fact-list construction: a card's retrieved chunks ARE its
    # facts, verbatim, one fact per chunk, source_chunk_ids = [that chunk's id].
    id2cl = {m: c for c in doc.cluster_order for m in doc.clusters[c]}
    snap_cards, doc_clusters, infographics = [], set(), []
    total = 0
    for c in cards:
        rids = c["retrieved_chunk_ids"]
        cls = sorted({str(id2cl.get(m)) for m in rids if id2cl.get(m) is not None})
        doc_clusters.update(cls)
        snap_cards.append({
            "card_id": c["card_id"], "topic": c.get("topic", ""),
            "query": c.get("query", ""), "sub_queries": c.get("sub_queries", []),
            "n_chunks": len(rids), "cluster_ids": cls,
            "retrieved_chunks": [{"id": m, "cluster_id": str(id2cl.get(m)),
                                  "text": texts.get(m, {}).get("text", "")} for m in rids]})
        facts = [{"fact": texts.get(m, {}).get("text", ""), "source_chunk_ids": [m]}
                 for m in rids]
        total += len(facts)
        infographics.append({
            "index": c["card_id"] + 1, "theme": c.get("topic", ""),
            "summary": c.get("summary", ""), "query": c.get("query", ""),
            "sub_queries": c.get("sub_queries", []), "key_stat": c.get("summary", ""),
            "template": c.get("template", "hub"),
            "design": c.get("bg_design", "studio_gradient"),
            "color": c.get("bg_color", "navy"),
            "n_facts": len(facts), "facts": facts})

    payload = {
        "set": doc.name, "variant": "fast_direct_chunks_no_fact_gen",
        "card_specific": bool(cfg.get("card_specific")),
        "run_rel": run_rel, "embedding_model": P.EMBED_MODEL,
        "planner_model": P.CHAT_MODEL, "extractor_model": None,
        "num_infographics": len(cards), "n_facts_total": total,
        "infographics": infographics}
    payload["_retrieval"] = {"set": doc.name, "run_rel": run_rel,
                             "doc_cluster_ids": sorted(doc_clusters), "cards": snap_cards}
    t5 = time.time()
    _log(f"[extract-fast] fact_assembly={t5 - t4:.1f}s")
    _log(f"[extract-fast] total={t5 - t0:.1f}s "
         f"(load_doc={t1 - t0:.1f}s load_chunk_texts={t2 - t1:.1f}s "
         f"design_cards={t3 - t2:.1f}s retrieve={t4 - t3:.1f}s fact_assembly={t5 - t4:.1f}s)")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clustered-dir", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=Path("facts_out"))
    ap.add_argument("--run-rel", default=settings.DEFAULT_RUN_REL)
    ap.add_argument("--card-specific", action="store_true")
    ap.add_argument("--stem", default=None, help="output filename stem (default: dir name)")
    args = ap.parse_args(argv)

    settings.apply_to_planner(P)
    client = settings.build_client()
    cfg = {**P.V5_DEFAULT, "card_specific": args.card_specific}
    payload = extract_one_fast(args.clustered_dir, client, cfg, args.run_rel)
    stem = args.stem or Path(args.clustered_dir).name
    _write(payload, args.out, stem)
    print(f"{stem}: {payload['num_infographics']} cards, {payload['n_facts_total']} facts "
          f"(direct chunks, no fact-gen LLM call) -> {args.out}/{stem}_facts.json")


if __name__ == "__main__":
    main()
