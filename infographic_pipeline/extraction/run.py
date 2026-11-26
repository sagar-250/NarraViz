"""Extraction stage: run the tuned V5 fact pipeline over ONE clustering output
directory and write the fact sheet + the pre-extraction retrieval snapshot.

  python -m infographic_pipeline.extraction.run \\
      --clustered-dir path/to/clustering_output \\
      --out path/to/facts_out [--run-rel clustering/hdbscan/mcs5_ms3.json]
      [--card-specific]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import settings
from . import loader, planner as P


def extract_one(out_dir: Path, client, cfg, run_rel: str, name: str | None = None) -> dict:
    """Full V5 pipeline over one clustered doc dir. Returns the fact-sheet payload;
    also stashes a retrieval snapshot under ._retrieval."""
    doc = loader.load_doc(out_dir, run_rel=run_rel, name=name)
    texts = loader.load_chunk_texts(out_dir)
    sid = f"extract-{doc.name}"

    cards = P.design_cards(doc, texts, client, sid)
    P.retrieve(cards, doc, client, "cluster_first", cfg=cfg, texts=texts)

    # pre-extraction snapshot: chunks + clusters assigned to each prompt
    id2cl = {m: c for c in doc.cluster_order for m in doc.clusters[c]}
    snap_cards, doc_clusters = [], set()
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

    P.generate_facts(cards, texts, client, sid)
    P.apply_grounding(cards)
    P.dedup_facts(cards, client)

    total = sum(len(c.get("facts", [])) for c in cards)
    infographics = []
    for c in cards:
        facts = [{"fact": f, "source_chunk_ids": s}
                 for f, s in zip(c.get("facts", []), c.get("fact_sources", []))]
        infographics.append({
            "index": c["card_id"] + 1, "theme": c.get("topic", ""),
            "summary": c.get("summary", ""), "query": c.get("query", ""),
            "sub_queries": c.get("sub_queries", []), "key_stat": c.get("key_stat", ""),
            "template": c.get("template", "hub"),
            "design": c.get("bg_design", "studio_gradient"),
            "color": c.get("bg_color", "navy"),
            "n_facts": len(facts), "facts": facts})
    payload = {
        "set": doc.name, "variant": "v5_cluster_first_quality",
        "card_specific": bool(cfg.get("card_specific")),
        "run_rel": run_rel, "embedding_model": P.EMBED_MODEL,
        "planner_model": P.CHAT_MODEL, "extractor_model": P.CHAT_MODEL,
        "num_infographics": len(cards), "n_facts_total": total,
        "infographics": infographics}
    payload["_retrieval"] = {"set": doc.name, "run_rel": run_rel,
                             "doc_cluster_ids": sorted(doc_clusters), "cards": snap_cards}
    return payload


def _write(payload: dict, out: Path, stem: str) -> None:
    out.mkdir(parents=True, exist_ok=True)
    retr = payload.pop("_retrieval")
    (out / f"{stem}_facts.json").write_text(json.dumps(payload, indent=2))
    (out / f"{stem}_retrieval.json").write_text(json.dumps(retr, indent=2))
    md = [f"# {payload['set']} — fact sheet ({payload['n_facts_total']} facts, "
          f"{payload['num_infographics']} cards)\n"]
    for g in payload["infographics"]:
        md.append(f"\n## {g['index']}. {g['theme']}  ({g['n_facts']} facts)")
        if g["summary"]:
            md.append(f"_{g['summary']}_")
        if g["key_stat"]:
            md.append(f"**Key stat:** {g['key_stat']}")
        for fo in g["facts"]:
            md.append(f"- {fo['fact']}  `[chunks {fo['source_chunk_ids']}]`")
    (out / f"{stem}_facts.md").write_text("\n".join(md) + "\n")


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
    payload = extract_one(args.clustered_dir, client, cfg, args.run_rel)
    stem = args.stem or Path(args.clustered_dir).name
    _write(payload, args.out, stem)
    print(f"{stem}: {payload['num_infographics']} cards, {payload['n_facts_total']} facts "
          f"-> {args.out}/{stem}_facts.json")


if __name__ == "__main__":
    main()
