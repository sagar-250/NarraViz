"""Path 2 (MERGED extraction + design): one call per card straight from that card's
retrieved chunks to a populated layout section — no separate fact sheet.

Shares the pipeline with Path 1 up to and INCLUDING chunk assignment (design_cards +
retrieve), then diverges: instead of generate_facts -> fact sheet -> design, it feeds
each card's raw retrieved chunks to design_layout_combined. Because there is no cross-
card fact step here, per-card chunk DIFFERENTIATION is forced on (card_specific=True)
so cards don't all extract from an identical shared pool.

Path 1 (extraction.run + design.run) remains the default; this is the opt-in merged
variant. Output: layout_design_combined.json + image_prompts + optional gpt-image-2 PNGs.

  python -m infographic_pipeline.design.run_combined \\
      --clustered-dir runs/mydoc/cluster --out-dir runs/mydoc/design_combined
      [--run-rel ...] [--aspect-ratio 16:9] [--no-hero] [--skip-render]
      [--image-model gpt-image-2] [--shared-pool]   # --shared-pool = disable differentiation
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import settings
from ..extraction import loader, planner as P
from . import layout_designer as LD
from . import layout_designer_combined as LDC
from .client import ChatJSONClient


def build_cards_with_chunks(doc, texts, client, cfg, sid):
    """Path-1-identical up to chunk assignment, then package raw chunk text per card."""
    cards = P.design_cards(doc, texts, client, sid)
    P.retrieve(cards, doc, client, "cluster_first", cfg=cfg, texts=texts)
    combined = []
    for c in cards:
        combined.append({
            "topic": c.get("topic", ""), "query": c.get("query", ""),
            "sub_queries": c.get("sub_queries", []),
            "retrieved_chunk_ids": c["retrieved_chunk_ids"],
            "_retrieved_chunks": [{"id": cid, "text": texts.get(cid, {}).get("text", "")}
                                  for cid in c["retrieved_chunk_ids"]],
        })
    return combined


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--clustered-dir", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--run-rel", default=settings.DEFAULT_RUN_REL)
    ap.add_argument("--aspect-ratio", default="16:9")
    ap.add_argument("--content-type", default=None)
    ap.add_argument("--style-ref", default=None)
    ap.add_argument("--no-hero", action="store_true")
    ap.add_argument("--skip-render", action="store_true")
    ap.add_argument("--image-model", default=LD.IMAGE_MODEL)
    ap.add_argument("--shared-pool", action="store_true",
                    help="disable per-card differentiation (default: card_specific ON)")
    args = ap.parse_args(argv)

    settings.apply_to_planner(P)
    client = settings.build_client()
    doc = loader.load_doc(args.clustered_dir, run_rel=args.run_rel)
    texts = loader.load_chunk_texts(args.clustered_dir)
    out_dir = args.out_dir or Path(args.clustered_dir).parent / "design_combined"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Path 2: differentiate chunks across cards by default (no cross-card fact step here).
    cfg = {**P.V5_DEFAULT, "card_specific": not args.shared_pool}
    sid = f"combined-{doc.name}"
    cards = build_cards_with_chunks(doc, texts, client, cfg, sid)
    print(f"[combined] {doc.name}: {len(cards)} cards, chunks/card "
          f"{[len(c['_retrieved_chunks']) for c in cards]} "
          f"(card_specific={cfg['card_specific']})")

    llm = ChatJSONClient(client, settings.CHAT_MODEL, session_id=sid)
    layout = LDC.design_layout_combined(
        cards, [doc.name], llm, aspect_ratio=args.aspect_ratio,
        style_reference=args.style_ref, content_type=args.content_type,
        include_hero=not args.no_hero)

    (out_dir / "layout_design_combined.json").write_text(json.dumps(
        {"set": doc.name, "mode": "combined_fact_extraction_plus_layout",
         "card_specific": cfg["card_specific"], **layout}, indent=2))
    prompts = [{"section_number": s.get("header", {}).get("section_number"),
                "archetype": s.get("layout_archetype"),
                "image_prompt": s.get("image_prompt", "")}
               for s in layout.get("sections", [])]
    (out_dir / "image_prompts.json").write_text(json.dumps(prompts, indent=2))
    print(f"[combined] -> {out_dir}/layout_design_combined.json ({len(prompts)} sections)")

    if args.skip_render:
        print("[combined] --skip-render: prompts only.")
        return
    print(f"[combined] rendering {len(prompts)} images with {args.image_model} ...")
    results = LD.render_layout_images(layout, client, out_dir, model=args.image_model)
    (out_dir / "render_results.json").write_text(json.dumps(results, indent=2))
    ok = sum(1 for r in results if r.get("ok"))
    print(f"[combined] rendered {ok}/{len(results)} images -> {out_dir}/card_*.png")


if __name__ == "__main__":
    main()
