"""Design stage: fact sheet -> layout design (per-card image prompts) -> images.

Consumes the extraction stage's fact sheet (`<name>_facts.json`), builds a layout
design (global style system + one section per card, each with a final `image_prompt`),
writes layout_design.json, then optionally renders each prompt to a PNG with the
image model (default gpt-image-2).

  python -m infographic_pipeline.design.run \\
      --facts-json runs/mydoc/facts/mydoc_facts.json \\
      --out-dir runs/mydoc/design [--aspect-ratio 16:9] [--no-hero]
      [--skip-render] [--image-model gpt-image-2] [--content-type ...] [--style-ref ...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..config import settings
from . import layout_designer as LD
from .client import ChatJSONClient


def facts_to_cards(payload: dict) -> tuple[list[dict], list[str]]:
    """Adapt the fact-sheet schema (infographics[].facts[].fact) to the
    {topic, facts:[str], key_stat} shape layout_designer consumes."""
    cards = []
    for g in payload.get("infographics", []):
        cards.append({
            "topic": g.get("theme", ""),
            "key_stat": g.get("key_stat", ""),
            "facts": [f.get("fact", "") if isinstance(f, dict) else str(f)
                      for f in g.get("facts", [])],
        })
    doc_names = payload.get("doc_names") or [payload.get("set", "document")]
    return cards, doc_names


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--facts-json", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--aspect-ratio", default="16:9")
    ap.add_argument("--content-type", default=None)
    ap.add_argument("--style-ref", default=None)
    ap.add_argument("--no-hero", action="store_true", help="skip the cover/hero card")
    ap.add_argument("--skip-render", action="store_true", help="write prompts only, no images")
    ap.add_argument("--image-model", default=LD.IMAGE_MODEL)
    args = ap.parse_args(argv)

    payload = json.loads(args.facts_json.read_text())
    cards, doc_names = facts_to_cards(payload)
    out_dir = args.out_dir or args.facts_json.parent / "design"
    out_dir.mkdir(parents=True, exist_ok=True)

    client = settings.build_client()
    llm = ChatJSONClient(client, settings.CHAT_MODEL, session_id=f"layout-{payload.get('set','doc')}")

    print(f"[design] {payload.get('set')}: {len(cards)} cards -> layout")
    layout = LD.design_layout(
        cards, doc_names, llm, aspect_ratio=args.aspect_ratio,
        style_reference=args.style_ref, content_type=args.content_type,
        include_hero=not args.no_hero)
    (out_dir / "layout_design.json").write_text(json.dumps(layout, indent=2))
    # also dump just the prompts for quick inspection
    prompts = [{"section_number": s.get("header", {}).get("section_number"),
                "archetype": s.get("layout_archetype"),
                "image_prompt": s.get("image_prompt", "")}
               for s in layout.get("sections", [])]
    (out_dir / "image_prompts.json").write_text(json.dumps(prompts, indent=2))
    print(f"[design] -> {out_dir}/layout_design.json  ({len(prompts)} sections incl. hero)")

    if args.skip_render:
        print("[design] --skip-render: prompts only, no images.")
        return
    print(f"[design] rendering {len(prompts)} images with {args.image_model} ...")
    results = LD.render_layout_images(layout, client, out_dir, model=args.image_model)
    (out_dir / "render_results.json").write_text(json.dumps(results, indent=2))
    ok = sum(1 for r in results if r.get("ok"))
    print(f"[design] rendered {ok}/{len(results)} images -> {out_dir}/card_*.png")


if __name__ == "__main__":
    main()
