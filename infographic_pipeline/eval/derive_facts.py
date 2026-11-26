"""Recover a fact sheet from image prompts / layout when no fact sheet exists.

Path 2 (merged extract+design) and any prompt-only input have no separate fact
sheet, but the doc->fact evaluator needs one. This adds ONE LLM call that reads the
per-card layout (theme + the composed image_prompt, which already carries all the
quoted card copy) and re-expresses each card's content as facts written in normal,
expanded natural language (full sentences), NOT the terse bullet form the layout
uses. Output matches the fact-sheet schema fact_eval.load_facts consumes.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..config import settings
from ..design.client import ChatJSONClient

_SYS = (
    "You reconstruct an infographic's underlying FACT SHEET from its per-card design "
    "briefs. For each card you are given its theme and its image prompt (which contains "
    "all the card's real copy in double quotes: titles, stats, labels, chart values, "
    "notes). Recover the distinct facts each card conveys and write each as ONE complete, "
    "self-contained sentence in natural language — an EXPANDED point, not a terse "
    "keyword/bullet fragment. Preserve every number, %, $ figure, ranking, named entity, "
    "and tagline exactly as written. Do not invent anything not present in the brief. "
    "Output STRICT JSON only.")


def derive_facts_from_layout(layout: dict, set_name: str, client=None) -> dict:
    """layout = a layout_design(.combined).json dict. Returns a fact-sheet payload
    {set, infographics:[{index, theme, summary, facts:[{fact}]}]}."""
    settings.apply_to_planner  # noqa - ensure module import side effects are harmless
    client = client or settings.build_client()
    llm = ChatJSONClient(client, settings.CHAT_MODEL, session_id=f"derive-{set_name}")

    content_sections = [s for s in layout.get("sections", [])
                        if s.get("layout_archetype") != "hero_cover"]
    blocks = []
    for i, s in enumerate(content_sections):
        theme = (s.get("header", {}) or {}).get("main_title", "") or f"Card {i+1}"
        blocks.append(f"CARD {i+1} — {theme}\n  image_prompt: {s.get('image_prompt','')}")
    user = ("Reconstruct the fact sheet from these card briefs. For EACH card, list its "
            "distinct facts as full natural-language sentences (expanded points).\n\n"
            + "\n\n".join(blocks) +
            "\n\nReturn JSON: {\"cards\":[{\"index\":<n>,\"theme\":\"...\","
            "\"facts\":[\"full sentence fact\", ...]}]}")
    out = llm.chat_json(user, _SYS) or {}
    infographics = []
    for i, s in enumerate(content_sections):
        theme = (s.get("header", {}) or {}).get("main_title", "") or f"Card {i+1}"
        rec = next((c for c in out.get("cards", []) if c.get("index") == i + 1), None) \
            or (out.get("cards", [])[i] if i < len(out.get("cards", [])) else {})
        facts = [f for f in (rec.get("facts") or []) if isinstance(f, str) and f.strip()]
        infographics.append({"index": i + 1, "theme": rec.get("theme") or theme,
                             "summary": (s.get("header", {}) or {}).get("subtitle", ""),
                             "facts": [{"fact": f} for f in facts]})
    return {"set": set_name, "variant": "derived_from_prompts",
            "num_infographics": len(infographics),
            "n_facts_total": sum(len(g["facts"]) for g in infographics),
            "infographics": infographics}


def ensure_fact_sheet(run_dir: Path, variant_dir: Path, set_name: str,
                      client=None) -> Path:
    """Return a fact-sheet JSON path: prefer an existing facts sheet, else derive one
    from the layout in variant_dir and cache it under run_dir/eval/derived_facts.json."""
    run_dir, variant_dir = Path(run_dir), Path(variant_dir)
    existing = sorted((run_dir / "facts").glob("*_facts.json")) if (run_dir / "facts").exists() else []
    if existing:
        return existing[0]
    layout_files = list(variant_dir.glob("layout_design*.json"))
    if not layout_files:
        raise FileNotFoundError(f"no fact sheet and no layout_design*.json under {variant_dir}")
    layout = json.loads(layout_files[0].read_text())
    payload = derive_facts_from_layout(layout, set_name, client=client)
    out = run_dir / "eval"; out.mkdir(parents=True, exist_ok=True)
    p = out / "derived_facts.json"
    p.write_text(json.dumps(payload, indent=2))
    print(f"[derive] no fact sheet -> derived {payload['n_facts_total']} facts from "
          f"{layout_files[0].name} -> {p}")
    return p


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", required=True, type=Path)
    ap.add_argument("--set-name", default="document")
    ap.add_argument("--out", type=Path, default=Path("derived_facts.json"))
    a = ap.parse_args()
    payload = derive_facts_from_layout(json.loads(a.layout.read_text()), a.set_name)
    a.out.write_text(json.dumps(payload, indent=2))
    print(f"derived {payload['n_facts_total']} facts -> {a.out}")
