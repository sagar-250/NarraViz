"""Fast planner stage: ONE LLM call designs each card (topic/summary/query/
sub_queries) AND picks that card's lightweight-generation template, background
design, and background color in the SAME call -- instead of deciding the
template later (in the separate fact-extraction call `planner.generate_facts`
makes) or requiring a human to pass `--design`/`--color` by hand. Retrieval
(RAG cluster-first) is unchanged and reused directly from `planner.py`; there
is no separate fact-generation LLM call at all in the fast path (see
`run_fast.extract_one_fast`).
"""

from __future__ import annotations

from . import planner as P

_CHAT_MODEL_FAST = "gpt-4.1-nano"

_TEMPLATE_KEY = "\n".join(f'  - "{k}": {v}' for k, v in P.CARD_TEMPLATES.items())
_STYLE_KEY = ", ".join(f'"{s}"' for s in P.BG_STYLES)
_COLOR_KEY = ", ".join(f'"{c}"' for c in P.BG_COLORS)


def design_cards_with_template(doc, texts, client, sid: str) -> list[dict]:
    """One LLM call: brief of every non-noise cluster -> <=MAX_CARDS cards, each
    already carrying its `template` choice (merges planner.design_cards with the
    template-picking rule that planner.generate_facts otherwise applies later),
    plus a `bg_design`/`bg_color` pick for its rendered background."""
    blocks = []
    for cl in doc.cluster_order:
        rep = P.lexrank_brief(doc, cl, texts)
        label = texts.get(rep[0], {}).get("heading", "") or f"cluster {cl}"
        body = "\n".join(f"    - {P._clip(texts.get(m, {}).get('text', ''), 320)}" for m in rep)
        blocks.append(f"CLUSTER {cl} [{P._clip(label, 60)}]:\n{body}")
    system = (
        "You are an infographic planner. Given briefs of a document's topic clusters "
        "(each shown by its most central passages), DESIGN a small deck of infographic "
        "cards that together cover the document's most important, distinct ideas. "
        f"Design AT MOST {P.MAX_CARDS} cards. Cards are NOT owned by clusters -- invent "
        "the best angles, and you may merge or split themes. Each card needs: a short "
        "`topic` (theme title), a 1-2 sentence `summary` of what the card conveys, a "
        "primary `query` (a natural question the card answers), 2-3 `sub_queries` "
        "(specific facets to retrieve), exactly one `template` -- the lightweight-"
        "generation layout whose shape best fits the angle you are designing that card "
        f"around:\n{_TEMPLATE_KEY}\n"
        f"and exactly one `bg_design` -- the background style whose mood best fits that "
        f"card's content ({_STYLE_KEY}: confetti_sparkle/constellation_mesh suit "
        "celebratory or network/connection topics, translucent_ribbon suits softer or "
        "narrative topics, studio_gradient is a safe premium default, dashboard_panel "
        "suits dense technical/data-heavy topics) -- "
        f"and exactly one `bg_color` ({_COLOR_KEY}) that best complements that card's "
        "topic. Output STRICT JSON only.")
    user = ("DOCUMENT CLUSTER BRIEFS:\n\n" + "\n\n".join(blocks) +
            f"\n\nDesign at most {P.MAX_CARDS} infographic cards. Return JSON: "
            "{\"cards\":[{\"topic\":\"...\",\"summary\":\"...\",\"query\":\"...\","
            f"\"sub_queries\":[\"...\",\"...\"],\"template\":\"{P.TEMPLATE_CHOICES_STR}\","
            "\"bg_design\":\"...\",\"bg_color\":\"...\"}]}")
    out = P.parse_json(P.chat(client, _CHAT_MODEL_FAST, system, user, sid,
                               temperature=1.0)) or {}
    cards = out.get("cards", [])[:P.MAX_CARDS]
    for i, c in enumerate(cards):
        c["card_id"] = i
        c.setdefault("sub_queries", [])
        c.setdefault("summary", "")
        template = c.get("template")
        c["template"] = template if template in P.CARD_TEMPLATES else "hub"
        bg_design = c.get("bg_design")
        c["bg_design"] = bg_design if bg_design in P.BG_STYLES else "studio_gradient"
        bg_color = c.get("bg_color")
        c["bg_color"] = bg_color if bg_color in P.BG_COLORS else "navy"
    return cards
