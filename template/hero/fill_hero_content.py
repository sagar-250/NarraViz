"""Facts -> card_00-style hero content: a title block (big serif heading with
a key-stat, a subtitle, a short source line) and EXACTLY five numbered spokes
(icon + short title + short stat line with a key-stat).

The hero card always has five spokes (the connector art has five nodes baked
in -- see hero_asset.py), so N is pinned at 5.

  python schnell/hero/fill_hero_content.py --card-id 0
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import LLMClient  # noqa: E402

import hero_geometry as hg  # noqa: E402
from card_facts import load_card_facts  # noqa: E402

N_RANGE = (hg.N_SPOKES, hg.N_SPOKES)   # exactly 5

SYSTEM_PROMPT = (
    "You are a presentation content editor. You transform source facts about a "
    "company into content for a fixed hero-card template: a big title with a "
    "highlighted key-stat, a subtitle, a one-line source note, and a row of "
    "exactly five numbered spokes, each a short title + a short stat line whose "
    "key number is highlighted. Return strict JSON only, no prose, no markdown "
    "fences."
)

USER_PROMPT_TMPL = """\
Card topic: {topic}
Key stat (the single most important fact): {key_stat}

Source facts (numbered):
{numbered_facts}

Produce content for the hero template. Everything must be traceable to the
source facts, no fabrication. Do NOT use em dashes or en dashes anywhere; use a
comma or a plain hyphen.

DO NOT COPY THE EXAMPLES: every number, figure, company, and product name in
your output MUST come from THIS card's source facts above. The bracketed values
and names shown in the examples below (e.g. [[NN%]]) are FORMAT PLACEHOLDERS
only -- never reuse an example's number or name in your answer.

KEY-STAT HIGHLIGHT: in the heading and in EACH spoke's stat line, wrap the
single most important number/value (and its immediate unit or short qualifier)
in [[double brackets]] so it can be drawn in an accent color. Use EXACTLY two
square brackets on each side, like [[NN%]] -- never four brackets [[[[ ]]]] and
never a single [ ]. Wrap exactly ONE short span per field (e.g. format
"<Metric> reaches [[<figure>]] in <period>"). Never bracket a whole sentence.

Every spoke "icon" must depict the SPECIFIC concrete subject of that spoke's
title/text (a revenue spoke -> a dollar/coins/subscription symbol, a growth
spoke -> a rising chart, a termination spoke -> a broken link), never a generic
star/clock/checkmark. Prefer a concrete, easily-drawn object over an abstract
concept. Match any trend direction (a decline is a downward arrow, growth an
upward one).

1. "title_heading": 4-8 words, the card's main title, with its key-stat in
   [[brackets]] (format "The [[<key figure>]] <Topic> Story").
2. "title_subtitle": 10-16 words, a bold eyebrow line framing the five spokes
   (format "Key facts on <this card's core theme>"). No key-stat bracket here.
3. "title_text": 10-16 words, one softer intro sentence about THIS card's topic.
   No bracket.
4. "spokes": EXACTLY 5 numbered highlights, in order. Each:
   - "icon": a concrete SINGLE-OBJECT icon description, 3-8 words (see rule above)
   - "heading": 2-4 words, title case (a short label for this spoke)
   - "text": <=10 words, a short stat line with its key number in [[brackets]]
     (format "<Metric> reaches [[<figure>]] in <period>")
5. "side_decor_left" and "side_decor_right": two DIFFERENT decorative SCENES
   flanking the centered title, each a loose group of CONCRETE, SOLID, richly
   colored physical objects DIRECTLY depicting THIS card's specific subject.
   The compositor fades them to a soft wash on its own, so describe fully-drawn
   real objects -- NEVER anything "faint", "glowing", "wireframe", "outline" or
   "translucent", and NEVER an abstract process/concept, all of which render as
   a near-blank image that then disappears. Ground BOTH sides in the card's
   actual topic (e.g. a data/cloud card: a rack of servers in a data center /
   a network switch with cables -- NOT a generic skyscraper, palm trees, or
   globe). 6-12 words each. NOT a single icon. No text, no letters, no numbers.

Required JSON shape:
{{"title_heading": str, "title_subtitle": str, "title_text": str,
  "spokes": [{{"icon": str, "heading": str, "text": str}}, ...],
  "side_decor_left": str, "side_decor_right": str}}
"""


def _label(kind: str, content: str) -> str:
    return f"{kind}: {content}"


def fill_hero_content(facts: list[str], key_stat: str, topic: str,
                       client: "LLMClient | None" = None,
                       n_range: tuple[int, int] = N_RANGE) -> list[dict]:
    client = client or LLMClient()
    numbered_facts = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user_prompt = USER_PROMPT_TMPL.format(
        topic=topic, key_stat=key_stat, numbered_facts=numbered_facts)
    resp = client.chat_json(user_prompt, SYSTEM_PROMPT)
    return apply_hero_content(resp, n_range)


def apply_hero_content(resp: dict, n_range: tuple[int, int] = N_RANGE) -> list[dict]:
    n = len(resp["spokes"])
    if not (n_range[0] <= n <= n_range[1]):
        raise ValueError(f"model returned {n} spokes, expected exactly {hg.N_SPOKES}: {resp}")

    boxes = hg.generate_hero_layout(n)
    by_role = {b["role"]: b for b in boxes}
    by_role["title_heading"]["label"] = _label("heading", resp["title_heading"])
    by_role["title_subtitle"]["label"] = _label("subheading", resp["title_subtitle"])
    by_role["title_text"]["label"] = _label("text", resp["title_text"])
    by_role["side_decor_left"]["label"] = _label("decor", resp["side_decor_left"])
    by_role["side_decor_right"]["label"] = _label("decor", resp["side_decor_right"])
    # hero_geometry also emits two SMALL decor illustrations flanking the bottom
    # ribbon (bottom_decor_left/right); composite_hero pastes them and
    # generate_card_decor generates them. The LLM schema only returns the two
    # wide side decors, so reuse those descriptions for the bottom pair (same
    # topic, echoing the ribbon bookends) -- otherwise these boxes stay unfilled
    # and the completeness check below rejects the card.
    if "bottom_decor_left" in by_role:
        by_role["bottom_decor_left"]["label"] = _label("decor", resp["side_decor_left"])
    if "bottom_decor_right" in by_role:
        by_role["bottom_decor_right"]["label"] = _label("decor", resp["side_decor_right"])

    for i, spoke in enumerate(resp["spokes"]):
        by_role[f"spoke_icon_{i}"]["label"] = _label("icon", spoke["icon"])
        by_role[f"spoke_subheading_{i}"]["label"] = _label("subheading", spoke["heading"])
        by_role[f"spoke_text_{i}"]["label"] = _label("text", spoke["text"])

    for b in boxes:
        if not b["label"]:
            raise RuntimeError(f"box role {b['role']!r} was never filled")
    return boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--plan", type=Path, default=Path(__file__).parent.parent.parent / "infograph_plan_v3.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    card = load_card_facts(args.card_id, args.plan)
    boxes = fill_hero_content(card["facts"], card["key_stat"], card["topic"])
    out = args.out or (Path(__file__).parent / f"card_{args.card_id:02d}_hero_boxes_filled.json")
    out.write_text(json.dumps(boxes, indent=2))
    n = sum(1 for b in boxes if b["role"].startswith("spoke_icon_"))
    print(f"saved {out}  ({len(boxes)} boxes, {n} spokes)")
    for b in boxes:
        print(f"  {b['role']:22s} {b['label']}")


if __name__ == "__main__":
    main()
