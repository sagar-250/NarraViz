"""Facts -> hub template content.

Given a card's facts (topic + facts list + key_stat, the schema used in
infograph_plan_v3.json), asks an LLM to write the title, the hub-center
label, and bucket all substantive facts into N thematic spokes (N chosen by
the model within N_RANGE, since hub_geometry.py's ring generator now supports
any spoke count) -- each spoke getting a short subheading, a short supporting
sentence traceable to the source facts, and a concrete single-object icon
description.

The returned N then drives hub_geometry.generate_hub_layout(N) to produce the
box positions, and this module fills in every box's `label` field to match.

  python schnell/fill_hub_content.py --card-id 4
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import LLMClient  # noqa: E402

import hub_geometry  # noqa: E402
from card_facts import load_card_facts  # noqa: E402

N_RANGE = (5, 8)

N_STATS = 5  # fixed bottom KPI-callout count, matching hub_geometry.N_STATS

SYSTEM_PROMPT = (
    "You are a presentation content editor. You transform source facts about "
    "a company into content for a fixed hub infographic template: one central "
    "hub icon+label, flanked by two columns of spokes (each spoke = one icon + "
    "one short subheading + one short supporting sentence), a bottom row of "
    "exactly five KPI stat callouts (each = one icon + one short number/value + "
    "one short label), a title kicker/heading/subtitle at top, and a one-line "
    "closing takeaway banner at the bottom. Return strict JSON only, no prose, "
    "no markdown fences."
)

USER_PROMPT_TMPL = """\
Card topic: {topic}
Key stat (the single most important fact): {key_stat}

Source facts (numbered):
{numbered_facts}

Produce content for the hub-and-spoke template. Every icon field below must
depict the SPECIFIC subject of the text it sits next to, not a generic
decorative symbol -- e.g. a spoke about free breakfast needs a food/coffee
icon, a spoke about guest counts needs a person/group icon, never a generic
star, clock, checkmark, trophy, or badge unless the fact is literally about
that object. Prefer a concrete, physical, easily-drawn object over an
abstract concept word (e.g. describe the phone/app-screen itself rather
than "app icon") -- an abstract concept has no clean line-art rendering and
tends to come out as an unrecognizable blob. Also match the DIRECTION of
any trend named in the text: a decrease/decline/drop/fall must be described
as a downward arrow or a descending bar/line, never an upward one, and vice
versa for growth/increase/rise. When a spoke's heading/text is an abstract
action or strategy phrase rather than a literal object, do not reach for an
unrelated mechanism or metaphor icon (a traffic light for "flow", a gear
for "process", a server/database for "data" or "personalization") --
instead depict the single most concrete, directly-named real-world subject
in that spoke's own text (a spoke about tourists/visitors should show a
traveler, not a traffic light).

1. "title_heading": 2-6 words summarizing the whole card.
2. "title_subheading": 2-4 words, a short category kicker sitting above the
   heading (e.g. "Hilton's People") -- NOT a full sentence, just a label.
3. "title_subtitle": one short phrase/sentence (<=12 words) expanding on the
   heading, sitting under it (e.g. "Technologies driving open, trusted data").
4. "hub_text": 1-3 word theme/brand word for the center of the hub.
5. "hub_icon": a concrete SINGLE-OBJECT silhouette description for the hub's
   center icon (e.g. a brand mark or the single most iconic object for this
   topic) -- 3-8 words, never abstract, never text-in-icon.
6. "stats": EXACTLY {n_stats} KPI callouts, each the single most striking
   quantitative fact from the source (a number/percent/currency/multiple).
   Each needs:
   - "number": the value itself, short (e.g. "$427B", "72%", "19B", "4x") --
     just the figure and its unit, NO words
   - "label": <=4 words naming what the number measures (e.g. "Franchised
     hotel properties")
   - "icon": a concrete SINGLE-OBJECT silhouette description, 3-8 words,
     matching this stat (see icon rule above)
   Pick five DISTINCT numbers; do not reuse a figure already used as another
   stat's number.
7. "spokes": partition ALL substantive facts (exclude bare taglines/slogans)
   into between {n_min} and {n_max} thematic buckets -- merge related facts
   into one bucket if there are more facts than buckets; never invent
   ungrounded content; never leave a bucket empty. Pick the number of buckets
   that best fits how the facts naturally group (does not have to be the
   max). Each bucket needs:
   - "subheading": 2-4 words, title case
   - "text": <=8 words, paraphrased from and traceable to the source facts,
     no fabrication -- the box is narrow, so keep it genuinely short, not
     just under the word cap
   - "icon": a concrete SINGLE-OBJECT silhouette description, 3-8 words,
     matching THIS bucket's own subheading/text (see icon rule above) --
     e.g. "a compass with a needle pointing north" or
     "a step ladder, front view, three horizontal rungs" -- never abstract
     nouns alone, never text-in-icon
8. "closing_text": one sentence (<=16 words) tying the card's facts together
   as a closing takeaway.
9. "closing_heading": 3-6 words, a short label for that closing takeaway.
10. "closing_icon": a concrete single-object icon description for the closing
   takeaway (3-8 words), matching closing_text's own theme (see icon rule
   above).
11. "side_decor_left" and "side_decor_right": two SCENE descriptions (4-10
   words each) for the top-left and top-right corner illustrations. Each must
   depict CONCRETE, SOLID, richly-colored physical objects DIRECTLY relevant to
   THIS card's specific subject. The compositor fades them to a soft corner
   wash on its own, so describe fully-drawn real objects -- NEVER anything
   "faint", "pale", "glowing", "wireframe", "outline" or "translucent", and
   NEVER an abstract process/concept, all of which render as a near-blank image
   that then vanishes. E.g. a data/tech card: a rack of servers / a network
   switch with cables. Avoid unrelated vacation/nature clip-art and generic
   skylines unless the card is literally about that. NOT single objects.

Required JSON shape:
{{"title_heading": str, "title_subheading": str, "title_subtitle": str,
  "hub_text": str, "hub_icon": str,
  "stats": [{{"number": str, "label": str, "icon": str}}, ...],
  "spokes": [{{"subheading": str, "text": str, "icon": str}}, ...],
  "closing_heading": str, "closing_text": str, "closing_icon": str,
  "side_decor_left": str, "side_decor_right": str}}
"""


def _label(kind: str, content: str) -> str:
    return f"{kind}: {content}"


def fill_hub_content(facts: list[str], key_stat: str, topic: str,
                      client: "LLMClient | None" = None,
                      n_range: tuple[int, int] = N_RANGE) -> list[dict]:
    client = client or LLMClient()
    numbered_facts = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user_prompt = USER_PROMPT_TMPL.format(
        topic=topic, key_stat=key_stat, numbered_facts=numbered_facts,
        n_min=n_range[0], n_max=n_range[1], n_stats=N_STATS,
    )
    resp = client.chat_json(user_prompt, SYSTEM_PROMPT)

    n = len(resp["spokes"])
    if not (n_range[0] <= n <= n_range[1]):
        raise ValueError(f"model returned {n} spokes, outside allowed range {n_range}: {resp}")
    stats = resp["stats"]
    if len(stats) != N_STATS:
        raise ValueError(f"model returned {len(stats)} stats, expected exactly {N_STATS}: {resp}")

    boxes = hub_geometry.generate_hub_layout(n)
    by_role = {b["role"]: b for b in boxes}

    by_role["title_heading"]["label"] = _label("heading", resp["title_heading"])
    by_role["title_subheading"]["label"] = _label("subheading", resp["title_subheading"])
    by_role["title_subtitle"]["label"] = _label("text", resp["title_subtitle"])
    by_role["hub_text"]["label"] = _label("subheading", resp["hub_text"])
    by_role["hub_icon"]["label"] = _label("icon", resp["hub_icon"])
    by_role["closing_subheading"]["label"] = _label("subheading", resp["closing_heading"])
    by_role["closing_text"]["label"] = _label("text", resp["closing_text"])
    by_role["closing_icon"]["label"] = _label("icon", resp["closing_icon"])
    by_role["side_decor_left"]["label"] = _label("decor", resp["side_decor_left"])
    by_role["side_decor_right"]["label"] = _label("decor", resp["side_decor_right"])

    for i, spoke in enumerate(resp["spokes"]):
        by_role[f"spoke_subheading_{i}"]["label"] = _label("subheading", spoke["subheading"])
        by_role[f"spoke_text_{i}"]["label"] = _label("text", spoke["text"])
        by_role[f"spoke_icon_{i}"]["label"] = _label("icon", spoke["icon"])

    for i, stat in enumerate(stats):
        by_role[f"stat_number_{i}"]["label"] = _label("subheading", stat["number"])
        by_role[f"stat_label_{i}"]["label"] = _label("text", stat["label"])
        by_role[f"stat_icon_{i}"]["label"] = _label("icon", stat["icon"])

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
    boxes = fill_hub_content(card["facts"], card["key_stat"], card["topic"])

    out = args.out or (Path(__file__).parent / f"card_{args.card_id:02d}_boxes_filled.json")
    out.write_text(json.dumps(boxes, indent=2))
    print(f"saved {out}  ({len(boxes)} boxes, "
          f"{sum(1 for b in boxes if b['role'].startswith('spoke_icon_'))} spokes)")
    for b in boxes:
        print(f"  {b['role']:22s} {b['label']}")


if __name__ == "__main__":
    main()
