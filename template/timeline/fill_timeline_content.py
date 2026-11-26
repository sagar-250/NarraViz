"""Facts -> timeline+stats+chart+banner template content.

Given a card's facts (topic + facts list + key_stat, the schema used in
infograph_plan_v3.json), asks an LLM to write the title, N timeline
milestones (N chosen by the model within N_RANGE, since timeline_geometry.py
supports any step count), 5 KPI stat callouts, a small bar chart's
categories/values, and a closing banner -- all traceable to the source facts.

  python schnell/fill_timeline_content.py --card-id 4
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import LLMClient  # noqa: E402

import ribbon_asset as ra  # noqa: E402
import timeline_geometry as tg  # noqa: E402
from card_facts import load_card_facts  # noqa: E402

# The timeline row is a fixed ribbon asset (see ribbon_asset.py) whose circles
# are baked into its pixels, so the step count is limited to whatever ribbon
# variants exist -- ribbon_asset.available_steps() -- rather than free-form.
N_RANGE = (min(ra.available_steps()), max(ra.available_steps()))
N_STATS = tg.N_STATS

SYSTEM_PROMPT = (
    "You are a presentation content editor. You transform source facts about "
    "a company into content for a fixed template: a title, a horizontal "
    "timeline of milestones, a row of 5 KPI stat callouts, a small bar "
    "chart, and a one-line closing banner. Return strict JSON only, no "
    "prose, no markdown fences."
)

USER_PROMPT_TMPL = """\
Card topic: {topic}
Key stat (the single most important fact): {key_stat}

Source facts (numbered):
{numbered_facts}

Produce content for the template. Every box below is NARROW -- keep every
field within its word budget, not just under it, or it will get crushed to
an illegibly small font. Everything must be traceable to the source facts,
no fabrication.

Every "icon" field below (timeline_steps, stats) MUST depict the SPECIFIC
subject of the number/label/heading it sits next to, not a generic
decorative symbol -- a breakfast stat needs a food/plate/coffee icon, a
guest-count stat needs a person/group icon, a years-of-service stat needs a
calendar icon, an app-download stat needs a phone icon, etc. Never default
to a generic star, clock, checkmark, trophy, or badge unless the fact this
icon sits next to is literally about that object. Prefer a description of a
concrete, physical, easily-drawn object over an abstract concept word (e.g.
describe the phone/app-screen itself rather than "app icon", describe the
building/storefront rather than "brand icon") -- an abstract concept has no
clean line-art rendering and tends to come out as an unrecognizable blob.
Also match the DIRECTION of any trend in the fact: a decrease/decline/drop/
fall (e.g. "travel fell 75%") must be described as a downward arrow or a
descending bar/line, never an upward one, and vice versa for growth/
increase/rise -- do not default to an upward arrow or rising bars as a
generic "trend" symbol regardless of which way the number actually moved.
When a stat's or the banner's label/text is an abstract action or strategy
phrase rather than a literal object, do not reach for an unrelated
mechanism or metaphor icon (a traffic light for "flow", a gear for
"process", a server/database for "data" or "personalization") -- instead
depict the single most concrete, directly-named real-world subject in that
label/text (a stat about tourists/visitors should show a traveler, not a
traffic light).

1. "title_heading": 3-7 words, the card's main headline.
2. "title_kicker": 2-3 words, a short category label above the headline
   (e.g. "Capital Allocation").
3. "title_subtitle": 8-12 words, one sentence expanding on the headline.
4. "timeline_steps": between {n_min} and {n_max} chronological milestones
   from the facts -- pick the count that best fits how many genuinely
   distinct, dateable milestones the facts support (does not have to be the
   max; merge related facts into one milestone if there are more facts than
   room for milestones). Each:
   - "icon": a concrete SINGLE-OBJECT description, 3-8 words, for a clean
     outline icon depicting THIS milestone's own subject (see icon rule
     above); it is drawn inside a small circle on the timeline, so it must
     read at about 90px -- never a silhouette, never abstract, never text
   - "event_title": 2-4 words, short phrase
   - "detail": 3-6 words and AT MOST 36 CHARACTERS, a short supporting fact.
     All details share one font size taken from the LONGEST of them, so a
     single 43-character entry shrinks the text under every milestone. Avoid
     long compound words -- they cannot be split across lines.
5. "stats": EXACTLY {n_stats} KPI callouts, each:
   - "icon": a concrete SINGLE-OBJECT description, 3-8 words, suitable for
     a clean outline/line icon, matching THIS stat's own number/label (see
     icon rule above); describe recognizable structure or internal details
     where useful; never request a silhouette, never abstract, and never put
     text, letters, or numbers inside the icon
   - "number": the big stat VALUE and nothing else -- a numeral, optionally
     with a unit/symbol/qualifier attached, at most 8 characters (e.g. "$40B+",
     "26.5M+", "79%", "0.84", "3x"). It MUST begin with a digit or a currency
     symbol. Never a phrase, never a word-only value: "Overloaded",
     "UNESCO recognition" and "Holistic data systems" are all WRONG here --
     that belongs in "label". If a fact has no number, pick a different fact
     that does. All 5 numbers share one font size chosen from the LONGEST of
     them, so one wordy value shrinks every number on the card to unreadable.
   - "label": 2-5 words and AT MOST 24 CHARACTERS, describing what the number
     is. These 5 share one font size taken from the longest, exactly like the
     details above, so keep them all short and comparable.
6. "graph_title": 3-6 words describing the chart (e.g.
   "ASR Prepayments, FY2024 ($B)").
7. "graph_categories" and "graph_values": 2-5 parallel arrays -- short
   category labels (1-3 words each) and their numeric values (plain
   numbers, no currency symbols or commas), extracted or reasonably
   estimated from the facts.
8. "banner_decor": 6-12 words describing a SMALL WIDE GROUP of 2-3 related
   objects matching the banner_heading/banner_text's theme. Like
   "header_decor" below (and unlike every "icon" field), this is rendered as
   a faint translucent wash, mirrored at both ends of the closing banner, so
   describe a short scene rather than one centered object. No text, no
   letters, no numbers.
9. "banner_heading": 2-4 words, a punchy closing statement.
10. "banner_text": one SHORT punchy closing line, 5-8 words and AT MOST 42
    CHARACTERS INCLUDING SPACES. This is set very large on a single line, so
    every character over that budget shrinks it: 64 characters comes out at
    24px instead of 40px. Write a headline, not a sentence -- drop filler like
    "helps to", "in order to", and trailing clauses.
11. "header_decor": 8-15 words describing a WIDE DECORATIVE SCENE for the
    card's top-right corner -- not a single icon. Unlike every "icon" field
    above, this one is rendered large and then knocked back to a faint
    translucent wash behind the headline, so describe a small group of
    related objects arranged as a loose scene that evokes the card's topic
    (e.g. for healthcare: "desktop monitor showing patient charts, hospital
    building, smartphone, leafy plants"). No text, no letters, no numbers.

Required JSON shape:
{{"title_heading": str, "title_kicker": str, "title_subtitle": str,
  "timeline_steps": [{{"icon": str, "event_title": str, "detail": str}}, ...],
  "stats": [{{"icon": str, "number": str, "label": str}}, ...],
  "graph_title": str, "graph_categories": [str, ...], "graph_values": [number, ...],
  "banner_decor": str, "banner_heading": str, "banner_text": str,
  "header_decor": str}}
"""


def _label(kind: str, content: str) -> str:
    return f"{kind}: {content}"


#: stat_number values longer than this get salvaged; see _clamp_stat_numbers
STAT_NUMBER_MAX_CHARS = 8
#: Character budgets for the two group-sized text rows. render_text_timeline
#: gives every member of a group ONE font size, taken from its LONGEST member, so
#: a single overlong entry shrinks the whole row -- one 51-character milestone
#: detail held all six details to 16px where the other five fitted 20px+.
#: Measured limits: a detail up to 42 chars still fits 22px in its 230px box over
#: two lines; a stat label up to 30 chars still fits 21px in its 184px box.
#: The prompt asks for these; _clamp_row_text enforces them, because the model
#: does not reliably respect a character count.
DETAIL_MAX_CHARS = 42
STAT_LABEL_MAX_CHARS = 30


def _clamp_row_text(text: str, max_chars: int, what: str) -> str:
    """Trim `text` to `max_chars` by dropping WHOLE trailing words (never
    mid-word), so one overlong entry can't shrink the type for its whole row."""
    text = str(text).strip()
    if len(text) <= max_chars:
        return text
    kept: list[str] = []
    for word in text.split():
        if kept and len(" ".join(kept + [word])) > max_chars:
            break
        kept.append(word)
    out = " ".join(kept).rstrip(" ,;:-")
    if len(out) > max_chars:        # a single word longer than the whole budget
        out = out[:max_chars].rstrip()
    print(f"  [warn] {what} is {len(text)} chars (budget {max_chars}) -- trimmed "
          f"to {out!r} so it doesn't shrink the rest of its row")
    return out


def _clamp_stat_numbers(stats: list[dict]) -> None:
    """Keep every stat_number short, in place.

    render_text_timeline sizes the whole stat_number group from its LONGEST
    member, so one wordy value ("McKinsey risk metrics") drags all five numbers
    down to ~14px and makes the row unreadable. The prompt asks for a bare
    numeral, but the model does occasionally return a phrase, and aborting a
    whole GPU render over one field is worse than salvaging it: prefer the first
    number-like token in the string, else the first word, truncated.
    """
    for s in stats:
        raw = str(s["number"]).strip()
        if len(raw) <= STAT_NUMBER_MAX_CHARS:
            continue
        m = re.search(r"[\$€£¥]?\d[\d.,]*\s*[%kKmMbBxX+]?", raw)
        fixed = (m.group(0).strip() if m else raw.split()[0])[:STAT_NUMBER_MAX_CHARS]
        print(f"  [warn] stat number {raw!r} is too long for the callout "
              f"(>{STAT_NUMBER_MAX_CHARS} chars) -- using {fixed!r}; "
              f"the full text stays in its label")
        s["number"] = fixed


def fill_timeline_content(facts: list[str], key_stat: str, topic: str,
                           client: "LLMClient | None" = None,
                           n_range: tuple[int, int] = N_RANGE) -> tuple[list[dict], dict]:
    """Returns (boxes, graph_data) -- boxes is the filled box_2d/label/type/role
    list (ready for icon-gen/composite/render), graph_data is
    {"title","categories","values"} for generate_chart.py."""
    client = client or LLMClient()
    numbered_facts = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user_prompt = USER_PROMPT_TMPL.format(
        topic=topic, key_stat=key_stat, numbered_facts=numbered_facts,
        n_min=n_range[0], n_max=n_range[1], n_stats=N_STATS,
    )
    resp = client.chat_json(user_prompt, SYSTEM_PROMPT)

    n = len(resp["timeline_steps"])
    if not (n_range[0] <= n <= n_range[1]):
        raise ValueError(f"model returned {n} timeline steps, outside allowed range {n_range}: {resp}")
    if len(resp["stats"]) != N_STATS:
        raise ValueError(f"model returned {len(resp['stats'])} stats, expected exactly {N_STATS}: {resp}")
    if len(resp["graph_categories"]) != len(resp["graph_values"]):
        raise ValueError(f"graph_categories/graph_values length mismatch: {resp}")
    _clamp_stat_numbers(resp["stats"])

    boxes = tg.generate_timeline_layout(n)
    by_role = {b["role"]: b for b in boxes}

    by_role["title_heading"]["label"] = _label("heading", resp["title_heading"])
    by_role["title_kicker"]["label"] = _label("subheading", resp["title_kicker"])
    by_role["title_subtitle"]["label"] = _label("text", resp["title_subtitle"])

    for i, step in enumerate(resp["timeline_steps"]):
        by_role[f"timeline_icon_{i}"]["label"] = _label("icon", step["icon"])
        by_role[f"timeline_title_{i}"]["label"] = _label("subheading", step["event_title"])
        by_role[f"timeline_detail_{i}"]["label"] = _label(
            "text", _clamp_row_text(step["detail"], DETAIL_MAX_CHARS,
                                     f"timeline detail {i}"))

    for j, stat in enumerate(resp["stats"]):
        by_role[f"stat_icon_{j}"]["label"] = _label("icon", stat["icon"])
        by_role[f"stat_number_{j}"]["label"] = _label("subheading", stat["number"])
        by_role[f"stat_label_{j}"]["label"] = _label(
            "text", _clamp_row_text(stat["label"], STAT_LABEL_MAX_CHARS,
                                     f"stat label {j}"))

    by_role["graph"]["label"] = _label("graph", resp["graph_title"])
    # Both banner bookends share one description (and, at composite time, one
    # generated image -- the right-hand copy is mirrored), so the panel reads as
    # a symmetric pair rather than two unrelated scenes.
    for side in ("left", "right"):
        by_role[f"banner_decor_{side}"]["label"] = _label("decor", resp["banner_decor"])
    by_role["banner_heading"]["label"] = _label("subheading", resp["banner_heading"])
    by_role["banner_text"]["label"] = _label("text", resp["banner_text"])
    by_role["header_decor"]["label"] = _label("decor", resp["header_decor"])

    for b in boxes:
        if not b["label"]:
            raise RuntimeError(f"box role {b['role']!r} was never filled")

    graph_data = {
        "title": resp["graph_title"],
        "categories": resp["graph_categories"],
        "values": resp["graph_values"],
    }
    return boxes, graph_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--plan", type=Path, default=Path(__file__).parent.parent.parent / "infograph_plan_v3.json")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--graph-out", type=Path, default=None)
    args = ap.parse_args()

    card = load_card_facts(args.card_id, args.plan)
    boxes, graph_data = fill_timeline_content(card["facts"], card["key_stat"], card["topic"])

    out = args.out or (Path(__file__).parent / f"card_{args.card_id:02d}_timeline_boxes_filled.json")
    out.write_text(json.dumps(boxes, indent=2))
    graph_out = args.graph_out or (Path(__file__).parent / f"card_{args.card_id:02d}_graph_data.json")
    graph_out.write_text(json.dumps(graph_data, indent=2))

    n = sum(1 for b in boxes if b["role"].startswith("timeline_icon_"))
    print(f"saved {out}  ({len(boxes)} boxes, {n} timeline steps)")
    print(f"saved {graph_out}  {graph_data}")
    for b in boxes:
        print(f"  {b['role']:22s} {b['label']}")


if __name__ == "__main__":
    main()
