"""Facts -> KPI dashboard template content.

Given a card's facts (topic + facts list + key_stat, the schema used in
infograph_plan_v3.json), asks an LLM to write the title block, N numbered
process steps (N chosen by the model within N_RANGE, since
dashboard_geometry.py's step row supports any step count), a line chart +
a second chart ("chart_2") whose TYPE is picked deterministically per card_id
from CHART_TYPES (bar / growth-comparison / donut, NOT always forced to a
pie chart -- the LLM only fills in the field shape for whichever type was
picked), a 3-top/3-bottom stat grid, and a closing banner -- all traceable to
the source facts. `card_badge` is NOT part of the LLM response -- it's set
directly from card_id, same idea as the other pipelines' card_id-keyed
filenames.

  python schnell/dashboard/fill_dashboard_content.py --card-id 3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import LLMClient  # noqa: E402

import dashboard_geometry as dg  # noqa: E402
from card_facts import load_card_facts  # noqa: E402

# Pinned to exactly 6: the step row is a fixed crop of info.png's gradient
# ribbon (see ribbon_asset.py) whose six numbered circles are baked into the
# pixels, so the step count is no longer negotiable.
N_RANGE = (dg.N_STEPS, dg.N_STEPS)
N_SLICES = 3
N_STATS_TOP = 3
N_STATS_BOTTOM = 3

# graph_1's chart type is picked deterministically from card_id (not by the
# LLM, and not always "donut") -- "line" is excluded since graph_0 is
# already a line chart and a repeated type would look redundant.
CHART_TYPES = ["donut", "bar", "growth"]


def _pick_chart_type(card_id: int) -> str:
    return CHART_TYPES[card_id % len(CHART_TYPES)]


# per-type prompt instructions for item 7 and its "Required JSON shape"
# fragment -- selected before formatting USER_PROMPT_TMPL so the LLM only
# ever sees the one shape it must fill for the chart type already chosen.
_CHART_2_PROMPT = {
    "donut": """\
7. "chart_2": a donut chart with EXACTLY {n_slices} slices:
   - "title": 1-3 words (e.g. "Revenue mix")
   - "subtitle": 2-6 words (e.g. "% of total revenue, FY 2023")
   - "slices": EXACTLY {n_slices} {{"label": str, "value": number}} entries,
     values are percentages that should sum to roughly 100""",
    "bar": """\
7. "chart_2": a bar chart comparing a SINGLE concrete, real-world metric
   ACROSS the categories (e.g. adoption % per feature, revenue per region,
   satisfaction score per segment) -- NEVER a same-value tally like "1 per
   category" just because each category is a distinct item; the bars must
   differ where the facts (or a plausible estimate consistent with the key
   stat) support it:
   - "title": 1-3 words (e.g. "Revenue by segment")
   - "subtitle": 2-6 words naming the metric being compared (e.g. "% of
     guests using each feature")
   - "categories": 3-5 short category labels
   - "values": parallel array of plain numbers (no currency symbols/commas),
     same length as categories, each that category's actual value for the
     named metric -- not a count of how many categories there are""",
    "growth": """\
7. "chart_2": a before/after growth comparison:
   - "title": 1-3 words (e.g. "Adoption growth")
   - "subtitle": 2-6 words
   - "before_value": a short number/token (e.g. "2.5B")
   - "after_value": a short number/token (e.g. "4.4B")
   - "before_label": 1-3 words (e.g. "FY 2021")
   - "after_label": 1-3 words (e.g. "Q3 FY 2025")
   - "delta_label": a short delta (e.g. "+76%")""",
}
# inserted as a plain substitution value into USER_PROMPT_TMPL.format(...)
# below (str.format does not re-process substituted values), so these use
# single braces for the literal JSON they should render as.
_CHART_2_SHAPE = {
    "donut": '{"title": str, "subtitle": str, "slices": [{"label": str, "value": number}, ...]}',
    "bar": '{"title": str, "subtitle": str, "categories": [str, ...], "values": [number, ...]}',
    "growth": ('{"title": str, "subtitle": str, "before_value": str, "after_value": str, '
               '"before_label": str, "after_label": str, "delta_label": str}'),
}

SYSTEM_PROMPT = (
    "You are a presentation content editor. You transform source facts about "
    "a company into content for a fixed KPI-dashboard template: a title "
    "block, N numbered process steps (icon + short heading + short "
    "sentence), a line chart, a second chart (bar, growth comparison, or "
    "donut -- its type is already chosen for you, just fill the requested "
    "fields), a 3-top/3-bottom stat grid, and a one-line closing banner. "
    "Return strict JSON only, no prose, no markdown fences."
)

USER_PROMPT_TMPL = """\
Card topic: {topic}
Key stat (the single most important fact): {key_stat}

Source facts (numbered):
{numbered_facts}

Produce content for the KPI-dashboard template. Every box below is NARROW --
keep every field within its word budget, not just under it, or it will get
crushed to an illegibly small font. Everything must be traceable to the
source facts, no fabrication.

Do NOT use em dashes ("--" or the long dash character) or en dashes anywhere in
any field. Join clauses with a comma and keep phrases short; use a plain hyphen
only inside a numeric range.

Every "icon" field below (steps, stats_top, stats_bottom) MUST
depict the SPECIFIC subject of the number/label/heading it sits next to, not
a generic decorative symbol -- a breakfast stat needs a food/plate/coffee
icon, a guest-count stat needs a person/group icon, a years-of-service stat
needs a calendar icon, an app-download stat needs a phone icon, etc. Never
default to a generic star, clock, checkmark, trophy, or badge unless the
fact this icon sits next to is literally about that object. Prefer a
concrete, physical, easily-drawn object over an abstract concept word (e.g.
describe the phone/app-screen itself rather than "app icon") -- an abstract
concept has no clean line-art rendering and tends to come out as an
unrecognizable blob. Also match the DIRECTION of any trend in the fact: a
decrease/decline/drop/fall must be described as a downward arrow or a
descending bar/line, never an upward one, and vice versa for growth/
increase/rise -- do not default to an upward arrow or rising bars as a
generic "trend" symbol regardless of which way the number actually moved.
When a step's heading/text is an abstract action or strategy phrase rather
than a literal object (e.g. "Enhance Personalization", "Manage Tourist
Flows"), do not reach for an unrelated mechanism or metaphor icon (a traffic
light for "flow", a gear for "process", a server/database for "data" or
"personalization") -- instead depict the single most concrete, directly-
named real-world subject in that step's own text (a step about tourists/
visitors should show a traveler, not a traffic light; a step about
personalized offers should show the tailored item itself -- a gift box, a
custom offer card -- not a generic data icon).

1. "title_heading": 4-10 words, the headline.
2. "title_subtitle": 12-20 words, one or two sentences expanding on the
   headline.
3. "section_kicker": 4-8 words introducing the step row below (e.g. "From
   free trial to enterprise standardization").
4. "steps": {n_min}-{n_max} numbered process steps, one PER STEP, in order.
   Each:
   - "heading": 2-4 words, title case
   - "text": <=5 words, paraphrased from and traceable to the facts
   - "icon": a concrete single-object icon description, 3-8 words, matching
     THIS step's own heading/text (see icon rule above)
5. "line_chart": one line chart tracking a SINGLE concrete, real-world
   metric over time (e.g. revenue, guest count, satisfaction score,
   properties opened) -- NEVER a sequence index or a running count of "how
   many steps/milestones so far" (values like 1, 2, 3, 4 are not a metric):
   - "title": 2-4 words naming that metric (e.g. "Revenue growth", "Guest
     satisfaction trend")
   - "categories": 3-6 short period labels (e.g. "FY 2021")
   - "values": parallel array of plain numbers (no currency symbols/commas),
     same length as categories, each the metric's actual (or, if the facts
     don't state one for that period, a plausible estimate consistent with
     the key stat) value for that period -- the sequence must read as a
     real trend, not as 1/2/3/4 or a milestone tally
{chart_2_item}
7. "stats_top": EXACTLY {n_stats_top} KPI callouts with a number, each:
   - "icon": a concrete single-object icon description, 3-8 words, matching
     THIS stat's own number/label (see icon rule above)
   - "number": 1-3 words/tokens, the big stat value (e.g. "4.5 billion")
   - "label": 2-5 words describing what the number is
8. "stats_bottom": EXACTLY {n_stats_bottom} KPI callouts WITHOUT a number,
   each:
   - "icon": a concrete single-object icon description, 3-8 words, matching
     THIS stat's own label (see icon rule above)
   - "label": a real 4-5 word descriptive phrase (a proper line, NOT a vague
     2-3 word heading), NO em dash (e.g. "Serving customers across the globe",
     "Licensed data with IP indemnification")
9. "banner_heading": 3-6 words, a punchy closing statement.
10. "banner_text": 14-22 words, one or two sentences tying the facts together.
11. "banner_decor": 6-12 words describing a SMALL WIDE GROUP of 2-3 related
    objects matching the banner_heading/banner_text's theme. Unlike every
    "icon" field above, this is rendered as a faint translucent wash, mirrored
    at both ends of the closing banner, so describe a short scene rather than
    one centered object. No text, no letters, no numbers.

Required JSON shape:
{{"title_heading": str, "title_subtitle": str,
  "section_kicker": str,
  "steps": [{{"heading": str, "text": str, "icon": str}}, ...],
  "line_chart": {{"title": str, "categories": [str, ...], "values": [number, ...]}},
  "chart_2": {chart_2_shape},
  "stats_top": [{{"icon": str, "number": str, "label": str}}, ...],
  "stats_bottom": [{{"icon": str, "label": str}}, ...],
  "banner_heading": str, "banner_text": str, "banner_decor": str}}
"""


def _label(kind: str, content: str) -> str:
    return f"{kind}: {content}"


def fill_dashboard_content(facts: list[str], key_stat: str, topic: str, card_id: int,
                            client: "LLMClient | None" = None,
                            n_range: tuple[int, int] = N_RANGE) -> tuple[list[dict], dict]:
    """Returns (boxes, chart_data) -- boxes is the filled box_2d/label/type/role
    list (ready for icon-gen/composite/render), chart_data is
    {"line": {...}, "chart_2": {...}}."""
    client = client or LLMClient()
    chart_type = _pick_chart_type(card_id)
    chart_2_item = _CHART_2_PROMPT[chart_type].format(n_slices=N_SLICES)
    chart_2_shape = _CHART_2_SHAPE[chart_type]
    numbered_facts = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user_prompt = USER_PROMPT_TMPL.format(
        topic=topic, key_stat=key_stat, numbered_facts=numbered_facts,
        n_min=n_range[0], n_max=n_range[1],
        chart_2_item=chart_2_item, chart_2_shape=chart_2_shape,
        n_stats_top=N_STATS_TOP, n_stats_bottom=N_STATS_BOTTOM,
    )
    resp = client.chat_json(user_prompt, SYSTEM_PROMPT)
    # the type is picked in code, not trusted from the model's echo -- stamp
    # it directly so apply_dashboard_content can dispatch on it.
    resp["chart_2"]["type"] = chart_type
    return apply_dashboard_content(resp, card_id, n_range)


def apply_dashboard_content(resp: dict, card_id: int,
                             n_range: tuple[int, int] = N_RANGE) -> tuple[list[dict], dict]:
    """Shared box-filling logic for both the LLM response shape (
    fill_dashboard_content) and _demo_card_99_facts.DEMO_CONTENT, which uses
    the identical field shape so it can be smoke-tested without a live LLM
    call."""
    n = len(resp["steps"])
    if not (n_range[0] <= n <= n_range[1]):
        raise ValueError(f"model returned {n} steps, outside allowed range {n_range}: {resp}")
    chart_2 = resp["chart_2"]
    chart_type = chart_2["type"]
    if chart_type == "donut":
        if len(chart_2["slices"]) != N_SLICES:
            raise ValueError(f"model returned {len(chart_2['slices'])} donut slices, "
                              f"expected exactly {N_SLICES}: {resp}")
    elif chart_type == "bar":
        if len(chart_2["categories"]) != len(chart_2["values"]):
            raise ValueError(f"chart_2 bar categories/values length mismatch: {chart_2}")
    elif chart_type == "growth":
        required = ("before_value", "after_value", "before_label", "after_label", "delta_label")
        missing = [k for k in required if k not in chart_2]
        if missing:
            raise ValueError(f"chart_2 growth missing fields {missing}: {chart_2}")
    else:
        raise ValueError(f"unknown chart_2 type {chart_type!r}: {resp}")
    if len(resp["stats_top"]) != N_STATS_TOP:
        raise ValueError(f"model returned {len(resp['stats_top'])} top stats, expected exactly {N_STATS_TOP}: {resp}")
    if len(resp["stats_bottom"]) != N_STATS_BOTTOM:
        raise ValueError(f"model returned {len(resp['stats_bottom'])} bottom stats, "
                          f"expected exactly {N_STATS_BOTTOM}: {resp}")
    line = resp["line_chart"]
    if len(line["categories"]) != len(line["values"]):
        raise ValueError(f"line chart categories/values length mismatch: {line}")

    boxes = dg.generate_dashboard_layout(n)
    by_role = {b["role"]: b for b in boxes}

    by_role["card_badge"]["label"] = _label("heading", f"{card_id:02d}")
    by_role["title_heading"]["label"] = _label("heading", resp["title_heading"])
    by_role["title_subtitle"]["label"] = _label("text", resp["title_subtitle"])
    by_role["section_kicker"]["label"] = _label("subheading", resp["section_kicker"])

    for i, step in enumerate(resp["steps"]):
        by_role[f"step_icon_{i}"]["label"] = _label("icon", step["icon"])
        by_role[f"step_heading_{i}"]["label"] = _label("subheading", step["heading"])
        by_role[f"step_text_{i}"]["label"] = _label("text", step["text"])

    by_role["chart_title_0"]["label"] = _label("subheading", line["title"])
    by_role["graph_0"]["label"] = _label("graph", line["title"])

    by_role["chart_title_1"]["label"] = _label("subheading", chart_2["title"])
    by_role["chart_subtitle_1"]["label"] = _label("text", chart_2["subtitle"])
    by_role["graph_1"]["label"] = _label("graph", chart_2["title"])
    if chart_type == "donut":
        for j, sl in enumerate(chart_2["slices"]):
            by_role[f"legend_label_{j}"]["label"] = _label("text", f"{sl['value']:g}% {sl['label']}")
    else:
        # bar/growth don't need a color-keyed legend -- leave these blank
        # (non-empty label, empty content: skips both the "missing box"
        # placeholder in composite_dashboard.py and its legend-swatch draw).
        for j in range(N_SLICES):
            by_role[f"legend_label_{j}"]["label"] = _label("text", "")

    for k, stat in enumerate(resp["stats_top"]):
        by_role[f"stat_icon_{k}"]["label"] = _label("icon", stat["icon"])
        by_role[f"stat_number_{k}"]["label"] = _label("subheading", stat["number"])
        by_role[f"stat_label_{k}"]["label"] = _label("text", stat["label"])

    for m, stat in enumerate(resp["stats_bottom"]):
        by_role[f"bottom_icon_{m}"]["label"] = _label("icon", stat["icon"])
        by_role[f"bottom_label_{m}"]["label"] = _label("text", stat["label"])

    by_role["banner_heading"]["label"] = _label("subheading", resp["banner_heading"])
    by_role["banner_text"]["label"] = _label("text", resp["banner_text"])
    # Both banner bookends share one description (and, at composite time, one
    # generated image -- the right-hand copy is mirrored), so the panel reads as
    # a symmetric pair rather than two unrelated scenes.
    for side in ("left", "right"):
        by_role[f"banner_decor_{side}"]["label"] = _label("decor", resp["banner_decor"])

    for b in boxes:
        if not b["label"]:
            raise RuntimeError(f"box role {b['role']!r} was never filled")

    chart_data = {"line": line, "chart_2": chart_2}
    return boxes, chart_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--plan", type=Path, default=Path(__file__).parent.parent.parent / "infograph_plan_v3.json")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--chart-out", type=Path, default=None)
    args = ap.parse_args()

    card = load_card_facts(args.card_id, args.plan)
    boxes, chart_data = fill_dashboard_content(card["facts"], card["key_stat"], card["topic"], args.card_id)

    out = args.out or (Path(__file__).parent / f"card_{args.card_id:02d}_dashboard_boxes_filled.json")
    out.write_text(json.dumps(boxes, indent=2))
    chart_out = args.chart_out or (Path(__file__).parent / f"card_{args.card_id:02d}_dashboard_chart_data.json")
    chart_out.write_text(json.dumps(chart_data, indent=2))

    n = sum(1 for b in boxes if b["role"].startswith("step_icon_"))
    print(f"saved {out}  ({len(boxes)} boxes, {n} steps)")
    print(f"saved {chart_out}  {chart_data}")
    for b in boxes:
        print(f"  {b['role']:22s} {b['label']}")


if __name__ == "__main__":
    main()
