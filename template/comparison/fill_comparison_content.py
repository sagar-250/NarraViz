"""Facts -> two-column comparison template content.

Given a card's facts (topic + facts list + key_stat, the schema used in
infograph_plan_v3.json), asks an LLM to write the title, two column labels
("X" vs. "Y"), N paired comparison rows (N chosen by the model within
N_RANGE, since comparison_geometry.py's row band supports any row count),
3 KPI stat callouts, one "growth" before/after chart plus two small bar
charts, and a closing banner -- all traceable to the source facts.

  python schnell/fill_comparison_content.py --card-id 3
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import LLMClient  # noqa: E402

import comparison_geometry as cg  # noqa: E402
from card_facts import load_card_facts  # noqa: E402

N_RANGE = (3, 4)
N_STATS = cg.N_STATS
N_BAR_CHARTS = cg.N_CHARTS - 1  # one growth chart + this many bar charts

SYSTEM_PROMPT = (
    "You are a presentation content editor. You transform source facts about "
    "a company into content for a fixed two-column comparison template: a "
    "title, two contrasted column headers each with N paired rows "
    "(icon + short heading + short sentence), a row of 3 KPI stat callouts, "
    "a before/after growth chart plus two small bar charts, and a one-line "
    "closing banner. Return strict JSON only, no prose, no markdown fences."
)

USER_PROMPT_TMPL = """\
Card topic: {topic}
Key stat (the single most important fact): {key_stat}

Source facts (numbered):
{numbered_facts}

Produce content for the two-column comparison template. Every box below is
NARROW -- keep every field within its word budget, not just under it, or it
will get crushed to an illegibly small font. Everything must be traceable to
the source facts, no fabrication.

1. "title_heading": 3-7 words, framed as "X vs. Y" contrasting the two
   columns' subjects.
2. "title_subtitle": 8-12 words, one sentence expanding on the headline.
2b. "title_kicker": 2-4 words, a small eyebrow category label above the
   headline (e.g. "Luxury Travel Trends").
3. "col_left_header": 2-3 words naming the left column's side of the
   comparison (e.g. "Traveler Behaviors").
4. "col_left_icon": a concrete SINGLE-OBJECT icon description for that
   column, 3-8 words, never abstract, never text-in-icon.
5. "col_right_header": 2-3 words naming the right column's side.
6. "col_right_icon": a concrete single-object icon description, 3-8 words.
8. "rows": {n_min}-{n_max} paired comparison points, one PER ROW, contrasting
   the left side against the right side on the same dimension. Each:
   - "left_heading": 2-3 words, title case
   - "left_text": <=8 words, paraphrased from and traceable to the facts
   - "left_icon": a concrete single-object icon description, 3-8 words
   - "right_heading": 2-3 words, title case
   - "right_text": <=8 words, paraphrased from and traceable to the facts
   - "right_icon": a concrete single-object icon description, 3-8 words
9. "stats": EXACTLY {n_stats} KPI callouts, each ONE specific fact. Write
   "number" and "label" FIRST, then derive "icon" from a concrete noun that
   appears in the "label" text you just wrote -- never from the card's
   overall topic, and never reused from a different stat's or row's subject:
    - "number": 1-3 words/tokens, the big stat value (e.g. "$427B", "79%")
    - "label": 3-6 words describing what the number is
    - "icon": a concrete single-object icon description, 3-8 words, built
      from a noun inside THIS "label" -- a viewer shown the icon alone
      (no number/label visible) must be able to point back at this exact
      label, not a different one

ICON RULE (col_left_icon, col_right_icon, left_icon/right_icon, stats[].icon,
banner_icon -- NOT vs_icon, which is drawn as plain text, not generated):
name the most concrete visual noun from the exact fact each
icon illustrates (a named place, object, or action). Do not default to a
generic stock symbol for the broad topic/category (a globe for anything
"global", a mask for anything "culture", a bar chart for anything
"growth") when the icon is meant to represent one specific fact or number --
that generic symbol is almost never what that specific fact is actually
about. Prefer a concrete, physical, easily-drawn object over an abstract
concept word (e.g. describe the phone/app-screen itself rather than "app
icon") -- an abstract concept has no clean line-art rendering and tends to
come out as an unrecognizable blob. Also match the DIRECTION of any trend
named in the fact: a decrease/decline/drop/fall must be described as a
downward arrow or a descending bar/line, never an upward one, and vice
versa for growth/increase/rise. When a row/column heading is an abstract
action or strategy phrase rather than a literal object, do not reach for an
unrelated mechanism or metaphor icon (a traffic light for "flow", a gear
for "process", a server/database for "data" or "personalization") --
instead depict the single most concrete, directly-named real-world subject
in that row/column's own text (a row about tourists/visitors should show a
traveler, not a traffic light).
10. "growth_chart": one before/after growth visual, built from ONE specific
    fact that actually names two values changing over time/stages (see
    CHART RULE below) -- not a generic "growth" theme invented to fit the
    template:
    - "title": 3-6 words describing what's growing, naming the specific
      thing from that fact (not a generic category label)
    - "before_value": NEVER a 4-digit year -- the actual MAGNITUDE that grew,
      INCLUDING whatever short unit symbol the fact itself uses ("$", "B",
      "M", "%") directly attached to the number (e.g. "$240B", not a bare
      "240") so the number is self-interpretable on its own, without relying
      on the chart title for units. A year/time period belongs in
      before_label, not here.
    - "after_value": same rule as before_value -- the magnitude after growth,
      WITH its unit attached (e.g. "$427B"). If the fact only gives a
      percent change plus two time periods, not two magnitudes, invent a
      plausible consistent pair with a unit (e.g. "$100M" -> "$186M" for
      "+86%") rather than putting a year here.
    - "before_label": 1-3 words, the time period/stage before_value is from
      (e.g. "2023")
    - "after_label": 1-3 words, the time period/stage after_value is from
      (e.g. "2028E")
    - "delta_label": short signed change (e.g. "+78%")
11. "bar_charts": EXACTLY {n_bars} entries for the small chart column(s).
    Every entry has a "title" (3-6 words) and is EITHER a bar chart OR, for
    the LAST entry only, a single stat callout -- pick whichever shape the
    fact you're using actually supports. Don't force a weak/degenerate bar
    chart (e.g. several near-identical or made-up-looking bars) onto a fact
    that is really just one number; use the stat shape for that instead.
    - Bar-chart shape (required for every entry except the last), built
      from ONE specific fact that names several comparable entities/values
      (see CHART RULE below):
       - "title": 3-6 words naming the specific entities being compared
         (not a generic category label)
       - "categories" and "values": 2-4 parallel arrays -- short category
         labels (1-3 words each) naming the actual entities from that fact
         (e.g. real city/group/segment names), and their real numeric
         values (plain numbers, no currency symbols or commas)
    - Fact shape (LAST entry only, use when no remaining fact cleanly
      supplies 2+ comparable values for a bar chart -- including facts
      that are qualitative or don't reduce to one clean number either):
       - "title": 3-6 words, a short caption for the callout
       - "fact": ONE specific fact, written as a short sentence, plus an
         icon derived from a concrete noun in that sentence (see ICON RULE
         above): {{"text": str, "icon": str}}
          - "text": <=10 words, one specific sentence/point from the facts
            (a number if the fact has one, e.g. "43% travel during
            off-peak periods" -- but does NOT need one; a purely
            qualitative point, e.g. "Amsterdam modernized visitor
            infrastructure", is equally valid here)
          - "icon": a concrete single-object icon description, 3-8 words,
            built from a noun inside THIS "text"

CHART RULE (growth_chart, bar_charts): every title, category label, and
value must come from a fact that literally states it or a number close
enough to count as "reasonably estimated" from one -- never invent
placeholder categories (e.g. "Category A/B/C") or round numbers with no
basis in the facts just to fill the chart shape. If no single fact cleanly
supplies enough distinct values for a chart, pick the fact that comes
closest rather than blending two unrelated facts into one invented chart.
If growth_chart already used a fact's entities/numbers, do not stretch that
same fact into a bar_chart by substituting in an entity or number it never
stated -- pick a different fact for the bar_chart instead.
12. "banner_icon": a concrete single-object icon description, 3-8 words
    (see ICON RULE above -- tie it to the specific closing point, not a
    generic "connected world" symbol).
13. "banner_heading": 2-4 words, a punchy closing statement.
14. "banner_text": 10-14 words, one sentence tying the facts together.
15. "side_decor_left" and "side_decor_right": two DIFFERENT wide decorative
    scenes for the top-left and top-right corners (each rendered large then
    knocked back to a faint translucent wash). Each 6-12 words describing a
    loose group of related objects evoking the card's topic (e.g. left "a faint
    globe with an airplane and dotted travel routes", right "a luxury resort
    with palm trees beside calm water"). NOT a single icon. No text, no letters.

Required JSON shape:
{{"title_heading": str, "title_subtitle": str, "title_kicker": str,
  "side_decor_left": str, "side_decor_right": str,
  "col_left_header": str, "col_left_icon": str,
  "col_right_header": str, "col_right_icon": str,
  "rows": [{{"left_heading": str, "left_text": str, "left_icon": str,
             "right_heading": str, "right_text": str, "right_icon": str}}, ...],
  "stats": [{{"number": str, "label": str, "icon": str}}, ...],
  "growth_chart": {{"title": str, "before_value": str, "after_value": str,
                     "before_label": str, "after_label": str, "delta_label": str}},
  "bar_charts": [{{"title": str, "categories": [str, ...], "values": [number, ...]}}, ...
                 -- the LAST entry may instead be
                 {{"title": str, "fact": {{"text": str, "icon": str}}}}],
  "banner_icon": str, "banner_heading": str, "banner_text": str}}
"""


def _label(kind: str, content: str) -> str:
    return f"{kind}: {content}"


def fill_comparison_content(facts: list[str], key_stat: str, topic: str,
                             client: "LLMClient | None" = None,
                             n_range: tuple[int, int] = N_RANGE,
                             max_attempts: int = 3) -> tuple[list[dict], dict]:
    """Returns (boxes, chart_data) -- boxes is the filled box_2d/label/type/role
    list (ready for icon-gen/composite/render), chart_data is
    {"growth": {...}, "bars": [{"title","categories","values"}, ...]}.

    Retries the LLM call on a malformed response (missing/wrong-shaped
    field) -- smaller models occasionally drop a key under this prompt's
    length, and a fresh sample is far cheaper than failing the whole
    pipeline over one bad JSON blob."""
    client = client or LLMClient()
    last_err: Exception | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return _fill_once(facts, key_stat, topic, client, n_range)
        except (KeyError, ValueError) as e:
            last_err = e
            print(f"[fill] attempt {attempt}/{max_attempts} got malformed response ({e!r}), retrying" if attempt < max_attempts else f"[fill] attempt {attempt}/{max_attempts} failed ({e!r}), giving up")
    raise last_err


def _fill_once(facts: list[str], key_stat: str, topic: str, client: "LLMClient",
                n_range: tuple[int, int]) -> tuple[list[dict], dict]:
    numbered_facts = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user_prompt = USER_PROMPT_TMPL.format(
        topic=topic, key_stat=key_stat, numbered_facts=numbered_facts,
        n_min=n_range[0], n_max=n_range[1], n_stats=N_STATS, n_bars=N_BAR_CHARTS,
    )
    resp = client.chat_json(user_prompt, SYSTEM_PROMPT)

    n = len(resp["rows"])
    if not (n_range[0] <= n <= n_range[1]):
        raise ValueError(f"model returned {n} rows, outside allowed range {n_range}: {resp}")
    if len(resp["stats"]) > N_STATS:
        resp["stats"] = resp["stats"][:N_STATS]
    if len(resp["stats"]) != N_STATS:
        raise ValueError(f"model returned too few stats ({len(resp['stats'])} < {N_STATS}): {resp}")
    # tolerate the model returning MORE bar charts than the layout has slots (a
    # frequent gpt-4.1-nano habit) -- keep the first N_BAR_CHARTS and only fail
    # when there are too FEW to fill the slots. The "last entry may be a fact"
    # check below still runs on the trimmed list.
    if len(resp["bar_charts"]) > N_BAR_CHARTS:
        resp["bar_charts"] = resp["bar_charts"][:N_BAR_CHARTS]
    if len(resp["bar_charts"]) != N_BAR_CHARTS:
        raise ValueError(f"model returned too few bar charts "
                         f"({len(resp['bar_charts'])} < {N_BAR_CHARTS}): {resp}")
    for i, bc in enumerate(resp["bar_charts"]):
        if "fact" in bc:
            if i != len(resp["bar_charts"]) - 1:
                raise ValueError(f"only the last bar_charts entry may be a fact callout: {resp['bar_charts']}")
            if not all(k in bc["fact"] for k in ("text", "icon")):
                raise ValueError(f"fact callout missing text/icon: {bc}")
        elif len(bc.get("categories", [])) != len(bc.get("values", [])):
            raise ValueError(f"bar chart categories/values length mismatch: {bc}")

    boxes = cg.generate_comparison_layout(n)
    by_role = {b["role"]: b for b in boxes}

    by_role["title_heading"]["label"] = _label("heading", resp["title_heading"])
    by_role["title_subtitle"]["label"] = _label("text", resp["title_subtitle"])
    by_role["title_kicker"]["label"] = _label("subheading", resp.get("title_kicker", ""))
    by_role["side_decor_left"]["label"] = _label("decor", resp["side_decor_left"])
    by_role["side_decor_right"]["label"] = _label("decor", resp["side_decor_right"])
    by_role["col_left_header"]["label"] = _label("subheading", resp["col_left_header"])
    by_role["col_left_icon"]["label"] = _label("icon", resp["col_left_icon"])
    by_role["col_right_header"]["label"] = _label("subheading", resp["col_right_header"])
    by_role["col_right_icon"]["label"] = _label("icon", resp["col_right_icon"])
    # vs_icon is drawn as plain text by composite_comparison.py, not
    # generated -- "letters VS, bold condensed lettering" is exactly the
    # kind of text-in-icon request diffusion renders unreliably (it has
    # come out as "LOVE"), and it's always the same two letters anyway.
    by_role["vs_icon"]["label"] = _label("icon", "VS (rendered as text, not generated)")

    for i, row in enumerate(resp["rows"]):
        by_role[f"left_row_marker_{i}"]["label"] = _label("icon", "small dot marker")
        by_role[f"left_row_heading_{i}"]["label"] = _label("subheading", row["left_heading"])
        by_role[f"left_row_text_{i}"]["label"] = _label("text", row["left_text"])
        by_role[f"left_row_icon_{i}"]["label"] = _label("icon", row["left_icon"])
        by_role[f"right_row_heading_{i}"]["label"] = _label("subheading", row["right_heading"])
        by_role[f"right_row_text_{i}"]["label"] = _label("text", row["right_text"])
        by_role[f"right_row_icon_{i}"]["label"] = _label("icon", row["right_icon"])

    for j, stat in enumerate(resp["stats"]):
        by_role[f"stat_icon_{j}"]["label"] = _label("icon", stat["icon"])
        by_role[f"stat_number_{j}"]["label"] = _label("subheading", stat["number"])
        by_role[f"stat_label_{j}"]["label"] = _label("text", stat["label"])

    growth = resp["growth_chart"]
    by_role["chart_title_0"]["label"] = _label("subheading", growth["title"])
    by_role["graph_0"]["label"] = _label("graph", growth["title"])
    for k, bc in enumerate(resp["bar_charts"], start=1):
        by_role[f"chart_title_{k}"]["label"] = _label("subheading", bc["title"])
        if "fact" in bc:
            fact = bc["fact"]
            sub = cg.chart_fact_sub_boxes(by_role[f"graph_{k}"]["box_2d"])
            boxes.append({"box_2d": sub["icon"], "label": _label("icon", fact["icon"]),
                          "type": "icon", "role": f"chart_fact_icon_{k}"})
            boxes.append({"box_2d": sub["text"], "label": _label("text", fact["text"]),
                          "type": "text", "role": f"chart_fact_text_{k}"})
            # marks this graph slot as fact-rendered, so composite_comparison.py
            # skips pasting a chart image here and draws the sub-boxes above
            # instead -- see chart_fact_icon_k/chart_fact_text_k.
            by_role[f"graph_{k}"]["label"] = _label("fact_graph", bc["title"])
        else:
            by_role[f"graph_{k}"]["label"] = _label("graph", bc["title"])

    by_role["banner_icon"]["label"] = _label("icon", resp["banner_icon"])
    by_role["banner_heading"]["label"] = _label("subheading", resp["banner_heading"])
    by_role["banner_text"]["label"] = _label("text", resp["banner_text"])

    for b in boxes:
        if not b["label"]:
            raise RuntimeError(f"box role {b['role']!r} was never filled")

    chart_data = {"growth": growth, "bars": resp["bar_charts"]}
    return boxes, chart_data


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--plan", type=Path, default=Path(__file__).parent.parent.parent / "infograph_plan_v3.json")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--chart-out", type=Path, default=None)
    args = ap.parse_args()

    card = load_card_facts(args.card_id, args.plan)
    boxes, chart_data = fill_comparison_content(card["facts"], card["key_stat"], card["topic"])

    out = args.out or (Path(__file__).parent / f"card_{args.card_id:02d}_comparison_boxes_filled.json")
    out.write_text(json.dumps(boxes, indent=2))
    chart_out = args.chart_out or (Path(__file__).parent / f"card_{args.card_id:02d}_comparison_chart_data.json")
    chart_out.write_text(json.dumps(chart_data, indent=2))

    n = sum(1 for b in boxes if b["role"].startswith("left_row_marker_"))
    print(f"saved {out}  ({len(boxes)} boxes, {n} rows)")
    print(f"saved {chart_out}  {chart_data}")
    for b in boxes:
        print(f"  {b['role']:22s} {b['label']}")


if __name__ == "__main__":
    main()
