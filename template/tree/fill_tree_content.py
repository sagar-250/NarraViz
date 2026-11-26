"""Facts -> branching-milestone-timeline ("tree") template content.

Given a card's facts (topic + facts list + key_stat, the schema used in
infograph_plan_v3.json), asks an LLM to write the title block, N chronological
milestones (N chosen by the model within N_RANGE), each with its own small
set of child call-outs (children_count chosen per-milestone within
CHILD_COUNT_RANGE, since tree_geometry.generate_tree_layout takes an explicit
children_counts list, not one shared count), and a closing banner -- all
traceable to the source facts.

  python fill_tree_content.py --card-id 4
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import LLMClient  # noqa: E402

import tree_geometry as tg  # noqa: E402
from card_facts import load_card_facts  # noqa: E402

# tree_geometry's own supported/verified variant space (see its __main__):
# 2 or 3 top-layer nodes, each with 2 or 3 children.
N_RANGE = (2, 3)
CHILD_COUNT_RANGE = (2, 3)

SYSTEM_PROMPT = (
    "You are a presentation content editor. You transform source facts about "
    "a company into content for a fixed template: a title block, a "
    "horizontal timeline of milestones each branching into a few supporting "
    "call-outs, and a one-line closing banner. Return strict JSON only, no "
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

Every "icon" field below (milestone icons, child icons, banner_icon) MUST
depict the SPECIFIC subject of the heading/text it sits next to, not a
generic decorative symbol -- describe a concrete, physical, easily-drawn
object over an abstract concept word (e.g. describe the phone/app-screen
itself rather than "app icon", describe the building/storefront rather than
"brand icon") -- an abstract concept has no clean line-art rendering and
tends to come out as an unrecognizable blob. Never default to a generic
star, clock, checkmark, trophy, or badge unless the fact this icon sits next
to is literally about that object.

1. "title_heading": 3-7 words, the card's main headline.
2. "title_kicker": 2-3 words, a short category label above the headline
   (e.g. "Capital Allocation").
3. "title_subtitle": 8-12 words, one sentence expanding on the headline.
4. "steps": between {n_min} and {n_max} chronological milestones from the
   facts -- pick the count that best fits how many genuinely distinct,
   dateable milestones the facts support. Each:
   - "icon": a concrete SINGLE-OBJECT description, 3-8 words, for a clean
     outline icon depicting THIS milestone's own subject (see icon rule
     above); it is drawn inside a small circle above the timeline, so it
     must read at about 90px -- never a silhouette, never abstract
   - "event_title": 2-4 words, short phrase (may include a year, e.g.
     "1925: Heat-Avoiding Design")
   - "detail": 3-7 words and AT MOST 40 CHARACTERS, a short supporting fact.
     All step details share one font size taken from the LONGEST of them, so
     a single overlong entry shrinks the text under every milestone. Avoid
     long compound words -- they cannot be split across lines.
   - "children": between {c_min} and {c_max} supporting call-outs that branch
     off THIS milestone -- pick the count that best fits how many distinct
     supporting facts belong under this one milestone. Each:
     - "icon": a concrete SINGLE-OBJECT description, 3-8 words, matching
       THIS child's own subject (see icon rule above); read at about 70px
     - "subheading": 2-4 words, short phrase
     - "text": 4-10 words and AT MOST 48 CHARACTERS, a short supporting fact.
       All children of the SAME milestone share one font size taken from the
       longest of them, so keep siblings comparable in length.
5. "banner_icon": a concrete SINGLE-OBJECT description, 3-8 words, matching
   the banner_heading/banner_text's theme (see icon rule above).
6. "banner_heading": 2-4 words, a punchy closing statement.
7. "banner_text": one SHORT punchy closing line, 5-8 words and AT MOST 42
   CHARACTERS INCLUDING SPACES. This is set very large on a single line, so
   every character over that budget shrinks it. Write a headline, not a
   sentence -- drop filler like "helps to", "in order to", and trailing
   clauses.

Required JSON shape:
{{"title_heading": str, "title_kicker": str, "title_subtitle": str,
  "steps": [{{"icon": str, "event_title": str, "detail": str,
             "children": [{{"icon": str, "subheading": str, "text": str}}, ...]}}, ...],
  "banner_icon": str, "banner_heading": str, "banner_text": str}}
"""


def _label(kind: str, content: str) -> str:
    return f"{kind}: {content}"


#: Character budgets for the group-sized text rows. render_text_tree gives
#: every member of a group ONE font size, taken from its LONGEST member, so
#: a single overlong entry shrinks the whole row -- these mirror
#: fill_timeline_content.py's DETAIL_MAX_CHARS/STAT_LABEL_MAX_CHARS pattern.
DETAIL_MAX_CHARS = 40
CHILD_TEXT_MAX_CHARS = 48
BANNER_TEXT_MAX_CHARS = 42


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


def fill_tree_content(facts: list[str], key_stat: str, topic: str,
                       client: "LLMClient | None" = None,
                       n_range: tuple[int, int] = N_RANGE,
                       child_range: tuple[int, int] = CHILD_COUNT_RANGE) -> list[dict]:
    """Returns the filled box_2d/label/type/role list, ready for icon-gen/
    composite/render. `title_badge`'s numeral is NOT set here -- it's the
    card id, drawn directly by composite_tree.py, same as
    composite_timeline.py's card_number chip."""
    client = client or LLMClient()
    numbered_facts = "\n".join(f"{i+1}. {f}" for i, f in enumerate(facts))
    user_prompt = USER_PROMPT_TMPL.format(
        topic=topic, key_stat=key_stat, numbered_facts=numbered_facts,
        n_min=n_range[0], n_max=n_range[1], c_min=child_range[0], c_max=child_range[1],
    )
    resp = client.chat_json(user_prompt, SYSTEM_PROMPT)

    steps = resp["steps"]
    n = len(steps)
    if not (n_range[0] <= n <= n_range[1]):
        raise ValueError(f"model returned {n} steps, outside allowed range {n_range}: {resp}")
    children_counts = [len(s["children"]) for s in steps]
    for i, k in enumerate(children_counts):
        if not (child_range[0] <= k <= child_range[1]):
            raise ValueError(f"step {i} has {k} children, outside allowed range {child_range}: {resp}")

    boxes = tg.generate_tree_layout(children_counts)
    by_role = {b["role"]: b for b in boxes}

    by_role["title_heading"]["label"] = _label("heading", resp["title_heading"])
    by_role["title_kicker"]["label"] = _label("subheading", resp["title_kicker"])
    by_role["title_subtitle"]["label"] = _label("text", resp["title_subtitle"])

    for i, step in enumerate(steps):
        by_role[f"step_icon_{i}"]["label"] = _label("icon", step["icon"])
        by_role[f"step_title_{i}"]["label"] = _label("subheading", step["event_title"])
        by_role[f"step_text_{i}"]["label"] = _label(
            "text", _clamp_row_text(step["detail"], DETAIL_MAX_CHARS, f"step {i} detail"))

        for j, child in enumerate(step["children"]):
            by_role[f"child_icon_{i}_{j}"]["label"] = _label("icon", child["icon"])
            by_role[f"child_subheading_{i}_{j}"]["label"] = _label("subheading", child["subheading"])
            by_role[f"child_text_{i}_{j}"]["label"] = _label(
                "text", _clamp_row_text(child["text"], CHILD_TEXT_MAX_CHARS,
                                         f"step {i} child {j} text"))

    by_role["banner_icon"]["label"] = _label("icon", resp["banner_icon"])
    by_role["banner_heading"]["label"] = _label("subheading", resp["banner_heading"])
    by_role["banner_text"]["label"] = _label(
        "text", _clamp_row_text(resp["banner_text"], BANNER_TEXT_MAX_CHARS, "banner_text"))

    for b in boxes:
        # type=="marker" boxes (title_badge, step_marker_N, banner_bg) carry no
        # LLM content -- composite_tree draws them directly (the numbered chip,
        # the timeline dots, the banner band). Every non-marker box must be filled.
        if b["type"] != "marker" and not b["label"]:
            raise RuntimeError(f"box role {b['role']!r} was never filled")

    return boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--plan", type=Path, default=Path(__file__).parent.parent.parent / "infograph_plan_v3.json")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    card = load_card_facts(args.card_id, args.plan)
    boxes = fill_tree_content(card["facts"], card["key_stat"], card["topic"])

    out = args.out or (Path(__file__).parent / f"card_{args.card_id:02d}_tree_boxes_filled.json")
    out.write_text(json.dumps(boxes, indent=2))

    n = sum(1 for b in boxes if b["role"].startswith("step_icon_"))
    nc = sum(1 for b in boxes if b["role"].startswith("child_icon_"))
    print(f"saved {out}  ({len(boxes)} boxes, {n} steps, {nc} children)")
    for b in boxes:
        print(f"  {b['role']:22s} {b['label']}")


if __name__ == "__main__":
    main()
