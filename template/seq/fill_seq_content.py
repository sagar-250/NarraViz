"""Facts -> boustrophedon numbered-cycle ("seq") template content.

Given a card's facts (topic + facts list + key_stat, the same schema
fill_hub_content.py consumes), asks an LLM to write the header block (kicker +
heading + subtitle + header photo scene), N sequential numbered nodes (icon +
short title + short caption, ordered as a natural progression through the
facts) and the footer takeaway block (heading + paragraph + two photo scenes).
N is chosen by the model within N_RANGE since seq_geometry.py's node rows
support any N in that range.

  python schnell/seq/fill_seq_content.py   # runs the standalone literary demo
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from llm_client import LLMClient  # noqa: E402

import seq_geometry as sg  # noqa: E402
import _demo_seq_facts as facts  # noqa: E402

N_RANGE = sg.N_RANGE

SYSTEM_PROMPT = (
    "You are a presentation content editor. You transform source narrative "
    "beats into content for a fixed numbered-cycle template: a header block "
    "(kicker + heading + subtitle + photo), N sequential numbered nodes "
    "arranged in a boustrophedon loop (each a number badge + icon + short "
    "title + short caption), and a footer quote block (heading + paragraph "
    "+ two photos). Return strict JSON only, no prose, no markdown fences."
)

USER_PROMPT_TMPL = """\
Card topic: {topic}
Key fact (the single most important fact): {key_stat}

Source facts (numbered):
{numbered_facts}

Produce content for the seq template -- a header block, {n_min}-{n_max}
sequential numbered nodes arranged in a boustrophedon loop, and a footer
takeaway block. Everything must be traceable to the source facts above, no
fabrication.

1. "title_kicker": 3-6 words, eyebrow line above the heading.
2. "title_heading": 4-10 words, the card's main title.
3. "title_subtitle": 8-16 words, subtitle beneath the heading.
4. "header_photo": a concrete photographic SCENE description, 4-10 words,
   evoking the card's overall subject (derive it from the facts).
5. "nodes": {n_min}-{n_max} numbered highlights, one PER NODE, ordered as a
   natural PROGRESSION through the facts (chronological, cause->effect, or
   step-by-step -- pick the ordering the facts best support; if you merge/
   split facts, keep a coherent sequence). Each:
   - "icon": concrete SINGLE-OBJECT icon description, 3-8 words, never
     abstract, never text-in-icon
   - "heading": 2-4 words, title case
   - "text": <=12 words, a short caption paraphrased from and traceable to
     that fact
6. "footer_heading": 3-7 words, a closing takeaway label.
7. "footer_text": 15-35 words, a short closing paragraph tying the facts
   together.
8. "footer_photos": exactly 2 concrete photographic SCENE descriptions,
   3-8 words each, derived from the facts.

Required JSON shape:
{{"title_kicker": str, "title_heading": str, "title_subtitle": str,
  "header_photo": str,
  "nodes": [{{"icon": str, "heading": str, "text": str}}, ...],
  "footer_heading": str, "footer_text": str, "footer_photos": [str, str]}}
"""


def _label(kind: str, content: str) -> str:
    return f"{kind}: {content}"


def fill_seq_content(facts: list[str], key_stat: str, topic: str,
                      client: "LLMClient | None" = None,
                      n_range: tuple[int, int] = N_RANGE) -> list[dict]:
    client = client or LLMClient()
    numbered_facts = "\n".join(f"{i + 1}. {f}" for i, f in enumerate(facts))
    user_prompt = USER_PROMPT_TMPL.format(
        topic=topic, key_stat=key_stat, numbered_facts=numbered_facts,
        n_min=n_range[0], n_max=n_range[1],
    )
    resp = client.chat_json(user_prompt, SYSTEM_PROMPT)

    n = len(resp["nodes"])
    if not (n_range[0] <= n <= n_range[1]):
        raise ValueError(f"model returned {n} nodes, outside allowed range {n_range}: {resp}")
    if len(resp["footer_photos"]) != 2:
        raise ValueError(f"model returned {len(resp['footer_photos'])} footer_photos, expected 2: {resp}")

    boxes = sg.generate_seq_layout(n)
    by_role = {b["role"]: b for b in boxes}

    by_role["title_kicker"]["label"] = _label("subheading", resp["title_kicker"])
    by_role["title_heading"]["label"] = _label("heading", resp["title_heading"])
    by_role["title_subtitle"]["label"] = _label("subheading", resp["title_subtitle"])
    by_role["header_photo"]["label"] = _label("photo", resp["header_photo"])

    for i, node in enumerate(resp["nodes"]):
        by_role[f"node_badge_{i}"]["label"] = _label("subheading", f"{i + 1:02d}")
        by_role[f"node_icon_{i}"]["label"] = _label("icon", node["icon"])
        by_role[f"node_subheading_{i}"]["label"] = _label("subheading", node["heading"])
        by_role[f"node_text_{i}"]["label"] = _label("text", node["text"])

    by_role["footer_heading"]["label"] = _label("subheading", resp["footer_heading"])
    by_role["footer_text"]["label"] = _label("text", resp["footer_text"])
    by_role["footer_photo_left"]["label"] = _label("photo", resp["footer_photos"][0])
    by_role["footer_photo_right"]["label"] = _label("photo", resp["footer_photos"][1])

    for b in boxes:
        if not b["label"]:
            raise RuntimeError(f"box role {b['role']!r} was never filled")

    return boxes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    # demo: feed the standalone literary beats in as the facts list (KICKER
    # stands in as the headline key_stat), exercising the same facts-driven
    # path the end-to-end pipeline uses.
    boxes = fill_seq_content(facts.BEATS, facts.KICKER, facts.TOPIC)

    out = args.out or (Path(__file__).parent / "card_seq_boxes_filled.json")
    out.write_text(json.dumps(boxes, indent=2))

    n = sum(1 for b in boxes if b["role"].startswith("node_badge_"))
    print(f"saved {out}  ({len(boxes)} boxes, {n} nodes)")
    for b in boxes:
        print(f"  {b['role']:22s} {b['label']}")


if __name__ == "__main__":
    main()
