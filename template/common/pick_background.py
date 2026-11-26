"""VLM background picker.

Shows the labeled contact sheet of pre-generated translucent backgrounds
(backgrounds/gptimage_variants/colors/_contact_sheet.png -- 5 designs x 4
colors, each cell labeled "<design_name> / <color>") to a vision model and
asks it to pick the cell whose mood best fits a card's topic.

  python schnell/pick_background.py --card-id 4
"""
import argparse
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from llm_client import LLMClient  # noqa: E402

CONTACT_SHEET = Path(__file__).parent.parent.parent / "backgrounds/gptimage_variants/colors/_contact_sheet.png"

# design_name -> numeric filename prefix, confirmed against actual files in
# backgrounds/gptimage_variants/colors/
DESIGN_NUM = {
    "ribbon_flow": "01",
    "confetti_sparkle": "04",
    "marble_ink_wash": "05",
    "origami_fold": "06",
    "constellation_mesh": "09",
}
COLORS = {"navy", "emerald", "burgundy", "charcoal"}

SYSTEM_PROMPT = (
    "You are a visual design assistant. You are shown a contact sheet: a grid "
    "of background thumbnails, each labeled below it as '<design_name> / "
    "<color>'. Choose exactly one cell whose mood/style best fits the given "
    "card topic. Respond with strict JSON only, no prose, no markdown fences: "
    '{"design_name": "<one of ribbon_flow|confetti_sparkle|marble_ink_wash|'
    'origami_fold|constellation_mesh>", "color": "<one of navy|emerald|'
    'burgundy|charcoal>", "reason": "<short reason>"}'
)


def _parse_json_maybe_fenced(raw: str) -> dict:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
    return json.loads(raw)


def pick_background(topic: str, mood_hint: str = "",
                     contact_sheet_path: Path = CONTACT_SHEET,
                     client: "LLMClient | None" = None) -> Path:
    client = client or LLMClient()
    b64 = base64.b64encode(contact_sheet_path.read_bytes()).decode()
    user_prompt = f"Card topic: {topic}. {mood_hint}\nPick the best design/color."
    raw = client.chat_with_images(
        user_prompt, [b64], SYSTEM_PROMPT,
        response_format={"type": "json_object"},
    )
    data = _parse_json_maybe_fenced(raw)
    design, color = data["design_name"], data["color"]
    if design not in DESIGN_NUM or color not in COLORS:
        raise ValueError(f"unrecognized pick: {data}")
    path = contact_sheet_path.parent / f"{DESIGN_NUM[design]}_{design}__{color}.png"
    if not path.exists():
        raise FileNotFoundError(f"mapped file missing: {path}")
    print(f"picked {design} / {color} -> {path}  (reason: {data.get('reason', '')!r})")
    return path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--card-id", type=int, required=True)
    ap.add_argument("--plan", type=Path, default=Path(__file__).parent.parent.parent / "infograph_plan_v3.json")
    args = ap.parse_args()

    data = json.loads(args.plan.read_text())
    card = next(c for c in data["cards"] if c["card_id"] == args.card_id)
    pick_background(card["topic"])


if __name__ == "__main__":
    main()
