"""Shared helper for loading one card's facts out of infograph_plan_v3.json.
Used by fill_hub_content.py, fill_timeline_content.py, fill_comparison_content.py.
"""
import json
from pathlib import Path


def load_card_facts(card_id: int, plan_path: Path) -> dict:
    data = json.loads(plan_path.read_text())
    for c in data["cards"]:
        if c["card_id"] == card_id:
            return c
    raise KeyError(f"card_id {card_id} not found in {plan_path}")


def card_from_facts_entry(entry: dict) -> dict:
    """Adapt one infographic_pipeline `infographics[]` entry (extraction
    facts.json) into the {topic, key_stat, facts} shape the fill_*_content
    stages consume — no infograph_plan_v3.json involved."""
    return {
        "topic": entry.get("theme", ""),
        "key_stat": entry.get("key_stat", ""),
        "facts": [f["fact"] if isinstance(f, dict) else f for f in entry.get("facts", [])],
        "template": entry.get("template", "hub"),
        # already an LLM-made choice from the design/layout stage that wrote
        # this facts.json -- carried through so a template driver can use it
        # as its own default instead of requiring --design/--color by hand.
        "design": entry.get("design"),
        "color": entry.get("color"),
    }


def load_card_from_facts_json(index: int, facts_json_path: Path) -> dict:
    """Look up one card by its 1-based `infographics[].index` directly in an
    extraction facts.json and adapt it to the {topic, key_stat, facts} shape."""
    data = json.loads(Path(facts_json_path).read_text())
    for e in data["infographics"]:
        if e["index"] == index:
            return card_from_facts_entry(e)
    raise KeyError(f"index {index} not found in {facts_json_path}")
