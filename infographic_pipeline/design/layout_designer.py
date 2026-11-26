"""Layout design stage: turns finalized fact cards (from planner.py or planner_v2.py)
into a structured visual-design brief for downstream infographic rendering.

Consumes ANY planner output shaped like {"cards": [{"topic", "facts", "key_stat"?}]}
and produces one JSON layout spec: a global design system plus one populated section
per card, each built around a LAYOUT ARCHETYPE (hub-spoke, timeline, comparison,
dashboard, process flow, editorial), plus a hero/cover section introducing the deck.

Output: <set_dir>/layout_design.json
"""
from __future__ import annotations

import concurrent.futures
import json
import re
from pathlib import Path

_LAYOUT_SYS = (
    "You are a senior infographic/layout designer. You produce a premium, professional "
    "visual system whose genre and tone fit the SOURCE CONTENT — this could be an investor "
    "deck, a news article, a narrative/story explainer, a research paper figure, a how-to "
    "guide, or anything else; you infer the right fit from the facts rather than assuming "
    "one house style. You populate a FIXED structural template using only the facts given "
    "to you — you do not invent new sections, do not omit any field that has supporting "
    "facts, and you never fabricate numbers or claims beyond what's provided. For every "
    "element you also assign exactly one representation mode (ICON, VISUAL, TEXT, or "
    "DATA-VIZ) so the designer never has to guess how to render it."
)

_MODE_KEY = """MODE KEY (assign exactly one per element):
  ICON     = single minimal line/glyph icon (concept, no data)
  VISUAL   = supporting illustration or diagram (chart, sparkline, curve, connector)
  TEXT     = remains as typed words only (no graphic)
  DATA-VIZ = numeric value rendered visually (KPI figure, %, trend arrow)

RULE OF THUMB:
  - Concepts → ICON
  - Numbers & trends → DATA-VIZ
  - Explanations, context, nuance → TEXT
  - Relationships & flow → VISUAL connectors
  - Never illustrate something that reads clearer as text."""

# Assigned by the global call so a deck doesn't collapse into the same skeleton
# recolored per card. Each has its own field shape and rendering language below.
ARCHETYPES: dict[str, dict[str, str]] = {
    "hub_spoke": {
        "name": "Hub & spoke",
        "when": "A single concept/entity with several roughly co-equal, non-sequential "
                "facets or components (e.g. a product's feature set, an org's pillars).",
        "fields": "central_visual (anchor + pillars), kpi_callouts, charts",
    },
    "timeline": {
        "name": "Timeline",
        "when": "Facts anchored to distinct points/periods in time — history, roadmap, "
                "quarter-over-quarter progression, a sequence of dated milestones.",
        "fields": "timeline_events[] (period, label, detail), kpi_callouts, charts",
    },
    "comparison": {
        "name": "Comparison / split",
        "when": "Facts naturally fall into two contrasting groups — before/after, "
                "this-vs-that, bull-vs-bear, risk-vs-mitigation, us-vs-market.",
        "fields": "comparison (left_label, right_label, left_items[], right_items[]), kpi_callouts",
    },
    "dashboard": {
        "name": "Big-number dashboard",
        "when": "The card is dominated by one standout headline metric plus several "
                "supporting numbers — earnings, usage stats, a scorecard.",
        "fields": "hero_stat (value, label, context), kpi_callouts, charts",
    },
    "process_flow": {
        "name": "Process flow",
        "when": "Facts describe an ordered procedure, pipeline, or cycle a reader "
                "would follow step by step (not just dated events).",
        "fields": "process_flow (flow_type, stages[]), kpi_callouts",
    },
    "editorial": {
        "name": "Editorial / narrative",
        "when": "The card is mostly qualitative — context, nuance, risk narrative, "
                "legal/regulatory color — with few or no standalone numbers.",
        "fields": "pull_quote, marginal_notes[] (label, detail), kpi_callouts (if any numbers)",
    },
}

_ARCHETYPE_KEY = "\n".join(
    f"  {aid} — {a['name']}: use when {a['when']}\n      fields: {a['fields']}"
    for aid, a in ARCHETYPES.items()
)


def _content_type_lines(content_type: str | None, style_reference: str | None) -> list[str]:
    """Shared genre/style steer lines for both the global and per-card prompts."""
    lines: list[str] = []
    if content_type:
        lines.append(f"Content type: {content_type}")
    else:
        lines.append(
            "Content type: NOT specified — infer the best-fitting genre from the facts "
            "(e.g. investor/financial deck, news article explainer, narrative/story piece, "
            "research paper figure, how-to/process guide, etc.)."
        )
    if style_reference:
        lines.append(f"Visual language reference: {style_reference}")
    else:
        lines.append(
            "Visual language reference: NOT specified — choose a visual language that suits "
            "the inferred content type (e.g. a research paper figure should read as clinical "
            "and precise, not glossy corporate; a story/article piece can be warmer and more "
            "illustrative; a financial deck should be crisp and data-forward). Do not default "
            "to a corporate/investor-deck look unless the content is actually financial/corporate."
        )
    return lines


# ── Phase A — global design system + per-card archetype assignment (one call) ─

def _design_global_system(
    cards: list[dict],
    doc_names: list[str],
    llm_client,
    aspect_ratio: str,
    style_reference: str | None,
    content_type: str | None,
    max_tokens: int = 1800,
) -> tuple[dict, list[str]]:
    """One LLM call → (a) the global design system for the whole deck, and (b) a
    layout archetype assignment per card. This is the ONLY call that decides style
    tokens AND archetypes — per-card calls run independently afterwards, so only a
    call that sees every card at once can prevent them all picking the same shape."""
    lines = [
        f"Source documents: {', '.join(doc_names)}",
        f"Target aspect ratio: {aspect_ratio}",
        *_content_type_lines(content_type, style_reference),
        "",
        f"This infographic has {len(cards)} cards, whose topics are:",
    ]
    for i, card in enumerate(cards):
        line = f"  {i + 1:02d}. {card['topic']}"
        if card.get("key_stat"):
            line += f"  (key stat: {card['key_stat']})"
        lines.append(line)

    lines += [
        "",
        "Design ONE global visual system for the whole deck (it is one cohesive deck, "
        "not per-card styles), AND assign each card a LAYOUT ARCHETYPE — the shape its "
        "content will be built around. Options:",
        _ARCHETYPE_KEY,
        "",
        "Archetype assignment rules:",
        "- Judge each card's archetype from its topic/key_stat ALONE — pick whichever "
        "archetype the underlying facts most naturally fall into, don't force-fit.",
        "- Actively diversify: do not assign the same archetype to more than half the "
        "cards. If several cards could plausibly be 'hub_spoke' (the generic default), "
        "prefer a more specific archetype (timeline/comparison/dashboard/process_flow/"
        "editorial) for at least some of them so the deck doesn't read as one skeleton "
        "recolored per card.",
        "- 'hub_spoke' should be the fallback for cards that truly are just a list of "
        "co-equal facets, not the default first choice.",
        "- 'editorial' is a big-pull-quote treatment — use it on AT MOST ONE card in the "
        "whole deck. A deck with two or more large quote banners reads as text-heavy and "
        "repetitive, not varied. If more than one card is quote-worthy, pick only the "
        "single best fit and give the others a data-driven archetype instead.",
        "",
        "Return JSON with exactly these fields:",
        "  inferred_content_type: the genre you judged this to be",
        "  aspect_ratio, visual_language_reference, background, design_tone",
        "  must_avoid: [list of things the visuals should avoid]",
        "  typography: {display_font, body_font} — consider an elegant SERIF display font "
        "paired with a clean sans body font for a premium editorial contrast (not mandatory; "
        "an all-sans system is also fine for a more technical/clinical genre)",
        "  color_system: {max_accent_colors, accents: [...], neutrals: [...]}",
        "  consistency_rule: one sentence enforcing shared corner-radius, shadow depth, "
        "spacing scale, and icon stroke weight across all cards",
        "  card_archetypes: [one archetype id per card, in the SAME ORDER as the "
        f"topics listed above — must be a list of exactly {len(cards)} strings, each "
        f"one of {list(ARCHETYPES.keys())}]",
        "",
        'Return JSON: {"design_system": { ...fields above except card_archetypes... }, '
        '"card_archetypes": [...]}',
    ]
    result = llm_client.chat_json("\n".join(lines), _LAYOUT_SYS, max_tokens=max_tokens)
    design_system = result.get("design_system", result)
    archetypes = result.get("card_archetypes") or []
    valid = list(ARCHETYPES.keys())
    cleaned = [a if a in valid else "hub_spoke" for a in archetypes]
    while len(cleaned) < len(cards):
        cleaned.append("hub_spoke")
    cleaned = cleaned[: len(cards)]

    # Enforce "at most one editorial per deck" in code too, in case the model over-assigns it.
    editorial_idxs = [i for i, a in enumerate(cleaned) if a == "editorial"]
    for i in editorial_idxs[1:]:
        cleaned[i] = "hub_spoke"

    return design_system, cleaned


# Per-archetype primary-structure field spec, illustration_modes elements, and a
# "why this shape" nudge, so each archetype reads differently rather than swapping
# field names on the same hub-and-spoke shape.
_ARCHETYPE_FIELD_SPEC: dict[str, dict[str, str]] = {
    "hub_spoke": {
        "field": (
            "- central_visual: {anchor {type: ICON|VISUAL, concept}, pillars[] each with "
            "{title (3-6 words), description (a TIGHT, COHERENT phrase — roughly 5-6 words "
            "that reads sensibly together, not a bag of keywords — keep the specific "
            "name/number, drop filler), icon_concept}, connector_style (pick ONE: "
            "'curved-lines' or 'dotted-orbit')}"
        ),
        "modes": "central_anchor, pillars",
        "nudge": "Render as a center emblem — either a raised dimensional podium with thin "
                 "curved connector lines to each pillar, OR a soft-glow pill/circle with pillars "
                 "evenly spaced on a thin DOTTED ORBIT RING around it (pick whichever "
                 "connector_style is set) — with gradient-filled icons for every pillar (not "
                 "flat single-color line icons). Use this archetype ONLY because these facets "
                 "are genuinely co-equal and non-sequential.",
    },
    "timeline": {
        "field": (
            "- timeline_events[]: 3-8 entries, each {period (a short date/phase label e.g. "
            "'2013'/'Q4 FY24' — OR, if this is a named sequence rather than dated events, a "
            "short category name), label (3-6 words), detail (a TIGHT, COHERENT phrase — "
            "roughly 5-6 words that reads sensibly together, not a bag of keywords — with "
            "the specific number/name), sort_key (INTEGER used to order the events — for a "
            "dated event use YYYYMM, e.g. Dec 2020 → 202012, Q4 FY24 → 202411, a fiscal-year "
            "range like 'FY2023' → use its end date; for a named/categorical sequence with no "
            "real date, just use its intended display order 1, 2, 3...)}. You do NOT need to "
            "list entries in order yourself — they will be sorted by sort_key automatically, so "
            "focus on getting sort_key right for every entry."
        ),
        "modes": "timeline_events",
        "nudge": "If 5 or fewer events: render as ONE flowing curve/arrow across the card "
                 "(rising if the values trend up, like a growth-momentum line) with dated nodes "
                 "floating along it. If 6+ events (e.g. a named list of drivers/products rather "
                 "than dated milestones): render as a lighter-weight ROW OF COLOR-CODED DOTS on "
                 "a thin line, bold label above each dot and short caption below (no per-node "
                 "icons needed at this density). Either way — NOT a radial hub, NOT a plain "
                 "labels underneath. The curve itself is the unifying visual spine of the card.",
    },
    "comparison": {
        "field": (
            "- comparison: {left_label (2-4 words), right_label (2-4 words), "
            "left_items[] each {title, detail (≤10 words)}, right_items[] each "
            "{title, detail (≤10 words)}} — 2-4 items per side"
        ),
        "modes": "comparison_left, comparison_right",
        "nudge": "Render as a two-column split (or a vs.-style divider) with left_label and "
                 "right_label as column headers — NOT a radial hub. The contrast between the "
                 "two sides is the organizing idea.",
    },
    "dashboard": {
        "field": (
            "- hero_stat: {value (the single most important number on this card, rendered "
            "large and prominent — noticeably bigger than the kpi_callouts, not gigantic), "
            "label (≤4 words), context (≤10 words)}"
        ),
        "modes": "hero_stat",
        "nudge": "Render hero_stat as a clear visual anchor — bigger and bolder than the "
                 "kpi_callouts (roughly 2-3x their type size), with kpi_callouts as smaller "
                 "supporting tiles around it in a grid — NOT a radial hub. Keep it proportionate "
                 "to the card: a headline figure, not a giant character stretching most of the "
                 "card's height. Scale/magnitude is the organizing idea.",
    },
    "process_flow": {
        "field": (
            "- process_flow: {flow_type (linear|cyclical|funnel), stages[] each "
            "{label (2-5 words), caption (≤6 words)}, loops_back (bool)}. HARD CAP: 3-6 "
            "stages. If the underlying process has more steps than that, merge adjacent minor "
            "steps into a combined stage rather than listing every one — a single row of 8-10+ "
            "tiny circles is illegible, not thorough."
        ),
        "modes": "process_nodes",
        "nudge": "Render as numbered/arrowed stages a reader follows in order (or a loop, if "
                 "cyclical) — NOT a radial hub. Sequence/procedure is the organizing idea.",
    },
    "editorial": {
        "field": (
            "- pull_quote: a striking single sentence (≤16 words) synthesized FROM the facts "
            "below (not invented) that captures the card's core point — a modest accent, "
            "NOT the card's dominant element\n"
            "- marginal_notes[]: 3-5 short supporting notes, each {label (2-4 words), "
            "detail (≤12 words)}"
        ),
        "modes": "pull_quote, marginal_notes",
        "nudge": "Render as an editorial/magazine layout: the pull_quote is a SMALL accent "
                 "(roughly 10-15% of card height, one line, moderate type size — like a "
                 "magazine pull-quote in the margin, not a hero headline), with marginal_notes "
                 "doing most of the informational work below/beside it — NOT a radial hub, NOT "
                 "stat-card-heavy, and the quote must NOT dominate the card.",
    },
}


_ARCHETYPE_PRIMARY_KEY_EXAMPLE: dict[str, str] = {
    "hub_spoke": '"central_visual": {...}',
    "timeline": '"timeline_events": [...]',
    "comparison": '"comparison": {...}',
    "dashboard": '"hero_stat": {...}',
    "process_flow": '"process_flow": {...}',
    "editorial": '"pull_quote": "...", "marginal_notes": [...]',
}


# ── Phase B — per-card section (one call each, style-agnostic) ────────────────

def _design_card_section(
    card: dict,
    index: int,
    doc_names: list[str],
    llm_client,
    content_type: str | None,
    archetype: str = "hub_spoke",
    max_tokens: int = 3000,
) -> dict:
    """One LLM call → the populated layout section for a SINGLE card, built around
    the LAYOUT ARCHETYPE assigned to it by the global call. No style tokens or
    archetype choice here (both decided upstream), so these calls are independent
    and safe to run in parallel."""
    spec = _ARCHETYPE_FIELD_SPEC.get(archetype, _ARCHETYPE_FIELD_SPEC["hub_spoke"])
    steer = (f"Content type: {content_type}." if content_type
             else "Content type: inferred from the facts.")
    lines = [
        f"Source documents: {', '.join(doc_names)}",
        steer,
        "This card is part of a cohesive multi-card deck; keep representation choices "
        "restrained and consistent with a single professional design system.",
        "",
        f"CARD — \"{card['topic']}\"",
        f"Assigned layout archetype: {archetype} — {spec['nudge']}",
    ]
    if card.get("key_stat"):
        lines.append(f"Key stat: {card['key_stat']}")
    for j, fact in enumerate(card.get("facts", [])):
        lines.append(f"  [{j + 1}] {fact}")

    n_facts = len(card.get("facts", []))
    lines += [
        "",
        "════════════════════════════════════════════════════════════════",
        "SECTION FIELDS (use these EXACT JSON key names; do not rename or wrap them)",
        "════════════════════════════════════════════════════════════════",
        "- header: {eyebrow, main_title, subtitle, intro (OPTIONAL, ONE short line ≤12 words; "
        "omit if the subtitle already conveys it — do not repeat)}  "
        "(do NOT set section_number — it is assigned by the pipeline)",
        spec["field"] + "  (this is this card's PRIMARY structure — populate it fully)",
        "- kpi_callouts: a row of standalone stat cards for the card's punchiest STANDALONE "
        "numbers (%, $ figures, counts, rankings) that are NOT already the hero_stat/timeline/"
        "comparison items above. Each: {value (e.g. '$8.6T', '72%', 'No. 1'), label (≤4 words), "
        "icon_concept}. Include whenever such numbers remain. HARD CAP: at most 6 kpi_callouts. "
        "If more than 6 standalone numbers remain, select the 6 most important for individual "
        "treatment and either route the rest into a chart (if they form a series), fold them "
        "into the primary structure's items, or drop the least important ones entirely — a "
        "grid of 10-15+ same-size KPIs is repetitive clutter, not richness, even if every "
        "number is real.",
        "- charts: [] of small data-visualisations for facts that form a SERIES or comparison "
        "(a trend over years, a before/after, a breakdown) not already covered by the primary "
        "structure above. Each: {type (line|bar|step|donut|delta), title, unit, points[] each "
        "{label, value}}. Omit if no fact forms a series. Prefer a REAL chart over another "
        "floating KPI number whenever the facts support one: a 2-3 segment SHARE/BREAKDOWN OF "
        "A TOTAL → donut (color-match each segment to an external callout label with its value "
        "and %); a multi-period progression (3+ points) → step or bar with the value labeled "
        "directly on/above each point or bar (not just axis ticks); components that sum to a "
        "total each period → a stacked bar with each segment's own value baked in; EXACTLY 2 "
        "points (a before/after or two-year comparison) → 'bar' (two bars side by side) or "
        "'delta' (two big numbers joined by an arrow with the computed change called out, e.g. "
        "'10 → 22, +120%') — NEVER 'line' or 'step' for only 2 points, since that implies a "
        "continuous multi-sample trend that doesn't exist in the data. NEVER invent a donut/"
        "share chart for a plain qualitative list of contributing factors/categories just "
        "because it has 3+ items — if the source facts don't state an actual proportion, "
        "percentage, or count for EACH item, there is no real breakdown to chart. An equal-"
        "split placeholder (giving every segment the same made-up value/share) is fabricated "
        "data and is forbidden; represent that list as plain items in the primary structure or "
        "as icon labels instead. Every chart point's value must be an ACTUAL number/%/count "
        "taken from the facts — if a fact only states a qualitative direction with no measured "
        "amount (e.g. 'X rose while Y fell', with no figures given), do NOT chart it as "
        "bar/donut/step/line/delta, since those all imply a plotted height or magnitude and "
        "there is none to plot; state that relationship as a plain phrase in the primary "
        "structure or narrative instead.",
        "- narrative_panel: {headline, body (ONE short sentence, ≤25 words — a takeaway, not a "
        "recap of the facts above), placement (footer_band|sidebar|callout_box)}",
        "- illustration_modes: the representation mode (see MODE KEY) for every populated "
        f"element — titles, {spec['modes']}, kpi_callouts, charts, narrative",
        "- grid_zoning: a precise %height/%width band breakdown (not pixels) of the WHOLE "
        "canvas, top-to-bottom, that a compositor could follow directly. Requirements: "
        "(1) ONE zone must be the clear visual anchor, sized visibly larger than any other "
        "zone (e.g. a dashboard's hero_stat zone, a hub_spoke's center emblem, a timeline's "
        "curve band) — avoid four-or-five equal-height bands that read as a monotonous "
        "stack; (2) match the shape to the PRIMARY structure (a timeline runs one wide "
        "horizontal band, not a vertical stack; a comparison runs two side-by-side columns "
        "split down the middle, not stacked rows; a dashboard gives hero_stat 20-30% of the "
        "canvas) — do not default to the generic 'header/central/kpi/narrative' equal stack "
        "if the archetype implies a different shape; (3) reserve a consistent margin band "
        "(roughly 5-8% of width/height) around the whole card — nothing touches the edge; "
        "(4) let at least one zone break the grid asymmetrically (e.g. the header offset "
        "left while a chart bleeds right, or a KPI row inset rather than full-width) rather "
        "than centering everything — perfect symmetry reads as static and template-y, not "
        "premium; (5) name any deliberate empty/whitespace zones explicitly (e.g. '15% right "
        "margin: open whitespace') so the renderer doesn't fill them with invented content — "
        "BUT deliberate whitespace means a MARGIN or GUTTER at most ~10-15% of canvas height/"
        "width, never a large dead void inside the content area itself; if this card's "
        "element count is low, do not leave a big empty gap between them — either size the "
        "existing elements up (larger type, larger icons/quote, a bigger decorative non-data "
        "motif filling that region) so the content mass fills the frame, or tighten "
        "grid_zoning so zones sit adjacent with no gap larger than a normal gutter; (6) keep "
        "LEFT and RIGHT margins roughly EQUAL — if the primary structure doesn't naturally "
        "span the full canvas width, scale it up to fill the width or add a matching "
        "decorative (non-data) element on the sparser side, rather than leaving content "
        "hugging one edge while the other edge is a bare empty strip. Any such decorative "
        "element must span the SAME vertical extent as the content column beside it — flush "
        "with the same top and bottom edges, sitting directly adjacent to whatever zone comes "
        "next below it — never a decorative photo/illustration that stops partway down the "
        "canvas and leaves a bare gap between its bottom edge and the next zone.",
        "",
        _MODE_KEY,
        "",
        "Rules:",
        f"- This card has {n_facts} facts. REPRESENT them richly: aim to surface roughly "
        f"{max(4, n_facts - 2)}-{n_facts} distinct facts across the primary structure, "
        "kpi_callouts, charts, and the narrative combined. Do NOT collapse the card down to "
        "just 3-4 items and drop the rest — that loses information. It is fine to MERGE "
        "near-duplicate facts, but keep distinct facts (especially specific numbers, "
        "rankings, and named examples).",
        "- Every item's description/detail must carry the SPECIFIC fact (named examples, "
        "numbers), not a generic paraphrase.",
        "- ROUTE numbers to visuals, not prose: standalone stats → kpi_callouts (or hero_stat "
        "if this is a dashboard card); a series or comparison → charts; concepts/qualitative "
        "points → the primary structure's items. This keeps the card information-rich WITHOUT "
        "clutter, because numbers read as compact cards/charts.",
        "- KEEP COPY TERSE BUT COHERENT. This is a visual, not an article: use short phrases "
        "(roughly 5-6 words), not full sentences — but every phrase must still read as a "
        "sensible chunk a reader can parse at a glance, NOT a string of disconnected keywords. "
        "E.g. \"cuts onboarding time by 40%\" is TERSE AND COHERENT; \"onboarding time 40% "
        "reduction efficiency\" is keyword soup — avoid the latter. Every number/name should "
        "read off a stat, chart, or a tight item label — minimise running prose. The reader "
        "should scan, not read paragraphs.",
        "- Keep it clean and scannable: generous whitespace, clear zones. Favour more short "
        "KPI/chart elements over long text.",
        "- VISUAL HIERARCHY: not every element is equally important. Pick ONE element as the "
        "card's dominant focal point — the primary structure's anchor, hero stat, or biggest "
        "chart — and keep everything else (KPIs, secondary charts, narrative) visibly smaller "
        "and quieter in grid_zoning, so the eye has one clear entry point instead of landing "
        "on a wall of equal-sized tiles.",
        "- COMPOSITION: favour asymmetric, layered arrangements over centered, evenly-spaced "
        "grids of identical boxes — offset elements, vary zone sizes, let one element bleed "
        "toward an edge. Keep a consistent outer margin (~5-8%) and even internal gutters "
        "between zones so nothing touches the frame or overlaps another element. Separate "
        "zones with thin hairline rules or plain whitespace rather than heavy drop-shadowed "
        "boxes around every element — reserve a bordered/soft-background box for ONE grouped "
        "element at most (e.g. a small chart panel), not the whole card. If the extraction "
        "yields more distinct items than can be shown with a clear hierarchy (roughly 8+), "
        "give the strongest 3-5 prominent individual treatment and fold the remainder into "
        "ONE compact grouped box — a light, thin-bordered container holding small icon+label "
        "pairs arranged 2-3 per row — rather than rendering everything at equal size; a "
        "crowded card of same-weight tiles reads as cluttered, not information-rich.",
        "- NO ORPHANS: never place a single secondary element (one lone KPI, one lone chart) "
        "isolated in an empty corner or floating disconnected from the rest of the content — "
        "anchor it directly adjacent to (touching or immediately below/beside) the primary "
        "structure or another element block so the card reads as one composed group, not "
        "scattered pieces.",
        "- Every field must be grounded in this card's own facts — do not invent titles, numbers, "
        "or claims not present above.",
        "- Every number written into hero_stat/kpi_callouts/charts/items must match the fact's "
        "exact notation — powers of ten as '10^N' (never flattened to a plain digit string like "
        "'1014'), units and % signs kept, decimals/commas unchanged.",
        "- This card MUST have header + the primary structure above (fully populated) + "
        "narrative_panel + illustration_modes + grid_zoning, plus kpi_callouts and/or charts "
        "whenever facts include numbers not already placed.",
        "- Do NOT choose fonts, colors, or palette anywhere — those are set globally for the deck.",
        "- Do NOT switch archetypes or add a different primary structure than the one assigned.",
        "",
        "Return a flat JSON object with the exact keys above (primary structure field name "
        "depends on the assigned archetype), e.g.: "
        '{"header": {...}, ' + _ARCHETYPE_PRIMARY_KEY_EXAMPLE.get(archetype, '"central_visual": {...}') +
        ', "kpi_callouts": [...], "charts": [...], "narrative_panel": {...}, '
        '"illustration_modes": {...}, "grid_zoning": "..."}',
    ]
    result = llm_client.chat_json("\n".join(lines), _LAYOUT_SYS, max_tokens=max_tokens)
    return _drop_fabricated_charts(result, card)


def _fallback_section(card: dict) -> dict:
    """Minimal section used if a card's LLM call fails, so the deck stays complete."""
    return {
        "header": {
            "eyebrow": card.get("topic", ""),
            "main_title": card.get("topic", ""),
            "subtitle": "",
            "intro": "",
        },
        "narrative_panel": {"headline": card.get("topic", ""), "body": "", "placement": "footer_band"},
        "illustration_modes": {},
        "grid_zoning": "header 0-20%, narrative 20-100%",
    }


_DEFAULT_DESIGN_SYSTEM = {
    "inferred_content_type": "unknown",
    "aspect_ratio": "16:9",
    "visual_language_reference": "clean minimal editorial",
    "background": "clean white",
    "design_tone": "minimal, professional",
    "must_avoid": ["clipart", "clutter", "cartoon art"],
    "typography": {"display_font": "sans-serif display", "body_font": "sans-serif body"},
    "color_system": {"max_accent_colors": 2, "accents": [], "neutrals": []},
    "consistency_rule": "Shared corner-radius, shadow depth, spacing scale, and icon stroke weight across all cards.",
}


_NUMERIC_TOKEN_RE = re.compile(r"\d[\d,.]*\+?%?")


def _numeric_tokens(text: str) -> set[str]:
    return {t.rstrip(".,") for t in _NUMERIC_TOKEN_RE.findall(text or "")}


def _numeric_cores(text: str) -> set[str]:
    """Like _numeric_tokens but strips %/+/$/x decoration down to the bare digits,
    so "50%+" and "50" are recognised as the same underlying number instead of
    comparing as unequal strings."""
    return {re.sub(r"[^\d.]", "", t).rstrip(".") for t in _numeric_tokens(text)}


def _primary_structure_numeric_tokens(section: dict) -> set[str]:
    """Every numeric token already spoken for by this card's PRIMARY structure. The
    LLM's "not already covered" instruction is advisory only and can't be trusted
    alone (seen in practice: a timeline entry "10 to 22 brands in 10 years" also
    re-appeared as a standalone "22" KPI callout on the same card)."""
    tokens: set[str] = set()
    for p in (section.get("central_visual") or {}).get("pillars", []) or []:
        tokens |= _numeric_tokens(p.get("description", ""))
    for e in section.get("timeline_events", []) or []:
        tokens |= _numeric_tokens(e.get("detail", ""))
    comp = section.get("comparison") or {}
    for i in (comp.get("left_items", []) or []) + (comp.get("right_items", []) or []):
        tokens |= _numeric_tokens(i.get("detail", ""))
    hero = section.get("hero_stat") or {}
    if hero.get("value"):
        tokens |= _numeric_tokens(str(hero["value"])) | _numeric_tokens(hero.get("context", ""))
    for s in (section.get("process_flow") or {}).get("stages", []) or []:
        tokens |= _numeric_tokens(s.get("caption", ""))
    for n in section.get("marginal_notes", []) or []:
        tokens |= _numeric_tokens(n.get("detail", ""))
    if section.get("pull_quote"):
        tokens |= _numeric_tokens(section["pull_quote"])
    return tokens


def _dedupe_secondary_numbers(section: dict) -> dict:
    """Hard guard: drop any kpi_callout whose value was already stated by the
    primary structure above — a bare number re-stating a fact is pure redundancy.

    Charts get a lighter version of the same check: a chart is normally a
    distinct visual treatment that adds value even when ONE of its numbers
    echoes something already stated in passing. But if EVERY number the chart
    plots is already covered by the primary structure (e.g. hero_stat), the
    chart isn't showing any new information at all — it's the same single fact
    re-drawn as a second, bigger visual (seen in practice: a hero_stat "50%+
    reduction" duplicated as a "0 → 50" delta chart of that exact same figure).
    That's pure redundancy, not a distinct treatment, so such charts are
    dropped too."""
    covered = {core for t in _primary_structure_numeric_tokens(section)
               for core in _numeric_cores(t)}
    if not covered:
        return section

    kpis = section.get("kpi_callouts", []) or []
    kept_kpis = [k for k in kpis if not (_numeric_cores(str(k.get("value", ""))) & covered)]

    charts = section.get("charts", []) or []
    kept_charts = []
    for c in charts:
        points = c.get("points", []) or []
        chart_tokens: set[str] = set()
        for p in points:
            chart_tokens |= _numeric_cores(str(p.get("value", "")))
        # "0" is almost always a structural baseline (a before/placebo/none point in
        # a delta or bar), not a measured fact in its own right — ignore it when
        # judging whether the chart contributes anything new over the primary
        # structure, so a chart of e.g. "0 -> 50" doesn't survive purely because
        # of that baseline zero when the 50 alone already duplicates the hero_stat.
        informative_tokens = chart_tokens - {"0"}
        if informative_tokens and informative_tokens <= covered:
            print(f"  [warn] dropping redundant chart '{c.get('title', '')}': every "
                  f"non-baseline value ({sorted(informative_tokens)}) is already stated "
                  "by the primary structure — no new information over the hero stat/pillars")
            continue
        kept_charts.append(c)

    if len(kept_kpis) == len(kpis) and len(kept_charts) == len(charts):
        return section

    new_section = dict(section)
    new_section["kpi_callouts"] = kept_kpis
    new_section["charts"] = kept_charts
    return new_section


_MAGNITUDE_CHART_TYPES = {"bar", "donut", "step", "line", "delta"}


def _drop_fabricated_charts(section: dict, card: dict) -> dict:
    """Hard guard against two ways a chart ends up showing data that was never in
    the source facts:

    1. All points share one identical placeholder value (e.g. an N-way "share"/
       donut where every segment got 1/1/1/1/1, rendered downstream as an equal
       20%/20%/.../20% split) — a plain qualitative list of contributing
       factors with no stated proportions, turned into a fabricated breakdown.

    2. A magnitude-implying chart type (bar/donut/step/line/delta — anything
       whose visual encodes a plotted height, arc, or big number) whose points
       carry no actual number at all, only a qualitative direction like
       "higher"/"lower" or an arrow. The image model can't draw a bar without
       *some* height, so it invents a precise-looking number to fill the gap —
       fabricated data via the rendering step rather than the layout JSON.
    """
    charts = section.get("charts", []) or []
    if not charts:
        return section

    kept = []
    for c in charts:
        points = c.get("points", []) or []
        values = [str(p.get("value", "")).strip().lower() for p in points]
        ctype = c.get("type", "bar")

        if len(values) >= 2 and len(set(values)) == 1:
            print(f"  [warn] dropping fabricated chart '{c.get('title', '')}' on "
                  f"card '{card.get('topic', '')}': all {len(values)} points share "
                  f"identical value {values[0]!r} — no real proportion in source facts")
            continue

        if ctype in _MAGNITUDE_CHART_TYPES and values and not any(
            any(ch.isdigit() for ch in v) for v in values
        ):
            print(f"  [warn] dropping fabricated chart '{c.get('title', '')}' on "
                  f"card '{card.get('topic', '')}': type '{ctype}' has no numeric "
                  f"values ({values}) — rendering it would force an invented magnitude")
            continue

        kept.append(c)

    if len(kept) == len(charts):
        return section

    new_section = dict(section)
    new_section["charts"] = kept
    return new_section


def _compose_subject_prompt(section: dict) -> str:
    """Deterministically build the image prompt's SUBJECT from the structured layout
    fields, so the prompt is a strict SUPERSET of the layout data — every pillar
    (title + description), KPI (value + label), chart point, and the narrative appear
    verbatim. Nothing is left to a separate summarization step that could drop facts.
    (The shared global style descriptor is appended separately by the orchestrator.)"""
    section = _dedupe_secondary_numbers(section)
    h = section.get("header", {}) or {}
    grid = section.get("grid_zoning", "")
    parts: list[str] = []

    opener = "A single flat infographic panel, read as one finished design."
    if grid:
        opener += (f" Arrange elements top-to-bottom roughly as: {grid} (this is spatial "
                   "guidance for placement ONLY — do NOT draw these zone names or percentages "
                   "as text).")
    opener += (" GOLDEN RULE: only text that appears inside \"double quotes\" anywhere in this "
               "brief is real card copy meant to be lettered on the canvas. Every zone name, "
               "percentage, and ALL-CAPS structural marker in this brief (including the ones "
               "just used above, e.g. \"Header\", \"Hero Stat\", \"KPI Callouts Grid\") is "
               "placement guidance for you the illustrator, not content — it must never be "
               "drawn, written, or lettered anywhere on the card, including as a margin label, "
               "wireframe annotation, or section tag.")
    parts.append(opener)

    section_no = h.get("section_number", "")
    hdr = "HEADER: "
    if section_no:
        hdr += (f"a small bold colored square/circle number badge \"{section_no}\" anchoring "
                f"the top-left corner (a compact accent, not oversized), then ")
    hdr += f"the large main title \"{h.get('main_title', '')}\""
    if h.get("eyebrow"):
        hdr += f", with a small all-caps eyebrow label \"{h['eyebrow']}\" directly beside the badge"
    if h.get("subtitle"):
        hdr += f", subtitle \"{h['subtitle']}\""
    if h.get("intro"):
        hdr += f", intro line \"{h['intro']}\""
    parts.append(hdr + " — render this text crisply and legibly.")

    # Exactly one of these primary-structure blocks populates per card, driven by
    # the archetype assigned upstream.
    cv = section.get("central_visual") or {}
    pillars = cv.get("pillars", []) or []
    if pillars:
        anchor = (cv.get("anchor") or {}).get("concept", "the central concept")
        connector = cv.get("connector_style", "curved-lines")
        if connector == "dotted-orbit":
            rig = (f"a soft-glow center pill/circle representing {anchor}, with {len(pillars)} "
                   "pillar icons evenly spaced on a thin DOTTED ORBIT RING around it (no solid "
                   "spoke lines)")
        else:
            rig = (f"a raised, dimensional center emblem/podium representing {anchor} (not a "
                   f"flat outlined circle), connected by thin curved lines to {len(pillars)} "
                   "labeled pillars")
        seg = (f"CENTRAL EMBLEM WITH RADIATING ICONS: {rig}, each pillar a soft gradient-filled "
               "icon (not a flat single-color line icon) with its title and a short caption — ")
        seg += "; ".join(
            f"\"{p.get('title', '')}\" (icon: {p.get('icon_concept', 'simple line icon')}) — "
            f"{p.get('description', '')}"
            for p in pillars
        )
        parts.append(seg + ".")

    events = section.get("timeline_events", []) or []
    if events:
        # The LLM can't be trusted to list entries in order itself (seen in practice
        # — e.g. "Jun 2022" listed after two "Mar 2024" entries), so sort by the
        # numeric sort_key it supplies instead of relying on JSON array order.
        def _sort_key(item: tuple[int, dict]) -> tuple[float, int]:
            idx, e = item
            try:
                return (float(e.get("sort_key")), idx)
            except (TypeError, ValueError):
                return (float(idx), idx)
        events = [e for _, e in sorted(enumerate(events), key=_sort_key)]
        if len(events) >= 6:
            seg = (f"COLOR-CODED DOT SEQUENCE: a thin line with {len(events)} evenly-spaced "
                   "colored dot markers (no per-dot icons), each with a bold color-matched label "
                   "above and a short caption below — ")
            seg += "; ".join(
                f"\"{e.get('period', '')}\" / \"{e.get('label', '')}\" — {e.get('detail', '')}"
                for e in events
            )
            parts.append(seg + ". This is a lightweight list-on-a-line, NOT a hub-and-spoke.")
        else:
            seg = (f"FLOWING GROWTH-CURVE TIMELINE: one continuous curved arrow/line sweeping "
                   f"across the card as its unifying visual spine (rising toward the upper right "
                   f"if the underlying values trend up), with {len(events)} dated nodes floating "
                   "along it in order, labels alternating above/below to avoid stacking — ")
            seg += "; ".join(
                f"\"{e.get('period', '')}\": \"{e.get('label', '')}\" — {e.get('detail', '')}"
                for e in events
            )
            parts.append(seg + ". This is NOT a hub-and-spoke and NOT a flat straight ruler "
                                "line — the curve's motion is part of the visual story.")

    comp = section.get("comparison") or {}
    left_items, right_items = comp.get("left_items", []) or [], comp.get("right_items", []) or []
    if left_items or right_items:
        left_lbl = comp.get("left_label", "Left")
        right_lbl = comp.get("right_label", "Right")
        seg = (f"TWO-COLUMN COMPARISON SPLIT with a visible center divider: left column headed "
               f"\"{left_lbl}\" containing — ")
        seg += "; ".join(f"\"{i.get('title', '')}\" — {i.get('detail', '')}" for i in left_items)
        seg += f". Right column headed \"{right_lbl}\" containing — "
        seg += "; ".join(f"\"{i.get('title', '')}\" — {i.get('detail', '')}" for i in right_items)
        parts.append(seg + ". This is NOT a hub-and-spoke — the left/right contrast must read at a glance.")

    hero = section.get("hero_stat") or {}
    if hero.get("value"):
        parts.append(
            f"HERO METRIC: one standout figure \"{hero['value']}\" labeled "
            f"\"{hero.get('label', '')}\" with context \"{hero.get('context', '')}\", rendered "
            "clearly larger and bolder than the supporting KPI numbers (roughly 2-3x their type "
            "size — a confident headline figure, NOT a giant character spanning most of the "
            "card's height) so it reads as the anchor without overwhelming the card — smaller "
            "supporting stats sit around it, not around a hub. This is NOT a hub-and-spoke."
        )

    pf = section.get("process_flow") or {}
    if pf.get("stages"):
        n_stages = len(pf["stages"])
        stages = " → ".join(
            f"\"{s.get('label', '')}\" ({s.get('caption', '')})" for s in pf["stages"]
        )
        if pf.get("flow_type") == "cyclical":
            parts.append(f"PROCESS FLOW rendered as a looping cycle the reader follows in order: "
                         f"{stages}. This is NOT a hub-and-spoke — the sequence/direction must be visible.")
        elif pf.get("flow_type") == "funnel":
            parts.append(f"PROCESS FLOW rendered as a narrowing funnel the reader follows in order: "
                         f"{stages}. This is NOT a hub-and-spoke — the sequence/direction must be visible.")
        elif n_stages > 6:
            parts.append(
                f"PROCESS FLOW rendered as {n_stages} numbered circular stage badges in sequence, "
                "each its own accent color from the palette (colors progressing stage-to-stage), "
                "with a small icon inside each badge and its label+caption set beside it; a soft "
                "gradient color ribbon flows behind/through the badges connecting them end-to-end "
                "(not plain straight arrows). DO NOT cram all of these into one horizontal line — "
                "at this count that reads as tiny cramped bubbles. Instead WRAP the sequence into "
                "2-3 shorter rows (e.g. left-to-right then down and right-to-left snake-style, or "
                "stacked rows), each row still connected by the gradient ribbon, so every badge "
                "stays large enough to read clearly: "
                f"{stages}. This is NOT a hub-and-spoke — the sequence/direction must be visible."
            )
        else:
            parts.append(
                f"PROCESS FLOW rendered as {n_stages} numbered circular stage badges in "
                "sequence, each its own accent color from the palette (colors progressing "
                "stage-to-stage), with a small icon inside each badge and its label+caption set "
                "beside it; a soft gradient color ribbon flows behind/through the badges "
                "connecting them end-to-end (not plain straight arrows) so the sequence reads as "
                f"one continuous shape: {stages}. This is NOT a hub-and-spoke — the sequence/"
                "direction must be visible."
            )

    quote = section.get("pull_quote", "")
    notes = section.get("marginal_notes", []) or []
    if quote:
        seg = (f"EDITORIAL PULL-QUOTE, a SMALL one-line accent occupying roughly 10-15% of the "
               f"card's height (moderate type size, like a magazine margin quote — it must NOT "
               f"be the card's dominant element or fill a large colored band): \"{quote}\".")
        if notes:
            seg += (" The marginal_notes below/beside it carry MOST of the card's informational "
                     "weight, each its own small readable block — ")
            seg += "; ".join(f"\"{n.get('label', '')}\": {n.get('detail', '')}" for n in notes)
            seg += "."
        parts.append(seg + " This is NOT a hub-and-spoke and NOT stat-card-heavy — typography "
                            "and whitespace carry this card, minimal iconography.")

    kpis = section.get("kpi_callouts", []) or []
    if kpis:
        size = "small supporting" if hero.get("value") else "bold"
        seg = (f"A ROW/CLUSTER OF {len(kpis)} {size.upper()} KPI STAT CALLOUTS (floating, NOT "
               "boxed in individual bordered rectangles — separate them with whitespace or a "
               "thin connector line instead), each a number with a label and small gradient "
               "icon — ")
        seg += "; ".join(
            f"\"{k.get('value', '')}\" ({k.get('label', '')}, icon: {k.get('icon_concept', 'icon')})"
            for k in kpis
        )
        parts.append(seg + ".")

    for c in (section.get("charts", []) or []):
        chart_points = c.get("points", []) or []
        pts = ", ".join(f"{p.get('label', '')}={p.get('value', '')}" for p in chart_points)
        unit = f" ({c['unit']})" if c.get("unit") else ""
        ctype = c.get("type", "bar")

        # A 2-point fact must never render as a continuous line/step — that implies
        # interpolated data that was never in the source facts. Overrides the LLM's
        # chosen type regardless of what it picked.
        if len(chart_points) == 2 and ctype in ("line", "step"):
            ctype = "delta"

        if ctype == "delta":
            a, b = chart_points[0], chart_points[1]
            parts.append(
                f"A BEFORE/AFTER DELTA CALLOUT titled \"{c.get('title', '')}\"{unit}: two large "
                f"numbers joined by an arrow — \"{a.get('value', '')}\" ({a.get('label', '')}) "
                f"→ \"{b.get('value', '')}\" ({b.get('label', '')}) — with the computed change "
                "called out between them (e.g. a +N or +N% badge). Render ONLY these two values; "
                "no axes, no chart line, and no intermediate/interpolated points — there is no "
                "data between them."
            )
            continue

        if ctype == "donut":
            style_note = ("Render as a donut/ring chart with each segment in its own accent "
                           "color, and an EXTERNAL callout label beside the ring for each segment "
                           "(color-matched dot + value + % + short label) — do not rely on a "
                           "tiny in-ring legend.")
        elif ctype == "step":
            style_note = ("Render as a step/growth line with a soft gradient-filled area under "
                           "the line, and the value labeled directly at each step point (not "
                           "just on the axis). Plot ONLY the given points — do not add any "
                           "interpolated points between them.")
        elif ctype == "bar" and len(chart_points) == 2:
            style_note = ("Render as exactly two bars side by side (not connected by any line), "
                           "each labeled with its value directly above it.")
        else:
            style_note = "Label each bar/point's value directly on or above it, not just on the axis."
        parts.append(
            f"A {ctype} chart titled \"{c.get('title', '')}\"{unit} plotting: {pts}. {style_note}"
        )

    npnl = section.get("narrative_panel") or {}
    if npnl.get("body") or npnl.get("headline"):
        placement = npnl.get("placement", "footer_band")
        if placement == "footer_band":
            parts.append(
                f"A NARRATIVE PANEL (footer_band): a full-width band along the card's bottom "
                f"edge with the headline treated as a bold, colored, punchy takeaway phrase "
                f"\"{npnl.get('headline', '')}\" (not a plain gray heading), and smaller "
                f"supporting body text \"{npnl.get('body', '')}\" beside or below it."
            )
        else:
            parts.append(
                f"A NARRATIVE PANEL ({placement}) with headline \"{npnl.get('headline', '')}\" and "
                f"body text \"{npnl.get('body', '')}\"."
            )

    parts.append(
        "Render EVERY number, percentage, dollar figure, ranking, year, and named example above "
        "exactly as written, as legible text. Concepts as gradient-filled icons, numbers as bold "
        "figures / charts / floating stat callouts, context as short text. Clean, scannable, "
        "generous whitespace — dense with facts, not decoration, and not boxed into a grid of "
        "identical bordered rectangles. IMPORTANT: the structural markers used above (e.g. "
        "HEADER, CENTRAL EMBLEM WITH RADIATING ICONS, FLOWING GROWTH-CURVE TIMELINE, TWO-COLUMN "
        "COMPARISON SPLIT, DOMINANT HERO METRIC, PROCESS FLOW, EDITORIAL PULL-QUOTE, KPI STAT "
        "CALLOUTS, NARRATIVE PANEL) and any percentage zone ranges are layout instructions — do "
        "NOT render them as visible titles or labels on the image; only the actual content in "
        "quotes should appear as text. DATA INTEGRITY RULE: the elements listed above are the "
        "COMPLETE set of facts for this card — do not invent, add, or infer any additional chart, "
        "graph, donut, bar, percentage breakdown, extra KPI number, or icon-labeled stat that "
        "isn't explicitly described above, even to fill empty space or balance the layout. This "
        "also means: do NOT re-draw a number that already appears inside a pillar/timeline/"
        "comparison item's text as a SEPARATE standalone stat tile, badge, or chart elsewhere on "
        "the card — a number stated once, inline, is enough; duplicating it as its own callout "
        "is redundant clutter, not richness, even though the figure itself is real. If there is "
        "leftover space, use plain whitespace or a decorative (non-data) illustration — never "
        "fabricate a new statistic or dataset, and never restate an already-shown figure as a "
        "second, separate visual element."
    )
    return " ".join(parts)


# ── Hero/cover card — a deck-level title card built AFTER all cards exist ─────

def _section_content_digest(sec: dict) -> str:
    """Flatten a finished card's populated fields (whichever primary structure,
    plus kpi_callouts/charts/narrative) into one grounded fact list, so the hero
    call has the SAME kind of specific, numeric, named material to draw its
    insight from that the card itself was built from — never just its header."""
    bits: list[str] = []
    cv = sec.get("central_visual") or {}
    for p in cv.get("pillars", []) or []:
        bits.append(f"{p.get('title', '')}: {p.get('description', '')}")
    for e in sec.get("timeline_events", []) or []:
        bits.append(f"{e.get('period', '')} {e.get('label', '')}: {e.get('detail', '')}")
    comp = sec.get("comparison") or {}
    for i in (comp.get("left_items", []) or []) + (comp.get("right_items", []) or []):
        bits.append(f"{i.get('title', '')}: {i.get('detail', '')}")
    hero = sec.get("hero_stat") or {}
    if hero.get("value"):
        bits.append(f"{hero['value']} {hero.get('label', '')} ({hero.get('context', '')})")
    for s in (sec.get("process_flow") or {}).get("stages", []) or []:
        bits.append(f"{s.get('label', '')}: {s.get('caption', '')}")
    if sec.get("pull_quote"):
        bits.append(f"quote: {sec['pull_quote']}")
    for n in sec.get("marginal_notes", []) or []:
        bits.append(f"{n.get('label', '')}: {n.get('detail', '')}")
    for k in sec.get("kpi_callouts", []) or []:
        bits.append(f"{k.get('value', '')} {k.get('label', '')}")
    for c in sec.get("charts", []) or []:
        pts = ", ".join(f"{p.get('label', '')}={p.get('value', '')}" for p in c.get("points", []) or [])
        bits.append(f"{c.get('title', '')}: {pts}")
    npnl = sec.get("narrative_panel") or {}
    if npnl.get("body"):
        bits.append(f"takeaway: {npnl.get('headline', '')} — {npnl['body']}")
    return " | ".join(bits)


def _design_hero_cover(
    sections: list[dict],
    doc_names: list[str],
    llm_client,
    content_type: str | None,
    max_tokens: int = 1500,
) -> dict:
    """One LLM call → the cover/hero card that introduces the whole deck. Runs
    AFTER Phase B so it can draw on the cards' actual finished facts (kpi values,
    hero stats, chart points, narrative takeaways — via _section_content_digest),
    the same grounded-in-facts contract _design_card_section uses, rather than
    writing generic 'what you'll learn' marketing copy. Produces one title-page
    card whose per-card entries are each that card's single biggest INSIGHT."""
    lines = [
        f"Source documents: {', '.join(doc_names)}",
        (f"Content type: {content_type}." if content_type else
         "Content type: inferred from the facts."),
        "",
        f"This deck has {len(sections)} content cards. For each, here is its title "
        "and the grounded facts already built into it:",
    ]
    for i, sec in enumerate(sections):
        h = sec.get("header", {}) or {}
        digest = _section_content_digest(sec)
        lines.append(f"\n  CARD {i + 1:02d} — \"{h.get('main_title', '')}\"")
        if h.get("subtitle"):
            lines.append(f"    subtitle: {h['subtitle']}")
        lines.append(f"    facts: {digest or '(no additional facts captured)'}")

    lines += [
        "",
        "Design ONE cover/hero card that introduces this deck as a whole — its title "
        "page, read BEFORE the content cards.",
        "",
        "Return JSON with exactly these fields:",
        "  deck_title: the whole deck's overall title (NOT one card's title), ≤8 words — make "
        "it CATCHY: a punchy magazine-cover or news-headline hook, not a dry report title. "
        "Favour a bold claim, a striking number, or a curiosity hook drawn from the cards' own "
        "facts over a flat topic label (e.g. \"The $8.6T Data Race\" beats \"Enterprise Data "
        "Overview\") — still grounded in the real content, never an invented claim.",
        "  deck_subtitle: one line framing what this deck covers, ≤16 words — punchy and "
        "concrete, not generic filler.",
        "  intro_line: OPTIONAL one short supporting sentence, ≤20 words (omit if "
        "deck_subtitle already conveys it)",
        f"  topic_teasers: a list of EXACTLY {len(sections)} entries, SAME ORDER as the "
        "cards above, each {label (a short 2-5 word name for that card), insight "
        "(the SINGLE most important, specific finding from that card's facts above — "
        "≤12 words, MUST carry a real number/name/ranking pulled from its facts, NOT "
        "a generic description of the topic — e.g. \"22 brands across 10 years\", not "
        "\"Explores brand growth\"), icon_concept (a simple concept for a line icon)}",
        "",
        "Rules:",
        "- Every insight must be grounded in that card's own facts listed above — do "
        "not invent numbers or claims not present there.",
        "- If a card's facts include no standout number, use its sharpest concrete "
        "claim instead (a named example, a ranking, a specific outcome) — still not a "
        "generic topic restatement.",
        "",
        'Return JSON: {"deck_title": "...", "deck_subtitle": "...", "intro_line": "...", '
        '"topic_teasers": [...]}',
    ]
    result = llm_client.chat_json("\n".join(lines), _LAYOUT_SYS, max_tokens=max_tokens)
    teasers = result.get("topic_teasers") or []
    cleaned = []
    for i, sec in enumerate(sections):
        h = sec.get("header", {}) or {}
        t = teasers[i] if i < len(teasers) else {}
        cleaned.append({
            "label": t.get("label") or h.get("main_title", ""),
            "insight": t.get("insight") or h.get("subtitle", ""),
            "icon_concept": t.get("icon_concept") or "simple line icon",
        })
    return {
        "deck_title": result.get("deck_title") or "Overview",
        "deck_subtitle": result.get("deck_subtitle") or "",
        "intro_line": result.get("intro_line") or "",
        "topic_teasers": cleaned,
    }


def _fallback_hero_section(sections: list[dict]) -> dict:
    """Minimal hero content used if the hero LLM call fails, built straight from
    the already-finished cards' own facts (first available kpi/hero_stat/pillar/
    narrative takeaway) so the deck still gets a grounded cover card."""
    teasers = []
    for sec in sections:
        h = sec.get("header", {}) or {}
        digest = _section_content_digest(sec)
        insight = digest.split(" | ")[0] if digest else h.get("subtitle", "")
        teasers.append({
            "label": h.get("main_title", ""),
            "insight": insight,
            "icon_concept": "simple line icon",
        })
    return {"deck_title": "Overview", "deck_subtitle": "", "intro_line": "", "topic_teasers": teasers}


def _compose_hero_prompt(hero: dict) -> str:
    """Deterministically build the cover/hero card's image prompt from its
    structured fields — same contract as _compose_subject_prompt (strict
    superset of the layout data) but for a table-of-contents-style cover card."""
    parts: list[str] = []
    parts.append(
        "A single flat infographic COVER/TITLE panel, read as one finished design — "
        "this is the deck's opening card, introducing the topics covered by the "
        "content cards that follow it, NOT a content card itself."
    )

    hdr = f"COVER TITLE: large title \"{hero.get('deck_title', '')}\""
    if hero.get("deck_subtitle"):
        hdr += f", subtitle \"{hero['deck_subtitle']}\""
    if hero.get("intro_line"):
        hdr += f", intro line \"{hero['intro_line']}\""
    parts.append(hdr + " — render this text large, crisp, and legible, dominating the "
                        "upper portion of the card.")

    teasers = hero.get("topic_teasers", []) or []
    if teasers:
        seg = (f"ROW OF {len(teasers)} INSIGHT CALLOUTS below the title, one per content card, "
               "each a small gradient-filled icon above a short bold card label with its single "
               "biggest finding rendered as a compact stat/insight line beneath (like the KPI "
               "callouts on the content cards, not a plain caption) — ")
        seg += "; ".join(
            f"\"{t.get('label', '')}\" (icon: {t.get('icon_concept', 'simple line icon')}) — "
            f"{t.get('insight', '')}"
            for t in teasers
        )
        parts.append(seg + f". Number each callout 01–{len(teasers):02d} in reading order so it "
                            "reads as a contents/summary row, not a hub-and-spoke.")

    parts.append(
        "Render the title, subtitle, and every callout label/insight exactly as written, as "
        "legible text — the insight lines carry REAL specific numbers/names from their card and "
        "must render clearly, since this card is meant to summarize the deck's key findings at a "
        "glance, not just orient the reader to topics. Clean, scannable, generous whitespace. "
        "IMPORTANT: the structural markers used above (COVER TITLE, ROW OF INSIGHT CALLOUTS) are "
        "layout instructions — do NOT render them as visible labels on the image; only the actual "
        "quoted content should appear as text."
    )
    return " ".join(parts)


def _build_style_descriptor(design_system: dict, aspect_ratio: str) -> str:
    """Render the global style tokens into one compact suffix appended to every
    card's image_prompt. Deterministic (no LLM call), so it costs no latency and
    guarantees every prompt carries identical style — the same consistency
    guarantee we use for the per-card sections."""
    ds = design_system or {}
    typo = ds.get("typography", {}) or {}
    colors = ds.get("color_system", {}) or {}

    def _color_strs(items) -> list[str]:
        """Coerce color entries to strings — the model may return plain names,
        hex strings, or dicts like {name, hex}/{color}."""
        out = []
        for it in items or []:
            if isinstance(it, dict):
                s = it.get("hex") or it.get("value") or it.get("color") or it.get("name") or ""
                if it.get("name") and it.get("hex"):
                    s = f"{it['name']} ({it['hex']})"
                out.append(str(s))
            else:
                out.append(str(it))
        return [s for s in out if s]

    accents = ", ".join(_color_strs(colors.get("accents"))) or "restrained accent colors"
    neutrals = ", ".join(_color_strs(colors.get("neutrals"))) or "neutral tones"
    must_avoid = [str(x) for x in (ds.get("must_avoid", []) or [])]
    avoid = "; ".join(must_avoid) if must_avoid else "clutter, clipart, cartoon art"

    def _s(text: str, default: str) -> str:
        """Trim a design-system value and strip a trailing period so we don't double up."""
        return (str(text).strip().rstrip(".").strip() or default) if text else default

    parts = [
        "── SHARED DECK STYLE (apply consistently) ──",
        f"Visual language: {_s(ds.get('visual_language_reference'), 'clean minimal editorial')}.",
        f"Design tone: {_s(ds.get('design_tone'), 'minimal, professional')}.",
        f"Background: {_s(ds.get('background'), 'clean white')} with subtle soft gradient washes "
        "and faint directional motion lines/curves for energy — not flat dead white.",
        f"Accent colors: {accents}. Neutrals: {neutrals}. Prefer soft gradient fills on icons and "
        "connector lines (not flat single-tone) for a premium, energetic feel.",
        f"Typography: display font {typo.get('display_font', 'clean sans-serif')}, "
        f"body font {typo.get('body_font', 'clean sans-serif')}.",
        f"Render as a single flat vector infographic panel, aspect ratio {aspect_ratio}, "
        "high resolution, sharp legible text, consistent spacing / icon stroke weight.",
        "PREFERRED TREATMENT: favor floating icon clusters and elements connected by thin lines, "
        "flowing curves, or soft ribbons — do NOT enclose every stat/pillar/note in its own hard "
        "rectangular bordered box; let whitespace and connector lines separate elements instead. "
        "A bordered box is acceptable ONLY for a single unifying container (e.g. one chart panel), "
        "never repeated as a grid of identical boxes for every small item.",
        f"Avoid: {avoid}; avoid tiling many identical bordered rectangle cards.",
    ]
    return "\n".join(parts)


# ── Orchestrator — 1 global + N per-card calls, all in parallel ───────────────

def design_layout(
    cards: list[dict],
    doc_names: list[str],
    llm_client,
    aspect_ratio: str = "16:9",
    style_reference: str | None = None,
    content_type: str | None = None,
    include_hero: bool = True,
) -> dict:
    """Phase A: one global call sets shared style tokens and assigns each card a
    layout archetype. Phase B: N per-card calls run in parallel, each populating
    its assigned archetype from that card's own facts. Phase C (if `include_hero`):
    one more call, run after Phase B so it can see the cards' finished content,
    designs a cover/hero card — inserted as section_number "00", ahead of the cards.

    `content_type` and `style_reference` are optional steers. Leave both unset to
    have the model infer the best-fitting genre and visual language from the content.
    """
    design_system: dict = dict(_DEFAULT_DESIGN_SYSTEM)
    archetypes = ["hub_spoke"] * len(cards)
    try:
        design_system, archetypes = _design_global_system(
            cards, doc_names, llm_client, aspect_ratio, style_reference, content_type,
        )
        design_system = design_system or dict(_DEFAULT_DESIGN_SYSTEM)
    except Exception as e:
        print(f"  [warn] global design system failed ({e}); using default + hub_spoke for all cards")
    print(f"  [layout] archetypes: {list(zip((c['topic'] for c in cards), archetypes))}")

    sections: list[dict | None] = [None] * len(cards)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(cards))) as executor:
        futures = {
            executor.submit(
                _design_card_section, card, i, doc_names, llm_client, content_type, archetypes[i],
            ): i
            for i, card in enumerate(cards)
        }
        for fut in concurrent.futures.as_completed(futures):
            idx = futures[fut]
            try:
                result = fut.result()
            except Exception as e:
                print(f"  [warn] card {idx} section failed ({e}); using fallback")
                result = _fallback_section(cards[idx])
            result["layout_archetype"] = archetypes[idx]
            sections[idx] = result

    style_descriptor = _build_style_descriptor(design_system, aspect_ratio)
    design_system["image_style_descriptor"] = style_descriptor

    # Section numbers assigned here since parallel calls don't know their own position.
    ordered_sections = []
    for i, sec in enumerate(sections):
        sec = sec if sec is not None else _fallback_section(cards[i])
        header = sec.setdefault("header", {})
        header["section_number"] = f"{i + 1:02d}"

        subject = _compose_subject_prompt(sec)
        sec["image_prompt"] = f"{subject}\n\n{style_descriptor}"
        ordered_sections.append(sec)

    if include_hero:
        try:
            hero = _design_hero_cover(ordered_sections, doc_names, llm_client, content_type)
        except Exception as e:
            print(f"  [warn] hero cover design failed ({e}); using fallback")
            hero = _fallback_hero_section(ordered_sections)
        hero_section = {
            "header": {
                "section_number": "00",
                "eyebrow": "",
                "main_title": hero["deck_title"],
                "subtitle": hero["deck_subtitle"],
                "intro": hero["intro_line"],
            },
            "topic_teasers": hero["topic_teasers"],
            "layout_archetype": "hero_cover",
        }
        hero_subject = _compose_hero_prompt(hero)
        hero_section["image_prompt"] = f"{hero_subject}\n\n{style_descriptor}"
        ordered_sections = [hero_section] + ordered_sections

    return {"design_system": design_system, "sections": ordered_sections}


def run_layout_design(set_dir: Path, plan_path: Path, llm_client, **kwargs) -> dict:
    set_dir = Path(set_dir)
    with open(plan_path) as f:
        plan = json.load(f)

    cards = [{"topic": c["topic"], "facts": c.get("facts", []), "key_stat": c.get("key_stat", "")}
             for c in plan["cards"]]
    doc_names = plan.get("doc_names", [])

    layout = design_layout(cards, doc_names, llm_client, **kwargs)
    return {
        "set_dir": str(set_dir),
        "source_plan": str(plan_path),
        **layout,
    }


# ── Optional render step — image_prompt → PNG via a text-capable image model ──

IMAGE_MODEL = "gpt-image-2"


def _render_one(image_client, model: str, prompt: str, out_path: Path) -> tuple[bool, str]:
    """Generate one image from a prompt and save it as PNG. Returns (ok, note).

    Handles two proxy response styles:
      - gpt-image-* : the OpenAI images.generate API → data[0].b64_json
      - gemini image models : chat.completions → message.images[0].image_url.url
    """
    import base64

    if model.startswith("gpt-image"):
        resp = image_client.images.generate(model=model, prompt=prompt, size="1536x1024")
        d = resp.data[0]
        b64 = getattr(d, "b64_json", None)
        if not b64:
            return False, "no b64_json in images.generate response"
        out_path.write_bytes(base64.b64decode(b64))
        return True, f"{out_path.name}"

    resp = image_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
    )
    msg = resp.choices[0].message
    images = getattr(msg, "images", None) or []
    if not images:
        return False, "no image in response"
    url = images[0]["image_url"]["url"]
    b64 = url.split(",", 1)[1] if "," in url else url
    out_path.write_bytes(base64.b64decode(b64))
    return True, f"{out_path.name}"


def render_layout_images(
    layout: dict,
    image_client,
    out_dir: Path,
    model: str = IMAGE_MODEL,
) -> list[dict]:
    """Render every section's `image_prompt` to a PNG, all cards in parallel.

    `image_client` is a raw OpenAI-compatible client (proxy). Returns per-card
    render metadata; also writes card_01.png .. card_NN.png into `out_dir`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sections = layout.get("sections", [])

    results: list[dict | None] = [None] * len(sections)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(sections))) as executor:
        futures = {}
        for i, sec in enumerate(sections):
            num = sec.get("header", {}).get("section_number", f"{i + 1:02d}")
            out_path = out_dir / f"card_{num}.png"
            prompt = sec.get("image_prompt", "")
            futures[executor.submit(_render_one, image_client, model, prompt, out_path)] = (i, out_path)

        for fut in concurrent.futures.as_completed(futures):
            i, out_path = futures[fut]
            try:
                ok, note = fut.result()
            except Exception as e:
                ok, note = False, f"{type(e).__name__}: {str(e)[:150]}"
            results[i] = {"card": i, "ok": ok, "path": str(out_path) if ok else None, "note": note}
            status = "✓" if ok else "✗"
            print(f"  {status} card {i}: {note}")

    return [r for r in results if r is not None]
