"""EXPERIMENT: single-call-per-card layout design straight off raw RAG chunks.

Normal pipeline is two steps per card: planner.py's Stage 3 (`generate_all_cards_content`,
one cross-card call) turns retrieved chunks into a clean, deduped `facts` list, THEN
layout_designer.py's Phase B (`_design_card_section`) turns those facts into a populated
layout section.

This module collapses that into ONE call per card: the card's retrieved chunks (already
selected by whichever planner retrieval mode produced the plan — v5 hybrid+DPP by
default) are handed directly to the same layout-design prompt, with fact-extraction
instructions folded in. No separate fact list, no cross-card dedup call, no per-fact
grounding validation — this is exactly the machinery being cut for the experiment, so a
quality drop (repeated facts across cards, fewer distinct facts, weaker grounding) is
the thing to look for.

Phase A (global design system + archetype assignment) and Phase C (hero cover) are
reused unchanged from layout_designer.py — only Phase B changes.

Output: <set_dir>/layout_design_combined.json (by convention; see scripts/run_layout_combined.py)
"""
from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

from .layout_designer import (
    ARCHETYPES,
    _ARCHETYPE_FIELD_SPEC,
    _ARCHETYPE_PRIMARY_KEY_EXAMPLE,
    _DEFAULT_DESIGN_SYSTEM,
    _LAYOUT_SYS,
    _MODE_KEY,
    _build_style_descriptor,
    _compose_hero_prompt,
    _compose_subject_prompt,
    _design_global_system,
    _design_hero_cover,
    _drop_fabricated_charts,
    _fallback_hero_section,
    _fallback_section,
    _numeric_cores,
    _primary_structure_numeric_tokens,
)

# Per-chunk truncation for the combined prompt. Chunks here can run much longer than
# the 500-char snippets planner.py's generate_all_cards_content uses (that step ran
# once for ALL cards sharing one token budget; this runs per-card with only its own
# ~25 chunks, so a bit more room per chunk is affordable) — but still capped so a
# 25-chunk card doesn't blow past a sane input size.
_CHUNK_SNIPPET_CHARS = 600


def _load_chunk_lookup(set_dir: Path) -> dict[int, str]:
    with open(Path(set_dir) / "all_clusters.json") as f:
        all_clusters = json.load(f)
    return {c["id"]: c["text"] for c in all_clusters["chunks"]}


# ── Phase B (combined) — fact extraction + layout design in ONE call per card ─

def _design_card_section_from_chunks(
    card: dict,
    index: int,
    doc_names: list[str],
    llm_client,
    content_type: str | None,
    archetype: str = "hub_spoke",
    max_tokens: int = 3500,
) -> dict:
    """One LLM call → straight from this card's retrieved chunk excerpts to a fully
    populated layout section, skipping the separate fact-list step entirely. Same
    output contract as layout_designer._design_card_section, so everything
    downstream (fabricated-chart guard, dedupe, prompt composition, rendering) is
    reusable unchanged."""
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
        f"Primary question: {card.get('query', '')}",
    ]
    sub_queries = card.get("sub_queries") or []
    if sub_queries:
        lines.append(f"Sub-questions: {'; '.join(sub_queries)}")
    lines.append(f"Assigned layout archetype: {archetype} — {spec['nudge']}")
    lines.append("")
    lines.append("Retrieved source excerpts for this card (raw RAG output, NOT yet distilled "
                 "into facts — that extraction step is folded into this call):")
    chunks = card.get("_retrieved_chunks", [])
    for j, c in enumerate(chunks):
        snippet = c["text"][:_CHUNK_SNIPPET_CHARS].replace("\n", " ")
        lines.append(f"  [{j + 1}] {snippet}")

    lines += [
        "",
        "════════════════════════════════════════════════════════════════",
        "STEP 1 — EXTRACT (do this silently; only the layout fields below are returned)",
        "════════════════════════════════════════════════════════════════",
        "- Read the excerpts above and identify the distinct facts that answer this card's "
        "question — specific numbers, percentages, named entities, rankings, examples.",
        "- Be COMPREHENSIVE about specific named entities: every distinct property, market, "
        "country, brand, program, or announcement deserves its own fact — do not collapse "
        "or drop specific examples into one generic statement.",
        "- KEEP TAGLINES / SLOGANS: if a brand tagline, slogan, campaign line, or motto "
        "appears verbatim in the excerpts, preserve it exactly — do not paraphrase or drop it.",
        "- GROUNDING: use ONLY what these excerpts actually say — do not infer, extrapolate, "
        "or invent numbers/names/claims beyond them.",
        "- BE PRECISE WITH NUMBERS: copy every number in the EXACT form/notation the excerpt "
        "uses — preserve powers of ten and exponents (e.g. '10^14', '3.7 x 10^13') as exponent "
        "notation, NEVER flatten them into a plain digit string (e.g. '10^14' must stay "
        "'10^14', NOT become '1014' or '10 14' — that changes a ~100 trillion magnitude into a "
        "four-digit number and silently corrupts the fact). Same care for other formats: keep "
        "units ('$8.6T' not '8.6'), keep decimal points and commas exactly as given, keep "
        "'%' signs, and keep ranges/multipliers ('10x', '2-3x') intact rather than collapsing "
        "them to a single number.",
        "",
        "════════════════════════════════════════════════════════════════",
        "STEP 2 — LAYOUT (this is what you return)",
        "════════════════════════════════════════════════════════════════",
        "SECTION FIELDS (use these EXACT JSON key names; do not rename or wrap them)",
        "- header: {eyebrow, main_title, subtitle, intro (OPTIONAL, ONE short line ≤12 words; "
        "omit if the subtitle already conveys it — do not repeat)}  "
        "(do NOT set section_number — it is assigned by the pipeline)",
        spec["field"] + "  (this is this card's PRIMARY structure — populate it fully)",
        "- kpi_callouts: a row of standalone stat cards for the card's punchiest STANDALONE "
        "numbers (%, $ figures, counts, rankings) that are NOT already the hero_stat/timeline/"
        "comparison items above. Each: {value (e.g. '$8.6T', '72%', 'No. 1'), label (≤4 words), "
        "icon_concept}. HARD CAP: at most 6 kpi_callouts. If the excerpts support more than 6 "
        "standalone numbers, do NOT list them all — select the 6 most important/impactful for "
        "individual treatment and either route the rest into a chart (if they form a series), "
        "fold them into the primary structure's items, or drop the least important ones "
        "entirely. A grid of 10-15+ same-size icon-badge KPIs is repetitive clutter, not "
        "richness, even if every number is real.",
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
        "because it has 3+ items — if the excerpts don't state an actual proportion, "
        "percentage, or count for EACH item, there is no real breakdown to chart. An equal-"
        "split placeholder (giving every segment the same made-up value/share) is fabricated "
        "data and is forbidden; represent that list as plain items in the primary structure or "
        "as icon labels instead. Every chart point's value must be an ACTUAL number/%/count "
        "taken from the excerpts — if a fact only states a qualitative direction with no "
        "measured amount (e.g. 'X rose while Y fell', with no figures given), do NOT chart it "
        "as bar/donut/step/line/delta, since those all imply a plotted height or magnitude and "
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
        "split down the middle, not stacked rows; a dashboard gives hero_stat 35-50% of the "
        "canvas); (3) reserve a consistent margin band (roughly 5-8% of width/height) around "
        "the whole card — nothing touches the edge; (4) let at least one zone break the grid "
        "asymmetrically (e.g. the header offset left while a chart bleeds right, or a KPI row "
        "inset rather than full-width) rather than centering everything — perfect symmetry "
        "reads as static and template-y, not premium; (5) name any deliberate empty/"
        "whitespace zones explicitly (e.g. '15% right margin: open whitespace') so the "
        "renderer doesn't fill them with invented content — BUT deliberate whitespace means a "
        "MARGIN or GUTTER at most ~10-15% of canvas height/width, never a large dead void "
        "inside the content area itself; if this card's element count is low (e.g. only a "
        "short marginal_notes list + one KPI), do not leave a big empty gap between them — "
        "either size the existing elements up (larger type, larger icons/quote, a bigger "
        "decorative non-data motif or background illustration filling that region) so the "
        "content mass fills the frame, or tighten grid_zoning so zones sit adjacent with no "
        "gap larger than a normal gutter; (6) keep LEFT and RIGHT margins roughly EQUAL — if "
        "the primary structure (e.g. a row of process-flow stages, a hub-spoke ring) doesn't "
        "naturally span the full canvas width, scale it up to fill the width or add a matching "
        "decorative (non-data) element on the sparser side, rather than leaving content hugging "
        "one edge while the other edge is a bare empty strip. Any such decorative element "
        "must span the SAME vertical extent as the content column beside it — flush with the "
        "same top and bottom edges, sitting directly adjacent to whatever zone comes next "
        "below it — never a decorative photo/illustration that stops partway down the canvas "
        "and leaves a bare gap between its bottom edge and the next zone. Do not default to "
        "the generic 'header/central/kpi/narrative' equal stack.",
        "",
        _MODE_KEY,
        "",
        "Rules:",
        f"- This card has {len(chunks)} retrieved excerpts. REPRESENT the distinct facts in "
        "them richly: extract and surface as many well-supported, distinct facts as the "
        "excerpts support (typically 4-10) across the primary structure, kpi_callouts, "
        "charts, and the narrative combined. Do NOT collapse everything down to just 3-4 "
        "items and drop the rest — that loses information. It is fine to MERGE near-"
        "duplicate facts, but keep distinct facts (especially specific numbers, rankings, "
        "and named examples).",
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
        "between zones so nothing touches the frame or overlaps another element. If the "
        "extraction yields more distinct items than can be shown with a clear hierarchy "
        "(roughly 8+), give the strongest 3-5 prominent individual treatment and fold the "
        "remainder into one compact grouped element (a small list or secondary KPI row) "
        "rather than rendering everything at equal size — a crowded card of same-weight "
        "tiles reads as cluttered, not information-rich.",
        "- NO ORPHANS: never place a single secondary element (one lone KPI, one lone chart) "
        "isolated in an empty corner or floating disconnected from the rest of the content — "
        "anchor it directly adjacent to (touching or immediately below/beside) the primary "
        "structure or another element block so the card reads as one composed group, not "
        "scattered pieces.",
        "- Every field must be grounded in the excerpts above — do not invent titles, numbers, "
        "or claims not present in them.",
        "- Every number written into hero_stat/kpi_callouts/charts/items (value fields) must "
        "match the excerpt's exact notation — powers of ten as '10^N', units and % signs kept, "
        "decimals/commas unchanged. Do not silently reformat a number into a different-looking "
        "plain digit string.",
        "- This card MUST have header + the primary structure above (fully populated) + "
        "narrative_panel + illustration_modes + grid_zoning, plus kpi_callouts and/or charts "
        "whenever the excerpts include numbers not already placed.",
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


def _dedupe_secondary_numbers_across_cards(sections: list[dict]) -> list[dict]:
    """Cross-card counterpart to layout_designer._dedupe_secondary_numbers. Each Phase
    B call in this module is isolated to its own card's chunks — nothing stops the
    same standalone number from surfacing as a kpi_callout/chart on more than one
    card, unlike the normal pipeline where one cross-card fact-extraction call (plus
    a deterministic embedding dedup pass) enforces "each fact on exactly one card".

    Walk the deck in order; once a numeric core is claimed — by a card's PRIMARY
    structure, or by a kpi_callout/chart already kept on an earlier card — any LATER
    card's kpi_callout/chart repeating that same number is dropped as cross-card
    redundant. Only ever prunes kpi_callouts/charts, never the primary structure, so
    no card loses a load-bearing element; the number simply stays wherever it's
    already anchored (its own card's primary structure, or the first card to use it)
    and disappears from a purely secondary re-mention elsewhere."""
    claimed: set[str] = set()
    new_sections: list[dict] = []
    for sec in sections:
        claimed |= {core for t in _primary_structure_numeric_tokens(sec) for core in _numeric_cores(t)}

        kpis = sec.get("kpi_callouts", []) or []
        kept_kpis = []
        for k in kpis:
            cores = _numeric_cores(str(k.get("value", "")))
            if cores and cores <= claimed:
                print(f"  [warn] dropping cross-card-redundant kpi_callout "
                      f"'{k.get('value', '')}' on card "
                      f"'{(sec.get('header') or {}).get('main_title', '')}': already "
                      "claimed by an earlier card")
                continue
            kept_kpis.append(k)
            claimed |= cores

        charts = sec.get("charts", []) or []
        kept_charts = []
        for c in charts:
            points = c.get("points", []) or []
            chart_tokens: set[str] = set()
            for p in points:
                chart_tokens |= _numeric_cores(str(p.get("value", "")))
            informative = chart_tokens - {"0"}
            if informative and informative <= claimed:
                print(f"  [warn] dropping cross-card-redundant chart "
                      f"'{c.get('title', '')}' on card "
                      f"'{(sec.get('header') or {}).get('main_title', '')}': every "
                      "non-baseline value already claimed by an earlier card")
                continue
            kept_charts.append(c)
            claimed |= chart_tokens

        if len(kept_kpis) != len(kpis) or len(kept_charts) != len(charts):
            sec = dict(sec)
            sec["kpi_callouts"] = kept_kpis
            sec["charts"] = kept_charts
        new_sections.append(sec)
    return new_sections


# ── Orchestrator — same 1 global + N per-card parallel shape as design_layout ──

def design_layout_combined(
    cards: list[dict],
    doc_names: list[str],
    llm_client,
    aspect_ratio: str = "16:9",
    style_reference: str | None = None,
    content_type: str | None = None,
    include_hero: bool = True,
) -> dict:
    """Same Phase A (global system + archetypes, 1 call) / Phase B (N parallel calls)
    / Phase C (hero, 1 call) shape as layout_designer.design_layout. Only Phase B
    differs: each per-card call gets that card's raw retrieved chunks instead of a
    pre-extracted fact list, and does extraction + design together."""
    design_system: dict = dict(_DEFAULT_DESIGN_SYSTEM)
    archetypes = ["hub_spoke"] * len(cards)
    try:
        design_system, archetypes = _design_global_system(
            cards, doc_names, llm_client, aspect_ratio, style_reference, content_type,
        )
        design_system = design_system or dict(_DEFAULT_DESIGN_SYSTEM)
    except Exception as e:
        print(f"  [warn] global design system failed ({e}); using default + hub_spoke for all cards")
    print(f"  [layout-combined] archetypes: {list(zip((c['topic'] for c in cards), archetypes))}")

    sections: list[dict | None] = [None] * len(cards)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(cards))) as executor:
        futures = {
            executor.submit(
                _design_card_section_from_chunks, card, i, doc_names, llm_client, content_type,
                archetypes[i],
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

    resolved_sections = [
        sec if sec is not None else _fallback_section(cards[i])
        for i, sec in enumerate(sections)
    ]
    resolved_sections = _dedupe_secondary_numbers_across_cards(resolved_sections)

    style_descriptor = _build_style_descriptor(design_system, aspect_ratio)
    design_system["image_style_descriptor"] = style_descriptor

    ordered_sections = []
    for i, sec in enumerate(resolved_sections):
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


def run_layout_design_combined(set_dir: Path, plan_path: Path, llm_client, **kwargs) -> dict:
    """Loads a planner output for its retrieval (topic/query/sub_queries/
    retrieved_chunk_ids) — NOT its `facts` — and re-hydrates the raw chunk text by id
    from all_clusters.json, so the combined per-card call sees exactly what v5 RAG
    retrieved rather than the already-distilled fact list."""
    set_dir = Path(set_dir)
    with open(plan_path) as f:
        plan = json.load(f)

    chunk_lookup = _load_chunk_lookup(set_dir)
    cards = []
    for c in plan["cards"]:
        chunk_ids = c.get("retrieved_chunk_ids", [])
        cards.append({
            "topic": c["topic"],
            "query": c.get("query", ""),
            "sub_queries": c.get("sub_queries", []),
            "_retrieved_chunks": [
                {"text": chunk_lookup[cid]} for cid in chunk_ids if cid in chunk_lookup
            ],
        })
    doc_names = plan.get("doc_names", [])

    layout = design_layout_combined(cards, doc_names, llm_client, **kwargs)
    return {
        "set_dir": str(set_dir),
        "source_plan": str(plan_path),
        "mode": "combined_fact_extraction_plus_layout",
        **layout,
    }
