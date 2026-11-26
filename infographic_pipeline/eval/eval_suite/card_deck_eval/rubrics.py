"""Data-driven rubrics for the card-deck metrics.

Each metric's question, scoring tip, 1-5 anchors, and few-shot calibration
examples are defined once as data here and formatted into the *human* prompt
at call time (the system prompt stays generic), rather than being baked as
static text into the ``.txt`` prompt files. This makes the rubrics easy to
read, diff, and tune independently of prompt plumbing.

LLM output for the categorical ``category`` field is fuzzily normalized to
one of a fixed set of canonical labels, falling back to ``DEFAULT_CATEGORY``
rather than raising on an unexpected value.
"""

from __future__ import annotations

from typing import Any

from card_deck_eval.constants import DEFAULT_CATEGORY

# ---------------------------------------------------------------------------
# Score -> category mapping (shared 1-5 adherence scale across all metrics)
# ---------------------------------------------------------------------------

_SCORE_CATEGORIES: dict[int, str] = {
    5: 'Fully Adherent',
    4: 'Mostly Adherent',
    3: 'Partially Adherent',
    2: 'Largely Non-Adherent',
    1: 'Non-Adherent',
}

_CATEGORY_ALIASES: dict[str, str] = {
    'fully adherent': 'Fully Adherent',
    'pass': 'Fully Adherent',
    'excellent': 'Fully Adherent',
    'mostly adherent': 'Mostly Adherent',
    'good': 'Mostly Adherent',
    'partially adherent': 'Partially Adherent',
    'partial': 'Partially Adherent',
    'mixed': 'Partially Adherent',
    'largely non-adherent': 'Largely Non-Adherent',
    'poor': 'Largely Non-Adherent',
    'non-adherent': 'Non-Adherent',
    'fail': 'Non-Adherent',
    'not adherent': 'Non-Adherent',
}


def category_for_score(score: int) -> str:
    """Deterministic category label for a given 1-5 score (used as a fallback
    when the model returns a score but omits/garbles the category field)."""
    return _SCORE_CATEGORIES.get(score, DEFAULT_CATEGORY)


def normalize_category(raw: Any) -> str:
    """Fuzzily map arbitrary model output to one of the fixed category labels."""
    if not isinstance(raw, str) or not raw.strip():
        return DEFAULT_CATEGORY
    key = raw.strip().lower()
    if key in {c.lower() for c in _SCORE_CATEGORIES.values()}:
        return next(c for c in _SCORE_CATEGORIES.values() if c.lower() == key)
    return _CATEGORY_ALIASES.get(key, DEFAULT_CATEGORY)


# ---------------------------------------------------------------------------
# Per-metric rubrics: question / tip / anchors / few-shot
# ---------------------------------------------------------------------------

_METRIC_RUBRICS: dict[str, dict[str, Any]] = {
    'layout': {
        'question': 'Does the rendered card follow the layout that was requested for it?',
        'tip': (
            'What to check: region placement, reading order, grouping, and any requested '
            'connectors/directional cues. Do not consider icon quality, wording, or overall '
            'aesthetics here — only spatial/structural adherence.'
        ),
        'anchors': {
            5: 'The layout matches the request in every respect: placement, ordering, '
            'grouping, and connectors are all correct.',
            4: 'The layout matches overall; at most one minor placement/ordering slip a '
            'viewer would barely notice.',
            3: 'The general structure requested is present, but there is one clear, '
            'noticeable deviation (e.g. wrong region order, a missing connector, an '
            'element grouped with the wrong cluster).',
            2: 'The layout only loosely resembles what was requested; multiple structural '
            'elements are misplaced, misordered, or missing.',
            1: 'The layout ignores or contradicts the request entirely (e.g. a requested '
            'side-by-side comparison rendered as a single stacked block).',
        },
        'few_shot': (
            'Example (score 2): Requested layout is "3-step left-to-right sequence with '
            'arrows between steps." Rendered card shows the 3 steps as an unordered 2x2 '
            'grid with no arrows and no numbering.\n'
            'Reasoning: "The request was an explicit ordered 3-step sequence, but the card '
            'shows the steps in a grid with no arrows or numbering, so a viewer cannot tell '
            'which step comes first."\n\n'
            'Example (score 4): Requested layout is "header top, big number centered, '
            'caption bottom." Rendered card matches this, but the caption sits slightly '
            'left-aligned instead of centered.\n'
            'Reasoning: "The core structure — header, centered number, bottom caption — is '
            'correct; only the caption alignment is slightly off, which barely affects '
            'readability."'
        ),
    },
    'icons_text': {
        'question': 'Are the correct icons and correct text used on the rendered card?',
        'tip': (
            "What to check: every requested icon is present and correctly depicts its "
            'concept (no wrong/swapped icon); requested text is present, legible, complete, '
            'and faithful in meaning (paraphrases are fine, meaning changes are not). Extra, '
            'unrequested decorative icons that do not contradict the content are a minor '
            'issue, not a major one — do not penalize heavily for those alone.'
        ),
        'anchors': {
            5: 'All requested icons are present and correct; all requested text is present, '
            'legible, and faithful to the requested wording/meaning.',
            4: 'Icons and text are correct in substance; at most one small issue (e.g. one '
            'extra unrequested decorative icon, or a trivial wording variation).',
            3: 'One requested icon is wrong/missing, OR text has a clear error (missing '
            'line, garbled word, altered meaning) — but not both.',
            2: 'Multiple requested icons are wrong/missing AND/OR text has multiple clear '
            'errors.',
            1: 'Icons are unrelated to what was requested, or text is largely missing, '
            'illegible, or contradicts the requested content.',
        },
        'few_shot': (
            'Example (score 3): Requested icons: ["upward trend arrow"]. Requested text: '
            '"Revenue grew 24% YoY." Rendered card shows a downward arrow instead of upward, '
            'but the text is correct and legible.\n'
            'Reasoning: "The requested icon was an upward trend arrow, but the rendered '
            'icon points downward — the opposite concept. The text matches exactly."'
        ),
    },
    'content_fidelity': {
        'question': (
            'Is all content from the planner specification faithfully represented on the '
            'card, with nothing missing and nothing hallucinated?'
        ),
        'tip': (
            'Compare the full specification (layout intent, icons, text) against the '
            'rendered card holistically. Missing = a requested fact/label/icon/text element '
            'is absent, truncated, or garbled. Hallucinated = a fact, number, label, or '
            'claim visible on the card that was never part of the specification and is not '
            'neutral decoration (e.g. a fabricated statistic, an invented claim, an '
            'unrequested logo). Purely decorative elements that assert no new content '
            '(borders, gradients, generic accents) are not hallucinations.'
        ),
        'anchors': {
            5: 'Every piece of requested content is present and accurate; nothing '
            'hallucinated.',
            4: 'Essentially complete and accurate; at most one very minor, non-essential '
            'omission, with no hallucinated claims.',
            3: 'One clear omission or one clear hallucinated claim (but not both, and not '
            'multiple instances).',
            2: 'Multiple omissions and/or multiple hallucinated claims that meaningfully '
            'change what the card communicates.',
            1: 'The card is substantially incomplete or fabricates significant content not '
            'grounded in the specification.',
        },
        'few_shot': (
            'Example (score 2): Spec text is "Q3 revenue: $4.2M, up 12% QoQ." Rendered card '
            'shows "$4.2M" but also adds "Now the market leader in our segment" — a claim '
            'never in the spec — and omits the QoQ growth figure entirely.\n'
            'Reasoning: "The QoQ growth figure was dropped (missing), and a market-leadership '
            'claim was added that was never specified (hallucinated)."'
        ),
    },
    'relevance': {
        'question': (
            "Are this card's visuals (icons, illustrations, imagery, decorative graphics) "
            'topically relevant, with no random or hallucinated visual elements?'
        ),
        'tip': (
            'This is broader than a spec comparison — judge every visual element against '
            "the card's topic (from its caption/text), even elements never explicitly "
            'forbidden. A visual fails this check if it is simply out of place for the '
            "topic (an unrelated object, an icon depicting an unconnected concept, a scene "
            'that contradicts or has nothing to do with the subject). Purely abstract/'
            'neutral decoration that asserts no specific concept is fine.'
        ),
        'anchors': {
            5: 'Every visual element is clearly relevant to the topic; nothing feels random '
            'or out of place.',
            4: 'Visuals are relevant overall; at most one small, low-impact element is '
            'slightly tangential.',
            3: 'One visual element is clearly irrelevant or unrelated to the topic, but the '
            'rest of the card is fine.',
            2: 'Multiple visual elements are irrelevant, or one prominent/central visual '
            'element is unrelated to the topic.',
            1: 'The dominant visual content of the card is unrelated to its topic, or the '
            'card is dominated by random/hallucinated imagery.',
        },
        'few_shot': (
            'Example (score 3): Card topic is "onboarding step 2: account setup." Rendered '
            'card includes a relevant gear icon and checklist, plus one unrelated palm-tree '
            'illustration in a corner.\n'
            'Reasoning: "The gear and checklist icons are directly relevant to account '
            'setup; the palm-tree illustration has no connection to the topic and reads as '
            'a random element."'
        ),
    },
    'style_consistency': {
        'question': 'Do all the cards in this deck look like they belong to the same designed system?',
        'tip': (
            'Judge the deck as a whole across four dimensions: color palette, icon/'
            'illustration style (line weight, fill style, level of detail), typography '
            '(font family, weight, sizing hierarchy), and layout language (margins, framing, '
            'header treatment) — independent of each card\'s own content-specific layout.'
        ),
        'anchors': {
            5: 'Fully consistent: palette, icon/illustration style, typography, and framing '
            'all match across every card.',
            4: 'Consistent overall; at most one small, isolated deviation in one card.',
            3: 'Mostly consistent, but one dimension (e.g. icon style or palette) clearly '
            'diverges on at least one card.',
            2: 'Multiple dimensions diverge, or one dimension diverges across multiple '
            'cards, making the deck look visibly mismatched.',
            1: 'The cards look like they come from different design systems entirely.',
        },
        'few_shot': (
            'Example (score 3): Cards 1-3 use a flat, single-color-line icon style; card 4 '
            'switches to detailed, multi-color, shaded icons.\n'
            'Reasoning: "Cards 1 through 3 share a consistent flat line-icon style, but card '
            '4 breaks that convention with a detailed, shaded icon style — a clear, '
            'isolated divergence."'
        ),
    },
}


def format_rubric_block(metric: str) -> str:
    """Render a metric's question/tip/anchors/few-shot into human-prompt text."""
    rubric = _METRIC_RUBRICS.get(metric)
    if rubric is None:
        return f'Metric: {metric}\n(No rubric defined; use your best judgment on a 1-5 scale.)'
    lines = [
        f'Question: {rubric["question"]}',
        f'Tip: {rubric["tip"]}',
        '',
        'Score anchors (pick the one that best matches the card; category is derived from score):',
    ]
    for score in (5, 4, 3, 2, 1):
        category = _SCORE_CATEGORIES[score]
        lines.append(f'  {score} ({category}) — {rubric["anchors"][score]}')
    few_shot = rubric.get('few_shot')
    if few_shot:
        lines.append('')
        lines.append('Calibration example(s):')
        lines.append(few_shot)
    return '\n'.join(lines)
