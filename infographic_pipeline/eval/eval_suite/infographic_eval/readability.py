"""Readability metrics on VLM-transcribed text box content — no OCR needed,
the label content is already the transcribed string."""

from __future__ import annotations

import re
from dataclasses import dataclass

import textstat

from .parse import Box

LONG_BOX_WORD_THRESHOLD = 20

# Flesch Reading Ease is a sentence-level formula; on a single word or short
# caption ("Personalization", "Destination Priorities") it produces nonsense
# (observed as low as -300) rather than "very hard to read". Titles/captions
# aren't prose and this metric doesn't apply to them — score only boxes with
# enough words to plausibly be a sentence/phrase, matching the same word-count
# boundary hierarchy.py uses to call something title-like (<6 words).
MIN_WORDS_FOR_READABILITY = 6

# textstat's syllable counter divides by word count and blows up on
# number-only / symbol-only content ("72%", "$8.6T") that has no real word —
# skip scoring those rather than let it raise or return garbage.
_HAS_WORD = re.compile(r"[a-zA-Z]{2,}")


def _is_scorable(content: str, word_count: int) -> bool:
    return word_count >= MIN_WORDS_FOR_READABILITY and bool(_HAS_WORD.search(content))


@dataclass
class BoxReadability:
    index: int
    content: str
    word_count: int
    flesch_reading_ease: float | None


def per_box_readability(boxes: list[Box]) -> list[BoxReadability]:
    results = []
    for i, b in enumerate(boxes):
        if b.category != "text" or not b.content:
            continue
        word_count = len(b.content.split())
        flesch = None
        if _is_scorable(b.content, word_count):
            try:
                flesch = textstat.flesch_reading_ease(b.content)
            except ZeroDivisionError:
                flesch = None
        results.append(BoxReadability(index=i, content=b.content, word_count=word_count, flesch_reading_ease=flesch))
    return results


def long_box_flags(boxes: list[Box], word_threshold: int = LONG_BOX_WORD_THRESHOLD, excluded: set[int] = frozenset()) -> list[dict]:
    """`excluded` (see flow.compute_excluded_indices) keeps the closing-band caption out
    of this check -- a footer tagline is expected to read as a full sentence, not a
    "should have been compressed" defect."""
    return [
        {"index": i, "word_count": len(b.content.split()), "content": b.content}
        for i, b in enumerate(boxes)
        if i not in excluded and b.category == "text" and b.content and len(b.content.split()) > word_threshold
    ]


@dataclass
class ReadabilityReport:
    flesch_avg: float | None
    max_box_word_count: int
    long_box_flags: list[dict]
    per_box: list[BoxReadability]


def analyze_readability(
    boxes: list[Box], word_threshold: int = LONG_BOX_WORD_THRESHOLD, excluded: set[int] = frozenset()
) -> ReadabilityReport:
    per_box = per_box_readability(boxes)
    scored = [r.flesch_reading_ease for r in per_box if r.flesch_reading_ease is not None]
    return ReadabilityReport(
        flesch_avg=(sum(scored) / len(scored)) if scored else None,
        max_box_word_count=max((r.word_count for r in per_box), default=0),
        long_box_flags=long_box_flags(boxes, word_threshold, excluded),
        per_box=per_box,
    )
