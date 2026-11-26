"""Pixel-level rendering-quality metrics: estimated font size and ink crowding.

Deliberate, explicit exception to this project's usual "no pixel analysis
needed" stance (see CLAUDE.md) -- that stance is about not needing to re-run
OCR for *content* (the VLM already transcribed it). Measuring *rendering
geometry* (actual glyph height, actual ink density within a box) is a
different concern the VLM's transcription never captured: character count
per box area can't tell you whether text was rendered at a genuinely
too-small font size, only pixels can.

Font-size measurement uses real OCR (pytesseract) word-level bounding boxes,
run ONCE per card (not per-box crop -- text detection on tiny individually
-cropped snippets is unreliable, confirmed empirically: both EasyOCR and
Tesseract independently hallucinated/failed on isolated small captions that
they read correctly once given the whole page for context). Each VLM text
box is matched against OCR words by centroid-containment, each matched
word's height is clipped to the VLM box's own y-range (guards against a
merged/bled OCR polygon spanning into a neighboring line), outliers are
trimmed, and the box's representative size is the MEAN of what survives.
Falls back to a row-projection ink-profile heuristic (the original method)
when OCR finds nothing in a box, so numeric-only or stylized text some OCR
passes miss doesn't just go unmeasured.
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pytesseract
from PIL import Image

from .parse import Box

Confidence = Literal["ok", "low_contrast", "busy_background", "no_ink_detected", "no_ocr_match"]

_MIN_PLAUSIBLE_LINE_PX = 4.0  # below this, no real legible text renders this small -- if OCR
# found nothing AND the row-projection fallback lands under this floor, the fallback measurement
# itself is almost certainly a sliver of noise (thin anti-aliasing, a stray pixel), not real text;
# don't report it as "ok" with a fabricated number, same "don't fabricate" policy as the other
# confidence gates in this module.

_OCR_MIN_CONF = 30  # below this, tesseract's own confidence says "don't trust this read" at all
_OCR_OUTLIER_LOW, _OCR_OUTLIER_HIGH = 0.5, 1.8  # trim matched heights outside this multiple of
# the group's own median before averaging -- confidence alone isn't a reliable outlier signal
# (observed a conf=96 word with an obviously-wrong merged-stroke height), a robust median-relative
# trim catches what confidence-filtering alone misses.


def _ocr_words_full_page(image: Image.Image) -> list[tuple[float, float, float, float, str, int]]:
    """Run OCR once for the whole card; returns (x1, y1, x2, y2, text, conf) per detected word."""
    data = pytesseract.image_to_data(image.convert("RGB"), output_type=pytesseract.Output.DICT)
    words = []
    for j in range(len(data["text"])):
        if not data["text"][j].strip():
            continue
        x1, y1 = float(data["left"][j]), float(data["top"][j])
        words.append((x1, y1, x1 + data["width"][j], y1 + data["height"][j], data["text"][j], int(data["conf"][j])))
    return words


_MATCH_Y_MARGIN_FRAC = 0.06  # tolerate OCR words whose centroid falls up to this fraction of the
# box's own height beyond its top/bottom edges. VLM boxes are sometimes truncated by just a few
# pixels right at the boundary (confirmed: a paragraph's last line had its centroid land ~5px
# past the box's bottom edge and got silently dropped) -- strict containment would lose real
# content that belongs to the box rather than just being tolerant of imprecise VLM geometry.
# Calibrated against a real adjacent-box case: large enough to catch that ~5px miss, small
# enough to NOT also pull in a neighboring (also-truncated) box's bled-over first line, which
# a wider margin (tried 0.12) did.


def _ocr_match_for_box(
    b: Box, ocr_words: list[tuple[float, float, float, float, str, int]]
) -> tuple[float, tuple[float, float, float, float]] | None:
    """Returns (avg_height, union_bbox) from OCR words matched to this VLM box, or None if
    nothing matched. union_bbox is the tight bounding box of the surviving (outlier-trimmed)
    OCR words -- more accurate than the VLM's own box for visualization purposes, since VLM
    boxes are often imprecisely aligned (confirmed on real cards: several VLM boxes visibly
    clip the text they're meant to bound). Matching uses a small Y margin around the VLM box
    (see _MATCH_Y_MARGIN_FRAC) and does NOT clip matched words to the box's own y-range -- a
    truncated VLM box shouldn't also truncate the height of a legitimately-matched word."""
    bx1, by1, bx2, by2 = b.px
    y_margin = _MATCH_Y_MARGIN_FRAC * (by2 - by1)
    candidates = []  # (height, x1, y1, x2, y2) -- word's own natural extent, unclipped
    for wx1, wy1, wx2, wy2, _text, conf in ocr_words:
        if conf < _OCR_MIN_CONF:
            continue
        wcx, wcy = (wx1 + wx2) / 2, (wy1 + wy2) / 2
        if not (bx1 <= wcx <= bx2 and (by1 - y_margin) <= wcy <= (by2 + y_margin)):
            continue
        h = wy2 - wy1
        if h > 0:
            candidates.append((h, wx1, wy1, wx2, wy2))

    if not candidates:
        return None

    heights = [c[0] for c in candidates]
    if len(heights) == 1:
        survivors = candidates
    else:
        median_h = statistics.median(heights)
        survivors = [c for c in candidates if _OCR_OUTLIER_LOW * median_h <= c[0] <= _OCR_OUTLIER_HIGH * median_h]
        if not survivors:
            survivors = candidates

    avg_height = statistics.mean(c[0] for c in survivors)
    union_bbox = (
        min(c[1] for c in survivors),
        min(c[2] for c in survivors),
        max(c[3] for c in survivors),
        max(c[4] for c in survivors),
    )
    return avg_height, union_bbox

_BUSY_BACKGROUND_MIN_BG_FRAC = 0.35  # if even the single most common color covers less than
# this fraction of the crop, no flat "background" assumption holds (photo/gradient/busy region)
_LOW_CONTRAST_INK_RATIO = 0.005  # ink ratio below/above this (or 1 - this) -> split likely failed
_MIN_COLOR_DIST_FLOOR = 25.0
_QUANTIZE_STEP = 8  # coarsen colors before mode-finding, so anti-aliasing noise doesn't split
# what's visually one background color into many distinct exact-match buckets


def _clamp_box(px: tuple[float, float, float, float], width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = px
    return (
        max(0, min(width, int(round(x1)))),
        max(0, min(height, int(round(y1)))),
        max(0, min(width, int(round(x2)))),
        max(0, min(height, int(round(y2)))),
    )


def _background_estimate(arr: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Dominant color of the WHOLE crop (not just a border ring) as the background
    estimate. VLM boxes are tight-fitted around the visible text, so a border-ring
    sample often catches glyph edges, not pure background -- but background is still
    reliably the plurality color across the box as long as ink coverage stays under
    ~50% (true for essentially all real text rendering), so a quantized color mode
    over the full crop is robust to tight cropping in a way ring-sampling isn't.
    Returns (background_rgb, background_pixel_fraction, background_cluster_std)."""
    flat = arr.reshape(-1, 3)
    quantized = (flat // _QUANTIZE_STEP * _QUANTIZE_STEP).astype(int)
    colors, inverse, counts = np.unique(quantized, axis=0, return_inverse=True, return_counts=True)
    mode_idx = counts.argmax()
    bg = colors[mode_idx].astype(float)

    dist = np.linalg.norm(flat - bg, axis=1)
    bg_cluster = dist < 40.0  # rough initial cluster of "close to background color" pixels
    bg_frac = float(bg_cluster.mean())
    bg_std = float(dist[bg_cluster].std()) if bg_cluster.any() else 0.0
    return bg, bg_frac, bg_std


def _segment_lines(active: np.ndarray, box_height_px: int) -> list[tuple[int, int]]:
    """Row-projection line segmentation: contiguous active-row runs are candidate
    lines, merged across small (anti-aliasing/descender) gaps, with too-thin bands
    discarded as noise."""
    raw_bands: list[tuple[int, int]] = []
    start = None
    for i, is_active in enumerate(active):
        if is_active and start is None:
            start = i
        elif not is_active and start is not None:
            raw_bands.append((start, i - 1))
            start = None
    if start is not None:
        raw_bands.append((start, len(active) - 1))

    if not raw_bands:
        return []

    median_h = statistics.median([end - s + 1 for s, end in raw_bands])
    merged = [raw_bands[0]]
    for s, end in raw_bands[1:]:
        prev_s, prev_end = merged[-1]
        gap = s - prev_end - 1
        if gap < max(2, 0.15 * median_h):
            merged[-1] = (prev_s, end)
        else:
            merged.append((s, end))

    min_band_h = max(3, 0.05 * box_height_px)
    return [(s, end) for s, end in merged if (end - s + 1) >= min_band_h]


@dataclass
class BoxGlyphMetrics:
    index: int
    content: str
    line_height_px: float | None
    relative_line_height: float | None
    ink_coverage_ratio: float | None
    confidence: Confidence
    ocr_bbox: tuple[float, float, float, float] | None = None  # tight union of the OCR words
    # matched to this box, in image pixel space -- more accurate than the VLM's own box.px for
    # visualization, since VLM boxes are often imprecisely aligned (confirmed on real cards).
    # None when OCR matched nothing (the row-projection fallback was used, or no measurement at all).


def _glyph_metrics_for_box(
    image: Image.Image,
    idx: int,
    b: Box,
    canvas_diag: float,
    ocr_words: list[tuple[float, float, float, float, str, int]],
) -> BoxGlyphMetrics:
    width, height = image.size
    x1, y1, x2, y2 = _clamp_box(b.px, width, height)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return BoxGlyphMetrics(idx, b.content, None, None, None, "no_ink_detected")

    arr = np.asarray(image.crop((x1, y1, x2, y2)).convert("RGB"), dtype=float)
    bg, bg_frac, bg_std = _background_estimate(arr)

    if bg_frac < _BUSY_BACKGROUND_MIN_BG_FRAC:
        return BoxGlyphMetrics(idx, b.content, None, None, None, "busy_background")

    dist = np.linalg.norm(arr - bg, axis=-1)
    threshold = max(_MIN_COLOR_DIST_FLOOR, 3 * bg_std)
    mask = dist > threshold
    ink_ratio = float(mask.mean())

    if ink_ratio < _LOW_CONTRAST_INK_RATIO or ink_ratio > (1 - _LOW_CONTRAST_INK_RATIO):
        return BoxGlyphMetrics(idx, b.content, None, None, None, "low_contrast")

    box_width_px = x2 - x1
    box_height_px = y2 - y1
    row_ink = mask.sum(axis=1)
    active = row_ink > max(1, 0.02 * box_width_px)

    bands = _segment_lines(active, box_height_px)

    if len(bands) < 2:
        active_rows = np.where(active)[0]
        if len(active_rows) == 0:
            return BoxGlyphMetrics(idx, b.content, None, None, None, "no_ink_detected")
        fallback_line_height = float(active_rows[-1] - active_rows[0] + 1)
    else:
        fallback_line_height = statistics.median([end - s + 1 for s, end in bands])

    # Font size: OCR-measured average word height is primary (real glyph geometry, not a
    # row-count heuristic); fall back to the row-projection estimate only when OCR matched
    # nothing in this box (e.g. stylized/numeric text some OCR passes miss).
    ocr_match = _ocr_match_for_box(b, ocr_words)
    ocr_bbox = None
    if ocr_match is not None:
        line_height_px, ocr_bbox = ocr_match
    elif fallback_line_height >= _MIN_PLAUSIBLE_LINE_PX:
        line_height_px = float(fallback_line_height)
    else:
        return BoxGlyphMetrics(idx, b.content, None, None, round(ink_ratio, 4), "no_ocr_match")

    return BoxGlyphMetrics(
        index=idx,
        content=b.content,
        line_height_px=round(line_height_px, 2),
        relative_line_height=round(line_height_px / canvas_diag, 5),
        ink_coverage_ratio=round(ink_ratio, 4),
        ocr_bbox=ocr_bbox,
        confidence="ok",
    )


@dataclass
class RenderingReport:
    per_box: list[BoxGlyphMetrics]
    small_font_flags: list[dict]
    low_confidence_boxes: list[int]


def analyze_rendering(
    boxes: list[Box],
    image: Image.Image,
    small_font_rel_threshold: float = 0.005,
) -> RenderingReport:
    """Thresholds calibrated by inspecting actual crops across the 5 real cards in data/:
    small_font_rel_threshold sits just below the smallest genuinely-fine small-caps label
    found (~0.0054, "LEADERSHIP") and above the cluster of clearly-broken tiny measurements
    (~0.0011-0.0049) that turned out to be box-detection defects (vertically truncated or
    content-mismatched boxes), not real small text -- see rendering.py's module docstring.
    Both cases are worth surfacing either way (small text to read, or a bad box either way),
    they just call for different follow-up, which isn't resolvable from geometry alone.
    relative_line_height is normalized by canvas DIAGONAL, not height alone -- height-only
    normalization isn't orientation-invariant (a 1536x1024 landscape card and a 1024x1536
    portrait card have the same two side lengths, and identical absolute font sizes should
    score identically regardless of which side is "up"; diagonal is symmetric under swapping
    width/height, so it doesn't have that bias). Caught via a real card (kk.png, landscape)
    scoring differently than the portrait calibration set would have for the same font size."""
    canvas_width, canvas_height = image.size
    canvas_diag = math.hypot(canvas_width, canvas_height)
    ocr_words = _ocr_words_full_page(image)  # once per card, not once per box -- see module docstring
    per_box = [
        _glyph_metrics_for_box(image, i, b, canvas_diag, ocr_words)
        for i, b in enumerate(boxes)
        if b.elem_type == "text"
    ]

    small_font_flags = [
        {"index": m.index, "relative_line_height": m.relative_line_height, "content": m.content, "ocr_bbox": m.ocr_bbox}
        for m in per_box
        if m.confidence == "ok" and m.relative_line_height < small_font_rel_threshold
    ]
    low_confidence_boxes = [m.index for m in per_box if m.confidence != "ok"]

    return RenderingReport(
        per_box=per_box,
        small_font_flags=small_font_flags,
        low_confidence_boxes=low_confidence_boxes,
    )


def _ocr_lines_full_page(image: Image.Image) -> list[dict]:
    """Group OCR words into lines using tesseract's OWN line grouping (block/paragraph/line
    number), completely independent of any VLM box. This sidesteps VLM-box matching entirely --
    no need to reconcile against boxes that are sometimes truncated or misaligned (confirmed on
    real cards), since the line's extent comes purely from where tesseract itself found text."""
    data = pytesseract.image_to_data(image.convert("RGB"), output_type=pytesseract.Output.DICT)
    lines: dict[tuple[int, int, int], list[tuple[float, float, float, float, float, str]]] = {}
    for j in range(len(data["text"])):
        text = data["text"][j]
        if not text.strip() or int(data["conf"][j]) < _OCR_MIN_CONF:
            continue
        key = (data["block_num"][j], data["par_num"][j], data["line_num"][j])
        x1, y1 = float(data["left"][j]), float(data["top"][j])
        x2, y2 = x1 + data["width"][j], y1 + data["height"][j]
        lines.setdefault(key, []).append((x1, y1, x2, y2, float(data["height"][j]), text))

    results = []
    for words in lines.values():
        words.sort(key=lambda w: w[0])  # left-to-right

        # Tesseract's line grouping assumes normal document flow and doesn't know this is a
        # multi-column infographic -- it will happily merge unrelated captions from different
        # columns into one "line" just because they share a similar y-coordinate. Split back
        # apart wherever the horizontal gap between adjacent words is large relative to the
        # REST OF THIS LINE'S OWN word-spacing (not a fixed multiple of font height, which is
        # too tight and fragments normal justified/wide word-spacing into single-word noise) --
        # cross-column gaps are hundreds of px, real word-spacing is a few to ~15px.
        median_h_all = statistics.median(w[4] for w in words)
        if len(words) > 1:
            word_gaps = [words[i + 1][0] - words[i][2] for i in range(len(words) - 1)]
            median_gap = statistics.median(word_gaps)
            gap_threshold = max(60.0, 4 * median_gap, 3 * median_h_all)
        else:
            gap_threshold = float("inf")
        clusters: list[list[tuple[float, float, float, float, float, str]]] = [[words[0]]]
        for w in words[1:]:
            prev = clusters[-1][-1]
            if w[0] - prev[2] > gap_threshold:
                clusters.append([w])
            else:
                clusters[-1].append(w)

        for cluster in clusters:
            content = " ".join(w[5] for w in cluster)
            alnum_count = sum(1 for ch in content if ch.isalnum())
            bbox_width = max(w[2] for w in cluster) - min(w[0] for w in cluster)
            if alnum_count < 3 or bbox_width < 20:
                continue  # a lone character/digit/punctuation fragment -- almost certainly OCR
                # noise (misread glyph, stray artifact) at this size, not real flaggable text

            heights = [w[4] for w in cluster]
            median_h = statistics.median(heights)
            survivors = [w for w in cluster if _OCR_OUTLIER_LOW * median_h <= w[4] <= _OCR_OUTLIER_HIGH * median_h] or cluster
            results.append(
                {
                    "bbox": (
                        min(w[0] for w in cluster),
                        min(w[1] for w in cluster),
                        max(w[2] for w in cluster),
                        max(w[3] for w in cluster),
                    ),
                    "height": statistics.mean(w[4] for w in survivors),
                    "content": content,
                }
            )
    return results


def analyze_small_text_ocr(image: Image.Image, small_font_rel_threshold: float = 0.005) -> list[dict]:
    """Small-text flags computed purely from OCR line geometry -- no VLM box lookup at all,
    for the small-text overlay specifically (see rendering.py's module docstring for why VLM
    box matching, while useful for per-box metrics, isn't needed for this particular flag)."""
    canvas_diag = math.hypot(*image.size)
    flags = []
    for line in _ocr_lines_full_page(image):
        rel_h = line["height"] / canvas_diag
        if rel_h < small_font_rel_threshold:
            flags.append({"bbox": line["bbox"], "relative_line_height": round(rel_h, 5), "content": line["content"]})
    return sorted(flags, key=lambda f: f["relative_line_height"])
