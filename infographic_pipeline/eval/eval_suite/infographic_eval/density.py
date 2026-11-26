"""Text/visual density metrics computed purely from box geometry + content strings."""

from __future__ import annotations

import statistics
from dataclasses import dataclass

import numpy as np

from .parse import Box


def _area(box: Box) -> float:
    x1, y1, x2, y2 = box.px
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def text_area_ratio(boxes: list[Box], width: int, height: int) -> float:
    text_area = sum(_area(b) for b in boxes if b.category == "text")
    return text_area / (width * height)


def text_to_visual_ratio(boxes: list[Box]) -> float:
    text_area = sum(_area(b) for b in boxes if b.category == "text")
    visual_area = sum(_area(b) for b in boxes if b.category in ("visual", "graph"))
    return text_area / visual_area if visual_area > 0 else float("inf")


def words_per_box(boxes: list[Box]) -> dict[int, int]:
    """Text boxes only; empty-content boxes (grounding failures) are excluded,
    not zero-word boxes — see parse.empty_content_violations for those."""
    return {i: len(b.content.split()) for i, b in enumerate(boxes) if b.category == "text" and b.content}


def _z_score_outliers(values: dict[int, float], z_thresh: float) -> list[int]:
    if len(values) < 3:
        return []
    arr = np.array(list(values.values()))
    mean, std = arr.mean(), arr.std()
    if std == 0:
        return []
    return [idx for idx, v in values.items() if (v - mean) / std > z_thresh]


def word_count_outliers(boxes: list[Box], z_thresh: float = 2.0, excluded: set[int] = frozenset()) -> list[dict]:
    """Boxes with unusually high word count relative to the rest of this card's
    text boxes. A stand-in for the role-aware check the spec describes ("high word
    count for their apparent role") until hierarchy.py's role inference exists —
    this flags card-relative outliers instead of role-relative ones.

    `excluded` (see flow.compute_excluded_indices) drops the closing-band caption
    from the population entirely, not just from the flagged results — a footer
    tagline is expected to read as a full sentence, so it shouldn't count as evidence
    the rest of the card's captions are unusually long, nor get flagged itself for
    being exactly what it's supposed to be.
    """
    counts = {i: c for i, c in words_per_box(boxes).items() if i not in excluded}
    return [
        {"index": idx, "word_count": counts[idx], "content": boxes[idx].content}
        for idx in _z_score_outliers(counts, z_thresh)
    ]


def char_density_per_box(boxes: list[Box]) -> dict[int, float]:
    result = {}
    for i, b in enumerate(boxes):
        if b.category != "text" or not b.content:
            continue
        area = _area(b)
        if area > 0:
            result[i] = len(b.content) / area
    return result


def cramped_box_flags(boxes: list[Box], z_thresh: float = 2.0) -> list[dict]:
    densities = char_density_per_box(boxes)
    return [
        {"index": idx, "char_density": round(densities[idx], 5), "content": boxes[idx].content}
        for idx in _z_score_outliers(densities, z_thresh)
    ]


def _is_contained(inner: Box, outer_boxes: list[Box], frac: float = 0.7) -> bool:
    ix1, iy1, ix2, iy2 = inner.px
    i_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if i_area <= 0:
        return False
    for o in outer_boxes:
        if o is inner:
            continue
        ox1, oy1, ox2, oy2 = o.px
        ax1, ay1 = max(ix1, ox1), max(iy1, oy1)
        ax2, ay2 = min(ix2, ox2), min(iy2, oy2)
        inter = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
        if inter / i_area > frac:
            return True
    return False


def _crowding_candidate_boxes(boxes: list[Box]) -> list[tuple[int, Box]]:
    """Primary TEXT content boxes for spacing analysis: "combined" boxes (each already
    representing one merged cluster) plus any other text/graph box not subsumed by one --
    mirrors flow.py's eligibility filtering, kept local here to avoid cross-module coupling.
    Scoped to text-bearing content (category text/graph, not plain "visual" icons/images):
    this is a TEXT crowding check, and a standalone icon's spacing (e.g. a process-flow
    diagram's connector arrow sitting intentionally close to the icon it links) is a decorative
    layout choice, not a text-crowding defect -- confirmed on real data, where treating icons as
    peers flagged a repeated "arrow next to icon" pattern that's by design, not crowded."""
    combined = [b for b in boxes if b.elem_type == "combined"]
    return [
        (i, b)
        for i, b in enumerate(boxes)
        if b.category in {"text", "graph"} and (b.elem_type == "combined" or not _is_contained(b, combined))
    ]


_MAX_WIDTH_VS_ROW_MEDIAN = 2.5  # a box this many times wider than its row's own median width
# isn't a peer element in the sequence -- it's a background/connective element (a timeline's
# full-width spine, a wide banner image) that happens to share a y-band with the real peers,
# and comparing gaps against something that size produces meaningless huge "overlaps".


def _y_overlap_frac(a: Box, b: Box) -> float:
    ay1, ay2 = a.px[1], a.px[3]
    by1, by2 = b.px[1], b.px[3]
    inter = max(0.0, min(ay2, by2) - max(ay1, by1))
    shorter = min(ay2 - ay1, by2 - by1)
    return inter / shorter if shorter > 0 else 0.0


_MAX_ROW_SPAN_FRAC = 1.4  # a box can only join a row if doing so keeps the row's total y-span
# (max y2 - min y1 across all members) within this multiple of the row's own median box height.
# Y-overlap-with-any-member alone still permits transitive chaining (A overlaps B, B overlaps C,
# but A and C don't overlap each other, yet a naive union-find style join would still put all
# three in one row) -- this caps how far that chaining can drift a row from what a real single
# visual sequence looks like.


def _cluster_rows(candidates: list[tuple[int, Box]], min_y_overlap_frac: float = 0.4) -> list[list[tuple[int, Box]]]:
    """Group boxes into visual rows by actual Y-RANGE overlap -- not distance-to-running-mean,
    which lets a chain of boxes drift the row's effective center far enough to admit a box that
    doesn't actually vertically overlap any single member (confirmed: a title and the caption
    stacked directly below it got chained into one "row" this way, despite having zero Y overlap
    with each other). A box joins a row only if it substantially overlaps at least one existing
    member's own Y-range AND doing so keeps the row's total span bounded (see _MAX_ROW_SPAN_FRAC)."""
    items = sorted(candidates, key=lambda t: (t[1].px[1] + t[1].px[3]) / 2)
    rows: list[list[tuple[int, Box]]] = []
    for i, b in items:
        by1, by2 = b.px[1], b.px[3]
        for row in rows:
            if not any(_y_overlap_frac(b, rb) >= min_y_overlap_frac for _, rb in row):
                continue
            heights = [rb.px[3] - rb.px[1] for _, rb in row] + [by2 - by1]
            span = max(max(rb.px[3] for _, rb in row), by2) - min(min(rb.px[1] for _, rb in row), by1)
            if span <= _MAX_ROW_SPAN_FRAC * statistics.median(heights):
                row.append((i, b))
                break
        else:
            rows.append([(i, b)])

    filtered_rows = []
    for row in rows:
        widths = [rb.px[2] - rb.px[0] for _, rb in row]
        median_w = statistics.median(widths)
        filtered_rows.append([(i, rb) for (i, rb), w in zip(row, widths) if w <= _MAX_WIDTH_VS_ROW_MEDIAN * median_w])
    return [row for row in filtered_rows if len(row) >= 3]


_MAX_X_OVERLAP_FRAC = 0.3  # two "row" members whose X-ranges overlap more than this aren't
# actually side-by-side horizontal peers -- they're vertically stacked (e.g. a two-line logo
# lockup like "Hilton" directly over "LEADERSHIP", sharing nearly the same x-span) that happened
# to satisfy the Y-overlap row test. A real horizontal sequence has members spread out in X.


def _x_overlap_frac(a: Box, b: Box) -> float:
    ax1, ax2 = a.px[0], a.px[2]
    bx1, bx2 = b.px[0], b.px[2]
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    shorter = min(ax2 - ax1, bx2 - bx1)
    return inter / shorter if shorter > 0 else 0.0


_ABS_GAP_FRAC_OF_WIDTH = 0.12  # a gap narrower than this fraction of the row's own median box
# WIDTH is absolutely cramped regardless of how it compares to its row peers -- catches the case
# where a WHOLE row is uniformly tight (no single gap stands out as a *relative* outlier, but
# they're all objectively narrow), the same reason rendering.py's small-font check needed both a
# relative (z-score/peer-outlier) AND an absolute threshold. Width, not height, is the right
# reference scale for a HORIZONTAL gap -- box height here reflects a multi-line caption block's
# vertical extent, which has no relationship to how much horizontal breathing room looks normal;
# calibrated against real data (a timeline row) where gap/width ratios cleanly split into a
# "comfortable" cluster (0.15-0.23) and a "tight" cluster (0.06-0.10).


def adjacent_spacing_flags(boxes: list[Box], z_thresh: float = -1.5, abs_gap_frac: float = _ABS_GAP_FRAC_OF_WIDTH) -> list[dict]:
    """Flags pairs of horizontally-adjacent same-row elements whose gap is EITHER unusually
    small relative to the rest of that row's own spacing (or literally overlapping), OR
    absolutely small relative to the row's typical box width regardless of its peers -- crowding
    BETWEEN elements (e.g. a timeline's milestones packed tighter at one point than elsewhere, or
    a whole row uniformly packed with no single standout gap), distinct from cramped_box_flags'
    crowding WITHIN a single element's own box."""
    rows = _cluster_rows(_crowding_candidate_boxes(boxes))
    flags = []
    for row in rows:
        row_sorted = sorted(row, key=lambda t: t[1].px[0])
        median_w = statistics.median(rb.px[2] - rb.px[0] for _, rb in row_sorted)
        abs_threshold = abs_gap_frac * median_w
        gaps = [
            (row_sorted[k + 1][1].px[0] - row_sorted[k][1].px[2], row_sorted[k][0], row_sorted[k + 1][0])
            for k in range(len(row_sorted) - 1)
            if _x_overlap_frac(row_sorted[k][1], row_sorted[k + 1][1]) <= _MAX_X_OVERLAP_FRAC
        ]
        gap_values = [g[0] for g in gaps]
        if len(gap_values) < 3:
            continue
        mean_g, std_g = statistics.mean(gap_values), statistics.pstdev(gap_values)
        for gap, i1, i2 in gaps:
            overlap = gap < 0
            z = (gap - mean_g) / std_g if std_g > 0 else 0.0
            is_absolute = gap < abs_threshold
            if overlap or z <= z_thresh or is_absolute:
                reason = "overlap" if overlap else ("relative_outlier" if z <= z_thresh else "absolute_narrow")
                flags.append(
                    {
                        "index_a": i1,
                        "index_b": i2,
                        "gap_px": round(gap, 1),
                        "z_score": round(z, 2),
                        "overlap": overlap,
                        "reason": reason,
                        "content_a": boxes[i1].content,
                        "content_b": boxes[i2].content,
                    }
                )
    return flags


@dataclass
class DensityReport:
    text_area_ratio: float
    text_to_visual_ratio: float
    words_per_box: dict[int, int]
    word_count_outliers: list[dict]
    cramped_box_flags: list[dict]
    adjacent_spacing_flags: list[dict]


def analyze_density(boxes: list[Box], width: int, height: int, excluded: set[int] = frozenset()) -> DensityReport:
    return DensityReport(
        text_area_ratio=text_area_ratio(boxes, width, height),
        text_to_visual_ratio=text_to_visual_ratio(boxes),
        words_per_box=words_per_box(boxes),
        word_count_outliers=word_count_outliers(boxes, excluded=excluded),
        cramped_box_flags=cramped_box_flags(boxes),
        adjacent_spacing_flags=adjacent_spacing_flags(boxes),
    )
