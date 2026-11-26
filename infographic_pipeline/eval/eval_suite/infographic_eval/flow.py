"""Semantic reading-flow metric, plus order-agnostic topic-set cohesion.

An LLM is given only the *content* of text/graph boxes (no coordinates, no
box order) and asked to find clusters of related facts, classifying each
cluster as a `sequence` (order matters -- step 1 -> step 2, cause -> effect)
or a `set` (facts belong to the same specific topic/entity but have no
intended order, e.g. an icon + a stat + a caption all about the same
entity). Coordinates are withheld deliberately: if the LLM saw position it
could infer/derive its answer from layout, which would make comparing that
answer back against layout circular.

`sequence` clusters are walked centroid-to-centroid (geometry.box_centroid)
to check whether the spatial layout actually supports that narrative --
consistent direction, no backtracking, no sudden long jumps (scored here).
`set` clusters are checked for spatial cohesion instead -- do all members
sit near each other? -- scored in groups.py, since order plays no role
there.

Many infographics are legitimately a set of independent facts with no
relation to anything else at all (e.g. unrelated stat+caption pairs side by
side). The LLM is explicitly told this is normal, and a card with zero real
clusters of a given kind reports that kind's card-level score as None /
applicable=False -- never a low score.
"""

from __future__ import annotations

import json
import math
import random
import statistics
import warnings
from dataclasses import dataclass
from itertools import combinations

from shapely.geometry import box as shapely_box
from shapely.ops import unary_union

from .geometry import box_centroid
from .groups import GroupReport, score_group
from .llm_client import LLMClient
from .parse import Box

_JUMP_RATIO = 2.5  # a step this many times longer than the flow's median step is a distance outlier
_JUMP_ABS_FRAC = 0.25  # a step covering this fraction of the canvas diagonal is a distance outlier
# regardless of the flow's own median -- needed because short flows (2-3 steps) have too few
# samples for a local median to mean anything; one big step just drags its own baseline up.
# Both feed jump_outlier_frac, a gradual score component -- moderate jumps should still cost
# some score even if they don't rise to an explicit human-reviewable flag.
_SHARP_TURN_DEG = 100  # a turn sharper than this (near-reversal, more than a right-angle row/column
# wrap) combined with a jump is flagged
_HUGE_JUMP_FRAC = 0.3  # bar for the compound flag: angular deviation alone, or a merely-outlier
# -sized jump alone, isn't enough on its own -- flag when a step is BOTH a sharp reversal AND
# covers a genuinely huge span of the canvas.
_VERY_HUGE_JUMP_FRAC = 0.5  # a step covering this much of the canvas diagonal is flagged on
# distance alone, no direction-reversal required. A 2-node flow (one hop, e.g. two genuinely
# related facts placed in opposite corners) structurally can't have a "turn" to compare against --
# but a single walk covering half the canvas diagonal is still worth surfacing regardless of
# direction, so direction-change is a lesser factor here, not a hard gate.
_HOP_VIOLATION_SIDE_FRAC = 0.35  # a box that projects onto the hop's own line (t in [0, 1] --
# genuinely between the two endpoints, not behind the start or beyond the destination) with a
# perpendicular offset under this fraction of the hop's length counts as "the hop travels over
# it": a physically incoherent reading path even when direction/jump-size alone wouldn't flag it
# (e.g. the very first step has no prior direction to reverse against, so the sharp-turn check
# can't catch it; this check can, since it only needs relative geometry, not history). Checking
# distance-to-current-node alone (the original approach) isn't enough -- a box can be near the
# CURRENT position without being anywhere near the path to the NEXT one (e.g. directly behind
# you); the projection+perpendicular-offset test is what actually captures "passes over".

_SYSTEM_PROMPT = (
    "You are analyzing the semantic content of an infographic's facts, given only their text -- "
    "no layout, position, or coordinate information. Group facts that are genuinely related into "
    "clusters, and classify EACH cluster as one of two kinds:\n\n"
    "- \"sequence\": order matters -- one fact directly explains, quantifies, leads to, or is a "
    "direct consequence of another (e.g. general fact -> supporting detail, step 1 -> step 2, "
    "cause -> effect, stat -> explanation of that stat). List its `indices` in that reading order.\n"
    "- \"set\": the facts are clearly about the same specific entity/topic and are meant to be read "
    "together, but NO fact logically precedes another -- there is no direction, no before/after "
    "(e.g. an icon depicting a trophy + the stat '59' + the caption 'Condé Nast Awards', all about "
    "the same specific award: none of the three comes 'before' the others). `indices` order carries "
    "no meaning for a set.\n\n"
    "Many infographics present entirely independent, unrelated facts side by side -- this is normal "
    "and expected, not a defect. Only cluster facts together if there is a genuine, specific "
    "connection between them; do not force unrelated facts together. Sharing a broad theme or "
    "category alone (e.g. both being award-related, or both being about expansion) is NOT sufficient "
    "reason to cluster two facts -- they must be about the same specific entity/topic, or one must "
    "directly explain/quantify/lead to/be a consequence of the other. When in doubt, treat them as "
    "standalone rather than forcing them into a cluster, and prefer \"set\" over \"sequence\" unless "
    "there is a genuine, specific direction to the relationship -- do not invent an order where none "
    "exists. It is completely valid to return zero clusters if every fact is independent. A common "
    "trap: a hub-and-spoke or grid layout lists several distinct milestones/features/products under "
    "one shared heading (e.g. 'Room service launched in 1930', 'TVs added to rooms in 1947', "
    "'Avoided west-facing rooms in 1925', 'Digital Key app added' -- all under a 'Comfort "
    "Innovations' theme). These are independent facts, NOT a sequence, even though they could "
    "technically be read in some order (chronological or otherwise) and even though a plausible-"
    "looking reading order can always be constructed after the fact -- being orderable is not the "
    "same as one fact explaining/quantifying/causing another. Do not sequence a list of parallel "
    "items just because they share an umbrella heading; each stays standalone (or forms a \"set\" "
    "only with the ONE specific item it individually pairs with, e.g. its own icon or its own "
    "caption -- never with sibling items from the same list). If a short "
    "connective/divider token (e.g. 'VS.', 'vs', '&', 'and') is being compared against two other "
    "facts, place it BETWEEN the two facts it connects in a sequence, not ahead of both -- it marks "
    "the transition from one to the other, not a separate step before either. Only ever reference the "
    "integer `index` values you are given -- never invent new ones. Respond with JSON only."
)


class FlowParseError(Exception):
    pass


_NON_INFORMATIVE = {"tm", "(tm)", "™", "®", "©", "(c)", "(r)"}
# a narrow denylist, not a broad length/token heuristic -- a broad "short + no digit + <=1 token"
# rule would also catch legitimate short content this pipeline depends on, e.g. the "VS." connective
# token _SYSTEM_PROMPT is explicitly tuned to place between two compared facts.


def _is_informative(content: str) -> bool:
    stripped = content.strip().strip("™®©").strip().lower()
    return stripped not in _NON_INFORMATIVE and stripped != ""


_SUBSUME_FRAC = 0.7  # a text/graph box this contained (by area) within a "combined" or "graph"
# box's span is treated as a fragment of that entity, not a separate one -- otherwise the same
# content would be sent to the LLM twice (once fragmented, once merged/charted), which corrupts
# both the semantic grouping and the flow-distance math (a near-zero-distance step to your own
# sub-component trivially inflates consistency). Graph boxes are containers for the same reason
# combined boxes are: a chart's own internal numbers/axis labels/dates are fragments of that one
# chart entity, not independent facts, even when the detector also emits them as separate text boxes.


def _is_subsumed(b: Box, container_boxes: list[Box]) -> bool:
    bx1, by1, bx2, by2 = b.px
    b_area = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    if b_area <= 0:
        return False
    for c in container_boxes:
        if c is b:
            continue
        cx1, cy1, cx2, cy2 = c.px
        ix1, iy1 = max(bx1, cx1), max(by1, cy1)
        ix2, iy2 = min(bx2, cx2), min(by2, cy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter / b_area > _SUBSUME_FRAC:
            return True
    return False


_WRAPPER_MIN_COMBINED_CHILDREN = 2  # a "graph" box that itself contains this many "combined" boxes
# is a redundant whole-diagram wrapper (e.g. a big "Circular diagram illustrating 7 leadership
# principles" box drawn around 7 nodes that each already have their own combined box) -- the
# per-node combined boxes already represent the diagram, so the wrapper is excluded from flow
# rather than double-counting the same content as both N nodes and one big graph entity.


def _wraps_multiple_combined(b: Box, combined_boxes: list[Box]) -> bool:
    if b.elem_type == "combined":
        return False
    bx1, by1, bx2, by2 = b.px
    count = 0
    for c in combined_boxes:
        cx1, cy1, cx2, cy2 = c.px
        c_area = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
        if c_area <= 0:
            continue
        ix1, iy1 = max(bx1, cx1), max(by1, cy1)
        ix2, iy2 = min(bx2, cx2), min(by2, cy2)
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter / c_area > _SUBSUME_FRAC:
            count += 1
            if count >= _WRAPPER_MIN_COMBINED_CHILDREN:
                return True
    return False


_PAIR_MAX_GAP_FRAC = 3.0  # a text box directly below a subheading, within this many multiples of
# the subheading's own height, is treated as that subheading's body -- keeps the proximity match
# from reaching across the canvas to whatever text happens to be nearest in x-range alone.


def _containment_frac(inner: Box, outer: Box) -> float:
    ix1, iy1, ix2, iy2 = inner.px
    inner_area = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inner_area <= 0:
        return 0.0
    ox1, oy1, ox2, oy2 = outer.px
    cx1, cy1 = max(ix1, ox1), max(iy1, oy1)
    cx2, cy2 = min(ix2, ox2), min(iy2, oy2)
    inter = max(0.0, cx2 - cx1) * max(0.0, cy2 - cy1)
    return inter / inner_area


def _join_cluster_content(members: list[Box]) -> str:
    members = sorted(members, key=lambda b: b.px[1])
    titles = [b.content.rstrip(".") for b in members if b.elem_type in {"heading", "subheading"}]
    bodies = [b.content for b in members if b.elem_type == "text"]
    if titles and bodies:
        return f"{'. '.join(titles)}: {' '.join(bodies)}"
    return ". ".join(b.content for b in members)


def _step_clusters(boxes: list[Box], excluded: set[int] = frozenset()) -> list[tuple[Box, str, list[int]]]:
    """Gemini Robotics-ER's timeline-step detector wraps each node's heading/subheading
    title and body text in a "step" container box, but the step box's own label is often a
    non-descriptive ordinal ("Step 1", "timeline step") rather than real content -- the
    synthetic fact has to be built from its heading/subheading+text members instead."""
    clusters = []
    for step in (b for b in boxes if b.elem_type == "step"):
        members = [
            (i, b)
            for i, b in enumerate(boxes)
            if i not in excluded
            and b.elem_type in {"heading", "subheading", "text"}
            and _is_informative(b.content)
            and _containment_frac(b, step) > _SUBSUME_FRAC
        ]
        if not members:
            continue
        content = _join_cluster_content([b for _, b in members])
        clusters.append((step, content, [i for i, _ in members]))
    return clusters


def _proximity_pairs(boxes: list[Box], already_consumed: set[int]) -> list[tuple[tuple[float, float, float, float], str, list[int]]]:
    """A subheading directly above a text box in the same column, with no "step" wrapper
    grouping them (e.g. a plain heading+caption layout, or an intro blurb with no timeline
    at all) -- pair them by simple spatial adjacency instead."""
    subheadings = [
        (i, b) for i, b in enumerate(boxes) if b.elem_type == "subheading" and i not in already_consumed and _is_informative(b.content)
    ]
    texts = [(i, b) for i, b in enumerate(boxes) if b.elem_type == "text" and i not in already_consumed and _is_informative(b.content)]

    used_text: set[int] = set()
    clusters = []
    for si, sb in subheadings:
        sx1, sy1, sx2, sy2 = sb.px
        best: tuple[float, int, Box] | None = None
        for ti, tb in texts:
            if ti in used_text:
                continue
            tx1, ty1, tx2, ty2 = tb.px
            if ty1 < sy2 - 2:  # body text must start at/after the subheading ends
                continue
            if min(sx2, tx2) - max(sx1, tx1) <= 0:  # require x-range overlap (same column)
                continue
            gap = ty1 - sy2
            if best is None or gap < best[0]:
                best = (gap, ti, tb)
        if best is None:
            continue
        gap, ti, tb = best
        if gap > _PAIR_MAX_GAP_FRAC * max(sy2 - sy1, 1):
            continue
        used_text.add(ti)
        tx1, ty1, tx2, ty2 = tb.px
        union_px = (min(sx1, tx1), min(sy1, ty1), max(sx2, tx2), max(sy2, ty2))
        clusters.append((union_px, _join_cluster_content([sb, tb]), [si, ti]))
    return clusters


_TITLE_ABOVE_TOL = 5  # normalized (0-1000) slack for "this subheading sits above the main
# heading" -- boxes from the detector can overlap slightly at a shared edge, so a strict
# subheading.y2 <= heading.y1 would miss a kicker/eyebrow line that grazes the heading's top.


def _top_title_exclusions(boxes: list[Box]) -> set[int]:
    """The page's own title block -- the single main "heading" (per the detector's own
    definition, "the single main title of the card") plus, if present, the eyebrow/kicker
    "subheading" line sitting directly above it -- is page furniture, not a fact in the
    reading flow, and must never reach the flow LLM. Take the topmost "heading" only (in
    case the detector ever emits more than one) and the subheading closest to its top edge,
    not the one below it -- the description line beneath the heading is still eligible to
    pair with body text as a real, orderable fact via _proximity_pairs.
    """
    headings = [(i, b) for i, b in enumerate(boxes) if b.elem_type == "heading"]
    if not headings:
        return set()
    top_i, top_b = min(headings, key=lambda ib: ib[1].box_2d[0])
    excluded = {top_i}
    heading_y1 = top_b.box_2d[0]
    above = [(i, b) for i, b in enumerate(boxes) if b.elem_type == "subheading" and b.box_2d[2] <= heading_y1 + _TITLE_ABOVE_TOL]
    if above:
        near_i, _ = max(above, key=lambda ib: ib[1].box_2d[2])  # closest to the heading, i.e. largest y2
        excluded.add(near_i)
    return excluded


_ENDING_BAND_PROMPT = (
    "You are looking at a rendered infographic image. Infographics sometimes end with a "
    "distinct closing band across the very bottom -- a short wrap-up statement (typically a "
    "subheading-style line plus one caption sentence) that reads as a standalone closing "
    "section, visually set apart from the main body above it (e.g. a different background "
    "color/texture, or a clear divider/whitespace gap), rather than being just one more "
    "content tile, stat, or column that's part of the main grid/body layout (equivalent in "
    "style to the other tiles above it).\n\n"
    "Does this image have such a closing/ending band at the very bottom? Answer false if the "
    "bottom of the image is just another regular content tile/stat/column belonging to the "
    "main body, not a distinct closing statement.\n\n"
    "Respond with JSON only: {\"has_ending_band\": true or false}"
)


def _has_ending_band(image_path, llm_client: LLMClient | None = None) -> bool:
    try:
        client = llm_client or LLMClient()
        raw = client.chat_json_with_image(_ENDING_BAND_PROMPT, str(image_path))
        return bool(raw.get("has_ending_band"))
    except Exception as e:  # VLM/network failure -- default to "no band", never crash the pipeline over this
        warnings.warn(f"flow.py: ending-band VLM check failed, assuming no ending band: {e}")
        return False


def _bottom_band_exclusions(boxes: list[Box], base_excluded: set[int]) -> set[int]:
    """The lowest loose (non-step) subheading+text pair on the card -- once a VLM call has
    confirmed the card actually has a closing band there. `base_excluded` must already
    include every index consumed by a timeline-step cluster, so a step's own trailing
    heading/subheading+text (which can legitimately sit near the bottom of a tall card) is
    never mistaken for the page's closing band."""
    pairs = _proximity_pairs(boxes, base_excluded)
    if not pairs:
        return set()
    _, _, member_idx = max(pairs, key=lambda p: p[0][3])  # largest y2 -- lowest pair on the canvas
    return set(member_idx)


def compute_excluded_indices(boxes: list[Box], image_path, llm_client: LLMClient | None = None) -> set[int]:
    """Indices that must never reach flow analysis, in either raw or combined form: the
    page's top title block always, plus the bottom-most loose subheading+text pair when a
    VLM call confirms this card actually closes with a distinct footer/tagline band."""
    top_excluded = _top_title_exclusions(boxes)
    step_consumed = {i for _, _, member_idx in _step_clusters(boxes, top_excluded) for i in member_idx}
    excluded = set(top_excluded)
    if _has_ending_band(image_path, llm_client):
        excluded |= _bottom_band_exclusions(boxes, top_excluded | step_consumed)
    return excluded


def build_flow_boxes(boxes: list[Box], excluded: set[int] = frozenset()) -> list[Box]:
    """Synthesize a "combined" entity per heading/subheading+text cluster (timeline-step
    wrapper, or a bare adjacent pair) so flow analysis treats each as the single semantic
    fact it visually reads as. Without this, heading/subheading has no "text"/"graph"
    category of its own (see parse._CATEGORY_BY_TYPE) so it never reaches the flow LLM at
    all -- the title half of every fact silently vanishes and only the body text remains.
    Original member boxes stay in the returned list (untouched, same indices) but get
    excluded from independent eligibility via the existing combined-box subsumption check
    in _eligible_indices, so each cluster is sent to the LLM once, not twice.

    `excluded` (see compute_excluded_indices) is seeded into `consumed` up front so the page
    title block and, when present, the closing footer band never get folded into a cluster
    in the first place -- not merely dropped from eligibility afterward, which would still
    leave an unpaired footer text box eligible as a standalone fact.
    """
    flow_boxes = list(boxes)
    consumed: set[int] = set(excluded)

    for step, content, member_idx in _step_clusters(boxes, excluded):
        flow_boxes.append(Box(box_2d=step.box_2d, elem_type="combined", content=content, category="text", px=step.px))
        consumed.update(member_idx)

    for union_px, content, member_idx in _proximity_pairs(boxes, consumed):
        flow_boxes.append(Box(box_2d=(0, 0, 0, 0), elem_type="combined", content=content, category="text", px=union_px))
        consumed.update(member_idx)

    return flow_boxes


def _eligible_indices(boxes: list[Box], excluded: set[int] = frozenset()) -> list[int]:
    combined_boxes = [b for b in boxes if b.elem_type == "combined"]
    container_boxes = combined_boxes + [b for b in boxes if b.category == "graph"]
    return [
        i
        for i, b in enumerate(boxes)
        if i not in excluded
        and b.category in {"text", "graph"}
        and _is_informative(b.content)
        and (b.elem_type == "combined" or not _is_subsumed(b, container_boxes))
        and not _wraps_multiple_combined(b, combined_boxes)
    ]


def _build_user_prompt(payload: list[dict]) -> str:
    return (
        "Here are the facts on this infographic card, given only as (index, content) pairs "
        "in arbitrary order (the order below carries no meaning):\n\n"
        f"{json.dumps(payload)}\n\n"
        "Group these into zero or more `clusters`. Each cluster has a list of indices "
        "(length >= 2), a short `topic` label, and a `kind` of either \"sequence\" (indices "
        "given in reading order) or \"set\" (indices order carries no meaning). Any fact that "
        "doesn't belong to a coherent cluster goes in `standalone_indices`.\n\n"
        "Respond with exactly this JSON shape:\n"
        '{"clusters": [{"indices": [i, j, k], "topic": "short label", "kind": "sequence"}], '
        '"standalone_indices": [...]}'
    )


_VALID_KINDS = {"sequence", "set"}


def _parse_flow_response(raw: dict, eligible_idx: set[int]) -> tuple[list[dict], list[dict], list[int]]:
    if not isinstance(raw, dict):
        raise FlowParseError(f"expected a JSON object, got {type(raw).__name__}")

    raw_clusters = raw.get("clusters", [])
    raw_standalone = list(raw.get("standalone_indices", []))
    if not isinstance(raw_clusters, list) or not isinstance(raw_standalone, list):
        raise FlowParseError("`clusters` and `standalone_indices` must be lists")

    seen: set[int] = set()
    sequences: list[dict] = []
    sets_: list[dict] = []
    for entry in raw_clusters:
        if not isinstance(entry, dict) or not isinstance(entry.get("indices"), list):
            warnings.warn(f"flow.py: dropping malformed cluster entry {entry!r}")
            continue
        kind = entry.get("kind")
        if kind not in _VALID_KINDS:
            warnings.warn(f"flow.py: dropping cluster with invalid kind {kind!r}")
            raw_standalone.extend(i for i in entry["indices"] if isinstance(i, int))
            continue
        topic = entry.get("topic", "")
        clean: list[int] = []
        for i in entry["indices"]:
            if not isinstance(i, int) or i not in eligible_idx or i in seen or i in clean:
                warnings.warn(f"flow.py: dropping hallucinated/duplicate index {i!r}")
                continue
            clean.append(i)
        if len(clean) < 2:
            # not a real cluster -- treat as standalone instead of a defect
            raw_standalone.extend(clean)
            continue
        seen.update(clean)
        cluster = {"indices": clean, "topic": topic if isinstance(topic, str) else ""}
        (sequences if kind == "sequence" else sets_).append(cluster)

    standalone: list[int] = []
    for i in raw_standalone:
        if isinstance(i, int) and i in eligible_idx and i not in seen:
            standalone.append(i)
            seen.add(i)

    for i in sorted(eligible_idx):  # anything the model never mentioned is implicitly standalone
        if i not in seen:
            standalone.append(i)
            seen.add(i)

    return sequences, sets_, standalone


def _score_flow(indices: list[int], boxes: list[Box], width: int, height: int) -> dict:
    centroids = [box_centroid(boxes[i]) for i in indices]
    steps = [(centroids[k + 1][0] - centroids[k][0], centroids[k + 1][1] - centroids[k][1]) for k in range(len(centroids) - 1)]
    distances = [math.hypot(dx, dy) for dx, dy in steps]
    median_d = statistics.median(distances) if distances else 0.0
    canvas_diag = math.hypot(width, height)
    net_dx = centroids[-1][0] - centroids[0][0]
    net_dy = centroids[-1][1] - centroids[0][1]

    step_details = []
    unit_vectors = []
    backtrack_count = jump_count = flagged_count = 0

    for k, (dx, dy) in enumerate(steps):
        dist = distances[k]
        if dist > 0:
            unit_vectors.append((dx / dist, dy / dist))

        is_backtrack = (dx * net_dx + dy * net_dy) < 0
        backtrack_count += is_backtrack

        is_jump_outlier = (median_d > 0 and dist > _JUMP_RATIO * median_d) or (dist > _JUMP_ABS_FRAC * canvas_diag)
        jump_count += is_jump_outlier
        is_huge_jump = dist > _HUGE_JUMP_FRAC * canvas_diag
        is_very_huge_jump = dist > _VERY_HUGE_JUMP_FRAC * canvas_diag

        turn_angle_deg = None
        is_sharp_turn = False
        if k > 0:
            prev_dx, prev_dy = steps[k - 1]
            diff = math.degrees(math.atan2(dy, dx) - math.atan2(prev_dy, prev_dx))
            turn_angle_deg = abs((diff + 180) % 360 - 180)
            is_sharp_turn = turn_angle_deg > _SHARP_TURN_DEG

        # Path-crossing check: does the straight-line hop from the current box to the next one
        # travel over/near some OTHER, not-yet-visited box in the flow?
        # Project each candidate onto the hop's own line: t in [0, 1] means it falls between the
        # two endpoints -- the hop is genuinely traveling near it, not just "some box happens to
        # be close to where I'm standing right now" (t<0 is behind the start, t>1 is beyond the
        # destination; neither means the hop passes over it, e.g. a box directly behind the
        # current position isn't on the path to somewhere else entirely). Among candidates the
        # hop actually travels over, the one with the smallest perpendicular offset from the
        # direct line (relative to the hop's own length) is reported.
        skipped_index = None
        skipped_distance_px = None
        seg_len_sq = dx * dx + dy * dy
        for m in range(k + 2, len(indices)):
            # Only not-yet-visited positions are eligible "skipped" candidates -- a
            # position at or before k was already visited earlier in this same
            # sequence, so it isn't something this hop skipped past, it's something
            # the hop is leaving behind (that's what backtrack_frac already tracks).
            # Without this, a hop leaving a tight, correctly-ordered pair (e.g. a
            # title immediately followed by its caption) almost always "skips" the
            # box it just left, since consecutive close-together stops sit right at
            # the hop's own start point.
            px, py = centroids[m][0] - centroids[k][0], centroids[m][1] - centroids[k][1]
            t = (px * dx + py * dy) / seg_len_sq if seg_len_sq > 0 else -1.0
            if not (0.0 <= t <= 1.0):
                continue
            perp_dist = math.hypot(px - t * dx, py - t * dy)
            if perp_dist < dist * _HOP_VIOLATION_SIDE_FRAC and (skipped_distance_px is None or perp_dist < skipped_distance_px):
                skipped_index = indices[m]
                skipped_distance_px = perp_dist
        is_hop_violation = skipped_index is not None

        # NOTE: turn-angle is computed from only the immediately adjacent step, so a
        # legitimate raster/line-wrap reading order (scan right across a row, then jump
        # back left to start the next row while steadily progressing downward) can also
        # produce a sharp angle here and get flagged -- distinguishing "reset one axis
        # while continuing the other" from a genuine erratic jump reliably needs more
        # steps of history than a single adjacent pair provides. Like hierarchy.py's role
        # heuristic, treat flagged_transitions as advisory (worth a human look), not proof
        # of a defect.
        #
        # Direction change is a secondary signal, not a hard requirement: a step covering
        # half the canvas diagonal is flagged on distance alone (is_very_huge_jump), since a
        # 2-node flow (one hop) structurally has no prior direction to reverse against, and a
        # single very long walk between two genuinely connected facts is worth surfacing either
        # way. A merely-huge (not very-huge) jump still needs the sharp-turn corroboration.
        flag_reasons = []
        if is_very_huge_jump:
            flag_reasons.append("very_huge_jump")
        elif is_huge_jump and is_sharp_turn:
            flag_reasons.append("huge_jump_and_sharp_turn")
        if is_hop_violation:
            flag_reasons.append("nearer_box_skipped")
        flag_reason = ", ".join(flag_reasons) if flag_reasons else None
        flagged = bool(flag_reasons)
        flagged_count += flagged

        step_details.append(
            {
                "from_index": indices[k],
                "to_index": indices[k + 1],
                "distance_px": round(dist, 2),
                "turn_angle_deg": round(turn_angle_deg, 2) if turn_angle_deg is not None else None,
                "is_jump_outlier": is_jump_outlier,
                "is_huge_jump": is_huge_jump,
                "is_very_huge_jump": is_very_huge_jump,
                "is_sharp_turn": is_sharp_turn,
                "is_hop_violation": is_hop_violation,
                "skipped_index": skipped_index,
                "skipped_distance_px": round(skipped_distance_px, 2) if skipped_distance_px is not None else None,
                "flagged": flagged,
                "flag_reason": flag_reason,
            }
        )

    n_steps = len(steps)
    if unit_vectors:
        mean_x = sum(v[0] for v in unit_vectors) / len(unit_vectors)
        mean_y = sum(v[1] for v in unit_vectors) / len(unit_vectors)
        consistency = math.hypot(mean_x, mean_y)
    else:
        consistency = 1.0

    backtrack_frac = backtrack_count / n_steps if n_steps else 0.0
    jump_outlier_frac = jump_count / n_steps if n_steps else 0.0
    disjointed_frac = flagged_count / n_steps if n_steps else 0.0

    # Simple human-facing severity instead of a composite float -- easier to act on than a
    # 0-1 score: "none" (nothing flagged), "minor" (one flagged hop -- worth a glance), or
    # "heavy" (multiple flagged hops -- the reading path is genuinely broken).
    if flagged_count == 0:
        flow_severity = "none"
    elif flagged_count == 1:
        flow_severity = "minor"
    else:
        flow_severity = "heavy"

    return {
        "consistency": round(consistency, 4),
        "backtrack_frac": round(backtrack_frac, 4),
        "jump_outlier_frac": round(jump_outlier_frac, 4),
        "disjointed_frac": round(disjointed_frac, 4),
        "step_details": step_details,
        "flagged_transitions": [d for d in step_details if d["flagged"]],
        "flow_severity": flow_severity,
    }


def _cross_flow_diagnostics(flows: list[dict], boxes: list[Box]) -> dict:
    """Pairwise bounding-region overlap between flows. Informational only -- not folded into flow_severity."""
    if len(flows) < 2:
        return {}

    def flow_bounds(flow: dict):
        xs, ys = [], []
        for i in flow["indices"]:
            x1, y1, x2, y2 = boxes[i].px
            xs += [x1, x2]
            ys += [y1, y2]
        return shapely_box(min(xs), min(ys), max(xs), max(ys))

    bounds = [flow_bounds(f) for f in flows]
    overlaps = []
    for i, j in combinations(range(len(flows)), 2):
        a, b = bounds[i], bounds[j]
        union_area = unary_union([a, b]).area
        iou = a.intersection(b).area / union_area if union_area > 0 else 0.0
        overlaps.append({"flow_a": i, "flow_b": j, "bbox_iou": round(iou, 4)})
    return {"pairwise_bbox_iou": overlaps}


_SEVERITY_RANK = {"none": 0, "minor": 1, "heavy": 2}


@dataclass
class FlowReport:
    num_flows: int
    flows: list[dict]
    standalone_indices: list[int]
    card_flow_severity: str | None
    applicable: bool
    diagnostics: dict
    error: str | None = None


def _empty_reports(standalone: list[int], error: str | None = None) -> tuple[FlowReport, GroupReport]:
    flow_report = FlowReport(
        num_flows=0,
        flows=[],
        standalone_indices=standalone,
        card_flow_severity=None,
        applicable=False,
        diagnostics={},
        error=error,
    )
    group_report = GroupReport(
        num_groups=0,
        groups=[],
        standalone_indices=standalone,
        card_group_score=None,
        applicable=False,
        error=error,
    )
    return flow_report, group_report


def analyze_flow(
    boxes: list[Box],
    width: int,
    height: int,
    llm_client: LLMClient | None = None,
    seed: int = 0,
    excluded: set[int] = frozenset(),
) -> tuple[FlowReport, GroupReport]:
    eligible = _eligible_indices(boxes, excluded)
    if len(eligible) < 2:
        return _empty_reports(eligible)

    shuffled = eligible[:]
    random.Random(seed).shuffle(shuffled)  # stop the LLM pattern-matching input order to output order
    payload = [{"index": i, "content": boxes[i].content} for i in shuffled]

    try:
        client = llm_client or LLMClient()
        raw = client.chat_json(_build_user_prompt(payload), _SYSTEM_PROMPT)
        sequences_raw, sets_raw, standalone = _parse_flow_response(raw, set(eligible))
    except Exception as e:  # LLM/network/parse failure -- fail loud in the report, don't crash the pipeline
        warnings.warn(f"flow.py: LLM cluster inference failed: {e}")
        return _empty_reports(eligible, error=str(e))

    scored_flows = [
        {"indices": f["indices"], "topic": f["topic"], **_score_flow(f["indices"], boxes, width, height)} for f in sequences_raw
    ]
    scored_groups = [
        {"indices": g["indices"], "topic": g["topic"], **score_group(g["indices"], boxes, width, height)} for g in sets_raw
    ]

    num_flows = len(scored_flows)
    if num_flows == 0:
        card_flow_severity = None
        flow_applicable = False
    else:
        # Card-level severity is the worst severity among its flows -- one genuinely
        # broken flow shouldn't get diluted away by other, well-behaved flows on the
        # same card the way an averaged score would.
        card_flow_severity = max((f["flow_severity"] for f in scored_flows), key=_SEVERITY_RANK.__getitem__)
        flow_applicable = True

    num_groups = len(scored_groups)
    if num_groups == 0:
        card_group_score = None
        group_applicable = False
    else:
        total_weight = sum(len(g["indices"]) for g in scored_groups)
        card_group_score = round(sum(g["cohesion_score"] * len(g["indices"]) for g in scored_groups) / total_weight, 4)
        group_applicable = True

    flow_report = FlowReport(
        num_flows=num_flows,
        flows=scored_flows,
        standalone_indices=standalone,
        card_flow_severity=card_flow_severity,
        applicable=flow_applicable,
        diagnostics=_cross_flow_diagnostics(scored_flows, boxes),
    )
    group_report = GroupReport(
        num_groups=num_groups,
        groups=scored_groups,
        standalone_indices=standalone,
        card_group_score=card_group_score,
        applicable=group_applicable,
    )
    return flow_report, group_report
