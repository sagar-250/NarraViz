"""Render a focused overlay for a single flow-flagged transition: just the two
boxes involved plus an arrow between their centroids, on top of the full card
(not just a tight crop) so the reviewer can still see how far apart they are
relative to the whole layout -- that's the whole point of the flag."""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .geometry import box_centroid
from .parse import Box

_FROM_COLOR = (0, 200, 0)
_TO_COLOR = (230, 30, 30)
_ARROW_COLOR = (230, 30, 30)

_PALETTE = [
    (230, 30, 30),
    (0, 120, 220),
    (230, 150, 0),
    (160, 0, 200),
    (0, 160, 120),
    (200, 0, 120),
]

_ARROW_OFFSET_PX = 16  # perpendicular separation between arrows in the combined overlay --
# flagged transitions on the same row/column (e.g. several jumps back along one horizontal
# timeline) share nearly the same centroid-to-centroid line, so drawing them at the raw
# centroids stacks them on top of each other. Fanning each arrow sideways by its index, in the
# direction perpendicular to ITS OWN travel vector, keeps them visually distinct regardless of
# each arrow's own orientation.


def _draw_arrow(draw: ImageDraw.ImageDraw, start: tuple[float, float], end: tuple[float, float], color, width=4) -> None:
    draw.line([start, end], fill=color, width=width)

    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    head_len = 22
    head_angle = math.radians(28)
    for side in (1, -1):
        wing = (
            end[0] - head_len * math.cos(angle - side * head_angle),
            end[1] - head_len * math.sin(angle - side * head_angle),
        )
        draw.line([end, wing], fill=color, width=width)


def render_flagged_transition(
    image: Image.Image,
    boxes: list[Box],
    from_index: int,
    to_index: int,
    out_path: str | Path,
    label: str | None = None,
) -> Path:
    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except Exception:
        font = ImageFont.load_default()

    a, b = boxes[from_index], boxes[to_index]
    draw.rectangle(a.px, outline=_FROM_COLOR, width=4)
    draw.rectangle(b.px, outline=_TO_COLOR, width=4)

    ca, cb = box_centroid(a), box_centroid(b)
    _draw_arrow(draw, ca, cb, _ARROW_COLOR)

    caption = label or f"{from_index} ({a.elem_type}: {a.content[:40]!r}) -> {to_index} ({b.elem_type}: {b.content[:40]!r})"
    text_pos = (10, 10)
    text_bbox = draw.textbbox(text_pos, caption, font=font)
    draw.rectangle([text_bbox[0] - 4, text_bbox[1] - 4, text_bbox[2] + 4, text_bbox[3] + 4], fill=(255, 255, 255, 220))
    draw.text(text_pos, caption, fill=(0, 0, 0), font=font)

    out_path = Path(out_path)
    img.save(out_path)
    return out_path


def render_all_flagged_transitions(image: Image.Image, boxes: list[Box], flow_report, out_dir: str | Path) -> list[Path]:
    """One overlay file per flagged transition -- for zooming in on one jump at a time."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for flow in flow_report.flows:
        for t in flow["flagged_transitions"]:
            i, j = t["from_index"], t["to_index"]
            label = f"{i}->{j}  dist={t['distance_px']:.0f}px  turn={t['turn_angle_deg']}  reason={t['flag_reason']}"
            out_path = out_dir / f"flag_{i}_{j}.png"
            saved.append(render_flagged_transition(image, boxes, i, j, out_path, label=label))
    return saved


_BADGE_FILL = (160, 0, 200)  # bright magenta chip -- deliberately NOT the card's own dark-teal
# circular step markers, and placed at the box's bottom-right corner rather than top-center
# where card_03-style designs already draw their own numbered node marker. Two different-looking
# badges in two different corners means visit-order and the card's native step number are never
# competing for the same pixels.
_NORMAL_HOP_COLOR = (0, 150, 90)
_FLAGGED_HOP_COLOR = (220, 30, 30)
_SKIP_COLOR = (230, 150, 0)
_NODE_W, _NODE_H = 210, 96
_NODE_GAP_X, _NODE_GAP_Y = 70, 110
_NODES_PER_ROW = 6


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int, max_lines: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        trial = f"{cur} {w}".strip()
        if draw.textbbox((0, 0), trial, font=font)[2] <= max_width or not cur:
            cur = trial
        else:
            lines.append(cur)
            cur = w
        if len(lines) == max_lines - 1:
            break
    if cur:
        lines.append(cur)
    if len(lines) == max_lines and draw.textbbox((0, 0), lines[-1], font=font)[2] > max_width:
        while lines[-1] and draw.textbbox((0, 0), lines[-1] + "...", font=font)[2] > max_width:
            lines[-1] = lines[-1][:-1]
        lines[-1] += "..."
    return lines[:max_lines]


def _draw_badge(draw: ImageDraw.ImageDraw, cx: float, cy: float, text: str, font) -> None:
    w = draw.textbbox((0, 0), text, font=font)[2] + 16
    h = 26
    draw.rounded_rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], radius=6, fill=_BADGE_FILL, outline=(255, 255, 255), width=2)
    draw.text((cx, cy), text, fill=(255, 255, 255), font=font, anchor="mm")


def _draw_dashed_segment(draw: ImageDraw.ImageDraw, p0, p1, color, width=3, dash=9, gap=6) -> None:
    length = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
    if length < 1:
        return
    ux, uy = (p1[0] - p0[0]) / length, (p1[1] - p0[1]) / length
    n = int(length // (dash + gap)) + 1
    for i in range(n):
        s0, s1 = i * (dash + gap), min(i * (dash + gap) + dash, length)
        draw.line([(p0[0] + ux * s0, p0[1] + uy * s0), (p0[0] + ux * s1, p0[1] + uy * s1)], fill=color, width=width)


_SKIP_UNDERPASS_OFFSET = 44  # how far below the row bottom the skip connector's horizontal run
# sits -- has to clear the hop-reason label lane (right under the row) before it starts, see
# render_flow_sequence's per-row vertical budget.


def _draw_skip_connector(draw: ImageDraw.ImageDraw, from_bottom, to_bottom, color, font) -> tuple[float, float]:
    """Dashed connector routed BELOW the row (down from from_bottom, across, up into to_bottom)
    rather than a straight line between node centers -- a straight line would cut across every
    node sitting between the two in the schematic. Returns the label anchor point."""
    fx, fy = from_bottom
    tx, ty = to_bottom
    underpass_y = max(fy, ty) + _SKIP_UNDERPASS_OFFSET
    _draw_dashed_segment(draw, (fx, fy), (fx, underpass_y), color)
    _draw_dashed_segment(draw, (fx, underpass_y), (tx, underpass_y), color)
    _draw_dashed_segment(draw, (tx, underpass_y), (tx, ty), color)
    return (tx, underpass_y + 4)


def render_flow_sequence(image: Image.Image, boxes: list[Box], flow: dict, out_path: str | Path) -> Path:
    """Render ONE flow as two stacked, deliberately SEPARATE panels instead of drawing connector
    lines on top of the artwork (tried that first -- arrows crossing dense illustration, each
    other, and the card's own colors turned into unreadable clutter, confirmed by the user on a
    real card). Top panel: the untouched card with just a small "visit order" badge (V1, V2, ...)
    on each box in the flow -- no lines, so it never competes with the art. Bottom panel: a clean
    flowchart on blank canvas, boxes laid out in ACTUAL VISIT ORDER left-to-right with a content
    snippet in each node, connected by straight arrows -- green where geometry agrees, red+labeled
    where flagged, with a dashed amber connector down to whichever earlier-drawn node the flagged
    hop skipped past. The badge number in the top panel and the node number in the bottom panel
    are the same number, so cross-referencing which real box corresponds to which flowchart node
    is a direct lookup, not a line to trace."""
    try:
        badge_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
        node_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        hop_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        title_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
    except Exception:
        badge_font = node_font = hop_font = title_font = ImageFont.load_default()

    # -- top panel: card + badges only, no connector lines --
    card = image.convert("RGB").copy()
    card_draw = ImageDraw.Draw(card)
    indices = flow["indices"]
    for pos, idx in enumerate(indices, start=1):
        x1, y1, x2, y2 = boxes[idx].px
        card_draw.rectangle((x1, y1, x2, y2), outline=_BADGE_FILL, width=3)
        _draw_badge(card_draw, x2 - 4, y2 - 4, f"V{pos}", badge_font)

    title = f'flow: "{flow["topic"][:70]}"  severity={flow["flow_severity"]}  ({len(flow["flagged_transitions"])} flagged)'
    title_bbox = card_draw.textbbox((10, 8), title, font=title_font)
    card_draw.rectangle([title_bbox[0] - 5, title_bbox[1] - 5, title_bbox[2] + 5, title_bbox[3] + 5], fill=(255, 255, 255))
    card_draw.text((10, 8), title, fill=(0, 0, 0), font=title_font)

    # -- bottom panel: schematic flowchart of visit order, blank canvas, no artwork underneath --
    n = len(indices)
    rows = (n + _NODES_PER_ROW - 1) // _NODES_PER_ROW
    cols = min(n, _NODES_PER_ROW)
    margin = 30  # clearance above row 0 for the badge, which straddles each node's top edge
    legend_h = 40  # dedicated strip below everything else drawn under the last row
    # Space below the last row has to fit whatever actually gets drawn there -- a flagged hop's
    # reason label, and (worse) a skip connector's underpass, which routes _SKIP_UNDERPASS_OFFSET
    # below the row before running its own label. Sizing this as a flat constant caused the
    # underpass + its label to land directly on top of the legend strip on a real card (both
    # ended up around y=170-190 in a 196px-tall canvas) -- scale it to what this flow actually draws.
    any_flagged = any(s["flagged"] for s in flow["step_details"])
    any_skip = any(s["flagged"] and s.get("skipped_index") is not None for s in flow["step_details"])
    bottom_pad = margin
    if any_flagged:
        bottom_pad += 30  # room for the flag-reason label under the row
    if any_skip:
        bottom_pad += _SKIP_UNDERPASS_OFFSET + 30  # room for the underpass run + its own label
    content_h = rows * _NODE_H + (rows - 1) * _NODE_GAP_Y
    sch_w = margin * 2 + cols * _NODE_W + (cols - 1) * _NODE_GAP_X
    sch_h = margin + content_h + bottom_pad + legend_h
    schematic = Image.new("RGB", (sch_w, max(sch_h, 1)), (255, 255, 255))
    sdraw = ImageDraw.Draw(schematic)

    centers = []
    for pos in range(n):
        row, col = divmod(pos, _NODES_PER_ROW)
        x1 = margin + col * (_NODE_W + _NODE_GAP_X)
        y1 = margin + row * (_NODE_H + _NODE_GAP_Y)
        x2, y2 = x1 + _NODE_W, y1 + _NODE_H
        idx = indices[pos]
        sdraw.rounded_rectangle([x1, y1, x2, y2], radius=8, outline=(90, 90, 90), width=2, fill=(250, 250, 245))
        _draw_badge(sdraw, x1 + 26, y1 - 2, f"V{pos + 1}", badge_font)
        lines = _wrap_text(sdraw, boxes[idx].content, node_font, _NODE_W - 16, 4)
        ty = y1 + 10
        for line in lines:
            sdraw.text((x1 + _NODE_W / 2, ty), line, fill=(20, 20, 20), font=node_font, anchor="ma")
            ty += 17
        centers.append(((x1 + x2) / 2, (y1 + y2) / 2, x1, y1, x2, y2))

    for k, step in enumerate(flow["step_details"]):
        flagged = step["flagged"]
        color = _FLAGGED_HOP_COLOR if flagged else _NORMAL_HOP_COLOR
        width = 5 if flagged else 3
        (ax, ay, ax1, ay1, ax2, ay2) = centers[k]
        (bx, by, bx1, by1, bx2, by2) = centers[k + 1]
        same_row = ay == by
        start = (ax2, ay) if same_row else (ax, ay2)
        end = (bx1, by) if same_row else (bx, by1)
        sdraw.line([start, end], fill=color, width=width)
        angle = math.atan2(end[1] - start[1], end[0] - start[0])
        head_len, head_angle = 14, math.radians(28)
        for side in (1, -1):
            wing = (end[0] - head_len * math.cos(angle - side * head_angle), end[1] - head_len * math.sin(angle - side * head_angle))
            sdraw.line([end, wing], fill=color, width=width)

        if flagged:
            label = step["flag_reason"].replace("_", " ")
            # Below the row, not at the arrow's own midpoint -- the arrow runs at node-center
            # height, squarely inside the gap between two nodes, and a label placed right there
            # collides with the neighboring nodes' own wrapped content text (confirmed on a real
            # card: the label visibly overlapped node text before this was moved down here).
            label_x = (start[0] + end[0]) / 2 if same_row else end[0] + 14
            label_y = max(ay2, by2) + 8 if same_row else (start[1] + end[1]) / 2
            sdraw.text((label_x, label_y), label, fill=color, font=hop_font, anchor="ma" if same_row else "lm")

        if flagged and step.get("skipped_index") is not None:
            skip_pos = indices.index(step["skipped_index"])
            (skx, sky, skx1, sky1, skx2, sky2) = centers[skip_pos]
            label_pt = _draw_skip_connector(sdraw, (ax, ay2), (skx, sky2), _SKIP_COLOR, hop_font)
            sdraw.text(label_pt, f"skipped past this (V{skip_pos + 1})", fill=_SKIP_COLOR, font=hop_font, anchor="ma")

    legend_y = margin + content_h + bottom_pad + 12
    legend_x = margin
    for text, color in (("green = agrees with visit order", _NORMAL_HOP_COLOR), ("red = flagged jump", _FLAGGED_HOP_COLOR), ("amber dashed = box it skipped past", _SKIP_COLOR)):
        sdraw.text((legend_x, legend_y), text, fill=color, font=hop_font, anchor="lm")
        legend_x += sdraw.textbbox((0, 0), text, font=hop_font)[2] + 30

    composite = Image.new("RGB", (max(card.width, schematic.width), card.height + schematic.height + 10), (0, 0, 0))
    composite.paste(card, (0, 0))
    composite.paste(schematic, (0, card.height + 10))

    out_path = Path(out_path)
    composite.save(out_path)
    return out_path


def render_flow_sequences(image: Image.Image, boxes: list[Box], flow_report, out_path: str | Path) -> list[Path]:
    """One sequence-diagram file per flow that has at least one flagged transition -- flows with
    no flags don't need this view, the existing box overlay already shows those fine. Multiple
    flagged flows get suffixed filenames (out_path's stem + _1, _2, ...); a single flagged flow
    keeps out_path's exact name so the common case (one bad flow per card) needs no path juggling."""
    flagged_flows = [f for f in flow_report.flows if f["flagged_transitions"]]
    if not flagged_flows:
        return []

    out_path = Path(out_path)
    saved = []
    for n, flow in enumerate(flagged_flows, start=1):
        path = out_path if len(flagged_flows) == 1 else out_path.with_stem(f"{out_path.stem}_{n}")
        saved.append(render_flow_sequence(image, boxes, flow, path))
    return saved


def render_flagged_transitions_combined(
    image: Image.Image, boxes: list[Box], flow_report, out_path: str | Path
) -> Path | None:
    """All flagged transitions for a card on one image -- each pair of boxes + arrow in its
    own color from a palette (cycled if there are more flags than colors), with a numbered
    legend so multiple overlapping jumps stay distinguishable at a glance."""
    all_flags = [(t, flow["topic"]) for flow in flow_report.flows for t in flow["flagged_transitions"]]
    if not all_flags:
        return None

    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        legend_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except Exception:
        font = legend_font = ImageFont.load_default()

    legend_lines = []
    n_flags = len(all_flags)
    for n, (t, topic) in enumerate(all_flags, start=1):
        color = _PALETTE[(n - 1) % len(_PALETTE)]
        i, j = t["from_index"], t["to_index"]
        a, b = boxes[i], boxes[j]
        draw.rectangle(a.px, outline=color, width=4)
        draw.rectangle(b.px, outline=color, width=4)
        ca, cb = box_centroid(a), box_centroid(b)

        dx, dy = cb[0] - ca[0], cb[1] - ca[1]
        length = math.hypot(dx, dy) or 1.0
        perp = (-dy / length, dx / length)
        offset = (n - (n_flags + 1) / 2) * _ARROW_OFFSET_PX
        ca_off = (ca[0] + perp[0] * offset, ca[1] + perp[1] * offset)
        cb_off = (cb[0] + perp[0] * offset, cb[1] + perp[1] * offset)
        _draw_arrow(draw, ca_off, cb_off, color, width=4)

        mid = ((ca_off[0] + cb_off[0]) / 2, (ca_off[1] + cb_off[1]) / 2)
        draw.text(mid, f"#{n}", fill=color, font=font, stroke_width=2, stroke_fill=(255, 255, 255))

        legend_lines.append(f"#{n}  {i}->{j}  dist={t['distance_px']:.0f}px  turn={t['turn_angle_deg']}  ({topic[:40]})")

    pad = 8
    line_h = 20
    legend_h = pad * 2 + line_h * len(legend_lines)
    legend_w = max(draw.textbbox((0, 0), line, font=legend_font)[2] for line in legend_lines) + pad * 2
    draw.rectangle([0, 0, legend_w, legend_h], fill=(255, 255, 255))
    draw.rectangle([0, 0, legend_w, legend_h], outline=(0, 0, 0), width=1)
    for k, line in enumerate(legend_lines):
        color = _PALETTE[k % len(_PALETTE)]
        draw.text((pad, pad + k * line_h), line, fill=color, font=legend_font)

    out_path = Path(out_path)
    img.save(out_path)
    return out_path
