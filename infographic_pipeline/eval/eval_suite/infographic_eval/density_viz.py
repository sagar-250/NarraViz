"""Render a single overlay highlighting every adjacent_spacing_flags pair on a card (the two
boxes involved plus a connector), mirroring flow_viz.py's combined-transitions view."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .parse import Box

_PALETTE = [
    (230, 30, 30),
    (0, 120, 220),
    (230, 150, 0),
    (160, 0, 200),
    (0, 160, 120),
    (200, 0, 120),
]


def render_adjacent_spacing_flags(
    image: Image.Image,
    boxes: list[Box],
    flags: list[dict],
    out_path: str | Path,
) -> Path | None:
    if not flags:
        return None

    img = image.convert("RGB").copy()
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 16)
        legend_font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15)
    except Exception:
        font = legend_font = ImageFont.load_default()

    legend_lines = []
    for n, flag in enumerate(flags, start=1):
        color = _PALETTE[(n - 1) % len(_PALETTE)]
        ia, ib = flag["index_a"], flag["index_b"]
        a, b = boxes[ia], boxes[ib]
        draw.rectangle(a.px, outline=color, width=4)
        draw.rectangle(b.px, outline=color, width=4)

        ax1, ay1, ax2, ay2 = a.px
        bx1, by1, bx2, by2 = b.px
        tag = "overlap" if flag["overlap"] else f"gap={flag['gap_px']:.0f}px"
        label_pos = (min(ax1, bx1) + 2, max(min(ay1, by1) - 20, 0))
        draw.text(
            label_pos, f"#{n} ({tag})", fill=color, font=font, stroke_width=2, stroke_fill=(255, 255, 255)
        )
        legend_lines.append(
            f"#{n}  gap={flag['gap_px']:.1f}px  z={flag['z_score']:.2f}  "
            f"{flag['content_a'][:35]!r} <-> {flag['content_b'][:35]!r}"
        )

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
