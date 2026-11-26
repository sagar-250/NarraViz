"""Render a single overlay highlighting flagged text boxes on a card (readability.py's
long_box_flags, or rendering.py's small_font_flags), mirroring flow_viz.py's combined
-transitions view."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .parse import Box


def _render_flags(
    image: Image.Image,
    boxes: list[Box],
    flags: list[dict],
    out_path: str | Path,
    color: tuple[int, int, int],
    label_fn,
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
        i = flag["index"]
        b = boxes[i]
        # prefer the OCR-measured bbox when available -- VLM boxes are often imprecisely
        # aligned (confirmed on real cards: several visibly clip the text they bound), while
        # the OCR union box tightly hugs the actual detected glyphs.
        box = flag.get("ocr_bbox") or b.px
        draw.rectangle(box, outline=color, width=4)
        label_pos = (box[0] + 2, max(box[1] - 20, 0))
        tag, legend_extra = label_fn(flag)
        draw.text(label_pos, f"#{n} {tag}", fill=color, font=font, stroke_width=2, stroke_fill=(255, 255, 255))
        snippet = flag["content"][:60].replace("\n", " ")
        legend_lines.append(f"#{n}  idx={i}  {legend_extra}  {snippet!r}")

    pad = 8
    line_h = 20
    legend_h = pad * 2 + line_h * len(legend_lines)
    legend_w = max(draw.textbbox((0, 0), line, font=legend_font)[2] for line in legend_lines) + pad * 2
    draw.rectangle([0, 0, legend_w, legend_h], fill=(255, 255, 255))
    draw.rectangle([0, 0, legend_w, legend_h], outline=(0, 0, 0), width=1)
    for k, line in enumerate(legend_lines):
        draw.text((pad, pad + k * line_h), line, fill=color, font=legend_font)

    out_path = Path(out_path)
    img.save(out_path)
    return out_path


def render_long_text_flags(
    image: Image.Image,
    boxes: list[Box],
    long_box_flags: list[dict],
    out_path: str | Path,
) -> Path | None:
    return _render_flags(
        image,
        boxes,
        long_box_flags,
        out_path,
        color=(200, 0, 0),
        label_fn=lambda f: (f"({f['word_count']}w)", f"{f['word_count']} words"),
    )


def render_small_font_flags(
    image: Image.Image,
    boxes: list[Box],
    small_font_flags: list[dict],
    out_path: str | Path,
) -> Path | None:
    return _render_flags(
        image,
        boxes,
        small_font_flags,
        out_path,
        color=(0, 90, 220),
        label_fn=lambda f: (f"({f['relative_line_height']:.4f})", f"rel_h={f['relative_line_height']:.4f}"),
    )


def render_small_font_flags_ocr(
    image: Image.Image,
    flags: list[dict],
    out_path: str | Path,
    color: tuple[int, int, int] = (0, 90, 220),
) -> Path | None:
    """Same idea as render_small_font_flags, but for rendering.analyze_small_text_ocr's flags --
    these carry their own OCR-native "bbox" directly, no VLM Box lookup involved at all."""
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
        box = flag["bbox"]
        draw.rectangle(box, outline=color, width=4)
        label_pos = (box[0] + 2, max(box[1] - 20, 0))
        draw.text(
            label_pos,
            f"#{n} ({flag['relative_line_height']:.4f})",
            fill=color,
            font=font,
            stroke_width=2,
            stroke_fill=(255, 255, 255),
        )
        snippet = flag["content"][:60].replace("\n", " ")
        legend_lines.append(f"#{n}  rel_h={flag['relative_line_height']:.4f}  {snippet!r}")

    pad = 8
    line_h = 20
    legend_h = pad * 2 + line_h * len(legend_lines)
    legend_w = max(draw.textbbox((0, 0), line, font=legend_font)[2] for line in legend_lines) + pad * 2
    draw.rectangle([0, 0, legend_w, legend_h], fill=(255, 255, 255))
    draw.rectangle([0, 0, legend_w, legend_h], outline=(0, 0, 0), width=1)
    for k, line in enumerate(legend_lines):
        draw.text((pad, pad + k * line_h), line, fill=color, font=legend_font)

    out_path = Path(out_path)
    img.save(out_path)
    return out_path
