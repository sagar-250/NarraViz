"""Generic full-res freeze-mask builder for the Klein9B background-diffusion
stage, shared by every template's generate_card_full.py driver
(comparison, hub, timeline). A content box (icon/text/header/graph/marker)
from a filled boxes.json is frozen at its full rectangular extent -- not
just literal ink -- and unioned with pixel-level non-white detection so
procedural decoration that has no box_2d entry at all (divider rules, hub
arrows, timeline connector line) also gets frozen.

Icon paste size varies per template (box-fraction scale for comparison/
timeline, a fixed pixel diameter regardless of box_2d for hub) -- so the
icon box's true footprint is supplied by the caller via `icon_diam_fn(role,
box_w_px, box_h_px) -> diameter_px`, mirroring that template's own
composite_*.py icon-placement sizing, instead of guessing from box_2d alone.
"""
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw, ImageFilter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
import standalone_gated_klein_icons as K  # noqa: E402


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def build_bbox_mask(boxes: list[dict], W: int, H: int, icon_diam_fn=None,
                     pad_px: int = 8) -> Image.Image:
    """'L' mask: 255 over the full rectangular extent of every content box,
    not just its literal ink pixels -- so whitespace inside/around a text
    box, and the true paste size of an icon (via icon_diam_fn), are frozen
    too instead of left open for background dust to settle into."""
    mask = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(mask)
    for b in boxes:
        role, btype = b["role"], b["type"]
        x0, y0, x1, y1 = _box_px(b["box_2d"], W, H)
        if btype == "icon" and icon_diam_fn is not None:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            dim = icon_diam_fn(role, x1 - x0, y1 - y0)
            x0, y0, x1, y1 = cx - dim / 2, cy - dim / 2, cx + dim / 2, cy + dim / 2
        draw.rectangle([x0 - pad_px, y0 - pad_px, x1 + pad_px, y1 + pad_px], fill=255)
    return mask


def build_content_mask(img: Image.Image, boxes: list[dict], icon_diam_fn=None,
                        dilate_px: int = 6, black_point: float = 235.0,
                        bbox_pad_px: int = 8) -> Image.Image:
    """Full-res 'L' mask: ~255 wherever content should be frozen, ~0 over
    true blank margins. Union of (a) the bbox mask above and (b) pixel-level
    non-white detection, dilated, to also catch procedural decoration with
    no box_2d entry (divider rules, hub arrows, timeline connector line)."""
    W, H = img.size
    bbox_mask = build_bbox_mask(boxes, W, H, icon_diam_fn, bbox_pad_px)
    pixel_alpha = K.key_white(img, black_point=black_point).split()[-1]
    if dilate_px > 0:
        pixel_alpha = pixel_alpha.filter(ImageFilter.MaxFilter(2 * dilate_px + 1))
    return ImageChops.lighter(bbox_mask, pixel_alpha)


def token_preserve_weight(mask_full: Image.Image, n_rows: int, n_cols: int,
                           feather_px: int = 10) -> torch.Tensor:
    """Downsample a full-res content mask to the per-token grid used by the
    RePaint freeze callback, with extra feathering so the diffusion-time
    freeze is soft (final pixel-exact recovery of content happens separately
    via a hard composite, not via this weight)."""
    m = mask_full.filter(ImageFilter.GaussianBlur(feather_px)) if feather_px > 0 else mask_full
    m = m.resize((n_cols, n_rows), Image.BILINEAR)
    return torch.from_numpy(np.asarray(m, dtype=np.float32) / 255.0).reshape(-1)
