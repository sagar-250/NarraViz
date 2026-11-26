"""Shared pale rounded-panel fill drawn behind a template's banner/closing-
summary icon+text cluster, so LLM-filled content reads as a distinct callout
instead of floating loose on the raw background -- the treatment
dashboard/composite_dashboard.py originated. Colors are always supplied by
the caller (each template's own accent constant), never hardcoded here, so
the panel matches that template's existing palette instead of drifting
toward dashboard's purple.
"""
from pathlib import Path

from PIL import Image, ImageDraw


def light_tint(color: tuple, amount: float = 0.85) -> tuple:
    """Pastel version of `color`, blended toward white."""
    return tuple(int(c + (255 - c) * amount) for c in color)


def _gradient_row(w: int, color_left: tuple, color_right: tuple) -> Image.Image:
    """1px-tall horizontal RGB gradient from `color_left` to `color_right`,
    meant to be resized to the panel's full height by the caller."""
    row = Image.new("RGB", (max(1, w), 1))
    for x in range(w):
        t = x / max(1, w - 1)
        row.putpixel((x, 0), tuple(int(color_left[i] + (color_right[i] - color_left[i]) * t)
                                    for i in range(3)))
    return row


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def draw_pale_panel(overlay: Image.Image, by_role: dict, roles: list,
                     w: int, h: int, tint_color: tuple, pad_x: int = 28,
                     pad_y: int = 22, radius: int = 16, alpha: int = 210,
                     center_on_card: bool = False, pad_top: int = None,
                     pad_bottom: int = None, tint_amount: tuple = (0.72, 0.95)) -> bool:
    """Paste a left-to-right gradient (light_tint(tint_color, 0.72) ->
    light_tint(tint_color, 0.95)) rounded-rect, at uniform `alpha`, behind
    the union of `roles`' boxes, directly onto `overlay` (the caller's RGBA
    layer). `center_on_card` symmetrically widens the rect around the
    canvas's horizontal center (for a banner meant to read as centered even
    when one of its roles -- e.g. an icon -- sits well off-center); leave it
    False for a banner that should just tightly wrap its own content.
    `pad_top`/`pad_bottom` override `pad_y` on just that edge -- for a band
    that sits close enough to other content above/below it that a symmetric
    pad would encroach on it (e.g. hub's closing band, which sits only a
    couple px below the bottom spoke row at max spoke count). Clamped to the
    canvas bounds. No-op (returns False) unless every role in `roles` is
    present in `by_role`."""
    if not all(r in by_role for r in roles):
        return False
    boxes_px = [_box_px(by_role[r]["box_2d"], w, h) for r in roles]
    x0 = min(b[0] for b in boxes_px) - pad_x
    x1 = max(b[2] for b in boxes_px) + pad_x
    y0 = min(b[1] for b in boxes_px) - (pad_y if pad_top is None else pad_top)
    y1 = max(b[3] for b in boxes_px) + (pad_y if pad_bottom is None else pad_bottom)
    if center_on_card:
        cx = w / 2
        half_width = max(cx - x0, x1 - cx)
        x0, x1 = cx - half_width, cx + half_width
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    pw, ph = int(x1 - x0), int(y1 - y0)
    if pw <= 0 or ph <= 0:
        return True

    gradient = _gradient_row(pw, light_tint(tint_color, tint_amount[0]),
                              light_tint(tint_color, tint_amount[1])).resize((pw, ph))
    mask = Image.new("L", (pw, ph), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, pw - 1, ph - 1], radius=radius, fill=alpha)
    overlay.paste(gradient, (int(x0), int(y0)), mask)
    return True


def bake_pale_panel(boxes: list, background_path: Path, out_path: Path,
                     roles: list, tint_color: tuple, **kwargs) -> None:
    """Alpha-composite draw_pale_panel onto `background_path` and save to
    `out_path` -- for templates whose driver renders text before running the
    compositor (the "order-swap" optimization), where the panel must exist
    on the background file BEFORE text renders on top of it, not inside the
    later compositor call (which would paint the panel over already-
    rendered text)."""
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw_pale_panel(overlay, by_role, roles, w, h, tint_color, **kwargs)
    out = Image.alpha_composite(bg, overlay)
    out.convert("RGB").save(out_path)
