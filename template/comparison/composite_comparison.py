"""Composite a filled comparison-template JSON onto a chosen background: the
diffusion-generated icons cut out onto a transparent background (grayscale ->
invert -> alpha-mask, keeping each icon's own generated colors) for the two
columns, their paired rows, the 3 KPI stats and the banner, a thin dotted
vertical spine down the left column only (card_03's "timeline node" markers --
the right column has no equivalent), and the three matplotlib-rendered charts
(1 growth + 2 bar) pasted into their boxes.

  python schnell/composite_comparison.py --boxes card_03_comparison_boxes_filled.json \\
      --chart-growth card_03_graph_0.png --chart-bar1 card_03_graph_1.png \\
      --chart-bar2 card_03_graph_2.png --background ../backgrounds/.../09_....png \\
      --icon-dir ../icons --card-id 03 --out card_03_comparison_composited.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from icon_fill import fit_icon_to_box  # noqa: E402
from panel_fill import bake_pale_panel  # noqa: E402
from spoke_palette import color_for_role  # per-index stat colors, same as dashboard  # noqa: E402

LEFT_COLOR = (13, 111, 105)     # teal, matches card_03.png's "Traveler Behaviors" column
RIGHT_COLOR = (139, 32, 49)     # maroon, matches card_03.png's "Brand Strategies" column
_ICON_COLOR = (30, 41, 110)     # neutral navy, used for vs_icon
_GOLD_COLOR = (214, 168, 58)    # gold accent, matches the VS spine's gold
_ROW_ICON_SCALE = 1.35       # icon size = box diagonal-ish * this
_COL_ICON_SCALE = 1.15
_STAT_ICON_SCALE = 1.4       # KPI stat icons are bigger, with more room to their left
_MARKER_D = 12                # left-column spine dot diameter, px


def _organic_vignette(dw: int, dh: int, opacity: float, seed: int) -> Image.Image:
    """An alpha mask that keeps almost the WHOLE box opaque (so the
    illustration isn't cropped) but softens the outer border into a gently
    wavy, NON-UNIFORM curvy edge instead of a hard rectangle. Uses a
    rectangular edge-distance falloff (full across the interior, fading only
    near the perimeter), with the fade inset modulated per-pixel by smooth
    low-frequency noise so the outline wobbles. Deterministic per `seed`."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:dh, 0:dw]
    # distance to the nearest edge, normalized: 0 at any edge, ~1 deep inside
    dx = np.minimum(xx, dw - 1 - xx) / (dw * 0.5)
    dy = np.minimum(yy, dh - 1 - yy) / (dh * 0.5)
    d = np.minimum(dx, dy)
    # smooth low-freq noise: random coarse grid -> upscale -> blur
    coarse = (rng.random((7, 7)) * 255).astype(np.uint8)
    noise = np.asarray(
        Image.fromarray(coarse).resize((dw, dh), Image.BICUBIC)
        .filter(ImageFilter.GaussianBlur(min(dw, dh) * 0.06))
    ).astype(np.float32) / 255.0
    # curvy border that fades transparent right at the edge (inset ~0) and ramps
    # to full over a WIDE feather band -> a long, gradual, soft fade-out; the
    # noise wobbles the inset so the outline stays organic/non-uniform.
    inset = 0.03 + 0.035 * (noise - 0.5) * 2
    feather = 0.18
    a = np.clip((d - inset) / feather, 0.0, 1.0)
    a = a * a * (3.0 - 2.0 * a)                      # smoothstep -> gentler fade
    alpha = Image.fromarray((a * opacity * 255).astype(np.uint8), "L")
    return alpha.filter(ImageFilter.GaussianBlur(min(dw, dh) * 0.025))


def to_transparent_icon(icon_path: Path) -> Image.Image:
    """Cut the diffusion-generated icon out onto a transparent background,
    keeping its own generated colors (no flat single-tone re-tint):
    grayscale -> invert (dark strokes become high alpha) -> use as the alpha
    channel of the icon's own RGB."""
    icon = Image.open(icon_path).convert("RGBA")
    gray = ImageOps.grayscale(icon.convert("RGB"))
    alpha = ImageOps.invert(gray)
    icon.putalpha(alpha)
    return icon


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def _center_px(box_2d, W, H):
    x0, y0, x1, y1 = _box_px(box_2d, W, H)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def _indexed_roles(by_role: dict, prefix: str) -> list[str]:
    return sorted(
        (r for r in by_role if r.startswith(prefix)),
        key=lambda r: int(r.rsplit("_", 1)[1]),
    )


def _underline(draw: ImageDraw.ImageDraw, cx: float, y: float, length: float,
                color: tuple, width: int = 3) -> None:
    draw.line([(cx - length / 2, y), (cx + length / 2, y)], fill=color, width=width)


def bake_banner_panel(boxes: list[dict], background_path: Path, out_path: Path) -> None:
    """Pale gold-tint panel behind banner_icon/banner_heading/banner_text,
    baked onto the background BEFORE render_text_comparison draws on top of
    it -- this template's driver renders text before compositing, so the
    panel can't be drawn inside composite_comparison() itself, or it would
    land on top of already-rendered text."""
    bake_pale_panel(boxes, background_path, out_path,
                     ["banner_icon", "banner_heading", "banner_text"], _GOLD_COLOR,
                     pad_x=110, center_on_card=True)


_RIBBON_GOLD = (196, 150, 62)
# whole card_03 bottom banner cropped as ONE asset (teal wave + gold compass +
# gold-ringed circle with the bell whited out into an icon slot + flowing gold
# curves), old heading/subtitle healed away -- see assets/build. The generated
# banner_icon is pasted into the white circle slot and our own heading/subtitle
# are rendered on top; nothing here is drawn procedurally anymore.
_BANNER_PATH = Path(__file__).parent / "assets" / "banner_full.png"
_BANNER_Y0 = 858                     # source y the banner was cropped from card_03


def _banner_path_for(color: str | None) -> Path:
    """The bottom banner asset for the LLM-chosen color -- banner_full__<color>.png
    when that variant was cut, else the default banner_full.png (e.g. teal, which
    has no full-banner variant yet)."""
    if color:
        tinted = _BANNER_PATH.parent / f"banner_full__{color}.png"
        if tinted.exists():
            return tinted
    return _BANNER_PATH


def _draw_bottom_ribbon(canvas: Image.Image, color: str | None = None) -> None:
    """Paste the pre-cropped card_03 bottom banner asset (full width) at its
    original y-offset, auto-rescaled if the canvas isn't 1536x1024. The asset is
    picked to match the LLM-chosen accent color when a colored variant exists."""
    banner_path = _banner_path_for(color)
    if not banner_path.exists():
        return
    w, h = canvas.size
    banner = Image.open(banner_path).convert("RGBA")
    sx, sy = w / 1536, h / 1024
    if (sx, sy) != (1.0, 1.0):
        banner = banner.resize((max(1, round(banner.width * sx)), max(1, round(banner.height * sy))), Image.LANCZOS)
    canvas.alpha_composite(banner, (0, round(_BANNER_Y0 * sy)))


def bake_banner_asset(background_path: Path, out_path: Path, color: str | None = None) -> None:
    """Stamp the bottom banner asset directly onto the background file, BEFORE
    text is rendered on top of it -- for the single-process generate_card_
    klein9b_full driver, which renders text first and only then runs
    composite_comparison() (so stamping the asset inside the compositor, as the
    staged pipeline does, would paint the opaque banner over the already-
    rendered banner heading/text -- exactly why they went missing). The staged
    run_comparison_pipeline keeps composite->render order and lets
    composite_comparison() stamp it instead (see draw_banner_asset). Mirrors
    composite_timeline.bake_banner_band / composite_hub.bake_closing_panel."""
    bg = Image.open(background_path).convert("RGBA")
    _draw_bottom_ribbon(bg, color)
    bg.convert("RGB").save(out_path)


def composite_comparison(boxes: list[dict], background_path: Path, chart_paths: dict,
                          icon_dir: Path, card_id: str, out_path: Path,
                          draw_placeholders: bool = True,
                          draw_banner_asset: bool = True) -> None:
    """chart_paths: {"graph_0": Path, "graph_1": Path, "graph_2": Path} (missing
    keys are treated as not-yet-generated, drawing a placeholder if enabled)."""
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}

    # --- two corner illustrations flanking the title, pasted BACKMOST (onto the
    # bg). Missing files are silently skipped. Unlike the icons, these are NOT
    # keyed white->transparent (which left a faint floating cutout on the
    # confetti bg that was hard to see). The generated scene is kept AS-IS on its
    # own WHITE background (no tint), then masked with an organic vignette whose
    # near-opaque centre covers the background sparkles under it and whose wide,
    # noise-wobbled border fades the illustration out into the card. ---
    _DECOR_OPACITY = 0.92
    for role in ("side_decor_left", "side_decor_right"):
        if role not in by_role:
            continue
        src = icon_dir / f"card_{card_id}_{role}.png"
        if not src.exists():
            continue
        dx0, dy0, dx1, dy1 = _box_px(by_role[role]["box_2d"], w, h)
        dw, dh = int(dx1 - dx0), int(dy1 - dy0)
        art = Image.open(src).convert("RGB").resize((dw, dh), Image.LANCZOS).convert("RGBA")
        # laterally invert (mirror) the right-hand illustration
        if role.endswith("right"):
            art = art.transpose(Image.FLIP_LEFT_RIGHT)
        # organic wide-feather vignette -> soft fade-out + confetti coverage
        seed = 11 if role.endswith("left") else 29
        art.putalpha(_organic_vignette(dw, dh, _DECOR_OPACITY, seed))
        bg.alpha_composite(art, (int(dx0), int(dy0)))

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    # --- gold diamond flourishes flanking the title kicker (comparision.png) ---
    _GOLD = (196, 150, 62)
    if "title_kicker" in by_role and by_role["title_kicker"]["label"].split(":", 1)[-1].strip():
        kx, ky = _center_px(by_role["title_kicker"]["box_2d"], w, h)
        for sgn in (-1, 1):
            dcx = kx + sgn * 0.140 * w
            draw.line([(dcx + sgn * 12, ky), (kx + sgn * 0.198 * w, ky)], fill=(*_GOLD, 235), width=2)
            ds = 6
            draw.polygon([(dcx, ky - ds), (dcx + ds, ky), (dcx, ky + ds), (dcx - ds, ky)], fill=(*_GOLD, 255))

    # --- card_03 bottom banner (whole thing, one cropped asset), stamped on the
    # bg. The gold-ringed circle + wave + compass + gold curves are baked into it;
    # the banner_icon paste lands in its white circle slot. Skipped when the
    # driver already baked it onto the bg before text-render (klein9b_full via
    # bake_banner_asset) -- re-stamping here would cover the banner text. ---
    if draw_banner_asset:
        _draw_bottom_ribbon(bg)

    # --- left-column spine: thin connector line + dot markers (right column
    # has no equivalent, matching the reference's asymmetry) ---
    marker_roles = _indexed_roles(by_role, "left_row_marker_")
    if marker_roles:
        centers = [_center_px(by_role[r]["box_2d"], w, h) for r in marker_roles]
        line_x = centers[0][0]
        draw.line([(line_x, centers[0][1]), (line_x, centers[-1][1])],
                   fill=(*LEFT_COLOR, 130), width=2)
        for cx, cy in centers:
            r = _MARKER_D / 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*LEFT_COLOR, 255))

    # --- thin translucent gold "VS" spine: connects the column headers
    # through the vs_icon badge down to the bottom of the row band (card_03's
    # vertical accent line through "VS."). Split into two segments so the
    # badge itself sits on top of the gap between them. ---
    if "vs_icon" in by_role:
        vs_x0, vs_y0, vs_x1, vs_y1 = _box_px(by_role["vs_icon"]["box_2d"], w, h)
        vs_cx = (vs_x0 + vs_x1) / 2
        header_roles = [r for r in ("col_left_header", "col_right_header") if r in by_role]
        row_icon_roles = _indexed_roles(by_role, "left_row_icon_")
        if header_roles:
            _, _, _, header_bottom = _box_px(by_role[header_roles[0]]["box_2d"], w, h)
            draw.line([(vs_cx, header_bottom), (vs_cx, vs_y0)], fill=(214, 168, 58, 140), width=2)
        if row_icon_roles:
            _, _, _, last_row_bottom = _box_px(by_role[row_icon_roles[-1]]["box_2d"], w, h)
            draw.line([(vs_cx, vs_y1), (vs_cx, last_row_bottom)], fill=(214, 168, 58, 140), width=2)

    # --- thin translucent horizontal rules separating the header/rows,
    # rows/stats, and stats/charts bands, matching card_03's faint section
    # dividers. Span the same left/right margin as the column icons. ---
    if "col_left_icon" in by_role and "col_right_icon" in by_role:
        margin_x0, _, _, _ = _box_px(by_role["col_left_icon"]["box_2d"], w, h)
        _, _, margin_x1, _ = _box_px(by_role["col_right_icon"]["box_2d"], w, h)
        row_icon_roles = _indexed_roles(by_role, "left_row_icon_")
        stat_icon_roles = _indexed_roles(by_role, "stat_icon_")
        stat_label_roles = _indexed_roles(by_role, "stat_label_")
        chart_title_roles = _indexed_roles(by_role, "chart_title_")
        rule_ys = []
        if "col_left_header" in by_role and row_icon_roles:
            _, _, _, header_bottom = _box_px(by_role["col_left_header"]["box_2d"], w, h)
            _, row_top, _, _ = _box_px(by_role[row_icon_roles[0]]["box_2d"], w, h)
            rule_ys.append((header_bottom + row_top) / 2)
        if row_icon_roles and stat_icon_roles:
            n_last = row_icon_roles[-1].rsplit("_", 1)[1]
            last_row_bottoms = [_box_px(by_role[row_icon_roles[-1]]["box_2d"], w, h)[3]]
            for side in ("left", "right"):
                text_role = f"{side}_row_text_{n_last}"
                if text_role in by_role:
                    last_row_bottoms.append(_box_px(by_role[text_role]["box_2d"], w, h)[3])
            last_row_bottom = max(last_row_bottoms)
            _, stat_top, _, _ = _box_px(by_role[stat_icon_roles[0]]["box_2d"], w, h)
            rule_ys.append((last_row_bottom + stat_top) / 2)
        if stat_label_roles and chart_title_roles:
            _, _, _, label_bottom = _box_px(by_role[stat_label_roles[0]]["box_2d"], w, h)
            _, title_top, _, _ = _box_px(by_role[chart_title_roles[0]]["box_2d"], w, h)
            rule_ys.append((label_bottom + title_top) / 2)
        for ry in rule_ys:
            draw.line([(margin_x0, ry), (margin_x1, ry)], fill=(150, 150, 150, 90), width=2)

    # --- short colored underline below each stat number, above its label.
    # Offset a fixed amount below stat_number's own box bottom -- NOT based
    # on stat_label's box top, since render_text_comparison.py's draw_block()
    # centers label text purely on the label box's CY (ignoring box height),
    # so the label box's edges don't reflect where the text actually renders
    # and using them here caused the underline to strike through the text. ---
    _STAT_UNDERLINE_GAP = 6  # px below stat_number's box bottom
    for role in _indexed_roles(by_role, "stat_number_"):
        i = role.rsplit("_", 1)[1]
        label_role = f"stat_label_{i}"
        if label_role not in by_role:
            continue
        cx, _ = _center_px(by_role[role]["box_2d"], w, h)
        _, _, _, ny1 = _box_px(by_role[role]["box_2d"], w, h)
        uy = ny1 + _STAT_UNDERLINE_GAP
        ucolor = color_for_role(role, _ICON_COLOR)   # per-index, matches stat number
        _underline(draw, cx, uy, 50, (*ucolor, 255))

    icon_pastes = []

    def place_plain_icon(role: str, box_2d, scale: float,
                          size_from: str = "max", margin_frac: float = 0.25):
        """Icon paste, sized to (box dimension * scale), cut out onto a
        transparent background via to_transparent_icon() (keeping the icon's
        own generated colors). Autocrops to the glyph's own visible bbox
        first, then scales THAT to fill the target size (preserving aspect
        ratio) -- so any blank margin baked into the generated icon's canvas
        doesn't shrink the visible glyph below the intended on-card size.
        `margin_frac` reserves a margin around the glyph proportional to the
        target box size (not a fixed pixel amount), so the glyph never
        touches its box edges regardless of box size."""
        icon_path = icon_dir / f"card_{card_id}_{role}.png"
        cx, cy = _center_px(box_2d, w, h)
        x0, y0, x1, y1 = _box_px(box_2d, w, h)
        dim = min(x1 - x0, y1 - y0) if size_from == "min" else max(x1 - x0, y1 - y0)
        side = max(1, int(dim * scale))
        if icon_path.exists():
            icon = fit_icon_to_box(to_transparent_icon(icon_path), side, margin_frac)
            new_w, new_h = icon.size
            icon_pastes.append((icon, (int(cx - new_w / 2), int(cy - new_h / 2))))
        elif draw_placeholders:
            r = side / 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(200, 60, 60, 220), width=2)
            draw.text((cx - r, cy - r - 14), f"missing: {role}", fill=(200, 60, 60, 220), font=font)

    # --- column header icons ---
    if "col_left_icon" in by_role:
        place_plain_icon("col_left_icon", by_role["col_left_icon"]["box_2d"], _COL_ICON_SCALE)
    if "col_right_icon" in by_role:
        place_plain_icon("col_right_icon", by_role["col_right_icon"]["box_2d"], _COL_ICON_SCALE)

    # --- vs divider: drawn directly as text rather than a diffusion-
    # generated icon -- "letters VS, bold condensed lettering" is exactly
    # the kind of text-in-icon request diffusion models render unreliably
    # (came out as "LOVE" more than once), and it's always the same two
    # letters anyway, so there is nothing for generation to add here. ---
    if "vs_icon" in by_role:
        vx0, vy0, vx1, vy1 = _box_px(by_role["vs_icon"]["box_2d"], w, h)
        vs_font_size = int(min(vx1 - vx0, vy1 - vy0) * 0.55)
        try:
            vs_font = ImageFont.truetype("Arial Bold.ttf", vs_font_size)
        except OSError:
            try:
                vs_font = ImageFont.truetype("DejaVuSans-Bold.ttf", vs_font_size)
            except OSError:
                vs_font = ImageFont.load_default()
        vs_cx, vs_cy = (vx0 + vx1) / 2, (vy0 + vy1) / 2
        # normally the two letters "VS"; a before/after (progression) card can
        # tag this box's label "arrow: ..." to draw a "->" arrow instead.
        vs_text = "→" if by_role["vs_icon"]["label"].lower().startswith("arrow") else "VS"
        draw.text((vs_cx, vs_cy), vs_text, font=vs_font, fill=(*_ICON_COLOR, 255),
                  anchor="mm")

    # --- paired comparison row icons ---
    for role in _indexed_roles(by_role, "left_row_icon_"):
        place_plain_icon(role, by_role[role]["box_2d"], _ROW_ICON_SCALE)
    for role in _indexed_roles(by_role, "right_row_icon_"):
        place_plain_icon(role, by_role[role]["box_2d"], _ROW_ICON_SCALE)

    # --- KPI stat icons ---
    for role in _indexed_roles(by_role, "stat_icon_"):
        place_plain_icon(role, by_role[role]["box_2d"], _STAT_ICON_SCALE)

    # --- thin translucent vertical dividers between stat items. Positioned
    # in the actual gap between item i's label right edge and item i+1's icon
    # left edge -- NOT the midpoint between icon centers, since the label is
    # wider than the icon and its text extends past that midpoint, which
    # made the divider cut through the label text. ---
    stat_icon_roles = _indexed_roles(by_role, "stat_icon_")
    stat_label_roles = _indexed_roles(by_role, "stat_label_")
    divider_xs = []
    if len(stat_icon_roles) > 1 and stat_label_roles:
        for i in range(len(stat_icon_roles) - 1):
            _, _, label_right, _ = _box_px(by_role[stat_label_roles[i]]["box_2d"], w, h)
            icon_left, _, _, _ = _box_px(by_role[stat_icon_roles[i + 1]]["box_2d"], w, h)
            divider_xs.append((label_right + icon_left) / 2)

    # --- thin translucent vertical dividers between chart columns.
    # Positioned in the gap between column i's rightmost edge (title or
    # graph, whichever extends further) and column i+1's leftmost edge. ---
    chart_title_roles = _indexed_roles(by_role, "chart_title_")
    graph_roles = _indexed_roles(by_role, "graph_")
    chart_divider_xs = []
    if len(chart_title_roles) > 1 and graph_roles:
        for i in range(len(chart_title_roles) - 1):
            title_x0, _, title_x1, _ = _box_px(by_role[chart_title_roles[i]]["box_2d"], w, h)
            graph_x0, _, graph_x1, _ = _box_px(by_role[graph_roles[i]]["box_2d"], w, h)
            right_i = max(title_x1, graph_x1)
            title_x0n, _, title_x1n, _ = _box_px(by_role[chart_title_roles[i + 1]]["box_2d"], w, h)
            graph_x0n, _, graph_x1n, _ = _box_px(by_role[graph_roles[i + 1]]["box_2d"], w, h)
            left_next = min(title_x0n, graph_x0n)
            chart_divider_xs.append((right_i + left_next) / 2)

    # Both dividers separate the same N column boundaries, but the stat and
    # chart bands compute slightly different gap midpoints -- average each
    # pair so the two bands' lines share one x and read as a single
    # continuous divider running top to bottom.
    if divider_xs and len(divider_xs) == len(chart_divider_xs):
        shared_xs = [(a + b) / 2 for a, b in zip(divider_xs, chart_divider_xs)]
        divider_xs = shared_xs
        chart_divider_xs = shared_xs

    if divider_xs and stat_icon_roles and stat_label_roles:
        _, top0, _, _ = _box_px(by_role[stat_icon_roles[0]]["box_2d"], w, h)
        _, _, _, bottom0 = _box_px(by_role[stat_label_roles[0]]["box_2d"], w, h)
        for dx in divider_xs:
            draw.line([(dx, top0), (dx, bottom0)], fill=(150, 150, 150, 90), width=2)

    if chart_divider_xs and chart_title_roles and graph_roles:
        _, title_top0, _, _ = _box_px(by_role[chart_title_roles[0]]["box_2d"], w, h)
        _, _, _, graph_bottom0 = _box_px(by_role[graph_roles[-1]]["box_2d"], w, h)
        for dx in chart_divider_xs:
            draw.line([(dx, title_top0), (dx, graph_bottom0)], fill=(150, 150, 150, 90), width=2)

    # --- closing banner icon: removed. The banner asset no longer has the
    # gold-ringed circle (edited out), so nothing is pasted here; the heading/
    # text are centered across the banner instead. ---

    # --- chart-slot fact callouts: a chart slot (fill_comparison_content.py's
    # choice, marked by a "fact_graph:" label prefix on its graph_k box) can
    # be rendered as an icon + fact sentence instead of a chart image -- see
    # chart_fact_icon_k/chart_fact_text_k below, carved out of that graph_k
    # box by comparison_geometry.chart_fact_sub_boxes(). The text itself is
    # drawn generically by render_text_comparison.py (type == "text"), so
    # only the icon needs placing here. ---
    for role in _indexed_roles(by_role, "chart_fact_icon_"):
        place_plain_icon(role, by_role[role]["box_2d"], _STAT_ICON_SCALE)

    out = Image.alpha_composite(bg, overlay)
    for icon, pos in icon_pastes:
        out.alpha_composite(icon, pos)

    # --- three chart images (1 growth + 2 bar) -- a graph_k slot marked
    # "fact_graph:" was already drawn above as an icon + fact sentence
    # instead, so skip pasting a chart image into it here. ---
    for role in _indexed_roles(by_role, "graph_"):
        if by_role[role]["label"].startswith("fact_graph:"):
            continue
        gx0, gy0, gx1, gy1 = _box_px(by_role[role]["box_2d"], w, h)
        gw, gh = int(gx1 - gx0), int(gy1 - gy0)
        chart_path = chart_paths.get(role)
        if chart_path and Path(chart_path).exists():
            chart = Image.open(chart_path).convert("RGBA")
            # A pure aspect-preserving fit leaves the chart visibly undersized
            # inside its box (empty margin on the constrained axis); a direct
            # (gw, gh) stretch fills the box but visibly distorts the rendered
            # numbers/text. Split the difference: keep the fit's scale on the
            # constrained axis (matches the box exactly, same as a plain fit),
            # but blend the OTHER axis halfway toward a full stretch -- mild,
            # not-fully-corrected distortion instead of either extreme.
            cw, ch = chart.size
            fit = min(gw / cw, gh / ch)
            fit_w, fit_h = cw * fit, ch * fit
            new_w = max(1, round((fit_w + gw) / 2))
            new_h = max(1, round((fit_h + gh) / 2))
            chart = chart.resize((new_w, new_h), Image.LANCZOS)
            paste_x = int(gx0 + (gw - new_w) / 2)
            paste_y = int(gy0 + (gh - new_h) / 2)
            out.alpha_composite(chart, (paste_x, paste_y))
        elif draw_placeholders:
            d2 = ImageDraw.Draw(out)
            d2.rectangle([gx0, gy0, gx1, gy1], outline=(200, 60, 60, 220), width=2)
            d2.text((gx0 + 4, gy0 + 3), f"missing: {role}", fill=(200, 60, 60, 220))

    out = out.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    n_icons = sum(1 for b in boxes if b["type"] == "icon")
    print(f"saved {out_path}  ({len(icon_pastes)}/{n_icons} icons found)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--chart-growth", type=Path, default=None)
    ap.add_argument("--chart-bar1", type=Path, default=None)
    ap.add_argument("--chart-bar2", type=Path, default=None)
    ap.add_argument("--icon-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="00")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    boxes = json.loads(args.boxes.read_text())
    chart_paths = {"graph_0": args.chart_growth, "graph_1": args.chart_bar1, "graph_2": args.chart_bar2}
    composite_comparison(boxes, args.background, chart_paths, args.icon_dir, args.card_id, args.out)


if __name__ == "__main__":
    main()
