"""Composite a filled dashboard-template JSON onto a chosen background: a
pale accent-tinted rounded-rect panel behind the footer banner's heading/
text (matching info.png's callout box, horizontally centered on the
card and colored via a light tint of _ICON_COLOR rather than a separately
hardcoded background color, so the panel always follows whatever this
card's accent is); a solid rounded-rect purple badge behind the
corner card number (matching info.png's other exception to the "no boxes
behind icons" rule below -- this is the card's own ID number, not a
per-item icon); icons for the step row and the stat grid keep their own
natural generated colors (no flat single-tone re-tint, no circular
badge/background drawn behind them); the step row's connector is the
info.png-derived gradient ribbon-arrow asset (ribbon_asset.py) stamped straight
onto the background, with each step's generated icon pasted into one of its six
whited-out circles and each step's heading/caption below -- replacing the old
thin-line + arrowhead stand-in; two mirrored translucent decor washes bookend
the closing banner (the "lower banner like timeline" treatment); thin
translucent guiding sectional lines matching info.png's layout -- a horizontal rule under
the step row, a vertical rule separating the chart block from the stat grid,
a horizontal rule between the two stacked charts (line chart above, chart_2
below) within that chart column, and a horizontal rule between the stat
grid's numbered and un-numbered rows, all computed from existing box
positions so they track n_steps/content automatically; small colored legend
swatches next to each legend_label_j
box's text, skipped when that box was left blank (i.e. graph_1 turned out
not to be a donut this card -- its type varies, see
fill_dashboard_content.py) -- when it IS a donut, the swatch colors are the
same color list passed into generate_donut_chart, so slice colors and legend
dots match exactly; and the two matplotlib-rendered charts (line + graph_1,
whatever type it is) pasted into their boxes.

  python schnell/dashboard/composite_dashboard.py --boxes card_99_dashboard_boxes_filled.json \\
      --chart-line card_99_graph_0.png --chart-donut card_99_graph_1.png \\
      --background ../../backgrounds/.../09_....png --icon-dir ../../icons \\
      --card-id 99 --out card_99_dashboard_composited.png
"""
import argparse
import colorsys
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

sys.path.insert(0, str(Path(__file__).parent.parent / "common"))
from icon_fill import fit_icon_to_box  # noqa: E402
from panel_fill import draw_pale_panel  # noqa: E402
from accent_color import accent_for, color_name_for  # noqa: E402

import ribbon_asset as ra  # noqa: E402

_ICON_COLOR = (10, 132, 137)     # teal accent (matches flywheel step 5's own color),
                                 # used for every non-step-row icon
_STEP_ICON_SCALE = 1.0           # box already IS the ribbon circle interior -- no scale-up
_STAT_ICON_SCALE = 1.05
_BOTTOM_ICON_SCALE = 1.0
_LEGEND_SWATCH_D = 11
_LINE_GAP = 20  # px kept clear at every divider-line intersection, so crossing
                # rules read as separate strokes instead of a connected grid

#: opacity multipliers for the banner decor washes (applied after _DECOR_GAMMA).
#: The bookends sit on the tinted banner panel and are downscaled a lot from
#: their generated size, so they need a little more than a header wash would.
_BANNER_DECOR_OPACITY = 0.90
#: Gamma applied to the decor alpha before the opacity multiplier. to_transparent
#: keying derives alpha as (255 - grey), right for icons (dark strokes on white)
#: but the decor illustrations are pale pastel, so their non-white pixels start
#: low; a gamma < 1 lifts those mid-pale pixels toward opaque while leaving true
#: white at alpha 0, so the art reads as a wash rather than a hard paste. Same
#: mechanism as composite_timeline.py's _DECOR_GAMMA.
_DECOR_GAMMA = 0.5

# same 3 colors used for generate_donut_chart's wedges -- kept here as the
# single source of truth so the pipeline's chart stage and this compositor's
# legend swatches never drift apart.
DONUT_COLORS = [(37, 99, 235), (20, 140, 120), (139, 92, 246)]


def to_transparent_icon(icon: Image.Image) -> Image.Image:
    """Cut Schnell's white-canvas symbol out onto a transparent background,
    keeping the icon's own generated colors (no flat single-tone re-tint)."""
    gray = ImageOps.grayscale(icon.convert("RGB"))
    alpha = ImageOps.invert(gray)
    alpha = alpha.point(lambda value: 0 if value < 45 else min(255, int(value * 1.35)))
    out = icon.convert("RGBA")
    out.putalpha(alpha)
    return out


def _box_px(box_2d, W, H):
    ymin, xmin, ymax, xmax = box_2d
    return (xmin / 1000 * W, ymin / 1000 * H, xmax / 1000 * W, ymax / 1000 * H)


def _center_px(box_2d, W, H):
    x0, y0, x1, y1 = _box_px(box_2d, W, H)
    return ((x0 + x1) / 2, (y0 + y1) / 2)


def recolor_chart_to_accent(img: Image.Image, target: tuple, sat_threshold: float = 0.12) -> Image.Image:
    """Hue-swap a pre-rendered matplotlib chart's colored data pixels (line,
    bar fill, gradient area) to `target` (this card's accent, same purple as
    section_kicker/card_badge), so the chart reads as color-matched to the
    rest of the card instead of stock matplotlib blue. Gated on the pixel's
    own HSV saturation -- axis text/tick labels and gridlines are near-gray
    (S≈0) and pass through unchanged; only genuinely-colored pixels shift
    hue, keeping their own saturation/value so the line's gradient-fill
    shading is preserved, just recolored.

    The generate_chart functions save transparent PNGs; this MUST preserve the
    alpha channel (operate in RGBA, not convert("RGB")) or the chart's
    transparent background flattens to an opaque white rectangle that reads as a
    hard box pasted on the page. The recolor is gated on saturation, so the
    fully-transparent background pixels (near-gray, a=0) pass through untouched
    and stay invisible."""
    target_h, _, _ = colorsys.rgb_to_hsv(*(c / 255 for c in target))
    rgba = img.convert("RGBA")
    out = []
    for r, g, b, a in rgba.getdata():
        h, s, v = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        if s > sat_threshold:
            nr, ng, nb = colorsys.hsv_to_rgb(target_h, s, v)
            out.append((round(nr * 255), round(ng * 255), round(nb * 255), a))
        else:
            out.append((r, g, b, a))
    recolored = Image.new("RGBA", rgba.size)
    recolored.putdata(out)
    return recolored


def _mid_divider_y(graph0_bottom, chart1_top, stat_bottom, bottom_top):
    """Shared y for the chart-column divider (between graph_0 and
    chart_title_1) and the stat-grid row divider (between stat_label and
    bottom_icon), so the two independently-computed rules land at the same
    height and read as one continuous line across the card. graph_0's
    bottom edge is a hard floor (the line can't overlap the chart image),
    so the shared y is the natural blend of both sides' own midpoints,
    clamped to stay clear of that floor and of bottom_icon's top edge."""
    cy2_natural = (graph0_bottom + chart1_top) / 2
    sy_natural = stat_bottom + (bottom_top - stat_bottom) * 0.25
    return max(graph0_bottom + 12, min(bottom_top - 12, (cy2_natural + sy_natural) / 2))


def _indexed_roles(by_role: dict, prefix: str) -> list[str]:
    return sorted(
        (r for r in by_role if r.startswith(prefix)),
        key=lambda r: int(r.rsplit("_", 1)[1]),
    )


def composite_dashboard(boxes: list[dict], background_path: Path, chart_paths: dict,
                         icon_dir: Path, card_id: str, out_path: Path,
                         draw_placeholders: bool = True,
                         donut_colors: list[tuple] = DONUT_COLORS) -> None:
    """chart_paths: {"graph_0": Path, "graph_1": Path} (missing keys are
    treated as not-yet-generated, drawing a placeholder if enabled)."""
    bg = Image.open(background_path).convert("RGBA")
    w, h = bg.size
    by_role = {b["role"]: b for b in boxes}

    # --- step row: stamp the gradient ribbon-arrow artwork straight onto the
    # background, first, so the step icons pasted further down land on top of the
    # ribbon's white circles rather than under them. This replaces the old thin
    # translucent line + arrowhead stand-in. ---
    ra.paste_ribbon(bg)

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    try:
        font = ImageFont.truetype("Arial.ttf", 13)
    except OSError:
        font = ImageFont.load_default()

    # --- footer banner background panel: pale accent-tinted rounded-rect behind
    # the banner heading/text AND the two decor bookends, matching info.png's
    # callout box. Fill follows whatever this card's accent (_ICON_COLOR) is, not
    # a separately hardcoded color. The two decor roles are included so the panel
    # spans bookend-to-bookend (same as composite_timeline.bake_banner_band);
    # draw_pale_panel silently no-ops unless every listed role exists, so this
    # list must track dashboard_geometry's banner roles exactly. ---
    # richer than draw_pale_panel's default (0.72->0.95, both very close to
    # white) -- that read as a flat, dull grey wash rather than a purple
    # gradient panel
    panel_seed = accent_for(color_name_for(background_path)) if color_name_for(background_path) else _ICON_COLOR
    draw_pale_panel(overlay, by_role,
                     ["banner_decor_left", "banner_heading", "banner_text",
                      "banner_decor_right"],
                     w, h, panel_seed, pad_x=20, pad_y=14, center_on_card=True,
                     tint_amount=(0.72, 0.92), alpha=255)

    # --- corner card_badge: filled rounded-rect swatch behind the card
    # number, matching info.png's solid purple badge (rendered text is
    # white -- see render_text_dashboard.py's BOOSTED_HEADER override). ---
    if "card_badge" in by_role:
        x0, y0, x1, y1 = _box_px(by_role["card_badge"]["box_2d"], w, h)
        radius = min(x1 - x0, y1 - y0) * 0.22
        draw.rounded_rectangle([x0, y0, x1, y1], radius=radius, fill=(*_ICON_COLOR, 255))

    # The step-row connector is now the ribbon artwork stamped onto the
    # background above -- no drawn line or arrowhead here any more.
    step_icon_roles = _indexed_roles(by_role, "step_icon_")

    # --- thin translucent horizontal rule separating the step row from the
    # chart/stat section below, same treatment as composite_comparison.py's
    # section dividers. ---
    step_text_roles = _indexed_roles(by_role, "step_text_")
    if step_text_roles and "chart_title_0" in by_role and "stat_icon_0" in by_role:
        _, _, _, text_bottom = _box_px(by_role[step_text_roles[0]]["box_2d"], w, h)
        _, chart_top, _, _ = _box_px(by_role["chart_title_0"]["box_2d"], w, h)
        ry = (text_bottom + chart_top) / 2
        # span the full content width symmetrically -- left edge of the first
        # step caption, mirrored on the right (w - margin_x0). NOT tied to
        # banner_text's right edge any more: the banner text is a narrow centred
        # column now, which cut this rule off well short of the right-hand step
        # columns.
        margin_x0, _, _, _ = _box_px(by_role[step_text_roles[0]]["box_2d"], w, h)
        margin_x1 = w - margin_x0
        draw.line([(margin_x0, ry), (margin_x1, ry)], fill=(150, 150, 150, 90), width=2)

        # --- vertical divider separating the chart block (line + chart_2)
        # from the stat grid, from just below the step-row rule above down
        # to just above the banner -- matches info.png's column rule. ---
        if "stat_number_0" in by_role and "banner_heading" in by_role:
            _, _, chart_right, _ = _box_px(by_role["graph_0"]["box_2d"], w, h)
            stat_left, _, _, _ = _box_px(by_role["stat_number_0"]["box_2d"], w, h)
            vx = (chart_right + stat_left) / 2
            _, banner_top, _, _ = _box_px(by_role["banner_heading"]["box_2d"], w, h)
            # starts _LINE_GAP below ry rather than exactly on it, so the two
            # rules don't touch where they'd otherwise meet in a T-junction.
            # Stops well short of the banner panel's own top edge (banner_top
            # - 14, matching draw_pale_panel's pad_y above) instead of
            # landing exactly on it -- previously the line ran flush into the
            # pale panel with zero visible gap.
            draw.line([(vx, ry + _LINE_GAP), (vx, banner_top - 34)], fill=(150, 150, 150, 90), width=2)

            # --- horizontal divider between the two stacked charts (line
            # chart above, chart_2 + legend below) within that same left
            # column -- matches info.png's rule between "Digital Media ARR"
            # and "Revenue mix". Shares its y with the stat-grid row divider
            # (sy, below) via _mid_divider_y() so the two rules read as one
            # continuous line across the full card width, like the step-row
            # rule (ry) above them. ---
            if "chart_title_1" in by_role and "stat_label_0" in by_role and "bottom_icon_0" in by_role:
                _, _, _, graph0_bottom = _box_px(by_role["graph_0"]["box_2d"], w, h)
                _, chart1_top, _, _ = _box_px(by_role["chart_title_1"]["box_2d"], w, h)
                _, _, _, stat_bottom = _box_px(by_role["stat_label_0"]["box_2d"], w, h)
                _, bottom_top, _, _ = _box_px(by_role["bottom_icon_0"]["box_2d"], w, h)
                divider_y = _mid_divider_y(graph0_bottom, chart1_top, stat_bottom, bottom_top)
                # stops _LINE_GAP short of vx instead of ending exactly on it,
                # so this rule doesn't touch the vertical divider it used to
                # butt into.
                draw.line([(margin_x0, divider_y), (vx - _LINE_GAP, divider_y)], fill=(150, 150, 150, 90), width=2)

    # --- horizontal divider between the stat grid's top (numbered) row and
    # bottom (icon+label only) row, spanning just the stat-grid columns --
    # matches info.png's rule between the two stat rows. ---
    if "stat_label_0" in by_role and "bottom_icon_0" in by_role and "stat_number_2" in by_role:
        _, _, _, stat_bottom = _box_px(by_role["stat_label_0"]["box_2d"], w, h)
        _, bottom_top, _, _ = _box_px(by_role["bottom_icon_0"]["box_2d"], w, h)
        # shares its y with the chart-column divider (cy2, above) via
        # _mid_divider_y() -- see that block for the graph_0/chart_title_1
        # side of the blend -- so the two mid-card rules read as one
        # continuous line across the full card width.
        if "graph_0" in by_role and "chart_title_1" in by_role:
            _, _, _, graph0_bottom = _box_px(by_role["graph_0"]["box_2d"], w, h)
            _, chart1_top, _, _ = _box_px(by_role["chart_title_1"]["box_2d"], w, h)
            sy = _mid_divider_y(graph0_bottom, chart1_top, stat_bottom, bottom_top)
        else:
            sy = stat_bottom + (bottom_top - stat_bottom) * 0.25
        sx0, _, _, _ = _box_px(by_role["stat_number_0"]["box_2d"], w, h)
        _, _, sx1, _ = _box_px(by_role["stat_number_2"]["box_2d"], w, h)

        # --- vertical dividers separating each stat-grid column (top
        # icon+number+label and bottom icon+label together), spanning from
        # just above the top icon row to just below the bottom label row --
        # turns the 3x2 stat grid into a proper grid rather than just
        # row-separated. Split points are the midpoints between adjacent
        # stat_number boxes, since every column's icon/number/label share
        # that column's cx/width. ---
        stat_number_roles = _indexed_roles(by_role, "stat_number_")
        stat_icon_roles = _indexed_roles(by_role, "stat_icon_")
        bottom_label_roles = _indexed_roles(by_role, "bottom_label_")
        col_vxs = []
        if stat_icon_roles and bottom_label_roles:
            for left_role, right_role in zip(stat_number_roles, stat_number_roles[1:]):
                _, _, left_x1, _ = _box_px(by_role[left_role]["box_2d"], w, h)
                right_x0, _, _, _ = _box_px(by_role[right_role]["box_2d"], w, h)
                col_vxs.append((left_x1 + right_x0) / 2)
            grid_top = min(_box_px(by_role[r]["box_2d"], w, h)[1] for r in stat_icon_roles) - 8
            grid_bottom = max(_box_px(by_role[r]["box_2d"], w, h)[3] for r in bottom_label_roles) + 8
            for col_vx in col_vxs:
                draw.line([(col_vx, grid_top), (col_vx, grid_bottom)], fill=(150, 150, 150, 90), width=2)

        # sy is drawn AFTER the column dividers, split into per-column
        # segments that stop _LINE_GAP short on each side of every col_vx
        # crossing, so the row rule and the column rules never touch.
        edge = sx0
        for col_vx in col_vxs:
            draw.line([(edge, sy), (col_vx - _LINE_GAP, sy)], fill=(150, 150, 150, 90), width=2)
            edge = col_vx + _LINE_GAP
        draw.line([(edge, sy), (sx1, sy)], fill=(150, 150, 150, 90), width=2)

    # --- legend swatches: small filled circle to the left of each
    # legend_label_j box, colored to match the donut chart's wedge colors.
    # Skipped for boxes left blank (fill_dashboard_content.py blanks all 3
    # when graph_1 isn't a donut this card) -- label is "kind: content", so
    # an empty content after the colon means nothing to swatch. ---
    for j, role in enumerate(_indexed_roles(by_role, "legend_label_")):
        label = by_role[role]["label"]
        content = label.split(":", 1)[1].strip() if ":" in label else label
        if not content:
            continue
        x0, y0, x1, y1 = _box_px(by_role[role]["box_2d"], w, h)
        cy = (y0 + y1) / 2
        r = _LEGEND_SWATCH_D / 2
        cx = x0 - r - 6
        color = donut_colors[j % len(donut_colors)]
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(*color, 255))

    icon_pastes = []

    def place_plain_icon(role: str, box_2d, scale: float, size_from: str = "max",
                          margin_frac: float = 0.25, valign: str = "center"):
        """Icon paste, sized to (box dimension * scale). Autocrops to the
        glyph's own visible bbox first (via icon_fill.fit_icon_to_box), then
        scales THAT to fill the target size (preserving aspect ratio) -- so
        any blank margin baked into the generated icon's canvas doesn't
        shrink the visible glyph below the intended on-card size.

        valign="bottom"/"top" anchors the icon's bottom/top edge to the
        box's own bottom/top edge (y1/y0) instead of centering vertically on
        cy -- since autocropped icons keep varying aspect ratios/heights
        after the same `side`-based scale, center-valign leaves a row's
        glyphs floating at visually different heights; anchoring to a
        shared edge gives the row a consistent baseline instead (used for
        the stat_icon_/bottom_icon_ rows; the step row is centered since its
        icons sit alone on the connector line rather than sharing a baseline
        with another role)."""
        icon_path = icon_dir / f"card_{card_id}_{role}.png"
        cx, cy = _center_px(box_2d, w, h)
        x0, y0, x1, y1 = _box_px(box_2d, w, h)
        dim = min(x1 - x0, y1 - y0) if size_from == "min" else max(x1 - x0, y1 - y0)
        side = max(1, int(dim * scale))
        if icon_path.exists():
            icon = Image.open(icon_path).convert("RGBA")
            icon = to_transparent_icon(icon)
            icon = fit_icon_to_box(icon, side, margin_frac)
            new_w, new_h = icon.size
            paste_x = int(cx - new_w / 2)
            if valign == "bottom":
                paste_y = int(y1 - new_h)
            elif valign == "top":
                paste_y = int(y0)
            else:
                paste_y = int(cy - new_h / 2)
            icon_pastes.append((icon, (paste_x, paste_y)))
        elif draw_placeholders:
            r = side / 2
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=(200, 60, 60, 220), width=2)
            draw.text((cx - r, cy - r - 14), f"missing: {role}", fill=(200, 60, 60, 220), font=font)

    for role in step_icon_roles:
        place_plain_icon(role, by_role[role]["box_2d"], _STEP_ICON_SCALE, valign="center")
    for role in _indexed_roles(by_role, "stat_icon_"):
        place_plain_icon(role, by_role[role]["box_2d"], _STAT_ICON_SCALE, valign="top")
    for role in _indexed_roles(by_role, "bottom_icon_"):
        place_plain_icon(role, by_role[role]["box_2d"], _BOTTOM_ICON_SCALE, valign="top")

    # --- unfilled header/text placeholders (matches composite_hub.py's
    # missing-box treatment, so a partially-filled deck stays legible) ---
    for role, b in by_role.items():
        if b["type"] not in ("header", "text") or b["label"]:
            continue
        x0, y0, x1, y1 = _box_px(b["box_2d"], w, h)
        draw.rectangle([x0, y0, x1, y1], outline=(160, 160, 160, 200), width=1)
        draw.text((x0 + 2, y0 + 1), role, fill=(160, 160, 160, 220), font=font)

    out = Image.alpha_composite(bg, overlay)
    for icon, pos in icon_pastes:
        out.alpha_composite(icon, pos)

    # --- two chart images (line + chart_2) ---
    # A donut chart_2 must be pasted with its OWN slice colors (DONUT_COLORS)
    # intact so it matches the legend swatches beside it; recolor_chart_to_accent
    # would hue-swap all three slices to one flat accent purple and break that
    # match. A bar/growth chart_2, which is single-accent, still gets recolored
    # to the card accent. A donut is detected by its legend having content
    # (fill_dashboard_content blanks the legend for bar/growth). graph_0 (the
    # line chart) is generated as a multicolor "flow" gradient by
    # generate_line_chart(multicolor=True) -- recoloring it to one flat accent
    # hue would undo that, so it's left alone just like a multicolor donut.
    donut_present = any(
        (by_role[r]["label"].split(":", 1)[1].strip() if ":" in by_role[r]["label"]
         else by_role[r]["label"])
        for r in _indexed_roles(by_role, "legend_label_")
    )
    for role in _indexed_roles(by_role, "graph_"):
        gx0, gy0, gx1, gy1 = _box_px(by_role[role]["box_2d"], w, h)
        gw, gh = int(gx1 - gx0), int(gy1 - gy0)
        chart_path = chart_paths.get(role)
        if chart_path and Path(chart_path).exists():
            chart = Image.open(chart_path)
            if not (role == "graph_0" or (role == "graph_1" and donut_present)):
                chart = recolor_chart_to_accent(chart, _ICON_COLOR)
            chart = chart.convert("RGBA").resize((gw, gh), Image.LANCZOS)
            out.alpha_composite(chart, (int(gx0), int(gy0)))
        elif draw_placeholders:
            d2 = ImageDraw.Draw(out)
            d2.rectangle([gx0, gy0, gx1, gy1], outline=(200, 60, 60, 220), width=2)
            d2.text((gx0 + 4, gy0 + 3), f"missing: {role}", fill=(200, 60, 60, 220))

    # --- banner decor bookends, as faint translucent washes -- one generated
    # image mirrored at both ends of the closing panel, same treatment as
    # composite_timeline.py. A missing decor file is NOT an error and gets no
    # placeholder: build_superset_mask() in generate_card_full.py calls
    # this function to rough out a placeholder canvas long before any decor has
    # been diffused. ---
    def paste_decor(role: str, src_name: str, opacity: float, mirror: bool = False) -> None:
        if role not in by_role:
            return
        # prefer a per-role generated image (the standard icon-job naming used
        # by the schnell/handoff pipeline) over the single shared image
        # generate_decor.py's klein9b_full path mirrors onto both sides --
        # a per-role file is already the correct side, so don't flip it too
        src = icon_dir / f"card_{card_id}_{role}.png"
        if src.exists():
            mirror = False
        else:
            src = icon_dir / f"card_{card_id}_{src_name}.png"
            if not src.exists():
                return
        dx0, dy0, dx1, dy1 = _box_px(by_role[role]["box_2d"], w, h)
        dw, dh = int(dx1 - dx0), int(dy1 - dy0)
        # key out the generated white background (grayscale -> invert -> alpha),
        # then scale the alpha down via a gamma curve so the art reads as a wash
        img = Image.open(src).convert("RGBA")
        alpha = ImageOps.invert(ImageOps.grayscale(img.convert("RGB")))
        img.putalpha(alpha)
        art = img.resize((dw, dh), Image.LANCZOS)
        if mirror:
            art = art.transpose(Image.FLIP_LEFT_RIGHT)
        lut = [int(255 * ((i / 255) ** _DECOR_GAMMA) * opacity) for i in range(256)]
        art.putalpha(art.getchannel("A").point(lut))
        out.alpha_composite(art, (int(dx0), int(dy0)))

    paste_decor("banner_decor_left", "banner_decor", _BANNER_DECOR_OPACITY)
    paste_decor("banner_decor_right", "banner_decor", _BANNER_DECOR_OPACITY, mirror=True)

    out = out.convert("RGB")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path)
    n_icons = sum(1 for b in boxes if b["type"] == "icon")
    print(f"saved {out_path}  ({len(icon_pastes)}/{n_icons} icons found)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--boxes", type=Path, required=True)
    ap.add_argument("--background", type=Path, required=True)
    ap.add_argument("--chart-line", type=Path, default=None)
    ap.add_argument("--chart-donut", type=Path, default=None)
    ap.add_argument("--icon-dir", type=Path, default=Path("icons"))
    ap.add_argument("--card-id", default="00")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    boxes = json.loads(args.boxes.read_text())
    chart_paths = {"graph_0": args.chart_line, "graph_1": args.chart_donut}
    composite_dashboard(boxes, args.background, chart_paths, args.icon_dir, args.card_id, args.out)


if __name__ == "__main__":
    main()
