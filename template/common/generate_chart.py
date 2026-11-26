"""Matplotlib bar chart generator for the timeline template's `graph` box,
styled to match schnell/card_06.png: bold title, dashed horizontal
gridlines, a black x-axis baseline (no other spines/ticks), vertical-
gradient bars in one accent color, bold value labels above each bar, bold
category labels below. Rendered on a transparent background so it composites
cleanly onto any card background, at the exact pixel size of the graph box.

  python schnell/generate_chart.py --title "ASR Prepayments, FY2024 ($B)" \\
      --categories "ASR Prepayments" "Structured Repurchase" --values 7 0 \\
      --color 214 90 40 --width 492 --height 338 --out chart.png
"""
import argparse
from pathlib import Path

import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

DEFAULT_COLOR = (214, 90, 40)  # warm orange-red, matches the card_06.png reference

# exact pixel colors sampled from card_02.png's "Wearable Health Metrics Tracked"
# bar chart (navy/blue/teal/coral/gold) -- the multicolor default for generate_chart()
MULTICOLOR_PALETTE = [
    (33, 80, 127),    # navy
    (65, 143, 205),   # blue
    (92, 189, 199),   # teal
    (247, 131, 137),  # coral
    (251, 196, 86),   # gold
]


def _hex(color: tuple) -> str:
    return "#%02x%02x%02x" % color


def generate_chart(title: str, categories: list[str], values: list[float],
                    out_path: Path, width_px: int = 492, height_px: int = 338,
                    color: tuple = DEFAULT_COLOR, dpi: int = 150,
                    multicolor: bool = True, gradient: bool = False) -> None:
    """gradient=False (default) fills each bar with one solid color, matching
    card_02.png's reference chart, whose bars measure a near-constant
    (36,82,129) top to bottom. Pass gradient=True for the older top-to-bottom
    lightened ramp."""
    fig_w, fig_h = width_px / dpi, height_px / dpi
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    n = len(categories)
    x = np.arange(n)
    max_v = max(values) if values else 1
    y_top = max_v * 1.25 if max_v > 0 else 1
    bar_w = max(0.35, 0.6 - 0.03 * n)
    tick_fontsize = max(7, 10.5 - 0.7 * n)

    for i, (xi, v) in enumerate(zip(x, values)):
        bar_color = MULTICOLOR_PALETTE[i % len(MULTICOLOR_PALETTE)] if multicolor else color
        if v <= 0:
            ax.text(xi, y_top * 0.02, f"{v:g}", ha="center", va="bottom",
                     fontsize=7.5, color="black", zorder=3)
            continue
        if gradient:
            # vertical gradient fill clipped to the bar's rectangle
            grad = np.linspace(0.35, 1.0, 256).reshape(-1, 1)
            rect = Rectangle((xi - bar_w / 2, 0), bar_w, v, transform=ax.transData)
            ax.add_patch(rect)
            rect.set_visible(False)
            im = ax.imshow(grad, extent=(xi - bar_w / 2, xi + bar_w / 2, 0, v),
                            aspect="auto", cmap=_gradient_cmap(bar_color), origin="lower", zorder=2)
            im.set_clip_path(rect)
        else:
            ax.bar(xi, v, width=bar_w, color=_hex(bar_color), zorder=2)
        ax.text(xi, v + y_top * 0.03, f"{v:g}", ha="center", va="bottom",
                 fontsize=7.5, color="black", zorder=3)

    # estimate chars-per-line from the actual pixel budget each tick label
    # has (width_px / n), not a fixed ratio -- a fixed "30/n" heuristic let
    # long two-word categories (e.g. "Mass Travelers") stay on one line at
    # narrow chart widths and collide with the neighboring tick's label.
    # A single WORD longer than that budget (e.g. "Adventure", "Americas")
    # can't be wrapped by textwrap with break_long_words=False, so it used
    # to just overflow past its slot into the neighboring label -- shrink
    # the font until every wrapped line actually fits, and only force-break
    # mid-word as a last resort at the size floor.
    avail_px = width_px / max(n, 1) * 0.78

    def _wrap_at(fontsize, break_long_words=False):
        char_px = fontsize * (dpi / 72) * 0.68
        wrap_w = max(4, int(avail_px / char_px))
        lines_per_cat = [textwrap.wrap(c, wrap_w, break_long_words=break_long_words) or [""]
                          for c in categories]
        longest_px = max((len(line) * char_px for lines in lines_per_cat for line in lines),
                          default=0)
        return lines_per_cat, longest_px

    lines_per_cat, longest_px = _wrap_at(tick_fontsize)
    while longest_px > avail_px and tick_fontsize > 5.5:
        tick_fontsize -= 0.5
        lines_per_cat, longest_px = _wrap_at(tick_fontsize)
    if longest_px > avail_px * 1.25:
        # still far too wide even at the size floor (a single very long
        # word) -- force a mid-word break, but never smaller than half the
        # word's own length, so it splits roughly in two rather than
        # textwrap's greedy fill leaving a tiny one-letter orphan tail
        # (e.g. "Adventur"/"e")
        char_px = tick_fontsize * (dpi / 72) * 0.68
        wrap_w = max(4, int(avail_px / char_px))
        lines_per_cat = [
            textwrap.wrap(c, max(wrap_w, (len(c) + 1) // 2), break_long_words=True) or [c]
            for c in categories
        ]

    max_lines = max(len(lines) for lines in lines_per_cat)
    wrapped = ["\n".join([""] * (max_lines - len(lines)) + lines) for lines in lines_per_cat]
    ax.set_xticks(x)
    ax.set_xticklabels(wrapped, fontsize=tick_fontsize, color="#222222")
    ax.set_ylim(0, y_top)
    ax.set_xlim(-0.6, n - 0.4)

    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=(max_v >= 4)))
    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#bbbbbb", zorder=0)
    ax.tick_params(axis="y", labelsize=9, colors="#666666")
    ax.set_axisbelow(True)

    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("black")
    ax.spines["bottom"].set_linewidth(1.4)
    ax.tick_params(axis="both", length=0)

    if title:
        title_wrapped = "\n".join(textwrap.wrap(title, 24, break_long_words=False))
        title_fontsize = 12.5 if len(title_wrapped.split("\n")) == 1 else 11
        ax.set_title(title_wrapped, fontsize=title_fontsize, color="#111111", pad=10)

    fig.tight_layout(pad=0.6)
    # tight_layout reserves room for the y-axis tick labels on the LEFT and
    # almost nothing on the right, so the plot area (axis + bars) ends up pushed
    # right of the figure's centre. Once this PNG is pasted into a fixed box on a
    # card, that reads as the chart being off-centre against everything else.
    # Equalise the two horizontal margins -- using the LARGER of them, so the tick
    # labels are never clipped -- which centres the plot area itself.
    pos = ax.get_position()
    margin = max(pos.x0, 1.0 - pos.x1)
    if 2 * margin < 1.0:
        ax.set_position([margin, pos.y0, 1.0 - 2 * margin, pos.height])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, transparent=True, dpi=dpi)
    plt.close(fig)


def _gradient_cmap(color: tuple):
    from matplotlib.colors import LinearSegmentedColormap
    r, g, b = (c / 255 for c in color)
    light = (min(1, r + (1 - r) * 0.55), min(1, g + (1 - g) * 0.55), min(1, b + (1 - b) * 0.55))
    return LinearSegmentedColormap.from_list("bar_grad", [light, (r, g, b)])


def _flow_cmap(colors: list[tuple]):
    """Smooth colormap that walks through `colors` in order -- used to give a
    line/marker sequence a continuous "flow" of color rather than one flat
    hue end to end."""
    from matplotlib.colors import LinearSegmentedColormap
    stops = [tuple(c / 255 for c in col) for col in colors]
    return LinearSegmentedColormap.from_list("flow", stops)


def generate_growth_chart(before_value: str, after_value: str, before_label: str,
                           after_label: str, delta_label: str, out_path: Path,
                           width_px: int = 384, height_px: int = 102,
                           color: tuple = DEFAULT_COLOR, dpi: int = 150) -> None:
    """Before/after "growth" visual for the comparison template's `graph_0`
    slot: two big numbers joined by a short line + rounded delta-percent pill
    + arrowhead (matching card_03.png's "240 -- +78% --> 427" reference), and
    a small year/period label under each number. The gap on either side of
    the arrow/pill is computed from the numbers' ACTUAL rendered text width
    (via get_window_extent), not a fixed x-position -- a fixed position
    caused the arrow to overlap/stick to wide 3-digit numbers. Transparent
    background, rendered at the exact pixel size of the target graph box."""
    fig_w, fig_h = width_px / dpi, height_px / dpi
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    # tight_layout must run BEFORE any text is measured/positioned below --
    # it resizes the axes box itself, which is what axes-fraction (0-1)
    # coordinates are relative to. Calling it at the end (after measuring
    # ink centers and placing labels in that pre-layout coordinate frame)
    # silently invalidates every position computed against the old box size
    # once the box is resized -- this cost ~10px of "the label isn't
    # actually centered under its number" despite the centering math itself
    # being correct.
    fig.tight_layout(pad=0.2)

    number_fontsize = 16
    y_num = 0.58
    before_txt = ax.text(0.01, y_num, before_value, ha="left", va="center",
                          fontsize=number_fontsize, fontweight="bold", color="#333333")
    after_txt = ax.text(1.06, y_num, after_value, ha="right", va="center",
                         fontsize=number_fontsize, fontweight="bold", color="black", clip_on=False)

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    inv = ax.transAxes.inverted()
    before_bbox = inv.transform(before_txt.get_window_extent(renderer))
    after_bbox = inv.transform(after_txt.get_window_extent(renderer))
    before_right = before_bbox[1][0]
    after_left = after_bbox[0][0]

    def _ink_center_x(txt) -> float:
        """Horizontal center of a text artist's actual rendered ink, in
        axes-fraction coords -- NOT its font-metric bbox center from
        get_window_extent(), which can sit several px off from where bold
        numerals visually look centered (asymmetric glyph bearings), enough
        to read as visibly off-center once a label is centered under it."""
        buf = np.asarray(renderer.buffer_rgba())
        fig_h_px = buf.shape[0]
        bb = txt.get_window_extent(renderer)
        x0, x1 = int(bb.x0), int(bb.x1) + 1
        row0, row1 = fig_h_px - int(bb.y1) - 1, fig_h_px - int(bb.y0) + 1
        row0, row1 = max(0, row0), min(fig_h_px, row1)
        x0, x1 = max(0, x0), min(buf.shape[1], x1)
        region = buf[row0:row1, x0:x1, :3]
        ink_cols = np.where((region < 200).any(axis=(0, 2)))[0]
        if len(ink_cols) == 0:
            return inv.transform(((x0 + x1) / 2, 0))[0]
        cx_px = x0 + (ink_cols.min() + ink_cols.max()) / 2
        return inv.transform((cx_px, 0))[0]

    before_cx = _ink_center_x(before_txt)
    after_cx = _ink_center_x(after_txt)

    gap = 0.003
    span_left = before_right + gap
    span_right = after_left - gap
    span_mid = (span_left + span_right) / 2

    # extra HORIZONTAL padding via leading/trailing spaces (boxstyle pad is
    # uniform, so it can't widen the pill without also making it taller)
    pill = ax.text(span_mid, y_num, f"  {delta_label}  ", ha="center", va="center",
                    fontsize=7, fontweight="bold", color="white",
                    bbox=dict(boxstyle="round,pad=0.4", facecolor=_hex(color), edgecolor="none"))
    fig.canvas.draw()
    pill_left, pill_right = inv.transform(pill.get_window_extent(renderer))[:, 0]

    # leave visible daylight between the pill and each connector segment --
    # too small a gap makes the arrowhead visually fuse into the pill's
    # rounded corner instead of reading as a distinct arrow. shrinkA/shrinkB=0
    # stops annotate() from eating even more of that gap on its own. Kept
    # small (rather than the original 0.008) so before/after values with a
    # unit suffix ("$240B") -- wider than a bare "240" -- still leave the
    # pill+connector some room instead of the whole assembly silently
    # collapsing to "no visible line" when span_left/span_right pinch close.
    line_gap = 0.003
    # the LEFT connector (before-value -> pill) is trimmed from its OWN left
    # end (the before-value side): it starts a bit further right of the
    # before-value than the default span_left, leaving more daylight after
    # "$240B", while its right end still reaches the pill (small line_gap).
    # The right arrow is unchanged -- plain small line_gap on the pill side.
    left_start_gap = 0.01
    lc_left = span_left + left_start_gap
    if pill_left - line_gap > lc_left:
        ax.plot([lc_left, pill_left - line_gap], [y_num, y_num],
                 color=_hex(color), linewidth=2.2, solid_capstyle="round")
    if span_right > pill_right + line_gap:
        ax.annotate("", xy=(span_right, y_num), xytext=(pill_right + line_gap, y_num),
                    arrowprops=dict(arrowstyle="-|>", color=_hex(color), linewidth=2.2,
                                     mutation_scale=7, shrinkA=0, shrinkB=0))

    ax.text(before_cx, 0.14, before_label, ha="center", va="center",
             fontsize=10, fontweight="bold", color="#888888")
    ax.text(after_cx, 0.14, after_label, ha="center", va="center",
             fontsize=10, fontweight="bold", color="#888888")

    # bbox_inches="tight" so the after_value text placed past the axes'
    # right edge (x=1.06, clip_on=False -- deliberately overshot to hug the
    # box's right side rather than sit at the tight_layout-trimmed axes
    # edge) is included in the saved raster instead of being cut off by the
    # figure boundary; pad_inches=0 keeps the box tight around that content
    # instead of re-adding uniform padding on every side.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, transparent=True, dpi=dpi, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def generate_line_chart(title: str, categories: list[str], values: list[float],
                         out_path: Path, width_px: int = 500, height_px: int = 260,
                         color: tuple = DEFAULT_COLOR, dpi: int = 150,
                         value_labels: list[str] | None = None,
                         multicolor: bool = False,
                         flow_colors: list[tuple] | None = None) -> None:
    """Step/line chart for the dashboard template's `graph_0` slot, matching
    the "Digital Media ARR" reference: dot markers per point, bold value
    label above each point, a light gradient fill under the line (reuses
    _gradient_cmap), dashed horizontal gridlines + black x-axis baseline
    (same spine/grid treatment as generate_chart), bold category labels
    below. Transparent background, one accent color. `title` is optional --
    the dashboard geometry draws its chart title as a separate text box, so
    pass "" to skip the in-chart title entirely. `value_labels`, if given,
    are pre-formatted per-point strings (e.g. "$4.4B") drawn instead of the
    bare `values` -- callers that don't have formatted labels just omit it
    and get the old f"{v:g}" behavior.

    multicolor=True swaps the flat single-`color` line for a "flow" line --
    a continuous gradient (via LineCollection, sampling `flow_colors` -- the
    bar chart's MULTICOLOR_PALETTE by default) that shifts color point to
    point rather than one flat hue end to end; each marker is tinted to match
    the flow color at its own position, and the under-curve wash tints
    per-column the same way instead of a single fading hue."""
    fig_w, fig_h = width_px / dpi, height_px / dpi
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    n = len(categories)
    x = np.arange(n)
    max_v = max(values) if values else 1
    y_top = max_v * 1.3 if max_v > 0 else 1

    if multicolor:
        flow_cmap = _flow_cmap(flow_colors or MULTICOLOR_PALETTE)
        norm = plt.Normalize(0, max(n - 1, 1))

        # interpolate to many small sub-segments (rather than one flat color
        # per real data segment) so the color genuinely flows/blends along
        # the line instead of stepping at each data point.
        x_fine = np.linspace(0, n - 1, 200) if n > 1 else x.astype(float)
        y_fine = np.interp(x_fine, x, values)
        points = np.array([x_fine, y_fine], dtype=float).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        seg_t = (x_fine[:-1] + x_fine[1:]) / 2 if len(segments) else np.array([])
        lc = LineCollection(segments, cmap=flow_cmap, norm=norm, zorder=3,
                             linewidth=2.4, capstyle="round")
        lc.set_array(seg_t)
        ax.add_collection(lc)

        marker_colors = [flow_cmap(norm(xi)) for xi in x]
        for xi, v, mc in zip(x, values, marker_colors):
            ax.plot(xi, v, marker="o", markersize=5.5, markerfacecolor=mc,
                     markeredgecolor="white", markeredgewidth=1, zorder=4)

        n_cols = 256
        col_colors = np.array([flow_cmap(norm(t))[:3]
                                for t in np.linspace(0, n - 1, n_cols)])
        alpha = np.linspace(1.0, 0.0, 256).reshape(-1, 1) * 0.22
        rgba = np.zeros((256, n_cols, 4))
        rgba[..., :3] = col_colors[None, :, :]
        rgba[..., 3] = alpha
        im = ax.imshow(rgba, extent=(0, n - 1, 0, y_top), aspect="auto",
                        origin="upper", zorder=1)
    else:
        ax.plot(x, values, color=_hex(color), linewidth=2.4, marker="o",
                 markersize=5.5, markerfacecolor=_hex(color), markeredgecolor="white",
                 markeredgewidth=1, zorder=3, solid_capstyle="round")

        grad = np.linspace(1.0, 0.0, 256).reshape(-1, 1)
        im = ax.imshow(grad, extent=(0, n - 1, 0, y_top), aspect="auto",
                        cmap=_gradient_cmap(color), origin="upper", alpha=0.22, zorder=1)

    fill_path = ax.fill_between(x, values, 0, color="none")
    im.set_clip_path(fill_path.get_paths()[0], transform=ax.transData)

    labels = value_labels if value_labels is not None else [f"{v:g}" for v in values]
    for xi, v, lbl in zip(x, values, labels):
        ax.text(xi, v + y_top * 0.05, lbl, ha="center", va="bottom",
                 fontsize=8, color="black", zorder=4)

    tick_fontsize = max(7, 10.5 - 0.4 * n)
    ax.set_xticks(x)
    ax.set_xticklabels(categories, fontsize=tick_fontsize, color="#222222")
    ax.set_ylim(0, y_top)
    ax.set_xlim(-0.4, n - 0.6)
    ax.set_yticks([])

    ax.yaxis.grid(True, linestyle="--", linewidth=0.7, color="#bbbbbb", zorder=0)
    ax.set_axisbelow(True)
    for spine in ("top", "right", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("black")
    ax.spines["bottom"].set_linewidth(1.4)
    ax.tick_params(axis="both", length=0)

    if title:
        ax.set_title(title, fontsize=12.5, color="#111111", pad=10, loc="left")

    fig.tight_layout(pad=0.6)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, transparent=True, dpi=dpi)
    plt.close(fig)


def generate_donut_chart(labels: list[str], values: list[float], colors: list[tuple],
                          out_path: Path, width_px: int = 260, height_px: int = 260,
                          dpi: int = 150) -> None:
    """Plain donut chart for the dashboard template's `graph_1` slot, matching
    the "Revenue mix" reference: no on-chart labels -- the legend is a
    separate set of text boxes drawn by composite_dashboard.py, using this
    same `colors` list for its swatches so slice colors and legend dots
    match exactly. Transparent background."""
    fig_w, fig_h = width_px / dpi, height_px / dpi
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=dpi)
    fig.patch.set_alpha(0)
    ax.patch.set_alpha(0)

    hex_colors = [_hex(c) for c in colors]
    ax.pie(values, colors=hex_colors, startangle=90, counterclock=False,
           wedgeprops=dict(width=0.4, edgecolor="white", linewidth=1.5))
    ax.set_aspect("equal")

    # headline share drawn INSIDE the donut's center hole: the single dominant
    # slice's value, in that slice's own color, so the chart carries its own
    # takeaway instead of relying only on the legend to its side.
    if values:
        top_i = max(range(len(values)), key=lambda i: values[i])
        ax.text(0, 0, f"{values[top_i]:g}%", ha="center", va="center",
                fontsize=19, fontweight="bold",
                color=_hex(colors[top_i % len(colors)]))

    fig.tight_layout(pad=0.1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, transparent=True, dpi=dpi)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--title", required=True)
    ap.add_argument("--categories", nargs="+", required=True)
    ap.add_argument("--values", nargs="+", type=float, required=True)
    ap.add_argument("--color", nargs=3, type=int, default=list(DEFAULT_COLOR))
    ap.add_argument("--width", type=int, default=492)
    ap.add_argument("--height", type=int, default=338)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    generate_chart(args.title, args.categories, args.values, args.out,
                    width_px=args.width, height_px=args.height, color=tuple(args.color))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
