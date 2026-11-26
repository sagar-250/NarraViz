"""Parametric geometry for the "boustrophedon numbered cycle" archetype:
a header block (kicker/heading/subtitle + photo), N numbered nodes running
left-to-right on row 1 then right-to-left on row 2 (an "S"-shaped loop, not
a straight line), and a footer quote block (heading/paragraph + two photos).
Calibrated from ../../seq_card_template.json (Gemini Robotics-ER detections
on the real seq.png).

Like hero_geometry.py's flattening of hub's radial spread into a linear row,
this flattens the reference's organic node placement into a clean 2-row
grid: N evenly spread per row across a SHARED x-span, so row 1 and row 2
endpoints line up vertically. That's what makes the boustrophedon connector
arrows simple (see seq_arrows.py) -- consecutive nodes (including the
row-1-end -> row-2-start wrap) are always geometrically adjacent, and only
the final loop-back edge (node N -> node 1) needs a curved connector, since
both sit in the leftmost column.

Each node is a vertical stack (number badge, icon, subheading, caption) --
same stack shape as hero_geometry.py's spoke, just laid out in 2 rows
instead of 1.
"""
import math
from pathlib import Path

DEFAULT_W, DEFAULT_H = 1536, 1024

N_RANGE = (6, 8)

# --- header block (fixed) ---
TITLE_KICKER_FRAC = dict(cx=0.235, cy=0.06, w=0.42, h=0.048)
TITLE_HEADING_FRAC = dict(cx=0.355, cy=0.115, w=0.67, h=0.105)
TITLE_SUBTITLE_FRAC = dict(cx=0.34, cy=0.17, w=0.64, h=0.05)
HEADER_PHOTO_FRAC = dict(cx=0.8375, cy=0.105, w=0.305, h=0.17)

# --- footer block (fixed) ---
FOOTER_HEADING_FRAC = dict(cx=0.60, cy=0.825, w=0.46, h=0.06)
FOOTER_TEXT_FRAC = dict(cx=0.60, cy=0.918, w=0.48, h=0.10)
FOOTER_PHOTO_LEFT_FRAC = dict(cx=0.17, cy=0.895, w=0.32, h=0.195)
FOOTER_PHOTO_RIGHT_FRAC = dict(cx=0.905, cy=0.895, w=0.11, h=0.195)

# --- node rows (N split across 2 fixed rows, evenly spread across a SHARED
# x-span regardless of N -- row 1 left-to-right, row 2 right-to-left) ---
ROW_CX_START = 0.15
ROW_CX_END = 0.80
ROW0_CY = 0.325
ROW1_CY = 0.595
ROW_W_DEFAULT = 0.20     # reference (4-per-row) node column width, used as a cap
ROW_W_RATIO = 0.85       # column width = min(cap, spacing * this ratio)

# per-node vertical stack, offsets relative to that node's row cy -- kept
# compact enough (badge top to text bottom spans < the row half-band) that
# the two rows never collide with each other or with the header/footer.
NODE_BADGE_DY = -0.098
NODE_BADGE_FRAC = (0.032, 0.038)
NODE_ICON_DY = -0.012
NODE_ICON_FRAC = (0.075, 0.095)
NODE_SUBHEAD_DY = 0.072
NODE_SUBHEAD_H = 0.026
NODE_TEXT_DY = 0.12
NODE_TEXT_H = 0.052


def _box_from_center(cx_frac, cy_frac, w_frac, h_frac):
    x0, x1 = cx_frac - w_frac / 2, cx_frac + w_frac / 2
    y0, y1 = cy_frac - h_frac / 2, cy_frac + h_frac / 2
    ymin, xmin, ymax, xmax = y0 * 1000, x0 * 1000, y1 * 1000, x1 * 1000
    return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]


def row_x_positions(n: int) -> list[float]:
    """N evenly spaced x-fractions across the shared node-row band."""
    if n == 1:
        return [(ROW_CX_START + ROW_CX_END) / 2]
    step = (ROW_CX_END - ROW_CX_START) / (n - 1)
    return [ROW_CX_START + i * step for i in range(n)]


def row_column_width(n: int) -> float:
    if n == 1:
        return ROW_W_DEFAULT
    spacing = (ROW_CX_END - ROW_CX_START) / (n - 1)
    return min(ROW_W_DEFAULT, spacing * ROW_W_RATIO)


def generate_seq_layout(n_nodes: int, W: int = DEFAULT_W, H: int = DEFAULT_H) -> list[dict]:
    boxes = []

    def add(role, box_type, cx, cy, w, h):
        boxes.append({
            "box_2d": _box_from_center(cx, cy, w, h),
            "label": "",
            "type": box_type,
            "role": role,
        })

    t = TITLE_KICKER_FRAC
    add("title_kicker", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_HEADING_FRAC
    add("title_heading", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = TITLE_SUBTITLE_FRAC
    add("title_subtitle", "header", t["cx"], t["cy"], t["w"], t["h"])
    t = HEADER_PHOTO_FRAC
    add("header_photo", "photo", t["cx"], t["cy"], t["w"], t["h"])

    top_n = math.ceil(n_nodes / 2)
    bottom_n = n_nodes - top_n
    top_xs = row_x_positions(top_n)
    bottom_xs = list(reversed(row_x_positions(bottom_n))) if bottom_n else []
    top_w = row_column_width(top_n)
    bottom_w = row_column_width(bottom_n) if bottom_n else top_w

    badge_w, badge_h = NODE_BADGE_FRAC
    icon_w, icon_h = NODE_ICON_FRAC

    node_slots = [(cx, ROW0_CY, top_w) for cx in top_xs] + \
                 [(cx, ROW1_CY, bottom_w) for cx in bottom_xs]

    for i, (cx, row_cy, col_w) in enumerate(node_slots):
        add(f"node_badge_{i}", "header", cx, row_cy + NODE_BADGE_DY, badge_w, badge_h)
        add(f"node_icon_{i}", "icon", cx, row_cy + NODE_ICON_DY, icon_w, icon_h)
        add(f"node_subheading_{i}", "header", cx, row_cy + NODE_SUBHEAD_DY, col_w, NODE_SUBHEAD_H)
        add(f"node_text_{i}", "text", cx, row_cy + NODE_TEXT_DY, col_w, NODE_TEXT_H)

    f = FOOTER_HEADING_FRAC
    add("footer_heading", "header", f["cx"], f["cy"], f["w"], f["h"])
    f = FOOTER_TEXT_FRAC
    add("footer_text", "text", f["cx"], f["cy"], f["w"], f["h"])
    f = FOOTER_PHOTO_LEFT_FRAC
    add("footer_photo_left", "photo", f["cx"], f["cy"], f["w"], f["h"])
    f = FOOTER_PHOTO_RIGHT_FRAC
    add("footer_photo_right", "photo", f["cx"], f["cy"], f["w"], f["h"])

    return boxes


def load_handplaced_reference(path: Path = None) -> list[dict]:
    """Load the real Robotics-ER-grounded seq_card_template.json and tag with
    the same role scheme, for bbox-preview comparison. Segments store bbox as
    [x, y, w, h] fractions (0-1) rather than box_2d permille -- converted
    here. Node numbers are 1-based in the source ("node.1.icon" etc); our
    0-based node_*_i roles map node N -> index N-1, which matches
    generate_seq_layout's own index order (row 1 ascending x = nodes 1..k in
    physical left-to-right order, row 2 descending x = nodes k+1..n in
    physical right-to-left order)."""
    import json
    path = path or (Path(__file__).parent.parent.parent / "seq_card_template.json")
    if not Path(path).exists():
        # the Robotics-ER reference detection file is not shipped with the
        # template -- only the preview overlay uses it; degrade to no overlay.
        return []
    data = json.loads(path.read_text())
    segments = data["segments"]

    kind_map = {"heading": "header", "subheading": "header", "text": "text",
                "icon": "icon", "number": "header", "image": "photo"}

    role_map = {
        "header.0": "title_kicker",
        "header.1": "title_heading",
        "header.2": "header_photo",
        "header.3": "title_subtitle",
        "footer.0": "footer_heading",
        "footer.1": "footer_photo_left",
        "footer.2": "footer_photo_right",
        "footer.3": "footer_text",
    }
    node_kind_to_role = {
        "number": "node_badge", "icon": "node_icon",
        "subheading": "node_subheading", "text": "node_text",
    }

    def _bbox_to_box_2d(bbox):
        x, y, w, h = bbox
        ymin, xmin, ymax, xmax = y * 1000, x * 1000, (y + h) * 1000, (x + w) * 1000
        return [int(round(max(1, min(999, v)))) for v in (ymin, xmin, ymax, xmax)]

    out = []
    for seg in segments:
        seg_id = seg["id"]
        if seg_id.startswith("node."):
            _, node_n, base = seg_id.split(".")
            role = f"{node_kind_to_role[base]}_{int(node_n) - 1}"
        else:
            role = role_map[seg_id]
        box_type = kind_map[seg["role"]]
        out.append({
            "box_2d": _bbox_to_box_2d(seg["bbox"]),
            "label": f"{seg['role']}: {seg['content']}",
            "type": box_type,
            "role": role,
        })
    return out


if __name__ == "__main__":
    for n in (6, 7, 8):
        layout = generate_seq_layout(n)
        expected = 8 + 4 * n
        assert len(layout) == expected, f"n={n}: got {len(layout)}, expected {expected}"
        for b in layout:
            ymin, xmin, ymax, xmax = b["box_2d"]
            assert 0 <= ymin < ymax <= 1000 and 0 <= xmin < xmax <= 1000, (n, b)
        print(f"n={n}: {len(layout)} boxes OK")

    ref = load_handplaced_reference()
    print(f"hand-placed reference: {len(ref)} boxes"
          + ("" if ref else " (seq_card_template.json not shipped -- overlay skipped)"))
    assert not ref or len(ref) == 40, f"expected 40, got {len(ref)}"
