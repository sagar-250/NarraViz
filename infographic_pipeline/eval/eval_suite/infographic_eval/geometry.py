"""Pure bbox-math checks: clipping, whitespace, grid balance, alignment, centroid.

All area/distance math operates in pixel space (boxes already carry `.px`),
since normalized 0-1000 coordinates can have different x/y scale factors on
non-square canvases and would distort distance-based checks (DBSCAN,
centroid offset).

No box-overlap/IoU check -- removed as unreliable given current box-detection
precision: `combined` boxes are designed to span their own constituent
icon/stat/caption sub-elements, which any IoU-based overlap check flags as a
false-positive "violation" on every card that uses them, and imprecise VLM
box edges make pairwise overlap noisy in general. Cramped/overlapping-looking
text is covered instead by density.py's word/char-density checks and
rendering.py's pixel-level ink/line-spacing metrics, which measure the actual
rendered result rather than relying on exact box-edge precision.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from shapely.geometry import box as shapely_box
from shapely.ops import unary_union
from sklearn.cluster import DBSCAN

from .parse import Box


def clipping_violations(boxes: list[Box]) -> list[dict]:
    """Check against the normalized 0-1000 scale directly (no px conversion needed)."""
    violations = []
    for idx, b in enumerate(boxes):
        y1, x1, y2, x2 = b.box_2d
        if x1 < 0 or y1 < 0 or x2 > 1000 or y2 > 1000:
            violations.append({"index": idx, "box_2d": b.box_2d, "label": f"{b.elem_type}: {b.content}"})
    return violations


def whitespace_ratio(boxes: list[Box], width: int, height: int) -> float:
    polys = [shapely_box(*b.px) for b in boxes if b.px[2] > b.px[0] and b.px[3] > b.px[1]]
    if not polys:
        return 1.0
    covered = unary_union(polys).area
    canvas_area = width * height
    return 1 - covered / canvas_area


def grid_density_balance(boxes: list[Box], width: int, height: int, n: int = 4) -> dict:
    cell_w, cell_h = width / n, height / n
    grid = np.zeros((n, n))

    for b in boxes:
        x1, y1, x2, y2 = b.px
        box_poly = shapely_box(x1, y1, x2, y2)
        # only touch cells the box could plausibly intersect
        col_range = range(max(0, int(x1 // cell_w)), min(n, int(x2 // cell_w) + 1))
        row_range = range(max(0, int(y1 // cell_h)), min(n, int(y2 // cell_h) + 1))
        for row in row_range:
            for col in col_range:
                cell_poly = shapely_box(col * cell_w, row * cell_h, (col + 1) * cell_w, (row + 1) * cell_h)
                grid[row, col] += box_poly.intersection(cell_poly).area

    return {"grid": grid.tolist(), "variance": float(np.var(grid))}


def alignment_score(boxes: list[Box], eps_px: float = 8.0) -> dict:
    """Cluster shared edges (x1s, y1s) with DBSCAN; tight clusters => strong alignment."""

    def cluster_variance(values: list[float]) -> float:
        if len(values) < 2:
            return 0.0
        arr = np.array(values).reshape(-1, 1)
        labels = DBSCAN(eps=eps_px, min_samples=2).fit_predict(arr)
        clustered = arr[labels != -1]
        if len(clustered) == 0:
            return float(np.var(arr))
        variances = [np.var(arr[labels == lbl]) for lbl in set(labels) if lbl != -1]
        return float(np.mean(variances))

    x1s = [b.px[0] for b in boxes]
    y1s = [b.px[1] for b in boxes]
    return {
        "x1_cluster_variance": cluster_variance(x1s),
        "y1_cluster_variance": cluster_variance(y1s),
    }


def box_centroid(b: Box) -> tuple[float, float]:
    x1, y1, x2, y2 = b.px
    return ((x1 + x2) / 2, (y1 + y2) / 2)


def visual_balance(boxes: list[Box], width: int, height: int) -> dict:
    total_area = 0.0
    weighted_x, weighted_y = 0.0, 0.0
    for b in boxes:
        x1, y1, x2, y2 = b.px
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        total_area += area
        weighted_x += area * cx
        weighted_y += area * cy

    if total_area == 0:
        return {"centroid": (width / 2, height / 2), "offset_px": 0.0}

    centroid = (weighted_x / total_area, weighted_y / total_area)
    canvas_center = (width / 2, height / 2)
    offset = float(np.hypot(centroid[0] - canvas_center[0], centroid[1] - canvas_center[1]))
    return {"centroid": centroid, "offset_px": offset}


@dataclass
class GeometryReport:
    clipping_violations: list[dict]
    whitespace_ratio: float
    grid_density: dict
    alignment: dict
    balance: dict


def analyze_geometry(boxes: list[Box], width: int, height: int) -> GeometryReport:
    return GeometryReport(
        clipping_violations=clipping_violations(boxes),
        whitespace_ratio=whitespace_ratio(boxes, width, height),
        grid_density=grid_density_balance(boxes, width, height),
        alignment=alignment_score(boxes),
        balance=visual_balance(boxes, width, height),
    )
