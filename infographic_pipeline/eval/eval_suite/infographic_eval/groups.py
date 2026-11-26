"""Spatial-cohesion scoring for order-agnostic topic sets.

Complementary to flow.py: some facts are clearly about the same specific
entity/topic but have no intended reading order between them (e.g. an icon
depicting X, a stat about X, and a caption naming X -- none of these
logically precedes another). For these, order doesn't matter; what matters
is proximity. This module scores that: given a set of box indices the LLM
(in flow.py) has already judged belong together with no order, flag any
member that sits spatially far from the rest of its own group.

Pure geometry, no LLM call here -- flow.py owns the single LLM call that
decides cluster membership AND whether a cluster is order-sensitive
("sequence", scored by flow.py's own path-coherence logic) or order-free
("set", scored here).
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass

from .geometry import box_centroid
from .parse import Box

_ISOLATION_ABS_FRAC = 0.3  # a group member whose nearest groupmate is this far away (as a
# fraction of the canvas diagonal) is spatially isolated regardless of how tight the rest of
# the group is -- mirrors flow.py's _JUMP_ABS_FRAC, which exists for the same reason: small
# groups (2-3 members) don't have enough samples for a relative/local baseline to mean anything.
_ISOLATION_RATIO = 2.5  # a member whose nearest-groupmate distance is this many times the
# median nearest-groupmate distance of the REST of the group is isolated relative to how
# tightly-clustered its groupmates are, even if that distance isn't large in absolute terms --
# mirrors flow.py's _JUMP_RATIO.


def _nearest_groupmate_distances(centroids: list[tuple[float, float]]) -> list[tuple[float, int]]:
    """For each member, (distance to nearest OTHER member, that member's position in the list)."""
    results = []
    for i, (xi, yi) in enumerate(centroids):
        best_dist, best_j = None, None
        for j, (xj, yj) in enumerate(centroids):
            if i == j:
                continue
            d = math.hypot(xi - xj, yi - yj)
            if best_dist is None or d < best_dist:
                best_dist, best_j = d, j
        results.append((best_dist, best_j))
    return results


def score_group(indices: list[int], boxes: list[Box], width: int, height: int) -> dict:
    centroids = [box_centroid(boxes[i]) for i in indices]
    canvas_diag = math.hypot(width, height)
    n = len(indices)

    nearest = _nearest_groupmate_distances(centroids)
    all_d = [d for d, _ in nearest]

    member_details = []
    isolated_indices = []
    for k, (d, nearest_pos) in enumerate(nearest):
        abs_flag = d > _ISOLATION_ABS_FRAC * canvas_diag

        rel_flag = False
        if n >= 3:
            others = [all_d[m] for m in range(n) if m != k]
            median_other = statistics.median(others)
            rel_flag = median_other > 0 and d > _ISOLATION_RATIO * median_other

        isolated = abs_flag or rel_flag
        if isolated:
            isolated_indices.append(indices[k])

        member_details.append(
            {
                "index": indices[k],
                "nearest_groupmate_index": indices[nearest_pos],
                "nearest_groupmate_distance_px": round(d, 2),
                "isolated": isolated,
            }
        )

    cohesion_score = 1 - len(isolated_indices) / n if n else 1.0

    return {
        "cohesion_score": round(cohesion_score, 4),
        "member_details": member_details,
        "isolated_indices": isolated_indices,
    }


@dataclass
class GroupReport:
    num_groups: int
    groups: list[dict]
    standalone_indices: list[int]
    card_group_score: float | None
    applicable: bool
    error: str | None = None
