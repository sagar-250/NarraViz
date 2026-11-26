"""Uniform result schema shared by all clustering algorithms."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ClusterResult:
    algorithm:   str
    params:      dict
    n_clusters:  int
    labels:      list[int]               # length N; -1 = noise (HDBSCAN only)
    communities: dict[str, list[int]]    # str(community_id) → [chunk node indices]
