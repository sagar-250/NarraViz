"""Serialise clustering and extraction results to JSON files.

Output layout:
    output-dir/
    ├── clustering/{algo}/{variant}.json
    └── extraction/{algo}/{variant}.json
    └── all_clusters.json

Communities in all output files contain FULL chunk dicts (text + metadata),
not bare node IDs.
"""

from __future__ import annotations

import json
from pathlib import Path

from .chunker import Chunk
from .cluster.base import ClusterResult


# ── chunk serialisation ────────────────────────────────────────────────────────

def _chunk_dict(c: Chunk) -> dict:
    """Full chunk metadata + text. neighborhood_text is excluded (derivable)."""
    return {
        "id":                       c.id,
        "text":                     c.text,
        "heading":                  c.heading,
        "section_idx":              c.section_idx,
        "subsection_idx":           c.subsection_idx,
        "chunk_idx_within_section": c.chunk_idx_within_section,
        "position":                 c.position,
        "token_count":              c.token_count,
        "doc_id":                   c.doc_id,
        "doc_name":                 c.doc_name,
    }


def _communities_with_text(
    communities: dict[str, list[int]],
    chunks: list[Chunk],
) -> dict[str, list[dict]]:
    return {
        cid: [_chunk_dict(chunks[i]) for i in nodes]
        for cid, nodes in communities.items()
    }


# ── variant filename ───────────────────────────────────────────────────────────

def variant_filename(result: ClusterResult) -> str:
    """Deterministic, human-readable filename for a single algorithm variant."""
    p = result.params
    if result.algorithm == "kmeans":
        return f"k{p['k']}.json"
    if result.algorithm == "gmm":
        return f"nc{p['n_components']}_{p['covariance_type']}.json"
    if result.algorithm == "hdbscan":
        return f"mcs{p['min_cluster_size']}_ms{p['min_samples']}.json"
    if result.algorithm == "leiden":
        return f"res{p['resolution']:.2f}.json"
    if result.algorithm == "spectral":
        return f"k{p['k']}.json"
    if result.algorithm == "agglomerative":
        return f"k{p['k']}_{p['linkage']}.json"
    return "result.json"


# ── per-variant clustering file ────────────────────────────────────────────────

def save_clustering_variant(
    result: ClusterResult,
    chunks: list[Chunk],
    out_dir: Path,
) -> Path:
    """Write clustering/{algo}/{variant}.json with full chunk texts."""
    obj = {
        "algorithm":   result.algorithm,
        "params":      result.params,
        "n_clusters":  result.n_clusters,
        "labels":      result.labels,
        "communities": _communities_with_text(result.communities, chunks),
    }
    path = out_dir / variant_filename(result)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ── per-variant extraction file ────────────────────────────────────────────────

def save_extraction_variant(
    result: ClusterResult,
    extraction_data: dict[str, dict],
    out_dir: Path,
) -> Path:
    """Write extraction/{algo}/{variant}.json.

    extraction_data maps community_id (str) → dict returned by
    extractor.extract_community().
    """
    obj = {
        "algorithm":   result.algorithm,
        "params":      result.params,
        "communities": extraction_data,
    }
    path = out_dir / variant_filename(result)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


# ── master unified file ────────────────────────────────────────────────────────

def save_all_clusters(
    all_results: dict[str, list[ClusterResult]],
    chunks: list[Chunk],
    distance_stats: dict,
    out_path: Path,
) -> Path:
    """Write all_clusters.json — chunks + distance stats + every clustering result."""
    # Filter out internal keys that aren't algorithm results
    algo_results = {k: v for k, v in all_results.items() if not k.startswith("_")}

    clusterings: dict[str, list[dict]] = {}
    for algo, results in algo_results.items():
        clusterings[algo] = [
            {
                "params":      r.params,
                "n_clusters":  r.n_clusters,
                "labels":      r.labels,
                "communities": _communities_with_text(r.communities, chunks),
            }
            for r in results
        ]

    obj = {
        "chunks":         [_chunk_dict(c) for c in chunks],
        "distance_stats": distance_stats,
        "clusterings":    clusterings,
    }
    out_path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")
    return out_path
