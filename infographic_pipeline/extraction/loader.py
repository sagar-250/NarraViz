"""GT-free document loader: build the retrieval `Doc` directly from the clustering
stage's output (chunks.json + embeddings.npz + a chosen clustering run), with NO
dependence on any jury ground truth. This is what lets extraction run on brand-new
documents that have no GT.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NOISE_ID = "-1"
DEFAULT_RUN_REL = "clustering/hdbscan/mcs5_ms3.json"   # matches hyperparams default


@dataclass
class Doc:
    name: str
    E: np.ndarray                       # (N, d) chunk embeddings, row order = ids
    ids: list                           # chunk ids, row order
    id2row: dict
    clusters: dict                      # cluster_id -> [chunk_id, ...]  (noise dropped)
    cluster_order: list                 # deterministic order (largest first)
    intra: dict = field(default_factory=dict)   # GT-free: empty (planner falls back to clusters)

    def rows(self, chunk_ids: list) -> np.ndarray:
        return np.array([self.id2row[c] for c in chunk_ids], dtype=int)

    def E_of(self, chunk_ids: list) -> np.ndarray:
        return self.E[self.rows(chunk_ids)]


def load_chunk_texts(out_dir: Path) -> dict:
    """{id: {"text","heading","doc_name"}} from the clustering output chunks.json."""
    chunks = json.loads((Path(out_dir) / "chunks.json").read_text(encoding="utf-8"))
    return {c["id"]: {"text": c.get("text", ""), "heading": c.get("heading", ""),
                      "doc_name": c.get("doc_name", "")} for c in chunks}


def _community_ids(members) -> list:
    """Communities may be lists of chunk dicts (with 'id') or bare ids."""
    return [m["id"] if isinstance(m, dict) else m for m in members]


def load_doc(out_dir: Path, run_rel: str = DEFAULT_RUN_REL,
             view: str = "body", name: str | None = None) -> Doc:
    """Load a Doc from a clustering output directory.

    out_dir/
      chunks.json                      (ids, text, heading, doc_name)
      embeddings.npz                   (body/neighborhood/heading views)
      <run_rel>                        (a clustering variant with `communities`)
    """
    out_dir = Path(out_dir)
    chunks = json.loads((out_dir / "chunks.json").read_text(encoding="utf-8"))
    ids = [c["id"] for c in chunks]

    npz = np.load(out_dir / "embeddings.npz")
    E = npz[view].astype(np.float64)
    if ids != list(range(len(ids))):                 # robust: reorder rows by id
        order = np.argsort(ids)
        E = E[order]
        ids = [ids[i] for i in order]
    id2row = {cid: i for i, cid in enumerate(ids)}

    run = json.loads((out_dir / run_rel).read_text(encoding="utf-8"))
    clusters = {str(cid): _community_ids(members)
                for cid, members in run["communities"].items() if str(cid) != NOISE_ID}
    cluster_order = sorted(clusters, key=lambda c: (-len(clusters[c]), str(c)))
    return Doc(name=name or out_dir.name, E=E, ids=ids, id2row=id2row,
               clusters=clusters, cluster_order=cluster_order)
