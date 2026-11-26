"""No-GT clustering evaluation: aggregate the internal quality metrics the
clustering stage already computes (silhouette / Davies-Bouldin / Calinski-Harabasz
/ intra-inter ratio) across every algorithm+variant. No ground truth required.
"""

from __future__ import annotations

import json
from pathlib import Path


def evaluate(cluster_dir: Path) -> dict:
    """Scan <cluster_dir>/clustering/<algo>/<variant>_metrics.json files."""
    cdir = Path(cluster_dir) / "clustering"
    rows = []
    for mfile in sorted(cdir.rglob("*_metrics.json")):
        algo = mfile.parent.name
        variant = mfile.name.replace("_metrics.json", "")
        try:
            m = json.loads(mfile.read_text())
        except Exception:
            continue
        rows.append({
            "algo": algo, "variant": variant,
            "n_clusters": m.get("n_clusters"),
            "silhouette": (m.get("silhouette") or {}).get("score"),
            "davies_bouldin": (m.get("davies_bouldin") or {}).get("score"),
            "calinski_harabasz": (m.get("calinski_harabasz") or {}).get("score"),
            "intra_inter_ratio": m.get("intra_inter_ratio"),
        })
    return {"n_variants": len(rows), "variants": rows}


def to_lines(res: dict) -> list[str]:
    out = [f"CLUSTERING (internal metrics, no GT) — {res['n_variants']} variants",
           f"{'algo/variant':<32}{'nCl':>5}{'sil':>7}{'DB':>7}{'CH':>8}{'intra/inter':>12}"]
    for r in res["variants"]:
        def f(x, w, p=3):
            return (f"{x:>{w}.{p}f}" if isinstance(x, (int, float)) else f"{'-':>{w}}")
        out.append(f"{(r['algo']+'/'+r['variant'])[:31]:<32}"
                   f"{(r['n_clusters'] if r['n_clusters'] is not None else '-'):>5}"
                   f"{f(r['silhouette'],7)}{f(r['davies_bouldin'],7)}"
                   f"{f(r['calinski_harabasz'],8,1)}{f(r['intra_inter_ratio'],12)}")
    return out
