"""Coverage metric (draft 2) — per corpus-unit representation by the fact sheet.

For each corpus unit i (LLM-extracted fact, in document order) we already have,
for every reference infographic-fact j, a sliding-window similarity
coverage[i, j]. Coverage asks: is unit i's information represented by the fact
sheet? We turn the (unit × fact) matrix into a per-unit signal with two knobs:

  * contrast exponent p:  x -> x**p  (p=4 suppresses weak/ambient matches and
    promotes strong ones; p=1 is the linear baseline);
  * fact aggregation:     max over facts (a unit is covered if ANY fact covers
    it — also avoids the floor-summation problem of `sum`) vs sum.

The per-unit signal is min-max normalised. High ⇒ well represented; low ⇒
under-represented (a coverage gap). This module plots x vs x**4 and sum vs max
for comparison so the exponent can be chosen from the graphs.

    python -m fact_eval.coverage --runs-root fact_eval/llm/runs \
        Cropa_both Set23_Hilton_none Set28_ADBE_none
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent
EXP = 4


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def per_unit_coverage(M: np.ndarray, exp: int, how: str) -> np.ndarray:
    """(n_units,) coverage signal. M is (n_units, n_facts) similarity."""
    Me = np.clip(M, 0.0, None) ** exp
    s = Me.max(axis=1) if how == "max" else Me.sum(axis=1)
    return s


# ── plotting ──────────────────────────────────────────────────────────────────

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    return plt


def _plot_pair(x, curves, out_path, title, ylabel):
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(13, 4.4))
    for (label, y, color, lw) in curves:
        ax.plot(x, y, lw=lw, color=color, label=label, alpha=0.9)
    ax.set_xlabel("unit index (document order)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=115)
    plt.close(fig)


def process_run(run_dir: Path) -> dict:
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    C = npz["coverage"]          # sliding-window base (n_units, n_facts)
    n = C.shape[0]
    x = range(n)
    pdir = run_dir / "plots"; pdir.mkdir(exist_ok=True)

    sig = {
        "max_x1": per_unit_coverage(C, 1, "max"),
        "max_x4": per_unit_coverage(C, EXP, "max"),
        "sum_x1": per_unit_coverage(C, 1, "sum"),
        "sum_x4": per_unit_coverage(C, EXP, "sum"),
    }
    norm = {k: _minmax(v) for k, v in sig.items()}

    # 1) exponent comparison (max aggregation): x vs x^4
    _plot_pair(
        x,
        [("max, x  (linear)", norm["max_x1"], "#8ac", 1.0),
         (f"max, x^{EXP}  (contrast)", norm["max_x4"], "#b22", 1.4)],
        pdir / "coverage__exponent_compare.png",
        f"{run_dir.name} — coverage per unit, MAX over facts: x vs x^{EXP} (min-max normalised)",
        "normalised coverage [0,1]")

    # 2) aggregation comparison (x^4): sum vs max
    _plot_pair(
        x,
        [("sum over facts", norm["sum_x4"], "#e88", 1.0),
         ("max over facts", norm["max_x4"], "#b22", 1.4)],
        pdir / "coverage__aggregation_compare.png",
        f"{run_dir.name} — coverage per unit, x^{EXP}: sum vs max over facts (min-max normalised)",
        "normalised coverage [0,1]")

    np.savez_compressed(
        run_dir / "coverage_signal.npz",
        **{f"{k}": sig[k] for k in sig},
        **{f"{k}_norm": norm[k] for k in norm},
    )
    (run_dir / "coverage_signal.json").write_text(json.dumps({
        "n_units": n, "n_facts": int(C.shape[1]), "base": "sliding_window_coverage",
        "exponent": EXP, "note": "min-max normalised per-unit coverage signals",
    }, indent=2))

    # quick descriptive stats: how peaky is the chosen (max, x^4) signal?
    m = norm["max_x4"]
    stats = {
        "case": run_dir.name, "n_units": n,
        "max_x4_frac_below_0.2": round(float((m < 0.2).mean()), 3),
        "max_x4_frac_above_0.6": round(float((m > 0.6).mean()), 3),
        "max_x4_mean": round(float(m.mean()), 3),
    }
    print(f"[{run_dir.name}] n={n} | (max,x^{EXP}) mean={stats['max_x4_mean']} "
          f"under-rep(<0.2)={stats['max_x4_frac_below_0.2']:.0%} "
          f"well-rep(>0.6)={stats['max_x4_frac_above_0.6']:.0%} "
          f"→ coverage_signal.{{npz,json}}, 2 compare plots")
    return stats


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="coverage metric (x vs x^4, sum vs max)")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "llm" / "runs"))
    args = ap.parse_args()
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        process_run(d)


if __name__ == "__main__":
    main()
