"""Diversity metric — does each source unit map to FEW judged facts?

Per corpus unit i (an LLM ground-truth fact, in document order) the inputs are
its similarities x_ij to the N judged facts (the infographic fact sheet). We want
a per-unit score in [0,1] that is:
  * high  iff the unit matches EXACTLY ONE judged fact strongly (clean, diverse,
            non-redundant coverage), proportional to that match's strength;
  * low   if the unit matches NONE (uncovered) or MANY judged facts (redundant —
            several judged facts cover the same source information).

Function — peak gated by a redundancy penalty over COMPETITORS only:

    diversity(x) = max_j(x_j) · Π_{k: x_k >= rho*max, k!=argmax} (1 - x_k)

The leading max gates on "is there a strong match at all" (no strong match → low
score, proportional to the peak). The product discounts the score for every OTHER
match that is genuinely competitive — within a relative fraction `rho` of the
peak — so a unit covered by several comparably-strong judged facts (redundant)
scores low. Restricting to competitors (option b) stops the ambient similarity
floor from attenuating clean single-match units, which the full-product form did
(it compressed every score toward 0). Bounded [0,1].

(Rejected: P(exactly one) = Σ_j x_j Π_{k≠j}(1-x_k). It fails here — a unit with
many *uniform weak* similarities, e.g. a citation ~equally close to every fact,
gets a HIGH score because ~one of many small "probabilities" fires. Empirically
it gave near-identical scores for 0 vs 1 strong match, i.e. no separation. The
max-gated form fixes this because a weak peak forces a low score.)

As with coverage we compare x vs x**4: with linear x the ~0.2 similarity floor
over N≈60 facts drives Π(1-x_k)→0 and kills the score; x**4 suppresses the floor
so only genuine matches penalise. Base matrix = the sliding-window coverage
matrix (same x as the coverage metric).

    python -m fact_eval.diversity --runs-root fact_eval/llm/runs Cropa_both ...
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .underrep import coverage_signal   # normalised Σ_j coverage^4 (the coverage metric)

PKG_ROOT = Path(__file__).resolve().parent
EXP = 4


def diversity_score(X: np.ndarray, rho: float = 0.5) -> np.ndarray:
    """(n_units,) max_j(x_j) * Π_{competitors}(1 - x_k), competitor = x_k>=rho*max
    (excluding the peak itself). X is (n_units, N) in [0,1]."""
    # C is float32, where 1.0 - 1e-9 rounds back to 1.0 (→ log1p(-1) = -inf); use
    # a float32-safe epsilon and accumulate in float64.
    eps = 1e-6
    Xc = np.clip(X.astype(np.float64), 0.0, 1.0 - eps)
    n = Xc.shape[0]
    rows = np.arange(n)
    amax = Xc.argmax(axis=1)
    mx = Xc[rows, amax]
    compet = Xc >= (rho * mx)[:, None]      # genuinely-competitive other facts
    compet[rows, amax] = False              # exclude the peak itself
    log1m = np.log1p(-Xc)                   # log(1 - x), stable
    prod = np.exp((log1m * compet).sum(axis=1))   # Π over competitors of (1-x_k)
    return np.clip(mx * prod, 0.0, 1.0)


# ── plotting ──────────────────────────────────────────────────────────────────

def _plot(run_dir, div_x1, div_x4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    n = len(div_x1)
    x = range(n)
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.plot(x, div_x1, lw=0.8, color="#8ac", alpha=0.85, label="diversity, x  (linear)")
    ax.plot(x, div_x4, lw=1.3, color="#7a2", label=f"diversity, x^{EXP}  (contrast)")
    ax.set_xlabel("unit index (document order)")
    ax.set_ylabel("intermediate diversity [0,1]  (max · Π(1-others))")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{run_dir.name} — INTERMEDIATE diversity per unit: x vs x^{EXP} "
                 f"(native [0,1], not renormalised)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "diversity__exponent_compare.png", dpi=115)
    plt.close(fig)


def _plot_final(run_dir, final, inter, cov):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    x = range(len(final))
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.plot(x, inter, lw=0.7, color="#7a2", alpha=0.5, label="intermediate diversity (x^4)")
    ax.plot(x, cov, lw=0.6, color="#39c", alpha=0.35, label="coverage")
    ax.plot(x, final, lw=1.4, color="#528", label="FINAL = 1 − (1−intermediate)·coverage")
    ax.set_xlabel("unit index (document order)")
    ax.set_ylabel("final diversity [0,1]")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{run_dir.name} — FINAL diversity: lifts only coverage-caused lows "
                 f"(redundant stays low, high-diversity barely moves)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "diversity__final.png", dpi=115)
    plt.close(fig)


def process_run(run_dir: Path, rho: float = 0.5) -> dict:
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    C = npz["coverage"]
    n, N = C.shape

    div_x1 = diversity_score(np.clip(C, 0.0, None), rho=rho)
    div_x4 = diversity_score(np.clip(C, 0.0, None) ** EXP, rho=rho)

    # FINAL diversity: lift the intermediate only where LOW coverage caused the low
    # diversity (uncovered units), while keeping the diversity essence elsewhere.
    #   final = 1 - (1 - d) * c
    # The change from d is (1-d)(1-c): largest for low-diversity + low-coverage
    # (uncovered → lifted), ~0 for high-diversity units (they barely move), and
    # small for low-diversity + high-coverage (redundant → stays low). Unlike
    # max(d, 1-c) this does not let 1-coverage overshadow the diversity signal.
    cov = coverage_signal(C, exp=EXP)                 # normalised max coverage^4
    div_x4 = np.asarray(div_x4, dtype=np.float64)
    final = 1.0 - (1.0 - div_x4) * cov

    (run_dir / "plots").mkdir(exist_ok=True)
    _plot(run_dir, div_x1, div_x4)
    _plot_final(run_dir, final, div_x4, cov)
    np.savez_compressed(run_dir / "diversity_signal.npz",
                        x1=div_x1, x4=div_x4, final=final, coverage=cov)
    (run_dir / "diversity_signal.json").write_text(json.dumps({
        "n_units": n, "n_facts": N, "base": "sliding_window_coverage",
        "intermediate_function": "max_j(x_j) * prod_{k: x_k>=rho*max, k!=argmax}(1-x_k)",
        "final_function": "1 - (1 - intermediate_x4) * coverage_norm",
        "exponent": EXP, "rho": rho,
        "intermediate_x4": {"mean": round(float(div_x4.mean()), 4), "max": round(float(div_x4.max()), 4)},
        "final": {"mean": round(float(final.mean()), 4), "min": round(float(final.min()), 4),
                  "frac_below_0.3": round(float((final < 0.3).mean()), 4)},
    }, indent=2))

    print(f"[{run_dir.name}] n={n} N={N} | intermediate x^{EXP} mean={div_x4.mean():.3f} "
          f"| FINAL mean={final.mean():.3f} redundant(final<0.3)={(final<0.3).mean():.0%} "
          f"→ diversity_signal.{{npz,json}}, 2 plots")
    return {"case": run_dir.name, "x4": div_x4, "final": final}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="diversity metric (P exactly-one-match, x vs x^4)")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "llm" / "runs"))
    ap.add_argument("--rho", type=float, default=0.5, help="competitor threshold (fraction of peak)")
    args = ap.parse_args()
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        process_run(d, rho=args.rho)


if __name__ == "__main__":
    main()
