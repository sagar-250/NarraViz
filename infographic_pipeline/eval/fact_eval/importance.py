"""Importance metric + importance-aware coverage and diversity.

IMPORTANCE (metric #3): rank units by LexRank (rank 0 = most important), then
map rank -> score on a Gaussian decay:
    importance(r) = exp(-0.5 * (r / (sigma*n))**2)          sigma = fraction of n
Top-ranked units ~1, tapering as a Gaussian in rank. Uses rank order (LexRank
raw scores are spiky). LexRank read from the run's lexrank.json (else computed).

IMPORTANCE-AWARE COVERAGE: only under-represented (low-coverage) units are
adjusted; the change is gated by (1-c) so well-covered facts are untouched, and
its direction is set by importance vs a pivot I0:
    c' = clip( c + s*(1-c)*(I0 - I), 0, 1 )
  low coverage + low importance  -> raise (forgive an unimportant gap)
  low coverage + high importance -> lower further (emphasise an important gap)

IMPORTANCE-AWARE DIVERSITY: two-sided importance modulation around pivot I0
(mirror of the coverage adjustment), gated by (1-D):
    D' = clip( D + s*(1-D)*(I - I0), 0, 1 )
  low D + high I -> raised  (important-but-redundant rescued to a "not bad" score);
  low D + low  I -> lowered further (unimportant AND redundant is worse);
  high D         -> barely moves (gated by 1-D), as expected.

    python -m fact_eval.importance --runs-root fact_eval/llm/runs Cropa_both ...
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .underrep import coverage_signal

PKG_ROOT = Path(__file__).resolve().parent
EXP = 4
SIGMA_FRAC = 0.3      # Gaussian width as a fraction of n (importance)
PIVOT = 0.5           # importance pivot I0 (importance-aware coverage)
STRENGTH = 1.0        # s (importance-aware coverage)


def importance_from_lexrank(lex: np.ndarray, sigma_frac: float = SIGMA_FRAC) -> np.ndarray:
    """Gaussian-decay importance from LexRank scores. rank 0 = highest LexRank."""
    n = len(lex)
    order = np.argsort(-lex)              # indices sorted by importance desc
    rank = np.empty(n, dtype=np.float64)
    rank[order] = np.arange(n)            # rank[i] = position of unit i (0=top)
    sigma = max(sigma_frac * n, 1.0)
    return np.exp(-0.5 * (rank / sigma) ** 2)


def _load_lexrank(run_dir: Path, units: list[str], emb=None) -> np.ndarray:
    lp = run_dir / "lexrank.json"
    if lp.exists():
        data = json.loads(lp.read_text())
        arr = np.zeros(len(units), dtype=np.float64)
        for rec in data["scores"]:
            arr[int(rec["idx"])] = float(rec["score"])
        return arr
    from .signals import lexrank
    return lexrank(embeddings=emb, texts=units)


# ── importance-aware metrics ─────────────────────────────────────────────────

def importance_aware_coverage(c, I, pivot=PIVOT, s=STRENGTH):
    return np.clip(c + s * (1.0 - c) * (pivot - I), 0.0, 1.0)


def importance_aware_diversity(D, I, pivot=PIVOT, s=STRENGTH):
    return np.clip(D + s * (1.0 - D) * (I - pivot), 0.0, 1.0)


# ── plotting ──────────────────────────────────────────────────────────────────

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    return plt


def _plot_importance(run_dir, imp, lex):
    plt = _mpl()
    n = len(imp)
    order = np.argsort(-lex)
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(13, 6.4))
    a0.plot(range(n), imp[order], lw=1.4, color="#a15")
    a0.set_xlabel("LexRank rank (0 = most important)")
    a0.set_ylabel("importance")
    a0.set_title(f"{run_dir.name} — rank → score Gaussian curve (sigma={SIGMA_FRAC:g}·n)",
                 fontsize=9, loc="left")
    a0.grid(alpha=0.25)
    a1.plot(range(n), imp, lw=0.8, color="#a15")
    a1.fill_between(range(n), imp, color="#a15", alpha=0.15)
    a1.set_xlabel("unit index (document order)")
    a1.set_ylabel("importance")
    a1.set_title("importance per unit (document order)", fontsize=9, loc="left")
    a1.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "importance.png", dpi=115)
    plt.close(fig)


def _plot_pair(run_dir, base, adj, imp, fname, title, base_lbl, adj_lbl):
    plt = _mpl()
    n = len(base)
    x = range(n)
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.plot(x, imp, lw=0.6, color="#a15", alpha=0.35, label="importance")
    ax.plot(x, base, lw=0.8, color="#888", alpha=0.8, label=base_lbl)
    ax.plot(x, adj, lw=1.4, color="#158", label=adj_lbl)
    ax.set_xlabel("unit index (document order)")
    ax.set_ylabel("score [0,1]")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / fname, dpi=115)
    plt.close(fig)


def process_run(run_dir: Path, sigma_frac=SIGMA_FRAC, pivot=PIVOT, s=STRENGTH) -> dict:
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    C = npz["coverage"]
    units = [str(t) for t in npz["sentences"]]

    emb = npz["unit_emb"] if "unit_emb" in npz.files else None
    lex = _load_lexrank(run_dir, units, emb)
    imp = importance_from_lexrank(lex, sigma_frac)

    cov = coverage_signal(C, exp=EXP)
    div = np.load(run_dir / "diversity_signal.npz")["final"]

    cov_ia = importance_aware_coverage(cov, imp, pivot, s)
    div_ia = importance_aware_diversity(div, imp, pivot, s)

    (run_dir / "plots").mkdir(exist_ok=True)
    _plot_importance(run_dir, imp, lex)
    _plot_pair(run_dir, cov, cov_ia, imp, "importance_aware_coverage.png",
               f"{run_dir.name} — importance-aware coverage: c' = c + s(1-c)(I0-I) "
               f"(important gaps pushed down, unimportant gaps forgiven)",
               "coverage", "importance-aware coverage")
    _plot_pair(run_dir, div, div_ia, imp, "importance_aware_diversity.png",
               f"{run_dir.name} — importance-aware diversity: D' = clip(D + s(1-D)(I-I0)) "
               f"(high-I rescues low-D; low-I+low-D reduced further)",
               "diversity (final)", "importance-aware diversity")

    np.savez_compressed(run_dir / "importance.npz",
                        importance=imp, lexrank=lex,
                        cov=cov, cov_ia=cov_ia, div=div, div_ia=div_ia)
    (run_dir / "importance.json").write_text(json.dumps({
        "n_units": len(units),
        "importance": {"function": "exp(-0.5*(rank/(sigma*n))^2)", "sigma_frac": sigma_frac,
                       "mean": round(float(imp.mean()), 4)},
        "importance_aware_coverage": {"function": "clip(c + s*(1-c)*(I0-I))",
                                      "pivot_I0": pivot, "strength_s": s,
                                      "mean_delta": round(float((cov_ia - cov).mean()), 4)},
        "importance_aware_diversity": {"function": "clip(D + s*(1-D)*(I-I0))",
                                       "pivot_I0": pivot, "strength_s": s,
                                       "mean_delta": round(float((div_ia - div).mean()), 4)},
    }, indent=2))

    print(f"[{run_dir.name}] n={len(units)} | importance mean={imp.mean():.3f} "
          f"| cov Δ={((cov_ia-cov).mean()):+.3f} | div Δ={((div_ia-div).mean()):+.3f} "
          f"→ importance.{{npz,json}}, 3 plots")
    return {"case": run_dir.name}


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="importance + importance-aware coverage/diversity")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "llm" / "runs"))
    ap.add_argument("--sigma-frac", type=float, default=SIGMA_FRAC)
    ap.add_argument("--pivot", type=float, default=PIVOT)
    ap.add_argument("--strength", type=float, default=STRENGTH)
    args = ap.parse_args()
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        process_run(d, args.sigma_frac, args.pivot, args.strength)


if __name__ == "__main__":
    main()
