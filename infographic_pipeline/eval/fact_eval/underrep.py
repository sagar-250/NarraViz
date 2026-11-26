"""Coverage metric + dynamic under-representation detection.

Coverage signal (draft 2, chosen variant): per corpus unit i, in document order,
    cov[i] = min-max_normalise( max_j clip(coverage[i,j], 0)**4 )
where coverage[i,j] is the sliding-window similarity of unit i to reference
infographic-fact j. The x**4 contrast suppresses ambient/weak similarity so the
signal actually separates covered vs uncovered units.

Under-represented regions are flagged with a *dynamic* (document-adaptive)
threshold — no hard constant:
  (2/3) GLOBAL cutoff: a 2-component Gaussian mixture splits the coverage
        histogram into "covered" vs "under-covered"; tau_global = the crossover.
        Otsu's threshold is also computed for reference.
  (4)   LOCAL adaptive dip: flag units well below their local rolling baseline,
        cov[i] < median_local[i] - k * MAD_local[i], catching relative gaps
        inside otherwise well-covered stretches.
  flag = (cov < tau_global) OR local_dip
  (6)   RUN-LENGTH: keep only contiguous runs of >= min_len flagged units, merge
        runs separated by < merge_gap, and report them as regions.

(7) saliency-weighting is intentionally left out for now.

    python -m fact_eval.underrep --runs-root fact_eval/llm/runs Cropa_both ...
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


def coverage_signal(C: np.ndarray, exp: int = EXP) -> np.ndarray:
    """MAX over facts of clip(sim,0)**exp, min-max normalised → (n_units,).
    max (not sum): a unit is covered if ANY fact covers it. With the x**exp
    contrast the top term dominates, so max ≈ sum but is the cleaner semantics."""
    return _minmax((np.clip(C, 0.0, None) ** exp).max(axis=1))


# ── global thresholds ─────────────────────────────────────────────────────────

def gmm_threshold(sig: np.ndarray) -> tuple[float, dict]:
    """2-component GMM crossover between the low (under-covered) and high modes."""
    from sklearn.mixture import GaussianMixture
    x = sig.reshape(-1, 1)
    g = GaussianMixture(n_components=2, covariance_type="full", random_state=0,
                        n_init=3).fit(x)
    means = g.means_.ravel()
    lo = int(np.argmin(means))
    grid = np.linspace(float(sig.min()), float(sig.max()), 1000)
    p_lo = g.predict_proba(grid.reshape(-1, 1))[:, lo]
    below = np.where(p_lo < 0.5)[0]
    tau = float(grid[below[0]]) if len(below) else float(np.median(sig))
    info = {"means": [round(float(m), 4) for m in means],
            "weights": [round(float(w), 4) for w in g.weights_]}
    return tau, info


def otsu_threshold(sig: np.ndarray, bins: int = 256) -> float:
    hist, edges = np.histogram(sig, bins=bins, range=(0.0, 1.0))
    hist = hist.astype(float)
    total = hist.sum()
    if total == 0:
        return 0.5
    w = np.cumsum(hist)
    centers = (edges[:-1] + edges[1:]) / 2
    csum = np.cumsum(hist * centers)
    mu_t = csum[-1]
    best_t, best_var = 0.5, -1.0
    for i in range(1, bins):
        wb = w[i]
        wf = total - wb
        if wb == 0 or wf == 0:
            continue
        mb = csum[i] / wb
        mf = (mu_t - csum[i]) / wf
        var = wb * wf * (mb - mf) ** 2
        if var > best_var:
            best_var, best_t = var, float(centers[i])
    return best_t


# ── local dip ─────────────────────────────────────────────────────────────────

def local_dip(sig: np.ndarray, window: int, k: float) -> np.ndarray:
    """Flag cov[i] < median_local - k * MAD_local (robust rolling baseline)."""
    from scipy.ndimage import median_filter
    if window % 2 == 0:
        window += 1
    med = median_filter(sig, size=window, mode="reflect")
    mad = median_filter(np.abs(sig - med), size=window, mode="reflect")
    return sig < (med - k * mad), med, mad


# ── run-length regions ──────────────────────────────────────────────────────

def flag_to_regions(flag: np.ndarray, min_len: int, merge_gap: int) -> list[tuple[int, int]]:
    idx = np.where(flag)[0]
    if len(idx) == 0:
        return []
    runs = []
    s = p = idx[0]
    for i in idx[1:]:
        if i - p <= merge_gap:
            p = i
        else:
            runs.append((s, p)); s = p = i
    runs.append((s, p))
    return [(a, b) for a, b in runs if (b - a + 1) >= min_len]


# ── driver ────────────────────────────────────────────────────────────────────

def process_run(run_dir: Path, k: float = 1.5, min_len: int = 3,
                merge_gap: int = 2) -> dict:
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    C = npz["coverage"]
    units = [str(s) for s in npz["sentences"]]
    n = len(units)

    cov = coverage_signal(C)
    tau_gmm, gmm_info = gmm_threshold(cov)
    tau_otsu = otsu_threshold(cov)

    window = max(11, (n // 50) | 1)
    dip, med, mad = local_dip(cov, window, k)

    flag = (cov < tau_gmm) | dip
    regions = flag_to_regions(flag, min_len, merge_gap)

    # ── plot ──
    _plot(run_dir, cov, tau_gmm, tau_otsu, med, regions)

    # ── regions json (with sample unit texts) ──
    region_recs = []
    for a, b in regions:
        seg = cov[a:b + 1]
        # the least-covered units in the region are the most representative gaps
        order = np.argsort(seg)[:3] + a
        region_recs.append({
            "start": int(a), "end": int(b), "n_units": int(b - a + 1),
            "mean_cov": round(float(seg.mean()), 4), "min_cov": round(float(seg.min()), 4),
            "example_units": [units[int(i)][:160] for i in order],
        })
    (run_dir / "underrep_regions.json").write_text(json.dumps({
        "case": run_dir.name, "n_units": n,
        "coverage_variant": f"max_x{EXP}_normalised",
        "tau_gmm": round(tau_gmm, 4), "tau_otsu": round(tau_otsu, 4),
        "gmm": gmm_info,
        "local_dip": {"window": window, "k": k},
        "runlength": {"min_len": min_len, "merge_gap": merge_gap},
        "n_flagged_units": int(flag.sum()),
        "n_regions": len(regions),
        "flagged_frac": round(float(flag.mean()), 4),
        "regions": region_recs,
    }, indent=2, ensure_ascii=False))
    np.savez_compressed(run_dir / "underrep.npz", coverage=cov, flag=flag,
                        local_median=med)

    print(f"[{run_dir.name}] n={n} | tau_gmm={tau_gmm:.3f} tau_otsu={tau_otsu:.3f} | "
          f"flagged {flag.sum()} units ({flag.mean():.0%}) → {len(regions)} regions")
    return {"case": run_dir.name, "cov": cov, "flag": flag, "regions": regions,
            "tau_gmm": tau_gmm, "npz": npz, "units": units}


def _plot(run_dir, cov, tau_gmm, tau_otsu, med, regions):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    x = range(len(cov))
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.plot(x, cov, lw=0.8, color="#b22", label="coverage (sum x^4, norm)")
    ax.plot(x, med, lw=1.0, color="#888", alpha=0.7, label="local median baseline")
    ax.axhline(tau_gmm, color="#27a", lw=1.0, ls="--", label=f"tau_gmm={tau_gmm:.2f}")
    ax.axhline(tau_otsu, color="#2a2", lw=1.0, ls=":", label=f"tau_otsu={tau_otsu:.2f}")
    for a, b in regions:
        ax.axvspan(a - 0.5, b + 0.5, color="#f80", alpha=0.20)
    ax.set_xlabel("unit index (document order)")
    ax.set_ylabel("normalised coverage [0,1]")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(f"{run_dir.name} — coverage + under-represented regions "
                 f"({len(regions)} regions shaded)", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(run_dir / "plots" / "coverage__underrep.png", dpi=115)
    plt.close(fig)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="dynamic under-representation detection")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "llm" / "runs"))
    ap.add_argument("--k", type=float, default=1.5)
    ap.add_argument("--min-len", type=int, default=3)
    ap.add_argument("--merge-gap", type=int, default=2)
    args = ap.parse_args()
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        process_run(d, k=args.k, min_len=args.min_len, merge_gap=args.merge_gap)


if __name__ == "__main__":
    main()
