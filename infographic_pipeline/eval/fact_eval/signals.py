"""Post-process a run: aggregate the fact-similarity signal over all facts and
compute an independent LexRank saliency over the same sentence corpus.

Two signals, both indexed by sentence position (document order):

  * fact coverage signal — for each sentence, sum its similarity across ALL
    facts (raw and sliding-window coverage variants), then min-max normalise.
    "How much of the extracted fact-mass does this sentence support?"

  * LexRank saliency — classic TF-IDF-cosine LexRank (graph centrality) over the
    whole corpus. An unsupervised, extraction-independent notion of which
    sentences are central to the document.

Plotting them together shows where the extracted facts concentrate vs. where a
generic extractive summariser would look. Operates on the run's saved
sim_matrix.npz — no re-embedding.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


# ── aggregation ───────────────────────────────────────────────────────────────

def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    if hi - lo < 1e-12:
        return np.zeros_like(x)
    return (x - lo) / (hi - lo)


def aggregate_fact_signal(raw: np.ndarray, coverage: np.ndarray) -> dict:
    """Sum each signal over facts (axis=1) → per-sentence, then normalise."""
    raw_sum = raw.sum(axis=1)
    cov_sum = coverage.sum(axis=1)
    return {
        "raw_sum": raw_sum,
        "cov_sum": cov_sum,
        "raw_sum_norm": _minmax(raw_sum),
        "cov_sum_norm": _minmax(cov_sum),
    }


# ── LexRank ───────────────────────────────────────────────────────────────────

def lexrank(
    embeddings: np.ndarray | None = None,
    texts: list[str] | None = None,
    threshold: float | None = None,
    damping: float = 0.85,
    max_iter: int = 200,
    tol: float = 1e-6,
) -> np.ndarray:
    """LexRank scores (sum to 1) over the units.

    Similarity graph is **embedding cosine** when `embeddings` is given (the
    default going forward); falls back to TF-IDF cosine on `texts` otherwise.
    Graph is thresholded, row-stochastic, power-iterated with PageRank damping.
    Embedding cosine has a high floor, so its default threshold (0.5) is higher
    than TF-IDF's (0.1) to keep the graph meaningfully sparse.
    """
    n = embeddings.shape[0] if embeddings is not None else len(texts)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)

    if embeddings is not None:
        E = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(E, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        E = E / norms
        sim = (E @ E.T).astype(np.float32)
        thr = 0.5 if threshold is None else threshold
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer
        tfidf = TfidfVectorizer(stop_words="english").fit_transform(texts)
        sim = (tfidf @ tfidf.T).toarray().astype(np.float32)
        thr = 0.1 if threshold is None else threshold

    np.fill_diagonal(sim, 0.0)
    if thr:
        sim[sim < thr] = 0.0

    deg = sim.sum(axis=1)
    deg[deg == 0] = 1.0
    M = sim / deg[:, None]                     # row-stochastic transition matrix

    p = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - damping) / n
    Mt = M.T.astype(np.float64)
    for _ in range(max_iter):
        pn = teleport + damping * (Mt @ p)
        if np.abs(pn - p).sum() < tol:
            p = pn
            break
        p = pn
    return (p / p.sum()).astype(np.float32)


# ── plotting ──────────────────────────────────────────────────────────────────

def plot_signals(sig: dict, lex_norm: np.ndarray, corr: dict, out_path: Path, title: str) -> None:
    """Three stacked panels (shared sentence-index x-axis), one signal each, so
    they can be read separately rather than overlaid."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False

    n = len(lex_norm)
    x = range(n)
    panels = [
        (sig["cov_sum_norm"], "#c33",
         "Fact COVERAGE signal — per sentence, Σ over all facts of the best "
         "sliding-window span similarity touching it (multi-sentence support), normalised"),
        (sig["raw_sum_norm"], "#d68",
         "Fact RAW signal — per sentence, Σ over all facts of the single-sentence "
         "cosine similarity (no windowing), normalised"),
        (lex_norm, "#37a",
         "LexRank SALIENCY — TF-IDF-cosine graph centrality over the whole corpus "
         "(extraction-independent importance), normalised"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.4), sharex=True)
    for ax, (y, color, subtitle) in zip(axes, panels):
        ax.plot(x, y, lw=0.9, color=color)
        ax.fill_between(x, y, color=color, alpha=0.15)
        ax.set_ylabel("norm [0,1]")
        ax.set_ylim(-0.02, 1.05)
        ax.grid(alpha=0.25)
        ax.set_title(subtitle, fontsize=8.5, loc="left")
    axes[-1].set_xlabel("sentence index (document order)")
    fig.suptitle(
        f"{title}   —   corr(fact-coverage vs LexRank): "
        f"pearson={corr['pearson']:.3f}, spearman={corr['spearman']:.3f}",
        fontsize=10, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(out_path, dpi=115)
    plt.close(fig)


def plot_smoothed_comparison(
    sig: dict, out_path: Path, title: str, sigma: float = 4.0
) -> None:
    """Overlay the per-sentence (raw) vs sliding-window (coverage) fact signals,
    Gaussian-smoothed, for a like-for-like comparison of the two aggregations.

    Each raw summed signal is Gaussian-smoothed (sigma in sentence units) then
    min-max normalised, so the two curves sit on the same [0,1] scale. Faint
    un-smoothed traces are drawn underneath for reference.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.ndimage import gaussian_filter1d
    plt.rcParams["text.parse_math"] = False

    raw_s = _minmax(gaussian_filter1d(sig["raw_sum"].astype(float), sigma))
    cov_s = _minmax(gaussian_filter1d(sig["cov_sum"].astype(float), sigma))
    n = len(raw_s)
    x = range(n)

    fig, ax = plt.subplots(figsize=(13, 4.6))
    # faint un-smoothed references
    ax.plot(x, sig["raw_sum_norm"], lw=0.4, color="#d68", alpha=0.25)
    ax.plot(x, sig["cov_sum_norm"], lw=0.4, color="#c33", alpha=0.25)
    # smoothed curves
    ax.plot(x, raw_s, lw=1.8, color="#d64", label=f"per-sentence RAW signal (Gauss σ={sigma:g})")
    ax.plot(x, cov_s, lw=1.8, color="#b22",
            label=f"sliding-window COVERAGE signal (Gauss σ={sigma:g})")
    ax.set_xlabel("sentence index (document order)")
    ax.set_ylabel("smoothed + normalised [0,1]")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(
        f"{title} — per-sentence vs sliding-window fact signal (Σ over all facts), "
        f"Gaussian-smoothed", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=115)
    plt.close(fig)


# ── driver ────────────────────────────────────────────────────────────────────

def process_run(run_dir: Path) -> None:
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    raw, coverage = npz["raw"], npz["coverage"]
    sentences = [str(s) for s in npz["sentences"]]

    sig = aggregate_fact_signal(raw, coverage)
    # LexRank on embedding cosine when unit embeddings are stored, else TF-IDF.
    emb = npz["unit_emb"] if "unit_emb" in npz.files else None
    lex = lexrank(embeddings=emb, texts=sentences)
    lex_norm = _minmax(lex)

    # correlation between the aggregated fact signal and LexRank saliency
    from scipy.stats import pearsonr, spearmanr
    corr = {
        "pearson": float(pearsonr(sig["cov_sum"], lex)[0]),
        "spearman": float(spearmanr(sig["cov_sum"], lex)[0]),
    }

    # save aggregate signal (arrays) + json
    np.savez_compressed(
        run_dir / "aggregate_signals.npz",
        raw_sum=sig["raw_sum"], cov_sum=sig["cov_sum"],
        raw_sum_norm=sig["raw_sum_norm"], cov_sum_norm=sig["cov_sum_norm"],
        lexrank=lex, lexrank_norm=lex_norm,
    )
    (run_dir / "aggregate_signals.json").write_text(json.dumps({
        "n_sentences": len(sentences),
        "n_facts": int(raw.shape[1]),
        "corr_factcov_vs_lexrank": corr,
        "per_sentence": [
            {"idx": i, "text": sentences[i],
             "fact_cov_norm": round(float(sig["cov_sum_norm"][i]), 4),
             "fact_raw_norm": round(float(sig["raw_sum_norm"][i]), 4),
             "lexrank": round(float(lex[i]), 6),
             "lexrank_norm": round(float(lex_norm[i]), 4)}
            for i in range(len(sentences))
        ],
    }, indent=2, ensure_ascii=False))

    # save LexRank json (ranked)
    order = np.argsort(-lex)
    (run_dir / "lexrank.json").write_text(json.dumps({
        "n_sentences": len(sentences),
        "params": {"algo": "lexrank", "tfidf": True, "threshold": 0.1, "damping": 0.85},
        "scores": [
            {"idx": int(i), "score": round(float(lex[i]), 6), "text": sentences[i]}
            for i in range(len(sentences))
        ],
        "top_20": [
            {"rank": r + 1, "idx": int(i), "score": round(float(lex[i]), 6), "text": sentences[i]}
            for r, i in enumerate(order[:20])
        ],
    }, indent=2, ensure_ascii=False))

    plot_signals(sig, lex_norm, corr, run_dir / "plots" / "_aggregate_signal.png",
                 title=run_dir.name)
    plot_smoothed_comparison(sig, run_dir / "plots" / "_signal_smoothed_compare.png",
                             title=run_dir.name)

    print(f"[{run_dir.name}] {len(sentences)} sents, {raw.shape[1]} facts | "
          f"corr(fact-cov,lexrank) pearson={corr['pearson']:.3f} spearman={corr['spearman']:.3f} "
          f"→ aggregate_signals.{{npz,json}}, lexrank.json, plots/_aggregate_signal.png")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="aggregate fact signal + LexRank over run folders")
    ap.add_argument("runs", nargs="*", help="run folder names (default: all under runs/)")
    ap.add_argument("--runs-root", default=str(Path(__file__).resolve().parent / "runs"))
    args = ap.parse_args()

    root = Path(args.runs_root)
    if args.runs:
        dirs = [root / r for r in args.runs]
    else:
        dirs = [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()]
    for d in dirs:
        process_run(d)


if __name__ == "__main__":
    main()
