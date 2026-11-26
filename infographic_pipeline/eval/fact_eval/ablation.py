"""Metric-reliability check via topic ablation.

Question: is the aggregated fact signal a *reliable* metric — i.e. does removing
all facts of one topic drop the signal specifically where that topic was
grounded, leaving the rest intact? If a topic's contribution is spatially
localized, the aggregation faithfully reflects *what* was extracted and *where*
it lives in the document; if contributions are smeared everywhere, it doesn't.

topic = infographic theme (each fact carries an `infographic_index`).

Because the aggregation is a plain sum over facts, ablating a topic subtracts
exactly that topic's columns from the saved similarity matrix — no re-embedding.
For each (case, topic, signal ∈ {coverage, raw}, smoothing ∈ {smoothed, raw}) we
emit a baseline-vs-ablated comparison, plus a per-case overview overlaying every
topic's contribution and a JSON of localization/separation stats.

    python -m fact_eval.ablation Cropa_both Set23_Hilton_none Set28_ADBE_none
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent
SIGMA = 4.0


def _smooth(x: np.ndarray, sigma: float | None) -> np.ndarray:
    if not sigma:
        return x
    from scipy.ndimage import gaussian_filter1d
    return gaussian_filter1d(x.astype(float), sigma)


def _load(run_dir: Path):
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    facts = json.loads((run_dir / "facts.json").read_text())
    summ = json.loads((run_dir / "fact_grounding_summary.json").read_text())
    src = json.loads(Path(summ["facts_json"]).read_text())
    themes = {i["index"]: i["theme"] for i in src.get("infographics", [])}

    topics: dict = {}
    for f in facts:
        k = f.get("infographic_index")
        topics.setdefault(k, {"label": themes.get(k, f"topic {k}"), "cols": []})
        topics[k]["cols"].append(f["fact_index"])
    return {
        "raw": npz["raw"], "coverage": npz["coverage"],
        "sentences": [str(s) for s in npz["sentences"]],
        "topics": dict(sorted(topics.items())),
    }


# ── plotting ──────────────────────────────────────────────────────────────────

def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    return plt


def _plot_baseline_vs_ablated(base, ablated, contrib, out_path, title, ylabel):
    plt = _mpl()
    denom = float(base.max()) or 1.0
    b, a, c = base / denom, ablated / denom, contrib / denom
    x = range(len(base))
    fig, ax = plt.subplots(figsize=(13, 4.4))
    ax.plot(x, b, lw=1.2, color="#333", label="baseline (all facts)")
    ax.plot(x, a, lw=1.2, color="#2a7", label="ablated (topic removed)")
    ax.fill_between(x, a, b, color="#c33", alpha=0.30, label="removed topic contribution")
    ax.set_xlabel("sentence index (document order)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title(title, fontsize=8.5, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=115)
    plt.close(fig)


def _plot_overview(contribs: dict, base, out_path, title, ylabel):
    plt = _mpl()
    denom = float(base.max()) or 1.0
    x = range(len(base))
    fig, ax = plt.subplots(figsize=(13, 4.6))
    colors = plt.get_cmap("tab10")
    for i, (k, info) in enumerate(contribs.items()):
        ax.plot(x, info["contrib"] / denom, lw=1.1, color=colors(i % 10),
                label=f"T{k}: {info['label'][:42]}")
    ax.set_xlabel("sentence index (document order)")
    ax.set_ylabel(ylabel)
    ax.set_ylim(-0.02, 1.05)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7)
    ax.set_title(title, fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=115)
    plt.close(fig)


# ── stats ─────────────────────────────────────────────────────────────────────

def _concentration(contrib: np.ndarray, top_frac: float = 0.10) -> float:
    """Fraction of a topic's contribution mass held by its top `top_frac` of
    sentences. ~top_frac ⇒ uniform (smeared); →1 ⇒ localized."""
    total = contrib.sum()
    if total <= 0:
        return 0.0
    k = max(1, int(len(contrib) * top_frac))
    return float(np.sort(contrib)[::-1][:k].sum() / total)


def _separation(vectors: list[np.ndarray]) -> float:
    """Mean pairwise cosine between topic contribution profiles; low ⇒ topics
    occupy distinct document regions (well-separated ⇒ reliable localisation)."""
    if len(vectors) < 2:
        return 0.0
    V = np.array([v / (np.linalg.norm(v) or 1.0) for v in vectors])
    S = V @ V.T
    iu = np.triu_indices(len(V), k=1)
    return float(S[iu].mean())


# ── driver ────────────────────────────────────────────────────────────────────

def process_run(run_dir: Path, out_root: Path) -> dict:
    data = _load(run_dir)
    sents = data["sentences"]
    topics = data["topics"]
    n_fact = data["raw"].shape[1]
    case_out = out_root / run_dir.name
    case_out.mkdir(parents=True, exist_ok=True)

    stats: dict = {"case": run_dir.name, "n_sentences": len(sents),
                   "n_facts": n_fact, "n_topics": len(topics), "signals": {}}

    for sig_name, mat in (("coverage", data["coverage"]), ("raw", data["raw"])):
        base_full = mat.sum(axis=1)
        # per-topic contribution (columns of this topic) and ablated (the rest)
        topic_contrib = {k: mat[:, info["cols"]].sum(axis=1) for k, info in topics.items()}

        for smoothing, sig_tag in ((None, "unsmoothed"), (SIGMA, "smoothed")):
            base = _smooth(base_full, smoothing)
            contribs_plot = {}
            for k, info in topics.items():
                ablated_cols = [c for c in range(n_fact) if c not in set(info["cols"])]
                ablated = _smooth(mat[:, ablated_cols].sum(axis=1), smoothing)
                contrib = _smooth(topic_contrib[k], smoothing)
                contribs_plot[k] = {"contrib": contrib, "label": info["label"]}

                tdir = case_out / f"topic{k}"
                tdir.mkdir(exist_ok=True)
                mass = float(topic_contrib[k].sum() / base_full.sum())
                _plot_baseline_vs_ablated(
                    base, ablated, contrib,
                    tdir / f"baseline_vs_ablated__{sig_name}__{sig_tag}.png",
                    title=(f"{run_dir.name} — remove T{k} ({info['label'][:48]}) | "
                           f"{sig_name} {sig_tag} | topic mass={mass:.1%} of total signal"),
                    ylabel=f"{sig_name} (scaled to baseline peak)")

            _plot_overview(
                contribs_plot, base,
                case_out / f"overview_contributions__{sig_name}__{sig_tag}.png",
                title=(f"{run_dir.name} — per-topic contribution to {sig_name} signal "
                       f"({sig_tag}); localized bumps ⇒ reliable topical metric"),
                ylabel=f"{sig_name} contribution (scaled to baseline peak)")

        # stats computed on the un-smoothed contributions
        per_topic = []
        for k, info in topics.items():
            c = topic_contrib[k]
            peak = int(c.argmax())
            per_topic.append({
                "topic": k, "label": info["label"], "n_facts": len(info["cols"]),
                "mass_frac": round(float(c.sum() / base_full.sum()), 4),
                "concentration_top10pct": round(_concentration(c), 4),
                "peak_sentence_idx": peak,
                "peak_sentence": sents[peak][:160],
            })
        sep = _separation([topic_contrib[k] for k in topics])
        stats["signals"][sig_name] = {
            "mean_pairwise_topic_overlap": round(sep, 4),
            "per_topic": per_topic,
        }

    (case_out / "ablation_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    cov = stats["signals"]["coverage"]
    print(f"[{run_dir.name}] {len(topics)} topics | coverage: "
          f"mean topic overlap={cov['mean_pairwise_topic_overlap']:.3f}, "
          f"concentration(top10%)="
          f"{np.mean([t['concentration_top10pct'] for t in cov['per_topic']]):.3f} "
          f"→ {case_out}")
    return stats


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="topic-ablation reliability check")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "runs"))
    ap.add_argument("--out-root", default=str(PKG_ROOT / "ablation_compare"))
    args = ap.parse_args()
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        process_run(d, Path(args.out_root))


if __name__ == "__main__":
    main()
