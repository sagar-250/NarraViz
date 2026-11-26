"""Per-fact similarity plots.

For each fact we plot, over sentence index (x):
  * raw sentence cosine similarity (thin line)
  * multi-scale sliding-window coverage (thick line) — the strongest contiguous
    span touching each sentence
and mark the single best-supporting span. This shows *where* in the document a
fact is grounded and how strong that grounding is.
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Fact/sentence text contains literal "$" (dollar amounts) which matplotlib
# would otherwise interpret as LaTeX math-mode delimiters and fail to parse.
plt.rcParams["text.parse_math"] = False


def plot_fact(
    fact_idx: int,
    fact_text: str,
    raw_col,          # (n_sent,) raw sentence sims for this fact
    cov_col,          # (n_sent,) coverage sims for this fact
    best,             # dict from best_span_per_fact
    out_path: Path,
) -> None:
    n = len(raw_col)
    x = range(n)
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.plot(x, raw_col, lw=0.8, color="#9bb", label="raw sentence cos")
    ax.plot(x, cov_col, lw=1.8, color="#c33", label="sliding-window coverage")

    s, e = best["start"], best["end"]
    ax.axvspan(s - 0.5, e + 0.5, color="#f2c", alpha=0.18)
    ax.scatter([raw_col.argmax()], [raw_col.max()], color="#357", zorder=5, s=28,
               label=f"best sentence ({raw_col.max():.3f})")
    ax.annotate(
        f"best span w={best['window_size']} [{s}..{e}]  sim={best['best_sim']:.3f}",
        xy=((s + e) / 2, best["best_sim"]),
        xytext=(0, 8), textcoords="offset points",
        ha="center", fontsize=8, color="#a0a",
    )

    ax.set_xlabel("sentence index")
    ax.set_ylabel("cosine similarity")
    ax.set_ylim(min(0.0, float(raw_col.min())) - 0.02, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=7)
    title = textwrap.fill(f"fact {fact_idx}: {fact_text}", width=110)
    ax.set_title(title, fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


def plot_heatmap(sim: "object", out_path: Path) -> None:
    """Overview heatmap of the full sentence x fact matrix (facts on x)."""
    import numpy as np

    sim = np.asarray(sim)
    fig, ax = plt.subplots(figsize=(max(6, sim.shape[1] * 0.35), 8))
    im = ax.imshow(sim, aspect="auto", cmap="magma", vmin=0, vmax=1)
    ax.set_xlabel("fact index")
    ax.set_ylabel("sentence index")
    ax.set_title("sentence × fact cosine (raw)")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
