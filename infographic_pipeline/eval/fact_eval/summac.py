"""SummaC-ZS (Laban et al., 2022) — cheap NLI-based faithfulness cross-check.

Original SummaC-ZS form:
  * premises  = document sentences (raw source sentences)
  * hypotheses = summary sentences (here: each judged infographic fact)
  * NLI entailment matrix E[i, j] = P(premise_i entails hypothesis_j)
  * per-hypothesis score  s_j = max_i E[i, j]   (zero-shot max-pooling)
  * document score        = mean_j s_j
No training (that's SummaC-Conv); ZS is the cheap variant. NLI model:
microsoft/deberta-base-mnli, run on MPS if available.

We then cross-check agreement with the LLM judge (faithfulness.json): correlation
of s_j with the judge score, and label agreement (s_j >= tau vs judge label).

    python -m fact_eval.summac --runs-root fact_eval/runs Cropa_both ...
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PKG_ROOT = Path(__file__).resolve().parent
NLI_MODEL = "microsoft/deberta-base-mnli"
TAU = 0.5            # entailment threshold for the binary agreement check
_MODEL = None
_TOK = None
_ENT_IDX = None
_DEVICE = None


def _load_model():
    global _MODEL, _TOK, _ENT_IDX, _DEVICE
    if _MODEL is not None:
        return
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    _DEVICE = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    _TOK = AutoTokenizer.from_pretrained(NLI_MODEL)
    _MODEL = AutoModelForSequenceClassification.from_pretrained(NLI_MODEL).to(_DEVICE).eval()
    # find the entailment class index from the model's own label map
    id2label = _MODEL.config.id2label
    _ENT_IDX = next(i for i, lab in id2label.items() if "entail" in lab.lower())
    print(f"[summac] {NLI_MODEL} on {_DEVICE} | entailment idx={_ENT_IDX} ({id2label})")


def summac_zs(premises: list[str], hypotheses: list[str],
              batch: int = 64, max_len: int = 256) -> np.ndarray:
    """Per-hypothesis SummaC-ZS score = max_i P(premise_i entails hypothesis_j)."""
    import torch
    _load_model()
    scores = np.zeros(len(hypotheses), dtype=np.float64)
    for j, hyp in enumerate(hypotheses):
        best = 0.0
        for s in range(0, len(premises), batch):
            prem = premises[s:s + batch]
            enc = _TOK(prem, [hyp] * len(prem), padding=True, truncation=True,
                       max_length=max_len, return_tensors="pt").to(_DEVICE)
            with torch.no_grad():
                logits = _MODEL(**enc).logits
            ent = torch.softmax(logits, dim=-1)[:, _ENT_IDX]
            best = max(best, float(ent.max()))
        scores[j] = best
        print(f"[summac]   hyp {j+1}/{len(hypotheses)}", end="\r", flush=True)
    print()
    return scores


def process_run(run_dir: Path, tau: float = TAU) -> dict:
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    premises = [str(s) for s in npz["sentences"]]
    facts = [str(f) for f in npz["facts"]]

    s = summac_zs(premises, facts)
    doc_score = float(s.mean())

    out = {"case": run_dir.name, "model": NLI_MODEL, "variant": "SummaC-ZS",
           "summac_zs_score": round(doc_score, 4),
           "per_fact": [{"fact_index": j, "summac": round(float(s[j]), 4), "fact": facts[j]}
                        for j in range(len(facts))]}

    # agreement with the LLM judge, if faithfulness.json exists
    fj = run_dir / "faithfulness.json"
    agree = None
    if fj.exists():
        data = json.loads(fj.read_text())
        llm = {v["fact_index"]: v for v in data["verdicts"]}
        llm_score = np.array([llm[j]["score"] for j in range(len(facts))])
        llm_supported = np.array([llm[j]["label"] == "SUPPORTED" for j in range(len(facts))])
        from scipy.stats import pearsonr, spearmanr
        summ_sup = s >= tau
        agree = {
            "tau": tau,
            "pearson_summac_vs_llmscore": round(float(pearsonr(s, llm_score)[0]), 4),
            "spearman_summac_vs_llmscore": round(float(spearmanr(s, llm_score)[0]), 4),
            "binary_agreement_supported": round(float((summ_sup == llm_supported).mean()), 4),
            "summac_supported_frac": round(float(summ_sup.mean()), 4),
            "llm_supported_frac": round(float(llm_supported.mean()), 4),
        }
        out["agreement_with_llm_judge"] = agree
        # disagreements worth eyeballing
        out["disagreements"] = [
            {"fact_index": j, "summac": round(float(s[j]), 3),
             "llm_label": llm[j]["label"], "fact": facts[j][:120]}
            for j in range(len(facts)) if summ_sup[j] != llm_supported[j]
        ]

    (run_dir / "summac.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    _plot(run_dir, s, llm if fj.exists() else None, doc_score)

    msg = f"[summac] {run_dir.name}: SummaC-ZS={doc_score:.3f}"
    if agree:
        msg += (f" | agree w/ judge: pearson={agree['pearson_summac_vs_llmscore']}, "
                f"binary={agree['binary_agreement_supported']}")
    print(msg + " → summac.json + plot")
    return out


def _plot(run_dir, s, llm, doc_score):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    n = len(s)
    color = {"SUPPORTED": "#2a8", "PARTIAL": "#e94", "UNSUPPORTED": "#c33"}
    cols = [color[llm[j]["label"]] for j in range(n)] if llm else "#48a"
    fig, ax = plt.subplots(figsize=(12, max(3, n * 0.16)))
    ax.barh(range(n), s, color=cols)
    ax.axvline(TAU, color="#555", ls="--", lw=0.8, label=f"tau={TAU}")
    ax.set_yticks(range(n))
    ax.set_yticklabels([str(j) for j in range(n)], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("SummaC-ZS max entailment")
    lbl = " (bar colour = LLM-judge label)" if llm else ""
    ax.set_title(f"{run_dir.name} — SummaC-ZS per fact (doc={doc_score:.3f}){lbl}",
                 fontsize=9, loc="left")
    ax.legend(fontsize=8)
    fig.tight_layout()
    (run_dir / "plots").mkdir(exist_ok=True)
    fig.savefig(run_dir / "plots" / "summac.png", dpi=115)
    plt.close(fig)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="SummaC-ZS NLI faithfulness cross-check")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "runs"))
    ap.add_argument("--tau", type=float, default=TAU)
    args = ap.parse_args()
    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])
    for d in dirs:
        process_run(d, args.tau)


if __name__ == "__main__":
    main()
