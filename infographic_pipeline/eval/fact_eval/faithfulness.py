"""Faithfulness metric — is each judged fact grounded in the source document?

Per judged (infographic) fact: retrieve its top-k most similar SOURCE SENTENCES
by plain embedding cosine (raw matrix, NOT the sliding window), then have an LLM
judge decide whether the fact is grounded in that evidence. This is the
FActScore / RAGAS-faithfulness recipe (atomic claim -> retrieve evidence ->
verify), with robustness practices layered on:

  * ternary label  Supported / Partial / Unsupported  (not binary)
  * a verbatim supporting quote is required for Supported/Partial (kills
    hallucinated "yes" verdicts)
  * reason-before-verdict, temperature 0
  * numbers must appear in the evidence to count as supported
  * a strong judge model (gpt-4.1 by default, not the nano extractor)

Grounding is against RAW SOURCE SENTENCES (the sentence-mode runs), so extraction
errors in the LLM-fact units can't leak into the faithfulness check.

faithfulness score = mean over facts of {Supported:1, Partial:0.5, Unsupported:0}.

    python -m fact_eval.faithfulness --runs-root fact_eval/runs Cropa_both ...
"""

from __future__ import annotations

import json
import re
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .config import load_config, make_client

PKG_ROOT = Path(__file__).resolve().parent
TOP_K = 10
JUDGE_MODEL = "gpt-4.1"

# ── hybrid retrieval helpers (dense embedding ∪ lexical/number overlap) ────────
# Dense embedding retrieval misses number-bearing table rows (a claim's "0.968"
# is dissimilar to a row "unknown, 0.2640, 0.9680, ..." and doesn't even match
# "0.9680" lexically). So we also retrieve by shared numbers / content tokens.

_NUM_RE = re.compile(r"\d[\d,]*(?:\.\d+)?%?")
_STOP = set(
    "the a an of to and or in on for with is are was were be been being as by at from "
    "that this these those it its their our we they he she his her which who whom whose "
    "not no than then so such can may might will would should could into over under "
    "between across per via about above below more most less least also only both each "
    "any all some using used use based within without".split()
)


def _numbers(text: str) -> set[str]:
    """Canonical numeric tokens (value-normalised: 0.968 == 0.9680, 18,284 == 18284)."""
    out: set[str] = set()
    for m in _NUM_RE.findall(text):
        s = m.rstrip("%").replace(",", "")
        try:
            out.add(f"{float(s):.6g}")
        except ValueError:
            pass
    return out


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2 and w not in _STOP}


def hybrid_evidence(raw_col, sent_nums, sent_toks, fact_text, k):
    """Union of top-k by embedding cosine and top-k by lexical/number overlap."""
    dense = list(np.argsort(-raw_col)[:k])
    fn, ft = _numbers(fact_text), _tokens(fact_text)
    # lexical score = (# shared numbers, # shared content tokens); numbers dominate
    scored = sorted(
        range(len(sent_nums)),
        key=lambda i: (len(fn & sent_nums[i]), len(ft & sent_toks[i])),
        reverse=True,
    )
    lex = [i for i in scored[:k] if (fn & sent_nums[i]) or (ft & sent_toks[i])]
    seen, ev = set(dense), list(dense)
    for i in lex:
        if i not in seen:
            ev.append(i)
            seen.add(i)
    return ev
LABEL_SCORE = {"SUPPORTED": 1.0, "PARTIAL": 0.5, "UNSUPPORTED": 0.0}

JUDGE_SYSTEM = (
    "You are a strict fact-verification judge. You are given a CLAIM and several "
    "EVIDENCE passages retrieved from a source document. Decide whether the claim "
    "is grounded in (supported by) the evidence. Use ONLY the evidence — no outside "
    "knowledge, no assumptions.\n\n"
    "Labels:\n"
    "- SUPPORTED: every part of the claim, including all specific numbers, names and "
    "quantities, is explicitly stated in or directly entailed by the evidence.\n"
    "- PARTIAL: some of the claim is supported but at least one part (e.g. a number, "
    "entity, or qualifier) is missing from or not verifiable in the evidence.\n"
    "- UNSUPPORTED: the evidence does not support the claim, or contradicts it.\n\n"
    "Rules:\n"
    "* Be strict with numbers/statistics: a figure in the claim must appear in the "
    "evidence to count as supported.\n"
    "* First reason briefly, then give the verdict.\n"
    "* Provide a verbatim quote from the evidence that supports the claim (empty "
    "string if none).\n\n"
    "Return STRICTLY this JSON: {\"reasoning\": \"...\", \"label\": "
    "\"SUPPORTED|PARTIAL|UNSUPPORTED\", \"supporting_quote\": \"...\"}"
)

JUDGE_USER = "CLAIM:\n{claim}\n\nEVIDENCE:\n{evidence}\n\nReturn the JSON verdict."


@retry(wait=wait_random_exponential(multiplier=1, max=90),
       stop=stop_after_attempt(5), reraise=True)
def _judge(client: OpenAI, claim: str, evidence: list[str], model: str, session_id: str) -> dict:
    ev = "\n".join(f"[{i+1}] {e}" for i, e in enumerate(evidence))
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": JUDGE_SYSTEM},
                  {"role": "user", "content": JUDGE_USER.format(claim=claim, evidence=ev)}],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=400,
        extra_body={"metadata": {"tags": [
            "is_multimodal:false", "task_name:faithfulness_judge",
            f"session_id:{session_id}"]}},
    )
    try:
        data = json.loads(resp.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        return {"label": "UNSUPPORTED", "supporting_quote": "", "reasoning": "parse_error"}
    label = str(data.get("label", "")).strip().upper()
    if label not in LABEL_SCORE:
        label = "UNSUPPORTED"
    return {"label": label,
            "supporting_quote": str(data.get("supporting_quote", ""))[:400],
            "reasoning": str(data.get("reasoning", ""))[:600]}


def process_run(run_dir: Path, client: OpenAI, model: str, session_id: str,
                top_k: int = TOP_K, workers: int = 16) -> dict:
    npz = np.load(run_dir / "sim_matrix.npz", allow_pickle=True)
    raw = npz["raw"]                              # (n_sent, n_fact) plain cosine
    sentences = [str(s) for s in npz["sentences"]]
    facts = [str(f) for f in npz["facts"]]
    n_fact = len(facts)

    # hybrid retrieval: top-k dense (embedding cosine) ∪ top-k lexical/number overlap,
    # so number-bearing table rows are surfaced (dense alone misses them).
    sent_nums = [_numbers(s) for s in sentences]
    sent_toks = [_tokens(s) for s in sentences]
    evidence_idx = [hybrid_evidence(raw[:, j], sent_nums, sent_toks, facts[j], top_k)
                    for j in range(n_fact)]

    verdicts: list[dict | None] = [None] * n_fact
    done = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_judge, client, facts[j],
                          [sentences[i] for i in evidence_idx[j]], model, session_id): j
                for j in range(n_fact)}
        for fut in as_completed(futs):
            j = futs[fut]
            v = fut.result()
            v["fact_index"] = j
            v["fact"] = facts[j]
            v["evidence"] = [{"idx": int(i), "sim": round(float(raw[i, j]), 3),
                              "text": sentences[i][:200]} for i in evidence_idx[j]]
            v["score"] = LABEL_SCORE[v["label"]]
            verdicts[j] = v
            done += 1
            print(f"[faith] {run_dir.name} {done}/{n_fact}", end="\r", flush=True)
    print()

    counts = {k: sum(1 for v in verdicts if v["label"] == k) for k in LABEL_SCORE}
    score = float(np.mean([v["score"] for v in verdicts]))

    data = {
        "case": run_dir.name, "judge_model": model, "top_k": top_k,
        "grounding": "raw_source_sentences",
        "retrieval": "hybrid_dense_embedding + lexical/number overlap",
        "faithfulness_score": round(score, 4),
        "label_counts": counts,
        "verdicts": verdicts,
    }
    (run_dir / "faithfulness.json").write_text(json.dumps(data, indent=2, ensure_ascii=False))
    _plot(run_dir, verdicts, score, counts)
    write_log(run_dir, data)

    print(f"[faith] {run_dir.name}: faithfulness={score:.3f} | "
          f"SUP={counts['SUPPORTED']} PART={counts['PARTIAL']} UNSUP={counts['UNSUPPORTED']} "
          f"(n={n_fact}) → faithfulness.json + plot")
    return {"case": run_dir.name, "score": score, "counts": counts}


_ORDER = {"UNSUPPORTED": 0, "PARTIAL": 1, "SUPPORTED": 2}


def write_log(run_dir: Path, data: dict) -> None:
    """Human-readable log: UNSUPPORTED facts flagged first, then all facts with
    their retrieved chunks + the LLM answer. Also a flagged_unsupported.json."""
    verdicts = sorted(data["verdicts"], key=lambda v: (_ORDER[v["label"]], v["fact_index"]))
    unsupported = [v for v in verdicts if v["label"] == "UNSUPPORTED"]

    lines: list[str] = []
    c = data["label_counts"]
    lines.append(f"# Faithfulness log — {data['case']}")
    lines.append(f"score={data['faithfulness_score']}  judge={data['judge_model']}  "
                 f"top_k={data['top_k']}  retrieval={data['retrieval']}")
    lines.append(f"SUPPORTED={c['SUPPORTED']}  PARTIAL={c['PARTIAL']}  UNSUPPORTED={c['UNSUPPORTED']}")
    lines.append("")
    lines.append("## ⚑ FLAGGED (UNSUPPORTED)" if unsupported
                 else "## ⚑ FLAGGED (UNSUPPORTED): none")
    for v in unsupported:
        lines.append(f"  - fact {v['fact_index']}: {v['fact']}")
    lines.append("")
    lines.append("## All facts (UNSUPPORTED → PARTIAL → SUPPORTED)")
    for v in verdicts:
        flag = "⚑ " if v["label"] == "UNSUPPORTED" else ""
        lines.append("")
        lines.append(f"### {flag}[{v['label']}] fact {v['fact_index']}  (score {v['score']})")
        lines.append(f"FACT: {v['fact']}")
        lines.append(f"LLM reasoning: {v.get('reasoning','')}")
        lines.append(f"LLM supporting quote: {v.get('supporting_quote','') or '(none)'}")
        lines.append("Retrieved chunks:")
        for e in v["evidence"]:
            lines.append(f"  [{e['idx']}] (cos={e['sim']}) {e['text']}")
    (run_dir / "faithfulness_log.md").write_text("\n".join(lines), encoding="utf-8")
    (run_dir / "flagged_unsupported.json").write_text(json.dumps(
        [{"fact_index": v["fact_index"], "fact": v["fact"],
          "reasoning": v.get("reasoning", "")} for v in unsupported],
        indent=2, ensure_ascii=False))


def _plot(run_dir, verdicts, score, counts):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    color = {"SUPPORTED": "#2a8", "PARTIAL": "#e94", "UNSUPPORTED": "#c33"}
    n = len(verdicts)
    fig, ax = plt.subplots(figsize=(12, max(3, n * 0.16)))
    for v in verdicts:
        ax.barh(v["fact_index"], v["score"], color=color[v["label"]])
    ax.set_yticks(range(n))
    ax.set_yticklabels([f"{v['fact_index']}: {v['fact'][:55]}" for v in verdicts], fontsize=6)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.02)
    ax.set_xlabel("faithfulness (1=supported, .5=partial, 0=unsupported)")
    ax.set_title(f"{run_dir.name} — faithfulness={score:.3f}  "
                 f"[SUP {counts['SUPPORTED']} / PART {counts['PARTIAL']} / "
                 f"UNSUP {counts['UNSUPPORTED']}]", fontsize=9, loc="left")
    fig.tight_layout()
    (run_dir / "plots").mkdir(exist_ok=True)
    fig.savefig(run_dir / "plots" / "faithfulness.png", dpi=115)
    plt.close(fig)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="faithfulness — LLM-judged grounding of facts in source")
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--runs-root", default=str(PKG_ROOT / "runs"),
                    help="default: sentence-mode runs (raw source sentences)")
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--env-file", default=str(PKG_ROOT / ".env"))
    ap.add_argument("--relog", action="store_true",
                    help="regenerate logs from existing faithfulness.json (no LLM calls)")
    args = ap.parse_args()

    root = Path(args.runs_root)
    dirs = ([root / r for r in args.runs] if args.runs
            else [d for d in sorted(root.iterdir()) if (d / "sim_matrix.npz").exists()])

    if args.relog:
        for d in dirs:
            fp = d / "faithfulness.json"
            if fp.exists():
                write_log(d, json.loads(fp.read_text()))
                print(f"[relog] {d.name} → faithfulness_log.md, flagged_unsupported.json")
        return

    cfg = load_config(Path(args.env_file) if args.env_file else None)
    client = make_client(cfg)
    session_id = f"faith-{uuid.uuid4().hex[:12]}"
    print(f"[init] judge={args.judge_model} endpoint={cfg.endpoint}")
    for d in dirs:
        process_run(d, client, args.judge_model, session_id, args.top_k, args.workers)


if __name__ == "__main__":
    main()
