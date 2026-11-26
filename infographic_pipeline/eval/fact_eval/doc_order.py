"""F-prerequisite: infer the order of the appended source docs, then a basic
card-order vs source-order correlation. Isolated (writes to coherence/doc_order/).

The multi-doc corpus is a *set* of md files appended with no explicit order. To
attempt narrative-flow test F (does the card order follow the source's own
progression?) we must first order the docs. Signals used:
  1. DATE extraction — regex for explicit dates / fiscal quarters in each doc.
  2. LLM ordering — give the model each doc's filename + opening text and ask for
     the natural chronological / narrative order (primary; robust to messy dates).
We report both and their agreement.

Then F: embed each card and each doc, assign each card to its most-similar doc,
and Spearman-correlate card index with the assigned doc's rank in the inferred
order. High positive ⇒ the deck follows the source's progression.

    python -m fact_eval.doc_order --corpus "<vlm folder>" \
        --cards "<infographic json>" --name Set28_ADBE_none
"""

from __future__ import annotations

import json
import re
import uuid
from pathlib import Path

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

import random

from . import embed
from .coherence import load_cards, card_text, _chat, _map
from .config import load_config, make_client

PKG_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PKG_ROOT / "coherence" / "doc_order"
ORDER_MODEL = "gpt-4.1"
EMBED_MODEL = "text-embedding-3-small"

_MONTHS = ("january february march april may june july august september october "
           "november december").split()
_MONTH_RE = re.compile(r"\b(" + "|".join(_MONTHS) + r")\s+(\d{1,2}),?\s+(\d{4})\b", re.I)
_ISO_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")
_FISCAL_RE = re.compile(r"\bQ([1-4])\s*(?:FY)?\s*'?(\d{2,4})\b", re.I)
_FY_RE = re.compile(r"\b(?:FY|fiscal(?:\s+year)?\s*)'?(\d{2,4})\b", re.I)


def _norm_year(y: str) -> int:
    y = int(y)
    return 2000 + y if y < 100 else y


def extract_dates(text: str) -> list[tuple[int, int, int]]:
    """Return sortable (y, m, d) tuples found in text (explicit + fiscal)."""
    out: list[tuple[int, int, int]] = []
    for mo, d, y in _MONTH_RE.findall(text):
        out.append((int(y), _MONTHS.index(mo.lower()) + 1, int(d)))
    for y, m, d in _ISO_RE.findall(text):
        out.append((int(y), int(m), int(d)))
    for q, y in _FISCAL_RE.findall(text):
        out.append((_norm_year(y), (int(q) - 1) * 3 + 1, 1))       # quarter → month
    for y in _FY_RE.findall(text):
        out.append((_norm_year(y), 12, 31))                        # fiscal year → year end
    return out


def doc_date_signal(text: str, head_chars: int = 4000):
    """A representative (y,m,d) for a doc: the most frequent date in its head, else min."""
    dates = extract_dates(text[:head_chars]) or extract_dates(text)
    if not dates:
        return None
    from collections import Counter
    c = Counter(dates)
    # most common; tie-break earliest (publish/period dates dominate the head)
    best = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    return best


@retry(wait=wait_random_exponential(multiplier=1, max=60), stop=stop_after_attempt(5), reraise=True)
def llm_order(client: OpenAI, docs: list[tuple[str, str]], model: str, sid: str) -> list[str]:
    listing = "\n\n".join(f"FILE: {name}\nOPENING: {head[:600]}" for name, head in docs)
    user = ("Below are documents from one corpus, in arbitrary order. Put them in their natural "
            "chronological / narrative order (earliest or foundational first). Use filenames, "
            "dates, and content.\n\n" + listing +
            '\n\nReturn JSON {"order":[filenames in order],"reasoning":"..."}.')
    resp = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": user}],
        response_format={"type": "json_object"}, temperature=0, max_tokens=800,
        extra_body={"metadata": {"tags": ["is_multimodal:false", "task_name:doc_order",
                                          f"session_id:{sid}"]}})
    data = json.loads(resp.choices[0].message.content or "{}")
    return [str(x) for x in data.get("order", [])]


def _spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b)[0])


# ── F (LLM part): pairwise, source-aware, vs hard alternatives ───────────────
# Absolute LLM scoring of an ordering does NOT discriminate (it rationalises any
# order to ~1.0, verified on shuffles). Pairwise comparison against HARD
# alternatives (adjacent swaps + block moves) does. F = fraction the original
# ordering is preferred, with the source order given as context so purposeful
# departures (comparison across periods, thematic grouping) are credited.

PAIR_SYS = (
    "You compare two orderings of the same presentation cards and choose the one that forms a "
    "more coherent narrative. You are given the chronological/logical order of the underlying "
    "source documents and which source each card draws from. A good ordering either follows the "
    "source progression OR departs from it for a clear narrative purpose (comparison across "
    "periods/entities, thematic grouping, importance-first, problem→solution). Do not reward an "
    "ordering merely for matching the source; reward whichever reads as the more deliberate, "
    "coherent presentation."
)


def _render(card_txts, order):
    return "\n".join(f"  {p + 1}. {card_txts[o]}" for p, o in enumerate(order))


def _source_ctx(inferred, dates, assign, n):
    docs = "\n".join(f"  rank {r}: {nm} [{dates.get(nm) or 'no date'}]"
                     for r, nm in enumerate(inferred))
    mp = "\n".join(f"  Card {i} ← '{inferred[int(assign[i])]}' (source rank {int(assign[i])})"
                   for i in range(n))
    return f"SOURCE DOCUMENT ORDER (earliest/foundational first):\n{docs}\n\nCARD→SOURCE:\n{mp}"


def _alternatives(n, seed, n_moves=3):
    """Hard alternatives to the identity order: all adjacent swaps + a few block moves."""
    orig = list(range(n))
    alts = []
    for i in range(n - 1):
        sw = orig.copy(); sw[i], sw[i + 1] = sw[i + 1], sw[i]
        alts.append((f"swap{i}-{i+1}", sw))
    rng = random.Random(seed)
    tries = 0
    while sum(1 for a in alts if a[0].startswith("move")) < n_moves and tries < n_moves * 6:
        tries += 1
        i, j = rng.randrange(n), rng.randrange(n)
        mv = orig.copy(); c = mv.pop(i); mv.insert(j, c)
        if mv != orig and all(mv != a[1] for a in alts):
            alts.append((f"move{i}->{j}", mv))
    return alts


def pairwise_source_F(client, card_txts, inferred, dates, assign, model, sid,
                      base_order=None, seed=0) -> dict:
    """Fraction of hard-alternative comparisons the `base_order` wins (source-aware)."""
    n = len(card_txts)
    base = base_order if base_order is not None else list(range(n))
    ctx = _source_ctx(inferred, dates, assign, n)
    rng = random.Random(seed)
    # alternatives are perturbations OF the base order
    alts = [(lab, [base[k] for k in perm]) for lab, perm in _alternatives(n, seed)]

    def one(item):
        lab, alt = item
        flip = rng.random() < 0.5
        A, B = (base, alt) if not flip else (alt, base)
        user = (f"{ctx}\n\nOrdering A:\n{_render(card_txts, A)}\n\nOrdering B:\n{_render(card_txts, B)}\n\n"
                f"Which ordering is the more coherent presentation given the source above?\n"
                f'Return JSON {{"reasoning":"...","choice":"A" or "B"}}.')
        r = _chat(client, PAIR_SYS, user, model, sid)
        choice = str(r.get("choice", "")).strip().upper()
        base_label = "A" if not flip else "B"
        return {"alt": lab, "base_won": choice == base_label}

    res = _map(one, alts)
    wr = float(np.mean([r["base_won"] for r in res])) if res else float("nan")
    return {"n_comparisons": len(res), "win_rate": round(wr, 3),
            "lost_to": [r["alt"] for r in res if not r["base_won"]], "per": res}


def _shuffled_F(client, card_txts, inferred, date_str, assign, model, sid, k=3, seed=0):
    """Discrimination check: pairwise win-rate for k random shuffles used AS the base
    (each compared against its own hard perturbations). A bad base should win ~0.5;
    the real order should win notably higher."""
    n = len(card_txts)
    rng = random.Random(seed)
    seen, uniq = set(), []
    while len(uniq) < k and len(seen) < 200:
        p = tuple(rng.sample(range(n), n))
        if p != tuple(range(n)) and p not in seen:
            seen.add(p); uniq.append(list(p))
    out = []
    for perm in uniq:
        pw = pairwise_source_F(client, card_txts, inferred, date_str, assign, model, sid,
                               base_order=perm, seed=seed)
        out.append({"perm": perm, "win_rate": pw["win_rate"]})
    return out


def process(corpus: Path, cards_json: Path, name: str, client, model, sid, cache_dir,
            shuffle_k: int = 0) -> dict:
    files = sorted(corpus.rglob("*.md"))
    texts = {f.name: f.read_text(encoding="utf-8") for f in files}
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    # 1) date signal
    dates = {n: doc_date_signal(t) for n, t in texts.items()}
    dated = {n: d for n, d in dates.items() if d}
    date_order = [n for n, _ in sorted(dated.items(), key=lambda kv: kv[1])]

    # 2) llm order
    heads = [(n, t) for n, t in texts.items()]
    lo = llm_order(client, heads, model, sid)
    lo = [n for n in lo if n in texts] + [n for n in texts if n not in lo]   # keep valid, append missing

    inferred = lo                                  # LLM order is primary
    rank = {n: i for i, n in enumerate(inferred)}

    # agreement between date-order and llm-order (over docs that have dates)
    date_agree = None
    if len(date_order) >= 3:
        common = [n for n in date_order if n in rank]
        date_agree = round(_spearman([date_order.index(n) for n in common],
                                     [rank[n] for n in common]), 3)

    # F: assign each card to its most-similar doc, correlate card idx vs doc rank
    cards = load_cards(cards_json)
    card_txts = [card_text(c) for c in cards]
    doc_names = list(inferred)
    doc_reps = [f"{n}. {texts[n][:1500]}" for n in doc_names]
    C = embed.embed_cached(client, card_txts, EMBED_MODEL, sid, cache_dir, tag=f"{name}_card")
    D = embed.embed_cached(client, doc_reps, EMBED_MODEL, sid, cache_dir, tag=f"{name}_doc")
    Cn = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-9)
    Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-9)
    sim = Cn @ Dn.T                                # (n_cards, n_docs)
    assign = sim.argmax(axis=1)                    # doc index (in inferred order) per card
    card_doc_rank = [int(assign[i]) for i in range(len(cards))]
    F_corr = round(_spearman(list(range(len(cards))), card_doc_rank), 3) if len(cards) >= 3 else None

    date_str = {nm: (f"{d[0]:04d}-{d[1]:02d}-{d[2]:02d}" if d else None) for nm, d in dates.items()}
    # F LLM part = pairwise, source-aware, vs hard alternatives (win-rate of the real order).
    pw = pairwise_source_F(client, card_txts, inferred, date_str, assign, model, sid)

    result = {
        "case": name, "n_docs": len(files), "n_cards": len(cards),
        "inferred_order": inferred,
        "date_signal": date_str,
        "date_order": date_order,
        "date_vs_llm_spearman": date_agree,
        "F_card_to_doc": [{"card": i, "assigned_doc": doc_names[assign[i]],
                           "doc_rank": int(assign[i]), "sim": round(float(sim[i, assign[i]]), 3)}
                          for i in range(len(cards))],
        "F_source_correlation": F_corr,                 # objective base signal (kept)
        "F_pairwise_win_rate": pw["win_rate"],          # LLM judging (approach 1)
        "F_pairwise_detail": pw,
    }
    if shuffle_k:
        shuf = _shuffled_F(client, card_txts, inferred, date_str, assign, model, sid, k=shuffle_k)
        result["F_shuffle_validation"] = {
            "original_win_rate": pw["win_rate"],
            "shuffled_win_rates": [s["win_rate"] for s in shuf],
            "shuffled_mean": round(float(np.mean([s["win_rate"] for s in shuf])), 3),
            "detail": shuf,
        }
        print(f"[doc_order] {name}: F_pairwise(original)={pw['win_rate']} | "
              f"F_pairwise(shuffled)={[s['win_rate'] for s in shuf]} "
              f"mean={result['F_shuffle_validation']['shuffled_mean']}")

    (OUT_ROOT / f"{name}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"[doc_order] {name}: {len(files)} docs | date↔llm spearman={date_agree} | "
          f"F source-corr={F_corr} | F_pairwise_win_rate={pw['win_rate']}")
    print("  inferred order:")
    for i, n in enumerate(inferred):
        print(f"    {i}: {n}  [{result['date_signal'].get(n)}]")
    return result


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="infer source-doc order + F correlation")
    ap.add_argument("--corpus", required=True, help="folder of source md docs")
    ap.add_argument("--cards", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=ORDER_MODEL)
    ap.add_argument("--shuffle", type=int, default=0,
                    help="also adjudicate F on N random card-order shuffles (discrimination check)")
    ap.add_argument("--env-file", default=str(PKG_ROOT / ".env"))
    args = ap.parse_args()
    cfg = load_config(Path(args.env_file) if args.env_file else None)
    client = make_client(cfg)
    sid = f"docord-{uuid.uuid4().hex[:12]}"
    process(Path(args.corpus), Path(args.cards), args.name, client, args.model, sid,
            OUT_ROOT / "cache", shuffle_k=args.shuffle)


if __name__ == "__main__":
    main()
