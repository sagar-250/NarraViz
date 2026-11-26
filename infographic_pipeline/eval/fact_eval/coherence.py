"""Narrative-flow / coherence evaluation across infographic CARDS.

Isolated from all other fact_eval work — reads the infographic JSON directly
(each infographic = one card, in presentation order) and writes to
fact_eval/coherence/<name>/. A card is represented by its theme + summary.

Test battery (all operate on the ordered card sequence):
  A1 reinsertion       — remove a card, LLM places it back; can it find the slot?
  A2 shuffle detection — original vs random permutations, pairwise LLM preference.
  A3 adjacent-swap     — original vs each adjacent-pair swap, pairwise preference.
  C7 relation          — LLM labels the discourse relation across each boundary.
  C6 transition rubric — LLM scores each boundary (topical link / progression /
                         non-redundancy / smoothness), informed by the C7 label.
  D  embedding-flow    — (separate) adjacency cosine band, trajectory straightness,
                         redundancy; reported apart, folded into the suite only if
                         it proves informative.

A1/A2/A3 are objective (ground truth = the original order); C is localized +
rubric-based; none is a global "rate coherence 1-10".

    python -m fact_eval.coherence --cards clustering/infographic/out_512/Cropa/both.json --name Cropa_both
"""

from __future__ import annotations

import itertools
import json
import random
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from . import embed
from .config import load_config, make_client

PKG_ROOT = Path(__file__).resolve().parent
OUT_ROOT = PKG_ROOT / "coherence"
JUDGE_MODEL = "gpt-4.1"
EMBED_MODEL = "text-embedding-3-small"
RELATIONS = ["ELABORATION", "CONTINUATION", "CONTRAST", "CAUSE_EFFECT",
             "EXAMPLE", "BACKGROUND", "TOPIC_SHIFT"]
RUBRIC_DIMS = ["topical_link", "progression", "non_redundancy", "smoothness"]


# ── cards ─────────────────────────────────────────────────────────────────────

def load_cards(cards_json: Path) -> list[dict]:
    data = json.loads(Path(cards_json).read_text())
    return [{"index": i.get("index"), "theme": i.get("theme", ""),
             "summary": i.get("summary", "")} for i in data["infographics"]]


def card_text(c: dict) -> str:
    return f"[{c['theme']}] {c['summary']}"


def render(cards: list[dict], order: list[int]) -> str:
    return "\n".join(f"{p + 1}. {card_text(cards[o])}" for p, o in enumerate(order))


# ── LLM helper ───────────────────────────────────────────────────────────────

@retry(wait=wait_random_exponential(multiplier=1, max=60), stop=stop_after_attempt(5), reraise=True)
def _chat(client: OpenAI, system: str, user: str, model: str, sid: str, max_tokens: int = 500) -> dict:
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        response_format={"type": "json_object"}, temperature=0, max_tokens=max_tokens,
        extra_body={"metadata": {"tags": ["is_multimodal:false", "task_name:coherence",
                                          f"session_id:{sid}"]}})
    try:
        return json.loads(resp.choices[0].message.content or "{}")
    except json.JSONDecodeError:
        return {}


def _map(fn, items, workers=12):
    with ThreadPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


SYS = "You evaluate the narrative flow / coherence of a multi-card presentation. Judge only how the cards connect as an ordered story."


# ── A1 reinsertion ───────────────────────────────────────────────────────────

def test_reinsertion(client, cards, model, sid) -> dict:
    n = len(cards)

    def one(t):
        order = [i for i in range(n) if i != t]
        user = (f"A {n}-card presentation had a deliberate order; ONE card was removed.\n"
                f"Remaining cards, in order:\n{render(cards, order)}\n\n"
                f"REMOVED card:\n{card_text(cards[t])}\n\n"
                f"Insertion positions: 0 = before card 1, k = right after card k (0..{n - 1}). "
                f"Pick the single position that best restores a coherent narrative.\n"
                f'Return JSON {{"reasoning":"...","position":<int 0..{n - 1}>}}.')
        r = _chat(client, SYS, user, model, sid)
        try:
            pred = int(r.get("position", -1))
        except (TypeError, ValueError):
            pred = -1
        return {"removed_index": t, "true_position": t, "pred_position": pred,
                "correct": pred == t, "distance": abs(pred - t) if 0 <= pred <= n - 1 else n}

    res = _map(one, list(range(n)))
    acc = float(np.mean([r["correct"] for r in res]))
    nd = float(np.mean([r["distance"] for r in res])) / max(n - 1, 1)
    # chance accuracy = 1/n (each removed card, n insertion slots)
    return {"per_card": res, "accuracy": round(acc, 3), "chance_accuracy": round(1 / n, 3),
            "mean_norm_distance": round(nd, 3), "score": round(1 - nd, 3)}


# ── A2 shuffle detection (pairwise) ──────────────────────────────────────────

def _pairwise(client, cards, order_a, order_b, model, sid):
    user = (f"Ordering A:\n{render(cards, order_a)}\n\nOrdering B:\n{render(cards, order_b)}\n\n"
            f"Which ordering reads as a more coherent, well-structured presentation narrative?\n"
            f'Return JSON {{"reasoning":"...","choice":"A" or "B"}}.')
    r = _chat(client, SYS, user, model, sid)
    return str(r.get("choice", "")).strip().upper()


def test_shuffle(client, cards, model, sid, m=6, seed=0) -> dict:
    n = len(cards)
    orig = list(range(n))
    rng = random.Random(seed)
    perms = [list(p) for p in itertools.permutations(range(n)) if list(p) != orig]
    rng.shuffle(perms)
    perms = perms[:m]

    def one(perm):
        flip = rng.random() < 0.5                       # randomise which is A
        a, b = (orig, perm) if not flip else (perm, orig)
        choice = _pairwise(client, cards, a, b, model, sid)
        orig_label = "A" if not flip else "B"
        return {"perm": perm, "orig_won": choice == orig_label, "choice": choice}

    res = _map(one, perms)
    wr = float(np.mean([r["orig_won"] for r in res])) if res else float("nan")
    return {"n_shuffles": len(res), "orig_win_rate": round(wr, 3), "score": round(wr, 3),
            "per_shuffle": res}


# ── A3 adjacent-swap ─────────────────────────────────────────────────────────

def test_adjacent_swap(client, cards, model, sid, seed=1) -> dict:
    n = len(cards)
    orig = list(range(n))
    rng = random.Random(seed)

    def one(i):
        sw = orig.copy(); sw[i], sw[i + 1] = sw[i + 1], sw[i]
        flip = rng.random() < 0.5
        a, b = (orig, sw) if not flip else (sw, orig)
        choice = _pairwise(client, cards, a, b, model, sid)
        orig_label = "A" if not flip else "B"
        return {"boundary": i, "orig_won": choice == orig_label, "choice": choice}

    res = _map(one, list(range(n - 1)))
    wr = float(np.mean([r["orig_won"] for r in res])) if res else float("nan")
    return {"n_boundaries": len(res), "orig_win_rate": round(wr, 3), "score": round(wr, 3),
            "weak_boundaries": [r["boundary"] for r in res if not r["orig_won"]],
            "per_boundary": res}


# ── C7 relation → C6 rubric ──────────────────────────────────────────────────

def test_relations(client, cards, model, sid) -> list[dict]:
    def one(i):
        user = (f"Card A:\n{card_text(cards[i])}\n\nCard B (the next card):\n{card_text(cards[i + 1])}\n\n"
                f"Classify the discourse relation from A to B. Exactly one of: {', '.join(RELATIONS)}. "
                f"TOPIC_SHIFT = an abrupt or unrelated jump.\n"
                f'Return JSON {{"reasoning":"...","relation":"..."}}.')
        r = _chat(client, SYS, user, model, sid)
        rel = str(r.get("relation", "")).strip().upper()
        return {"boundary": i, "relation": rel if rel in RELATIONS else "TOPIC_SHIFT"}
    return _map(one, list(range(len(cards) - 1)))


def test_transition_rubric(client, cards, model, sid, relations) -> dict:
    rel_by_b = {r["boundary"]: r["relation"] for r in relations}

    def one(i):
        rel = rel_by_b.get(i, "?")
        user = (f"Card A:\n{card_text(cards[i])}\n\nCard B (the next card):\n{card_text(cards[i + 1])}\n\n"
                f"The discourse relation A->B was classified as {rel}. Rate the TRANSITION A->B, each 0.0-1.0:\n"
                f"- topical_link: A and B are topically connected\n"
                f"- progression: B advances the narrative beyond A (not a step back)\n"
                f"- non_redundancy: B is not merely repeating A\n"
                f"- smoothness: the move A->B is natural, not an abrupt jump\n"
                f'Return JSON {{"reasoning":"...","topical_link":x,"progression":x,'
                f'"non_redundancy":x,"smoothness":x}}.')
        r = _chat(client, SYS, user, model, sid)
        dims = {}
        for k in RUBRIC_DIMS:
            try:
                dims[k] = float(r.get(k, 0.0))
            except (TypeError, ValueError):
                dims[k] = 0.0
        dims["mean"] = round(float(np.mean(list(dims.values()))), 3)
        return {"boundary": i, "relation": rel, **dims}

    per = _map(one, list(range(len(cards) - 1)))
    agg = {k: round(float(np.mean([p[k] for p in per])), 3) for k in RUBRIC_DIMS + ["mean"]}
    return {"per_boundary": per, "aggregate": agg, "score": agg["mean"]}


# ── D embedding-flow (separate) ──────────────────────────────────────────────

def test_embedding_flow(client, cards, sid, cache_dir, lo=0.35, hi=0.80) -> dict:
    """Supporting, LLM-free embedding signals of narrative flow."""
    texts = [card_text(c) for c in cards]
    E = embed.embed_cached(client, texts, EMBED_MODEL, sid, cache_dir, tag="card")
    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    n = len(cards)
    S = En @ En.T
    adj = [float(S[i, i + 1]) for i in range(n - 1)]
    steps = [float(np.linalg.norm(En[i + 1] - En[i])) for i in range(n - 1)]
    nonadj = [float(S[i, j]) for i in range(n) for j in range(i + 2, n)]

    # D8 cohesion-with-novelty band: adjacent sim neither too low (jump) nor high (redundant)
    band = [1.0 if lo <= a <= hi else 0.0 for a in adj]
    # D9 trajectory straightness: endpoint distance / path length (1=direct, 0=wanders)
    path = sum(steps) or 1e-9
    straightness = float(np.linalg.norm(En[-1] - En[0]) / path)
    # D9b direction reversals along the start→end axis (progress vs backtrack)
    axis = En[-1] - En[0]
    axis = axis / (np.linalg.norm(axis) + 1e-9)
    proj = En @ axis
    reversals = int(sum(1 for i in range(n - 1) if proj[i + 1] < proj[i]))
    # D_uniformity: step-size CV (erratic jumps vs even pacing)
    step_cv = float(np.std(steps) / (np.mean(steps) + 1e-9)) if steps else None
    # D_local_cohesion: adjacent cards more similar than distant ones? (>1 = local structure)
    mean_nonadj = float(np.mean(nonadj)) if nonadj else 0.0
    local_cohesion_ratio = float(np.mean(adj) / (mean_nonadj + 1e-9)) if adj else None
    # D10 regression: strongest non-adjacent echo (a later card rehashing an earlier one)
    reg_val, reg_pair = 0.0, None
    for i in range(n):
        for j in range(i + 2, n):
            if S[i, j] > reg_val:
                reg_val, reg_pair = float(S[i, j]), [i, j]
    # D_novelty: each card's newness vs all previous cards (1 - max sim to earlier)
    novelty = [1.0 - max(float(S[k, j]) for j in range(k)) for k in range(1, n)]

    return {
        "adjacent_cos": [round(a, 3) for a in adj],
        "adj_mean": round(float(np.mean(adj)), 3) if adj else None,
        "band_frac": round(float(np.mean(band)), 3) if band else None,
        "trajectory_straightness": round(straightness, 3),
        "direction_reversals": reversals,
        "reversal_frac": round(reversals / max(n - 1, 1), 3),
        "step_size_cv": round(step_cv, 3) if step_cv is not None else None,
        "local_cohesion_ratio": round(local_cohesion_ratio, 3) if local_cohesion_ratio else None,
        "regression_max": round(reg_val, 3), "regression_pair": reg_pair,
        "mean_novelty": round(float(np.mean(novelty)), 3) if novelty else None,
        "sim_matrix": np.round(S, 3).tolist(),
    }


# ── driver ────────────────────────────────────────────────────────────────────

def process(cards_json: Path, name: str, client, model, sid, cache_dir) -> dict:
    cards = load_cards(cards_json)
    n = len(cards)
    out_dir = OUT_ROOT / name
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[coherence] {name}: {n} cards")

    print("  A1 reinsertion…");   a1 = test_reinsertion(client, cards, model, sid)
    print("  A3 adjacent-swap…"); a3 = test_adjacent_swap(client, cards, model, sid)
    print("  C7 relations…");     rel = test_relations(client, cards, model, sid)
    print("  C6 rubric…");        c6 = test_transition_rubric(client, cards, model, sid, rel)
    print("  D embedding-flow…"); d = test_embedding_flow(client, cards, sid, cache_dir)

    result = {
        "case": name, "n_cards": n, "judge_model": model,
        "cards": [card_text(c) for c in cards],
        "A1_reinsertion": a1,
        "A3_adjacent_swap": a3,
        "C7_relations": rel,
        "C6_transition_rubric": c6,
        "D_embedding_flow": d,
    }
    (out_dir / "coherence.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    _plot(out_dir, name, cards, c6, d)

    print(f"[coherence] {name}: A1 acc={a1['accuracy']} (chance {a1['chance_accuracy']}) | "
          f"A3 orig-win={a3['orig_win_rate']} | C6 mean={c6['score']} | "
          f"D adj_mean={d['adj_mean']} straight={d['trajectory_straightness']} "
          f"reversals={d['direction_reversals']} local_cohesion={d['local_cohesion_ratio']}")
    return result


def _plot(out_dir, name, cards, c6, d):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["text.parse_math"] = False
    n = len(cards)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 4.4))
    # transition rubric per boundary
    b = [p["boundary"] for p in c6["per_boundary"]]
    for k in RUBRIC_DIMS:
        ax0.plot(b, [p[k] for p in c6["per_boundary"]], marker="o", label=k, lw=1)
    ax0.plot(b, [p["mean"] for p in c6["per_boundary"]], marker="s", color="k", lw=2, label="mean")
    ax0.set_xlabel("card boundary i→i+1"); ax0.set_ylabel("rubric 0-1"); ax0.set_ylim(-0.02, 1.05)
    ax0.set_title(f"{name} — C6 transition rubric (rel: "
                  f"{[p['relation'][:4] for p in c6['per_boundary']]})", fontsize=8, loc="left")
    ax0.grid(alpha=0.25); ax0.legend(fontsize=7)
    # D redundancy heatmap
    im = ax1.imshow(np.array(d["sim_matrix"]), cmap="magma", vmin=0, vmax=1)
    ax1.set_title(f"D card×card cosine (adj_mean={d['adj_mean']}, straight={d['trajectory_straightness']})",
                  fontsize=8, loc="left")
    ax1.set_xlabel("card"); ax1.set_ylabel("card")
    fig.colorbar(im, ax=ax1, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out_dir / "coherence.png", dpi=115)
    plt.close(fig)


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="narrative-flow / coherence eval across cards")
    ap.add_argument("--cards", required=True, help="infographic JSON (both.json/none.json)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--judge-model", default=JUDGE_MODEL)
    ap.add_argument("--env-file", default=str(PKG_ROOT / ".env"))
    args = ap.parse_args()
    cfg = load_config(Path(args.env_file) if args.env_file else None)
    client = make_client(cfg)
    sid = f"coh-{uuid.uuid4().hex[:12]}"
    process(Path(args.cards), args.name, client, args.judge_model, sid, OUT_ROOT / "cache")


if __name__ == "__main__":
    main()
