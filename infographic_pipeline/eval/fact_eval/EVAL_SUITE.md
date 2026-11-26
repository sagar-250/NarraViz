# `fact_eval` — Infographic Fact-Sheet Evaluation Suite

A complete, from-scratch guide to what this system evaluates and how every metric
works. No prior context needed.

---

## Table of contents
1. [What problem this solves](#1-what-problem-this-solves)
2. [Core concepts & vocabulary](#2-core-concepts--vocabulary)
3. [The shared infrastructure](#3-the-shared-infrastructure)
4. [Recurring design lessons (read this first)](#4-recurring-design-lessons-read-this-first)
5. [Metric 1 — Coverage](#5-metric-1--coverage)
6. [Metric 2 — Diversity](#6-metric-2--diversity)
7. [Metric 3 — Importance (+ importance-aware coverage/diversity)](#7-metric-3--importance)
8. [Metric 4 — Faithfulness](#8-metric-4--faithfulness)
9. [Metric 5 — Coherence / narrative flow](#9-metric-5--coherence--narrative-flow)
10. [Metric 6 — Redundancy](#10-metric-6--redundancy)
11. [File / module map](#11-file--module-map)
12. [How to run everything](#12-how-to-run-everything)

---

## 1. What problem this solves

We produce **infographics** from a **source corpus**. An infographic is a small
deck of **cards** (panels); each card has a *theme*, a *summary*, and a list of
extracted **facts**. The question this suite answers is:

> **Is this infographic fact-sheet any good, measured against the source it came from?**

"Good" is not one thing, so the suite breaks it into six independently-measured
dimensions:

| # | Dimension | The question it answers |
|---|-----------|-------------------------|
| 1 | **Coverage** | Does the fact sheet capture the source's information? (recall) |
| 2 | **Diversity** | Is each piece of source info covered by *few* facts, not redundantly by many? |
| 3 | **Importance** | Which source content is important — so we can weight the others? |
| 4 | **Faithfulness** | Is every fact actually *grounded* in the source? (precision / no hallucination) |
| 5 | **Coherence** | Do the cards form a deliberate narrative, or an arbitrary bag? |
| 6 | **Redundancy** | Do the facts repeat each other? |

Each dimension has one or more **methods**. Many have both a cheap
**embedding-based** method and an **LLM-based** method that cross-check each other.

---

## 2. Core concepts & vocabulary

- **Source corpus** — the original document(s). Can be a single markdown file
  (e.g. a paper) or a folder of markdown files appended together (e.g. 10 SEC
  filings). Tables (markdown and HTML) are preserved because many facts are
  numeric.

- **Units** — the atomic pieces of the *source* we compare against. Two flavours:
  - **Sentence units** (sentence mode): the source cleaned and split into
    sentences (tables linearised into one "sentence" per row).
  - **LLM-fact units** (LLM mode): the source passed through an LLM that extracts
    every atomic fact. These are cleaner, self-contained "atomic source claims".

- **Judged facts** — the infographic's facts, i.e. the thing being *evaluated*.
  Do not confuse these with the LLM-fact *units* (which represent the source).
  So there are effectively **two fact sheets**: the *source's* atomic facts
  (units) and the *infographic's* facts (judged).

- **Cards** — the infographics/panels, in presentation order. Coherence operates
  on these.

- **Similarity matrix** — the backbone. For every unit *i* and judged fact *j* we
  compute cosine similarity of their embeddings:
  - `raw[i,j]` = plain cosine (unit vs fact).
  - `coverage[i,j]` = **sliding-window** similarity (see §3), a smoothed version
    that lets a fact be supported by a short *span* of neighbouring units, not
    just a single one.

- **The embedding floor** — a crucial empirical fact. In this embedding space,
  *any* two texts from the same document have cosine ≈ 0.3–0.5 even when
  unrelated. This "floor" breaks naive metrics and is the reason for several
  design choices (see §4).

---

## 3. The shared infrastructure

Everything is built on a small set of shared steps.

1. **Chunking / sentencizing** (`sentencize.py`)
   Markdown → clean sentences. Drops headings, images, HTML wrappers, code
   fences, author/affiliation front-matter, URLs/emails, symbol-only fragments.
   **Keeps tables**: markdown pipe tables, `[TABLE:]` blocks, and HTML `<table>`
   rows are each linearised to one atomic sentence per data row, with the
   **column header prepended to every cell** so a row is self-describing
   (`Cash and cash equivalents, March 1 2024: $6,254, December 1 2023: $7,141`).
   Also tags each sentence with a `section` id (increments at each heading) for
   topic-aware chunking. Sentence order is preserved exactly.

2. **LLM fact extraction** (`corpus_facts.py`)
   For LLM-unit mode. The corpus is split into **512-token, topic-aware chunks**
   (heading/document boundaries are topic edges; sentences never split across
   chunks). Each chunk → one `gpt-4.1-nano` call that returns a JSON list of
   atomic, self-contained, fluff-free facts. 16 concurrent calls, results cached.
   Facts are concatenated in document order (so ordering is preserved for the
   sliding window).

3. **Embedding** (`embed.py`)
   `text-embedding-3-small` via the LLM proxy. Batched (bounded by item count and
   a char budget, because the proxy stalls on oversized requests) and **cached**
   by content hash — different judged-fact sets over the same source reuse the
   source embeddings for free.

4. **Similarity** (`similarity.py`)
   - `raw` = cosine of unit and fact embeddings.
   - `coverage` = **sliding-window** coverage. For window sizes w = 1..5 we build
     a "window vector" by mean-pooling the (normalised) unit embeddings over each
     contiguous run of w units and renormalising, then cosine against each fact.
     Per (unit, fact) we keep the best window score touching that unit. This lets
     a fact that summarises a *span* of source text be matched even if no single
     unit matches it. Computed as a 1-D convolution — **no extra API calls**.

5. **Run drivers**
   - `run.py` — sentence mode → `fact_eval/runs/<name>/`.
   - `run_llm.py` — LLM-unit mode → `fact_eval/llm/runs/<name>/`.
   Each writes `sim_matrix.npz` (raw, coverage, unit texts, fact texts, unit
   embeddings), a per-fact grounding summary, and plots.

**Models**: embeddings `text-embedding-3-small`; extraction `gpt-4.1-nano`;
LLM judges (faithfulness, coherence, redundancy, LLM-coverage/diversity)
`gpt-4.1`. All via the Adobe LLM proxy configured in `fact_eval/.env`.

---

## 4. Recurring design lessons (read this first)

These four lessons explain *why* the metrics look the way they do. They were each
discovered empirically in this project.

**L1 — The cosine floor kills naive aggregation.**
Because every text is ≈0.3–0.5 cosine to every other, a metric like "sum a fact's
similarity over all sentences" is dominated by floor noise, not real signal. Two
fixes recur:
- **Contrast exponent `x⁴`**: raise similarities to the 4th power before
  aggregating. The floor (0.3⁴ ≈ 0.008) is crushed while real matches (0.8⁴ ≈
  0.41) survive. Chosen after visually comparing `x` vs `x⁴`.
- **Thresholding / floor removal**: only count similarities above a (possibly
  dynamic) threshold as "real".

**L2 — Absolute LLM judging ("rate this 1–10") does not discriminate.**
Verified repeatedly: an LLM asked to score one artifact in isolation rationalises
almost anything to a high score (random-shuffled card orders scored 1.0 just like
the real order). The fixes that *do* discriminate:
- **Pairwise / comparative** ("which of A or B is better").
- **Perturbation-based** (compare the real thing to a corrupted version — a
  swap, a shuffle, an inserted duplicate — where we *know* the ground-truth
  answer).
- **Decomposition** (break "coverage" into many small per-claim yes/no checks
  instead of one holistic judgment).

**L3 — Retrieval, not the judge, is usually the weak link.**
When checking whether a numeric fact is grounded, plain embedding retrieval
returns prose *about* a table but not the row with the numbers (`0.968` vs
`0.9680` aren't even lexically equal, and a table row is embedding-dissimilar to
a prose claim). Fix: **hybrid retrieval** = dense embedding ∪ lexical/number
overlap.

**L4 — Cross-check embedding methods with LLM methods.**
Where possible each dimension has a cheap embedding metric and an LLM metric.
Agreement builds confidence; disagreement localises problems (e.g. SummaC NLI vs
the LLM faithfulness judge).

---

## 5. Metric 1 — Coverage

**Judges:** how much of the source's information the fact sheet captures (recall).
**Runs on:** the LLM-unit runs (`fact_eval/llm/runs`).

### 5a. Embedding coverage (`coverage.py`, `underrep.py`)

Per source unit *i*, in document order, define a coverage signal:

```
cov[i] = minmax( max_j  clip(coverage[i,j], 0)^4 )
```

- `coverage[i,j]` = sliding-window similarity of unit *i* to judged fact *j*.
- `^4` is the contrast exponent (L1) — without it the signal is a floor-dominated
  flat line; with it, well-covered vs uncovered source regions separate.
- `max_j` over all judged facts — a unit is covered if **any** fact covers it.
- `minmax` normalises to [0,1].

High `cov[i]` = this piece of source info is represented in the infographic;
low = a coverage **gap**.

**Why `max` and `x⁴`?** `max` is the clean semantics ("covered by any fact"). With
`x⁴` the floor is so suppressed that `max ≈ sum` anyway (the largest term
dominates), so the earlier `sum` variant was near-equivalent — we use `max`.
(Historical note: the *un*-exponentiated `sum` of raw cosine is unreliable — the
L1 floor failure mode — which is why `x⁴` is mandatory either way.)

**Under-representation regions** (`underrep.py`) — turn the signal into flagged
gaps with a *dynamic*, document-adaptive threshold (no magic constant):
1. **Global cutoff** — fit a 2-component Gaussian mixture to the `cov` histogram;
   `τ_gmm` = the crossover between the "covered" and "under-covered" modes.
   (Otsu's threshold is also computed for reference.)
2. **Local adaptive dip** — flag units far below their neighbourhood:
   `cov[i] < median_local − 1.5·MAD_local` over a rolling window. Catches a
   relative dip inside an otherwise well-covered stretch.
3. **Combine + run-length** — `flag = (cov < τ_gmm) OR local_dip`, then keep only
   contiguous runs ≥3 units, merging runs <2 apart, so we report **regions** not
   isolated noisy units.

*Validation (Cropa):* 0/30 of the infographic's own facts had their best-support
unit inside a flagged gap (so we never flag covered content), flagged mean
coverage 0.15 vs unflagged 0.51, and the flagged regions were genuinely omitted
content (implementation math, hyperparameters, the references section).

### 5b. LLM coverage — importance-weighted source-claim recall (`llm_evals.py`)

The LLM counterpart (a FActScore / Pyramid-style recall). Naively this is "for
each source atomic claim, ask an LLM if the fact sheet covers it" — thousands of
calls. Optimised to ~15 calls per deck with a funnel:

1. **Importance selection** (no clustering): rank source claims by the LexRank
   importance we already compute (§7), take the **top-K** (budget 250), weight
   each by its importance. This makes coverage a **Pyramid-style
   importance-weighted recall** — we measure capture of *important* source
   content, not trivia.
2. **Embedding pre-filter**: a claim's max cosine to any judged fact —
   `> 0.72` auto-covered, `< 0.45` auto-uncovered; only the **ambiguous band**
   goes to the LLM.
3. **Batch**: pack ~15 ambiguous claims (each with its top-3 candidate facts) per
   `gpt-4.1` call; it returns covered yes/no per claim.

`coverage = Σ importance·covered / Σ importance` over the selected claims, plus an
unweighted version and the pure-embedding coverage as an agreement baseline.
(ADBE: 10,193 source units → ~16 LLM calls.)

### 5c. Source-topic coverage (`topic_eval.py`)

A coarser, complementary view: induce a **topic taxonomy from the source** (an
*independent* reference space) and check which source **topics** the infographic
drops. This is the only way to name what is *missing* — the §6b judged-fact themes
can't, since they're defined from the facts themselves.

Pipeline (shared with §6c; isolated in `fact_eval/topic_eval/`):
1. **MMR-select source facts** for induction: relevance = LexRank importance,
   low-weight redundancy — `next = argmax_f[ λ·lexrank(f) − (1−λ)·max_{s∈sel}cos(f,s) ]`,
   λ=0.8, up to a budget (~500). Importance-driven but spread.
2. **Induce an 8–16 topic taxonomy** (each topic = descriptive name + scope
   boundary + example facts), then **freeze it** (cache keyed on source content +
   params) so every future evaluation of that source uses the *same* topic space
   and coverage is comparable across infographic versions.
3. **Topic support** (source side, cheap): assign every source unit to its nearest
   topic by embedding → how much source content each topic holds.
4. **Assign each judged fact** to a topic (`gpt-4.1`, one call), or `OTHER`.
5. **Coverage**: per topic, count judged facts; report **missing (0) / under-covered**
   topics. `coverage_support_weighted = Σ support(hit topics) / Σ support` (missing a
   big topic hurts more) plus an unweighted `#hit/#topics`. The **`OTHER` count** =
   judged facts fitting *no* source topic — a cheap off-source/hallucination signal
   (was 0 on all decks, consistent with faithfulness).

**Robust one-time (frozen) generation** — since the taxonomy is frozen and reused,
its single induction must be stable. Four techniques combine:
- **(#5) stratified MMR** — allocate the selection budget across strata (documents
  for multi-doc, sections for single-doc) so every part of the source is
  represented (Cropa: 85 section-strata — no area missed in the sample).
- **(#4) structure anchoring** — seed the induction with the source's real
  structure (document names, or markdown headings) as topic-area hints.
- **(#1) consensus** — induce N=3 times, then a consolidation call keeps topics
  that recur and drops one-offs.
- **(#6) validation pass** — a final audit call checks mutual-exclusivity /
  exhaustiveness / granularity and revises.
~6 one-time LLM calls, amortised over all future evaluations of the source.
(Why frozen at all: an un-frozen taxonomy varies run-to-run — a topic can flip
covered↔missing — so coverage wasn't reproducible; freezing fixes the reference,
robust generation makes that one reference good.)

---

## 6. Metric 2 — Diversity

**Judges:** whether each piece of source information is covered by *few* judged
facts (good) rather than redundantly by many. This is the *coverage-angle* view
of redundancy; §10 is the direct fact-vs-fact view.
**Runs on:** the LLM-unit runs.

### 6a. Embedding diversity (`diversity.py`)

For a source unit *i*, the inputs are its similarities `x = coverage[i,·]^4` to
the **N judged facts**. We want a per-unit score that is high iff the unit maps to
**exactly one** judged fact strongly (clean, non-redundant coverage).

**Intermediate diversity** — peak gated by a redundancy penalty over
*competitors* only:

```
d[i] = max_j(x_j) · Π_{k : x_k ≥ ρ·max, k ≠ argmax} (1 − x_k)        ρ = 0.5
```

- `max_j(x_j)` gates on "is there a strong match at all" (∝ the best match).
- The product penalises every *other* fact that is genuinely competitive (within
  ρ of the peak). Restricting to competitors is **option (b)** — it stops the
  ambient floor from multiplying the score down toward 0 (which the full product
  over all N facts did).
- *(Rejected alternative: `Σ_j x_j Π_{k≠j}(1−x_k)`, the Poisson-binomial
  "exactly one match". It fails — a citation weakly-but-uniformly similar to
  every fact scores high because many tiny probabilities sum to ≈one success.)*

**Final diversity** — combine with coverage so an *uncovered* unit (not a
redundancy problem) is not penalised:

```
D[i] = 1 − (1 − d[i]) · c[i]        c = coverage signal (§5a)
```

The change from `d` is `(1−d)(1−c)`: it lifts only **low-diversity + low-coverage**
(uncovered) units, keeps **low-diversity + high-coverage** (redundant) units low,
and barely moves high-diversity units. (An earlier `max(d, 1−c)` was rejected — it
was dominated by `1−c` and drowned the diversity signal.)

Reading: **redundant** (a source unit covered by many facts) → low; **uniquely
covered** or **uncovered** → high. Only redundancy pulls it down.

### 6b. LLM diversity — topic-spread (`llm_evals.py`)

A complementary content-diversity view over the **judged facts**: one `gpt-4.1`
call partitions the facts into distinct **themes** (each fact in exactly one),
and diversity = how spread out they are:

```
effective_themes = exp( entropy(theme sizes) )     # accounts for count AND evenness
normalized_entropy = entropy / log(#themes)
```

The LLM is the sole driver (a fact→topic partition catches semantic grouping that
cosine misses). High effective-themes = facts spread across many distinct topics;
low = clumped.

### 6c. Source-topic diversity (`topic_eval.py`)

Same frozen-taxonomy pipeline as §5c, but read as diversity: how do the judged
facts spread over the **source** topic axis (a fixed reference), rather than over
themes derived from themselves?

```
effective_topics    = exp( entropy(judged-fact counts per source topic) )   # HIGHER = broader
normalized_entropy  = entropy / log(#topics hit)                            # HIGHER = more even
```

- **`effective_topics`** (higher = the deck touches more distinct *source* topics,
  evenly) — bounded by coverage and deck size; a focused deck legitimately scores
  lower.
- **`normalized_entropy`** — evenness among the topics that are hit only (a deck
  hitting 2 topics 50/50 scores 1.0 here), so read it alongside `effective_topics`.
- **Agreement**: reported next to the §6b `effective_themes` (judged axis). They
  should be **close**; a large gap (e.g. Cropa `effective_topics≈4` vs
  `effective_themes≈6.4`) means the deck *looks* internally varied but occupies few
  distinct source topics — diverse in framing, narrow in source-topic breadth. This
  cross-axis signal is something the judged-axis diversity alone cannot reveal.

---

## 7. Metric 3 — Importance

**Judges:** which source units are important — used directly (to rank gaps) and to
weight the other metrics.
**Module:** `importance.py`. **Runs on:** the LLM-unit runs.

### 7a. The importance signal

1. **LexRank** on an **embedding-cosine** graph (`signals.py`): build a graph
   whose nodes are units and whose edges are unit-unit cosine (thresholded at 0.5
   because of the floor, L1), row-normalise, and power-iterate PageRank. This is
   graph *centrality* — units central to the document's semantics score high.
   (We switched the graph from TF-IDF to embedding cosine because TF-IDF rewarded
   boilerplate — repeated table headers — that share tokens.)
2. **Rank → Gaussian**: rank units by LexRank (rank 0 = most central) and map to a
   score on a Gaussian decay:

   ```
   importance(rank) = exp( −½ · (rank / (σ·n))² )      σ = 0.3
   ```

   Top-ranked ≈1, tapering. Uses rank order (LexRank raw scores are spiky).

*Known limitation:* centrality ≠ semantic importance — a structurally-central but
low-value sentence can still rank high. A future upgrade is LLM-scored importance.

### 7b. Importance-aware coverage & diversity

Both re-use importance `I` and a pivot `I₀ = 0.5`, strength `s = 1`, and are
mirror images of each other:

- **Importance-aware coverage** — only adjusts *under-represented* units (gated by
  `(1−c)`), direction set by importance:

  ```
  c′ = clip( c + s·(1−c)·(I₀ − I), 0, 1 )
  ```
  low-coverage + **low** importance → raised (an unimportant gap is forgiven);
  low-coverage + **high** importance → lowered further (an important gap is
  emphasised); well-covered units untouched.

- **Importance-aware diversity** — importance modulates diversity two-sidedly
  (gated by `(1−D)` so high-diversity facts barely move):

  ```
  D′ = clip( D + s·(1−D)·(I − I₀), 0, 1 )
  ```
  low-diversity + **high** importance → rescued (an important-but-redundant point
  is acceptable); low-diversity + **low** importance → reduced further
  (unimportant *and* redundant is worst).

---

## 8. Metric 4 — Faithfulness

**Judges:** is each judged fact actually grounded in the source? (precision / no
hallucination).
**Module:** `faithfulness.py`. **Grounds against RAW SOURCE SENTENCES**
(`fact_eval/runs`), not the LLM-extracted units — so extraction errors can't leak
into the check. This is the FActScore / RAGAS recipe: *atomic claim → retrieve
evidence → verify*.

**Retrieval (the part that matters, L3) — hybrid, top-k = 10:**
For each judged fact, take the union of
- **dense** top-k source sentences by embedding cosine, and
- **lexical/number** top-k: sentences sharing the fact's *numbers* (canonicalised
  so `0.968` == `0.9680`, `18,284` == `18284`) or content tokens.

Dense alone misses number-bearing table rows; the lexical/number leg guarantees
the row with the claimed figures is a candidate.

**Judge — `gpt-4.1`, ternary, robust prompt:**
Given the fact + its evidence, return one of **SUPPORTED / PARTIAL / UNSUPPORTED**,
with rules: be strict about numbers (a figure must appear in evidence), reason
before verdict, and **provide a verbatim supporting quote** (kills hallucinated
"yes"). Ternary (not binary) captures facts that add a *derived* claim beyond the
source (e.g. "$18,284M (94% of total)" where the $ is supported but the derived %
isn't → PARTIAL).

`faithfulness = mean over facts of {SUPPORTED:1, PARTIAL:0.5, UNSUPPORTED:0}`.

**Outputs:** `faithfulness.json` (per-fact verdict, evidence, quote), a
human-readable **`faithfulness_log.md`** with UNSUPPORTED facts **flagged first**
then every fact with its retrieved chunks + LLM answer, and
`flagged_unsupported.json`.

*Result:* Cropa 0.967, Hilton 0.949, ADBE 0.908, 0 unsupported. Hybrid retrieval
took Cropa from 0.63 (dense-only, numeric facts wrongly "unsupported") to 0.97.

*(A parked non-LLM cross-check, `summac.py`, implements SummaC-ZS NLI. It is
stricter — single-sentence entailment underscores multi-sentence facts — so it
agrees only weakly with the LLM judge; kept as an optional lower-bound.)*

---

## 9. Metric 5 — Coherence / narrative flow

**Judges:** whether the ordered **cards** form a deliberate narrative vs an
interchangeable bag.
**Modules:** `coherence.py` (per-card tests), `doc_order.py` (the source-order
test F). **Isolated** in `fact_eval/coherence/`. Reads the infographic JSON
directly; a card = theme + summary.

All tests are **objective (perturbation)**, **localized**, or **pairwise** — never
"rate coherence 1–10" (L2).

- **A1 — card reinsertion.** Remove a card, show the rest in order, ask the LLM
  where it belongs. `accuracy` = fraction placed in the true slot (vs chance
  `1/n`). If order carries information, each card has one natural slot.
- **A3 — adjacent-swap sensitivity.** For each adjacent pair, present *original*
  vs *that pair swapped* (randomised A/B) and ask which flows better; `win_rate` =
  fraction the original wins. Also lists the **weak boundaries** (where the swap
  wins) — this both scores and *localises*. (Best discriminator in practice.)
- **C7 — discourse relation.** Per card boundary, the LLM labels the relation
  (ELABORATION / CONTINUATION / CONTRAST / CAUSE_EFFECT / EXAMPLE / BACKGROUND /
  TOPIC_SHIFT). Many TOPIC_SHIFTs = disconnected panels.
- **C6 — transition rubric.** Per boundary, *informed by the C7 relation*, the LLM
  scores `topical_link`, `progression`, `non_redundancy`, `smoothness` (0–1).
  Explains *where* flow breaks.
- **D — embedding flow signals** (LLM-free, supporting): `local_cohesion_ratio`
  (adjacent vs distant card similarity — the cleanest cheap discriminator),
  `trajectory_straightness` (endpoint distance / path length), `direction_
  reversals`, `mean_novelty`, and `regression_max` (a later card echoing an
  earlier one).
- **F — source-order (`doc_order.py`).** Does the card order follow the source's
  own progression? Two parts:
  - **Objective base:** infer the order of the appended source docs (extract
    dates / fiscal quarters; primary signal is an LLM ordering from filenames +
    opening text), map each card to its most-similar doc, and report
    `Spearman(card position, source-doc rank)`.
  - **LLM judging (pairwise, source-aware):** because the source order is only one
    valid arrangement (a deck may reorder for a *comparison across years* or a
    *thematic* grouping), we do **not** score an ordering in isolation (that
    rationalises everything, L2). Instead: present the real order vs **hard
    alternatives** (adjacent swaps + block moves) *with the source order as
    context*, and `F = win_rate` of the real order.

**Dropped:** A2 shuffle-detection (saturated — full shuffles are trivially worse,
so it can't grade); and the *absolute* F score (rationalised random shuffles to
1.0 — the L2 failure, caught by a shuffle-validation where shuffled bases won only
~0.25–0.58 vs the real order's 0.75).

---

## 10. Metric 6 — Redundancy

**Judges:** do the judged facts repeat each other? (direct fact-vs-fact, distinct
from the coverage-angle diversity in §6).
**Module:** `redundancy.py`. Isolated in `fact_eval/redundancy/`. Redundancy has a
spectrum: **duplicate → paraphrase → subsumption (A entails B) → partial overlap**.

- **C6 — LLM pairwise labelling (primary).** Only *high-cosine* candidate pairs
  (cosine ≥ 0.7, capped at the top-40) go to `gpt-4.1`, which labels each
  **DUPLICATE / SUBSUMES / OVERLAPS / DISTINCT**. Pre-filtering by cosine bounds
  the calls; the LLM refines "similar" into a typed judgment. Headline =
  `strong_redundant_pairs` (DUPLICATE + SUBSUMES); OVERLAPS is the softer signal.
- **A4 — DPP log-det volume (cheap set-level).** The judged-fact embeddings span a
  "volume"; redundant (near-parallel) vectors span less. Computed stably via
  eigenvalues: `Σ log(clip(eig(S),0) + ε)` of the fact Gram matrix `S`, divided by
  #facts. **Lower = more redundant.**
- **D9 — self-BLEU (cheap lexical).** For each fact as hypothesis against the
  others as references, BLEU-4; averaged. High = repetitive *wording*. Catches
  duplicates/paraphrases, blind to semantic-only overlap.

**Dropped:** A2 mean-pairwise-cosine — directionally correct but far too weak
(3 additions to 60 facts barely move a mean over ~2000 pairs).

*Validation (ADBE):* added 3 each of redundant / semi-overlapping /
similar-but-distinct facts. All three metrics rose for redundant/overlap and
**not** for distinct: A4 put distinct ≈ base, D9 ≈ base, and the distinct facts had
cosine < 0.7 to everything so they never even reached C6's gate. No false
positives on same-topic-new-info — the key precision property. C6 correctly typed
the additions (`DUPLICATE` at cos 0.90, `SUBSUMES` for the overlaps).

---

## 11. File / module map

**Shared infrastructure**
- `sentencize.py` — markdown → clean, table-aware, section-tagged sentences.
- `corpus_facts.py` — topic-aware 512-tok chunking + gpt-4.1-nano fact extraction.
- `embed.py` — cached `text-embedding-3-small` via proxy.
- `similarity.py` — raw cosine + sliding-window coverage matrix.
- `config.py` — proxy `.env` loading + OpenAI client.
- `run.py` (sentence mode → `runs/`), `run_llm.py` (LLM-unit mode → `llm/runs/`).

**Metrics**
- Coverage: `coverage.py`, `underrep.py`; LLM recall: `llm_evals.py` (coverage);
  source-topic coverage: `topic_eval.py`.
- Diversity: `diversity.py`; LLM topic-spread: `llm_evals.py` (diversity);
  source-topic diversity: `topic_eval.py`.
- Importance: `importance.py` (+ signals `signals.py` for LexRank/aggregate).
- Faithfulness: `faithfulness.py` (+ parked `summac.py`).
- Coherence: `coherence.py`, `doc_order.py`.
- Redundancy: `redundancy.py`.
- Ablation / diagnostics: `ablation.py` (topic-ablation localization check).

**Outputs** (all isolated): `runs/`, `llm/runs/`, `coherence/`, `redundancy/`,
`llm_evals/`, `topic_eval/` (+ `topic_eval/taxonomies/` = frozen taxonomies),
plus cached embeddings/extractions under each `*/cache/`.

---

## 12. How to run everything

```bash
# 1. Build a run (LLM-unit mode) — extraction + embeddings + similarity
python -m fact_eval.run_llm \
    --doc  "<source md file or folder>" \
    --facts "<infographic json>" --name <NAME>

# (sentence mode, needed for faithfulness)
python -m fact_eval.run --doc <...> --facts <...> --name <NAME>

# 2. Coverage + under-representation regions   (embedding)
python -m fact_eval.coverage  --runs-root fact_eval/llm/runs <NAME>
python -m fact_eval.underrep  --runs-root fact_eval/llm/runs <NAME>

# 3. Diversity (embedding, intermediate + final)
python -m fact_eval.diversity --runs-root fact_eval/llm/runs <NAME>

# 4. Importance + importance-aware coverage/diversity
python -m fact_eval.signals    --runs-root fact_eval/llm/runs <NAME>   # LexRank + aggregate
python -m fact_eval.importance --runs-root fact_eval/llm/runs <NAME>

# 5. Faithfulness (grounds against raw source sentences)
python -m fact_eval.faithfulness --runs-root fact_eval/runs <NAME>

# 6. Coherence (cards) + source-order F
python -m fact_eval.coherence --cards "<infographic json>" --name <NAME>
python -m fact_eval.doc_order --corpus "<source folder>" --cards "<json>" --name <NAME> [--shuffle 3]

# 7. Redundancy
python -m fact_eval.redundancy --facts "<infographic json>" --name <NAME>
python -m fact_eval.redundancy --validate-adobe

# 8. LLM coverage-recall + topic-spread diversity
python -m fact_eval.llm_evals --metric both --runs-root fact_eval/llm/runs <NAME>

# 9. Source-topic coverage & diversity (robust frozen taxonomy)
#    first run induces + freezes the taxonomy; later runs reuse it.
python -m fact_eval.topic_eval --runs-root fact_eval/llm/runs <NAME> \
    [--n-consensus 3] [--refresh-taxonomy]
```

**Note on the LLM proxy:** chat and embeddings go through the Adobe proxy
(`fact_eval/.env`). Embeddings are fast; the chat endpoint can occasionally hang
for all models — probe chat separately before large runs.
