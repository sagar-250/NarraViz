# fact_eval — stage 1: fact ↔ source grounding similarity

Given a large markdown doc (or a folder of `.md`, concatenated) and a JSON of
extracted facts (`both.json`-style, or a list / `{"facts": [...]}`), this stage
sentence-chunks + de-noises the doc, embeds sentences and facts with
`text-embedding-3-small` via the LLM proxy, and computes sentence × fact cosine
similarity — both **raw** and a cheap **multi-scale sliding-window** version.
These matrices + per-fact plots are the raw material for the fact-quality
metrics defined in later stages.

## Run

```bash
python -m fact_eval.run \
  --doc   clustering/cluster-collection-512/Cropa/vlm_replaced.md \
  --facts clustering/infographic/out_512/Cropa/both.json \
  --name  Cropa_both
```

Flags: `--min-words` (prose sentence floor; numeric lines exempt),
`--windows 1,2,3,4,5` (sliding-window sizes), `--model`, `--no-plots`,
`--env-file`, `--cache-dir`, `--out-root`.

## What it does

1. **Chunk + de-noise** (`sentencize.py`): drops headings, images, HTML
   wrappers, code fences, author/affiliation front-matter, URL/email lines and
   short symbol-only fragments; **keeps tables** so numeric facts stay
   groundable. Markdown pipe tables, `[TABLE:]` blocks, and HTML `<table>` rows
   are each linearised to one atomic sentence per data row. Whole tables are
   buffered so a column-header row (detected via a markdown `|---|` separator,
   or a first row whose stub cell is empty / that is digit-free while the body
   has digits) is **prepended to every data row**, making each row
   self-describing — e.g. `Cash and cash equivalents, March 1 2024: $6,254,
   December 1 2023: $7,141`. spaCy rule-based `sentencizer` (no model download).
2. **Embed** (`embed.py`): sentences + facts, batched/retried like
   `baselines/clustering/embedder.py`. **Sentence embeddings are cached** in
   `cache/` keyed on content+model, so a different facts JSON over the same doc
   reuses them with zero API calls. Fact embeddings cached the same way.
3. **Similarity** (`similarity.py`):
   - `raw`: `S[i,j] = cos(sentence_i, fact_j)`.
   - `sliding window`: window vectors built by **mean-pooling cached sentence
     embeddings over each contiguous span (sizes 1..k) and re-normalising** — an
     approximation of the concatenated-span embedding, computed as a 1-D
     convolution over the sentence-embedding sequence, so **no extra API calls**.
     Per fact we keep the single best-supporting span and a per-sentence
     coverage curve. Facts compress info spread over several sentences, so this
     grounds multi-sentence facts that single-sentence max/mean misses.
4. **Plots** (`plots.py`): per-fact curve (raw + coverage + best span) and an
   overview heatmap.

## Run outputs (`runs/<name>/`)

- `sentences.jsonl` — cleaned sentences (`idx, text, kind, source_line`)
- `facts.json` — flattened facts
- `sim_matrix.npz` — `raw`, `coverage`, `sentences`, `facts`
- `sim_matrix.csv` — raw matrix (rows=sentences, cols=facts)
- `fact_grounding_summary.json` — per fact: best sentence + best span + scores
- `plots/fact_NNN.png`, `plots/_heatmap.png`
