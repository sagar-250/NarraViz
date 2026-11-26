# infographic_pipeline

Self-contained, end-to-end pipeline: **raw document(s) → topic clustering → grounded
infographic fact sheet**, plus a **combined no-GT evaluation suite**. Everything is
copied in-tree (no dependence on the surrounding research repo) and driven by the
defaults in `clustering_stage/hyperparams.json` and `extraction/planner.py`'s
`V5_DEFAULT`.

## Layout

```
infographic_pipeline/
  run_pipeline.py          # end-to-end: docs -> cluster -> facts
  config/
    settings.py            # models (chat/embed), paths, default clustering run
  clustering_stage/        # Stage 1 (self-contained copy of the clustering pkg)
    run.py                 # VLM -> chunk -> embed -> reduce -> distance -> cluster
    hyperparams.json       # DEFAULTS for the whole clustering stage
    cluster/ ...           # kmeans/gmm/hdbscan/leiden/spectral/agglomerative + refine
  extraction/              # Stage 2 (the tuned V5 fact planner)
    planner.py             # design cards -> gate clusters -> quality-filter -> facts
    loader.py              # GT-FREE Doc built from the clustering output
    run.py                 # extraction over ONE clustered dir -> fact sheet
    lib/                   # copied support: rankers, affinity, submodular,
                           #   quality (detectors+static_q), llm, config
  design/                  # Stage 3 (fact sheet -> image prompts -> images)
    layout_designer.py     # facts -> global style + per-card archetype + image_prompt
    layout_designer_combined.py  # Path 2: merged extract+design, one call/card off raw chunks
    client.py              # chat_json wrapper over the proxy chat model
    run.py                 # Path 1: fact sheet -> layout_design.json -> gpt-image-2 PNGs
    run_combined.py        # Path 2: clustered dir -> (shared thru chunk assignment) -> merged
  eval/
    clustering_eval.py     # internal metrics (silhouette/DB/CH/intra-inter), no GT
    extraction_eval.py     # intrinsic fact-sheet metrics, no GT
    run_all.py             # ONE command -> both -> eval_results.json
    combined.py            # FULL combined suite: doc->fact (fact_eval, 6 metrics)
                           #   + prompt->image (eval_suite, LLM-judged + bbox) in one run
    derive_facts.py        # LLM: recover expanded NL facts from prompts when no fact sheet
    fact_eval/             # vendored doc->fact suite (verbatim, unchanged metric logic)
    eval_suite/            # vendored prompt->image suite (verbatim, unchanged metric logic)
```

## Run it

```bash
# credentials: repo-root .env (or gt_extraction/.env.gt) with OPENAI_API_KEY,
# OPENAI_ENDPOINT, OPENAI_EMBEDDING_MODEL, OPENAI_VLM_MODEL. The extraction query
# embeddings use OPENAI_EMBEDDING_MODEL so they share the clustering embedding space.

# full pipeline (one document or a folder of .md)
python -m infographic_pipeline.run_pipeline \
    --input path/to/docs/ --output-dir runs/mydoc [--skip-vlm] [--refine] [--card-specific]
#   -> runs/mydoc/cluster/   (clustering artifacts)
#   -> runs/mydoc/facts/     (<name>_facts.json/.md + <name>_retrieval.json)

# extraction only, over an existing clustering output
python -m infographic_pipeline.extraction.run --clustered-dir runs/mydoc/cluster --out runs/mydoc/facts

# Stage 3 — Path 1 (DEFAULT, separate): fact sheet -> layout image prompts -> images
python -m infographic_pipeline.design.run \
    --facts-json runs/mydoc/facts/mydoc_facts.json --out-dir runs/mydoc/design
#   -> runs/mydoc/design/layout_design.json, image_prompts.json, card_00.png .. card_NN.png
#   add --skip-render to write prompts only (no image cost); --no-hero to drop the cover card

# Stage 3 — Path 2 (opt-in, MERGED extract+design): straight from a clustered dir.
# Shares Path 1's flow through chunk assignment, then one call/card off raw chunks.
# Forces per-card chunk differentiation (card_specific ON) so cards don't share a pool.
python -m infographic_pipeline.design.run_combined \
    --clustered-dir runs/mydoc/cluster --out-dir runs/mydoc/design_combined
#   -> layout_design_combined.json, image_prompts.json, card_*.png
#   --shared-pool disables differentiation; --skip-render / --no-hero as above

# quick intrinsic evaluation (NO ground truth, no LLM) — one command
python -m infographic_pipeline.eval.run_all --run-dir runs/mydoc

# FULL combined eval suite — doc->fact (6 metrics) + prompt->image (LLM-judged + bbox)
python -m infographic_pipeline.eval.combined \
    --run-dir runs/mydoc \
    --source path/to/source_docs \
    [--variant design|design_combined] [--set-name NAME] [--skip-image] [--skip-doc]
#   -> runs/mydoc/eval/combined_eval.json  (both suites merged)
#   If the chosen variant has no fact sheet (Path 2), facts are first DERIVED from the
#   layout via one LLM call (expanded natural-language points) -> eval/derived_facts.json.
#   doc->fact = vendored fact_eval eval_all (coverage/diversity/importance/faithfulness/
#   coherence/redundancy). prompt->image = vendored eval_suite (LLM-judged always; the
#   bbox metrics are skipped gracefully unless `textstat` + tesseract + GEMINI_API_KEY
#   are available). Neither suite's metric logic is modified.
```

## Stages

**Stage 1 — clustering** (`clustering_stage/run.py`): image captioning (VLM), section-
aware chunking, embeddings (`OPENAI_EMBEDDING_MODEL`), UMAP reduction, 5 similarity
matrices, and 6 clustering algorithms; optional LLM-free refinement. Writes
`chunks.json`, `embeddings.npz`, and `clustering/<algo>/<variant>.json` (+ metrics).

**Stage 2 — extraction** (`extraction/`): the best method from the research phase
(see the planner notes). Per doc: design ≤5 infographic cards from LexRank cluster
briefs; gate clusters (doc-level, top-25); quality-filter chunks within each cluster
(`static_q`, per-cluster fractional budget, MMR off); extract exactly 10 grounded
facts per card (each with `source_chunk_ids`); deterministic grounding + cross-card
dedup. Output matches the reference fact-sheet schema (`infographics[].facts[]`).
`--card-specific` blends each card's query relevance so prompts get differentiated
chunk sets (default off = shared, card-independent pool).

**Combined eval** (`eval/run_all.py`): aggregates clustering internal metrics and
extraction intrinsic metrics (fact count + per-card evenness, grounding rate, chunks/
card, clusters covered) into one report + `eval_results.json`. **Excludes jury-GT
comparison by design**, so it runs on brand-new documents with no ground truth.

Which clustering run feeds extraction is `--run-rel` (default
`clustering/hdbscan/mcs5_ms3.json`, the hyperparams default).
