# End-to-End Pipeline & Icon-Generation Methods

A map of how a finished infographic card is produced end to end, and the three
different ways icons get generated (batched text2img, single-pass **gated
attention**, and sequential). Read alongside `CLAUDE.md` (repo overview) and
`README_GPU_HANDOFF.md` (what to copy to a fresh GPU box).

---

## 1. The two halves

The repo is two related-but-separable systems:

1. **`infographic_pipeline/`** — raw docs → topic clustering → grounded fact
   extraction → per-card fact sheet. Pure CPU/LLM (no GPU).
2. **Top-level `template/` pipelines** — one card's facts → a finished PNG:
   LLM content-fill → background → **icon generation (the only GPU-bound step)**
   → composite → text render. Seven templates: `hub`, `timeline`, `comparison`,
   `dashboard`, `hero`, `seq`, `tree`.

The two top-level orchestrators chain both halves in one process.

---

## 2. End-to-end orchestrators

### `run_lightweight_pipeline.py` (normal)

Clustering + extraction → render the **whole deck** (a `hero` cover plus every
content card extraction produced) → ship the finished PNGs into
`<output-dir>/render/` as clean `card_<NN>_<template>.png`.

Each card renders as **its own subprocess** calling that template's
`generate_card_full.py`. With multiple visible GPUs the cards render
**concurrently, one per GPU** (round-robin via `CUDA_VISIBLE_DEVICES`); a single
GPU renders them sequentially. `--gpus` overrides the detected count.

    clustering (subprocess, CPU/VLM) + extraction (in-process, LLM)
                      │  (writes <run>_facts.json, ≤5 content cards)
                      ▼
    jobs = [ hero cover ] + [ every content card ]
                      ▼
    _render_jobs(): subprocess per card, min(gpus, n_cards) at a time,
    each pinned to one GPU → template/<t>/generate_card_full.py
                      ▼
    copy each card_<NN>_<t>_final_full_*.png → <output-dir>/render/


Key points:
- Each card subprocess preloads **FLUX.1-schnell** onto its pinned GPU — the only
  GPU model the default path loads. A subprocess per card is required anyway:
  every template ships a module literally named `generate_card_full`, so
  importing several in one process would collide in `sys.modules`, and a separate
  process is what lets each card pin its own CUDA device.
- Template is chosen by extraction — `hub`/`comparison`/`timeline`/`dashboard`/
  `seq`/`tree` (its `CARD_TEMPLATES` vocabulary). `hero` is the deck cover and is
  never auto-picked; the orchestrator always renders exactly one hero cover as
  the first job (source card via `--hero-index`).
- The default is a **plain white canvas + schnell icons/decor, no FLUX.2-klein
  background** (`--bg blank`); pass `--bg diffuse` for the old Klein9B path. The
  `klein9b` that still appears in some *output* filenames (e.g.
  `card_00_hero_final_full_klein9b_blank.png`) is a legacy tag, not a model load.


### `run_lightweight_pipeline_fast.py` (fast)

A separate, parallel path that trades grounding for latency. Differences live in
`infographic_pipeline.run_pipeline_fast` / `extraction.run_fast` /
`extraction.planner_fast`:

1. One LLM call designs each card **and** picks its template in the same call
   (no second template-selection call).
2. RAG cluster-first retrieval hands the retrieved chunks straight to the
   template as the card's facts (one fact per chunk, verbatim) — **no** separate
   atomic-fact extraction, grounding filter, or cross-card dedup.

It also loads **FLUX.1-schnell up front** (a fresh process always pays the full
`.to("cuda")` cost; there's no prior-process GPU state to reuse, so it just pays
it before the latency clock starts). The single-card driver runs in-process and
reuses that same schnell singleton — every template renders on the white-canvas
schnell path, so no Klein9B is loaded here.

---

## 3. Per-card template pipeline

Each template has a `generate_card_full.py` with a 3-stage design
(concurrency squeezes the independent work together):

- **Stage 1 (concurrent):** LLM content-fill **and** background generation. Under
  the default `--bg blank` the background is just a white canvas; under `--bg
  diffuse` it's a Klein9B diffusion against a union ("superset") content mask.
- **Stage 2 (concurrent, same loaded pipe):** **batched icon-gen** on the GPU,
  plus text-render (and chart-render, where the template has a chart) in a forked
  `ProcessPoolExecutor` (a process, not a thread — a GIL-holding icon loop was
  found to starve a threaded text-render). **All seven templates render text
  concurrently with icon-gen:** hub/comparison/timeline/hero/seq/tree draw text
  onto the (bg + any pre-baked bands/panels) canvas first, then composite icons
  on top ("order-swap"); dashboard renders its non-fill text via a safe-overlay
  in Stage 2 and only the banner/badge text (which sits on opaque fills) in
  Stage 3. See `template/<t>/generate_card_full.py` ~Stage 2.
- **Stage 3:** composite — paste the ribbon/asset, icons, chart, and translucent
  decor **on top of** the text canvas; draw connectors/arrows. Anything opaque
  that sits *behind* text (closing/banner panels, colored bands) is baked onto
  the bg **before** Stage 2's text-render, never drawn here.

There is also the older multi-stage `run_<template>_pipeline.py --stage ...`
flow (geometry → preview → fill → background → icon-jobs → composite → render),
whose `--icon-backend` flag selects *where* icons come from (see §4.4).

The concurrency inside these stages — what runs in parallel and how — is
detailed in §7.

---

## 4. Icon-generation methods

Icons are the **only GPU-bound step**. There are three distinct generation
strategies in the repo.

### 4.1 Batched independent text2img — the production default

File: `template/common/generate_icons_04_schnell.py`
(used directly in every template's `generate_card_full.py` Stage 2, and
by `run_<template>_pipeline.py --icon-backend cuda`).

Every `type == "icon"` box in the filled JSON becomes one prompt; all N prompts
go into **one batched call**:

```python
images = pipe(prompt=[p0, p1, ...],           # N prompts, one call
              height=448, width=448,           # GEN_RES, each icon independent
              num_inference_steps=4,           # schnell is 4-step distilled
              guidance_scale=0.0,
              generator=[gen_i, ...]).images    # per-icon seed = SEED + i
```

- Each icon is its **own independent latent** in the batch dimension — this is
  "batched," not "one shared canvas."
- Output is a small centered object on a plain white background, later keyed and
  pasted. Prompt style is picked per-role (`STYLE` / `TIMELINE_LINE_STYLE` /
  `RICH_CIRCULAR_STYLE`) in `prompt_for()`.
- Icons are keyed by their stable `role` field, so re-running content-fill with
  different wording never breaks filenames (`card_<id>_<role>.png`).
- The pipeline is a lazy singleton with `preload_async()` / `get_pipeline()`.
  `get_pipeline()` retries the load **synchronously once** if a background load
  failed — loading two big diffusers pipelines concurrently in threads can trip
  `Cannot copy out of meta tensor`, so this guarantees callers never get a
  `None` pipe.

Wide "decor" scene illustrations (top-right / banner bookends) are a **separate,
sequential** call on the same pipe (see `generate_decor` / `generate_card_decor`)
— they can't join the square icon batch (different aspect) and two concurrent
`pipe(...)` calls on one diffusers pipeline are unsafe, so they run right after
the batch while text/chart render underneath.

### 4.2 Single-pass **gated attention** grid — the batched-in-one-forward-pass method

Files: `standalone_gated_schnell_icons.py` (FLUX.1-schnell) and
`standalone_gated_klein_icons.py` (FLUX.2-klein). Intentionally self-contained,
single-file, no project imports — copy one file to a GPU box and run it.

Instead of N independent latents, **all N icons are tiled onto ONE grid canvas
and generated in a single forward pass**, each icon confined to its own cell.
This is what makes multi-icon generation cheap: one denoise, not N.

Two mechanisms cooperate to keep icons in their cells:

1. **Per-region additive attention bias** (`build_attention_bias`,
   `region_membership`, `GateConfig`). Each icon's prompt tokens get a spatial
   weight map `w_r(cell) ∈ [0,1]` (1 inside its box, decaying outside —
   Poisson/gaussian/linear/hard). The bias:
   - penalizes a region's text tokens attending to image cells **outside** its
     box (`floor * (1 - w)`),
   - hard-blocks one icon's prompt tokens from attending to another icon's
     tokens (`cross_region_text_bias`),
   - optionally confines in-icon image cells from attending outside
     (`image_image_gate`),
   - gives the global whitespace "background" region the partition-of-unity
     complement so it fills the gutters.
2. **RePaint-style latent freeze** (optional, `make_freeze_callback`): every
   denoising step re-asserts a known white latent `x0`, weighted per-token by a
   feathered "preserve" mask, so areas outside the icons stay white.

**Modes (`--mode`):**

| mode | what it does |
|------|--------------|
| `bettermask` (default) | gated attention **+** feathered latent-freeze over nearly the full cell — icon is *centered* by attention, not hard-clamped/cropped |
| `nomask` | gated attention only, no latent freeze |
| `boundary` | latent freeze only on a thin frame at each cell edge (`--boundary-px`); interior fully free, so icons are never clipped |

**Grid geometry:** N icons → `ceil(sqrt(N))` cols; each `--cell` px (default 448)
on a `cell + --gutter` pitch. The gutter is guaranteed dead space (outside every
region box, frozen white + attention-blocked) that an overflowing icon can bleed
into instead of clipping at a hard crop line. Canvas must stay divisible by 16
(one FLUX image token = 16×16 px).

**Glitch detection + retry:** each cell is checked for three failure signatures
— near-total flat fill (`interior_ink_fraction` too high), a solid blob filling
its own bbox (`bbox_fill_ratio` too high), or an empty cell (coverage too low).
Any bad cell triggers a whole-grid reseed (`--max-retries`, `--retry-seed-stride`);
only the now-clean cells are spliced back in.

**Post-process:** `key_white` (luminance → alpha) → `trim` → RGBA icon; also
saves the debug grid, raw cell crops, and a `timing.json`.

**schnell vs klein** (same grid/gating/retry design, different backbone):
- schnell: T5 tokens + CLIP pooled embedding; standard FLUX.1.
- klein: Qwen3 text encoder (chat-template, layers 9/18/27 → 7680-dim), **no**
  CLIP pooled embedding, per-region text RoPE ids reset to 0 (monkey-patched
  `_prepare_text_ids`), `guidance_scale` ignored (step-distilled). Needs
  `diffusers==0.39.0` and an HF token (FLUX.2-klein-9B is gated).

### 4.3 Sequential (one call per icon)

The naive one-at-a-time loop, used on Mac where there's no CUDA/diffusers:

- `template/common/generate_icons_mflux.py` — shells out to `mflux-generate
  --model schnell` **once per icon** (seed `SEED + i`). Kept for
  reference/parity with the CUDA path; **not** runnable on the GPU box.
- The decor illustrations in §4.1 are also generated sequentially (a separate
  call after the icon batch).

Sequential is the simplest and slowest; the batched (§4.1) and gated
single-pass (§4.2) methods exist to avoid paying N independent denoises.

### 4.4 Backends (`run_<template>_pipeline.py --icon-backend`)

| backend | behavior |
|---------|----------|
| `handoff` (default) | dump `card_<id>_icon_jobs.json` + print the exact command to run `generate_icons_04_schnell.py` on a separate GPU box, then copy `icons/card_<id>_*.png` back |
| `cuda` | generate in-process via `generate_icons_04_schnell.py` (§4.1) — needs local CUDA |
| `mflux` | generate locally via MLX / `mflux-generate` (§4.3) — Mac only |

---

## 5. Which method runs when

| Entry point | Icon method |
|-------------|-------------|
| `run_lightweight_pipeline.py` → `generate_card_full.py` | §4.1 batched schnell (Stage 2) + sequential decor |
| `run_lightweight_pipeline_fast.py` | §4.1-style batched, on the preloaded **schnell** pipe |
| `run_<template>_pipeline.py --icon-backend cuda` | §4.1 batched schnell |
| `run_<template>_pipeline.py --icon-backend handoff` | §4.1 batched, but run manually on the GPU box |
| `run_<template>_pipeline.py --icon-backend mflux` | §4.3 sequential (Mac) |
| `standalone_gated_{schnell,klein}_icons.py` | §4.2 single-pass gated-attention grid |

---

## 6. Model / environment notes

- **FLUX.1-schnell is a gated HF repo on this box.** `from_pretrained(repo_id)`
  401s even with a token, and offline/`local_files_only` both fail; the only
  thing that works is pointing `from_pretrained` at a fully-downloaded local
  snapshot **folder** (repo-root `.hf_cache` first, then `$HF_HOME`). See
  `_resolve_model()` in `generate_icons_04_schnell.py`.
- schnell: 4 inference steps, `guidance_scale=0.0`, 448×448. Do **not** lower
  `max_sequence_length` below the diffusers default (512) to "speed things up" —
  tested and reverted; T5 encoding is sensitive to padding length and icons lose
  detail.
- Everything except icon generation (geometry, fill, compositing, chart/text
  render, clustering, extraction) is plain CPU work — keep it that way when
  adding stages.

---

## 7. Concurrency & parallelism model

The wall-clock savings come from overlapping independent work of **different
resource classes** — network-bound LLM calls, GPU-bound diffusion, and
CPU-bound PIL/matplotlib — so they run at the same time. There are three layers,
and a few things that deliberately must **not** run in parallel.

### 7.1 Orchestrator — subprocess per card, one GPU each

`run_lightweight_pipeline.py` runs clustering (subprocess) + extraction
(in-process), then dispatches **one subprocess per card** via a
`ThreadPoolExecutor` whose workers pull GPU ids from a queue, so each card holds
one GPU (`CUDA_VISIBLE_DEVICES`) for its lifetime. Each subprocess loads its own
FLUX.1-schnell. `>1` GPU → cards render concurrently; 1 GPU → sequentially.

GPU 0:  [ card 0: schnell load → render ][ card 3: ... ]
GPU 1:  [ card 1: schnell load → render ][ card 4: ... ]
GPU 2:  [ card 2: schnell load → render ][ card 5: ... ]


(The single-process background-preload trick still lives in the *per-card*
driver: `preload_async()` kicks the schnell load off at Stage 1 so it overlaps
the LLM content-fill, and `get_pipeline()` joins it at Stage 2.)


### 7.2 Per-card Stage 1 — fill ∥ background (`ThreadPoolExecutor`, 2 workers)

Only under `--bg diffuse`. Thread A = LLM content-fill (network I/O, releases the
GIL while waiting); Thread B = Klein9B background diffusion (GPU, releases the
GIL inside torch/CUDA). Because they're different resource classes, plain
threads overlap fully — no process fork needed. Under the default `--bg blank`
there is no diffusion, so fill runs alone and the background is a white canvas.

```
thread A: [ LLM content-fill (network) .......... ]
thread B: [ Klein9B bg diffusion (GPU) ...... ]
          → both .result() → Stage 2
```

### 7.3 Per-card Stage 2 — icons (GPU, main) ∥ text + chart (`ProcessPoolExecutor`, 2 forked workers)

The batched icon `pipe(...)` call runs on the GPU in the **main** process, while
a `ProcessPoolExecutor` forks two workers for `render_text` and `render_charts`
(pure CPU/PIL/matplotlib).

These are **processes, not threads, on purpose:** the icon-gen loop holds the
GIL, which starved a *threaded* text-render (no real overlap was achieved).
Forking sidesteps the GIL entirely. The wide decor illustration is a second,
**sequential** GPU call right after the icon batch — two concurrent `pipe(...)`
calls on one diffusers pipeline are unsafe — but it still overlaps the
still-running text/chart futures. `.result()` joins everything before Stage 3.

```
main (GPU):  [ batched icons ......... ][ decor (sequential) .... ]
fork proc 1: [ render_text  (CPU/PIL) ........................ ]
fork proc 2: [ render_chart (matplotlib) ........... ]
                                                        → join → Stage 3 composite (serial)
```

Stage 3 (composite: paste ribbon/icons/chart/decor, draw connectors) is a single
serial PIL pass — everything it needs is already produced.

### 7.4 Parallelism *inside* icon generation

- **Batched (§4.1):** N prompts go into one `pipe(prompt=[...])` call, so the N
  icons run in the **batch dimension of a single GPU launch** — not a Python
  loop of N separate calls.
- **Gated grid (§4.2):** all N icons are produced in **one forward pass** over a
  single shared canvas, kept apart by the attention bias + latent freeze.

### 7.5 Ordering constraints — what must NOT run in parallel

- **Two diffusers pipelines loading at once.** Two big pipelines calling
  `.to("cuda")` concurrently trip `NotImplementedError: Cannot copy out of meta
  tensor` (accelerate's meta-device init isn't thread-safe). So the schnell
  preload is kicked off only **after** Klein9B is resident, and `get_pipeline()`
  retries a failed threaded load once **synchronously**. Model *loads* are
  serialized; only *compute* overlaps.
- **Two `pipe(...)` calls on the same pipeline.** Unsafe — that's why the decor
  illustration is generated sequentially after the icon batch (§7.3), not
  concurrently with it.
