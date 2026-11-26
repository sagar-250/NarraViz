# GPU-cloud handoff

What to copy to a fresh GPU box, which models it pulls, and the dependencies
each one needs. See `CLAUDE.md` for the repo overview and
`PIPELINE_AND_ICONS.md` for how the pipeline and the icon-generation methods
fit together.

## Layout (preserve this relative to repo root)

Lots of scripts locate siblings via `Path(__file__).parent.parent[.parent]`,
so keep this relative layout intact when copying a subset:

```
<repo root>/
├── run_lightweight_pipeline.py        # end-to-end (schnell preloaded in background)
├── run_lightweight_pipeline_fast.py   # end-to-end fast path (Klein9B preloaded up front)
├── standalone_gated_schnell_icons.py  # single-file gated-attention icon grid (FLUX.1-schnell)
├── standalone_gated_klein_icons.py    # single-file gated-attention icon grid (FLUX.2-klein)
├── llm_client.py                      # shared OpenAI-compatible client (proxy)
├── infograph_plan_v3.json             # per-card facts, read by card_facts.load_card_facts()
├── .env                               # create from .env.example -- NOT included (has your key)
├── .hf_cache/                         # local HF snapshot of FLUX.1-schnell (see "Models" below)
├── fonts/                             # PlayfairDisplay-var.ttf (header), OpenSans-var.ttf (body)
├── backgrounds/gptimage_variants/…    # pick_background.py's contact sheet + the 20 bg images
├── infographic_pipeline/              # docs -> cluster -> facts (CPU/LLM only, no GPU)
└── template/
    ├── common/   # generate_icons_04_schnell.py (CUDA), generate_icons_mflux.py (Mac-only, skip),
    │             # generate_chart.py, pick_background.py, accent_color.py, card_facts.py,
    │             # spoke_palette.py, render_text_*.py, etc.
    ├── hub/  timeline/  comparison/  dashboard/  hero/  seq/   # the six templates
```

## What actually needs the GPU

**Only icon (and optional background) generation.** Everything else — geometry,
compositing, chart rendering, text rendering, clustering, extraction — is plain
CPU/PIL/matplotlib/LLM-proxy work and runs anywhere.

The GPU entry points are:
- `template/common/generate_icons_04_schnell.py` — batched icon generator
  (`diffusers.FluxPipeline`, FLUX.1-schnell). Used in every template's
  `generate_card_full.py` Stage 2 and by `--icon-backend cuda`.
- `standalone_gated_{schnell,klein}_icons.py` — single-file gated-attention grid
  generators (copy one file to the box, run directly).
- Optional Klein backgrounds under `--bg diffuse` (`template/*/generate_background_klein.py`).

`generate_icons_mflux.py` is the Mac/MLX equivalent (`mflux-generate` CLI) — kept
for reference/diffing, **not** runnable on a CUDA box.

---

## Models

### Diffusion models (run locally on the GPU, pulled from Hugging Face)

| Model (HF repo) | Used by | Notes |
|-----------------|---------|-------|
| `black-forest-labs/FLUX.1-schnell` | `generate_icons_04_schnell.py` (default icon gen); `standalone_gated_schnell_icons.py` | 4-step distilled, `torch_dtype=bfloat16`, 448×448, `guidance_scale=0.0`. **Preloaded** by `run_lightweight_pipeline.py`. **Gated repo on this box** — see load note below. |
| `black-forest-labs/FLUX.2-klein-9B` | `standalone_gated_klein_icons.py` (`MODEL_ID_DEFAULT`); `--bg diffuse` backgrounds; `run_lightweight_pipeline_fast.py` (preloaded up front) | **Gated HF repo — needs `HF_TOKEN` / `huggingface-cli login`.** Qwen3 text encoder (chat-template, hidden layers 9/18/27 → 7680-dim), **no** CLIP pooled embedding, step-distilled (`guidance_scale` ignored). Requires `diffusers==0.39.0`. |
| `black-forest-labs/FLUX.2-klein-4B` | alternate `--model-id` (the `klein4b` output tag); some `experiments/` scripts | Smaller Klein sibling, same family/deps as 9B. |

**FLUX.1-schnell load quirk (important):** on this box the repo is gated —
`from_pretrained(repo_id)` 401s even with a token, and offline / `local_files_only`
both fail. The only thing that works is pointing `from_pretrained` at a
fully-downloaded local **snapshot folder**. `_resolve_model()` in
`generate_icons_04_schnell.py` searches, in order, repo-root `.hf_cache/` (the
known-good copy) then `$HF_HOME`, and falls back to the bare repo id on boxes
that can fetch from HF. **Copy `.hf_cache/` along with the code**, or make sure
the box can download the model.

### Hosted models (via the LiteLLM proxy — NOT local GPU)

These go through `llm_client.py` / the proxy and need `.env`
(`LITELLM_API_KEY`/`OPENAI_API_KEY` + `OPENAI_ENDPOINT`). They do not run on the
GPU:

| Model | Role | Where |
|-------|------|-------|
| `gpt-5.2` | main chat: extraction, content-fill, layout design | `llm_client._DEFAULT_MODEL`, `settings.CHAT_MODEL` |
| `gpt-4.1-nano` | fast query gen / per-card fill | `settings.QUERY_MODEL`, `FILL_MODEL_DEFAULT` in the `*_full` drivers |
| `gpt-4o` | vision/VLM: cluster captioning, `pick_background.py` | `llm_client._VISION_MODEL` / `OPENAI_VLM_MODEL` |
| `text-embedding-3-large` | clustering + extraction embeddings (one shared space) | `settings.EMBED_MODEL` (`OPENAI_EMBEDDING_MODEL`; `.env.example` ships `-3-small`) |
| `gpt-image-2` | design-stage card images (Path 1); timeline ribbon-variant assets | `layout_designer.IMAGE_MODEL`, `template/timeline/generate_ribbon_variants.py` |

Icon generation itself makes **no** proxy call — it only reads a filled boxes
JSON — so icon-gen alone works without `.env` if you already have that JSON.

---

## Dependencies

`requirements.txt` (CPU core + proxy access + the GPU diffusion stack):

```
# Core — geometry / compositing / rendering / charts (CPU)
Pillow
matplotlib
numpy

# Proxy access (llm_client.py, fill_*_content.py, pick_background.py) +
# orchestrators reading infographic_pipeline/.env via dotenv
openai
python-dotenv

# Diffusion icon/background generation (GPU)
torch                 # install the CUDA build that matches the box's driver
diffusers             # unpinned for schnell (>=0.31); pin ==0.39.0 by hand for Klein
transformers          # text encoders: T5 (FLUX.1-schnell), Qwen3 (FLUX.2-klein)
accelerate
safetensors
sentencepiece
protobuf
```

### Version-sensitive pins (diffusion)

`requirements.txt` leaves `diffusers` unpinned, but the two backbones disagree —
install for whichever you actually run:

- **FLUX.1-schnell** (default icons): `diffusers>=0.31`, `transformers` +
  `accelerate` + `sentencepiece`. `torch` in bf16 on CUDA.
- **FLUX.2-klein-9B / 4B**: **`diffusers==0.39.0`** (the gated-attention Klein
  script is written against this API), plus `protobuf` and a `transformers` new
  enough to provide the **Qwen3** text encoder. Requires `HF_TOKEN` (gated repo).

The single-file standalone scripts restate their own install lines in their
docstrings:
- `standalone_gated_schnell_icons.py`: `torch`, `diffusers>=0.31`, `transformers`,
  `accelerate`, `sentencepiece`, `pillow`, `numpy`.
- `standalone_gated_klein_icons.py`: `torch`, `diffusers==0.39.0`, `transformers`,
  `accelerate`, `sentencepiece`, `protobuf`, `pillow`, `numpy` + `huggingface-cli login`.

---

## Setup on the GPU box

```bash
pip install -r requirements.txt
# if you will run the FLUX.2-klein path, pin diffusers and log in:
pip install "diffusers==0.39.0"
huggingface-cli login           # or: export HF_TOKEN=...   (Klein is a gated repo)

cp .env.example .env            # fill LITELLM_API_KEY (or OPENAI_API_KEY) + OPENAI_ENDPOINT
```

Make sure `.hf_cache/` (the FLUX.1-schnell snapshot) came along, or that the box
can download the model — see the load quirk above.

## Running a stage remotely

Batched icons for one card (default schnell path):

```bash
cd template/comparison
python3 ../common/generate_icons_04_schnell.py \
    --boxes card_90_comparison_boxes_filled.json \
    --out-dir ../../icons --card-id 90
```

Single-pass gated-attention grid (copy just the one file):

```bash
python3 standalone_gated_schnell_icons.py --icons icons.json --out out/icons --mode bettermask --steps 4
python3 standalone_gated_klein_icons.py   --icons icons.json --out out/icons --mode bettermask --steps 4
```

Full end-to-end on the box:

```bash
python3 run_lightweight_pipeline.py \
    --input data/markdown --output-dir infographic_pipeline/runs/<set> \
    --run-rel clustering/hdbscan/mcs5_ms3.json --skip-clustering \
    --facts-index 1 --design confetti_sparkle --color navy
```

Then the composite/render stages are plain PIL and can run anywhere (copy
`icons/card_<id>_*.png` back to the Mac, or finish on the box).

## Not included (secrets / regeneratable)

- `.env` (your real key — use `.env.example`)
- `**/__pycache__`, `*.pyc`
- `wireframes/` previews and `card_*_final*.png` renders (regeneratable output)
