"""Embed chunk fields with text-embedding-3-large (or proxy equivalent).

For each chunk we embed three fields:
  * text               -> body_emb
  * neighborhood_text  -> neighborhood_emb
  * heading            -> heading_emb

Empty strings are replaced with a single space before sending (the API rejects
empty inputs). A first-batch probe determines the actual output dimensionality
so the code works with proxy models that differ from the 3072-dim default.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .chunker import Chunk

EMBED_DIM = 3072
BATCH_SIZE = 64
# The embedding proxy silently stalls (no response → timeout) on very large
# requests. Big neighborhood texts can push a 64-item batch past ~130k tokens,
# which hangs; ~60k tokens is reliable. Cap each request by an approximate
# token budget (~4 chars/token) as well as by item count.
MAX_BATCH_CHARS = 100_000


def _batch_indices(texts: list[str]):
    """Yield (start, end) slices so each batch stays under BATCH_SIZE items and
    MAX_BATCH_CHARS characters (a single oversized text still ships alone)."""
    start = 0
    n = len(texts)
    while start < n:
        end = start
        chars = 0
        while end < n and (end - start) < BATCH_SIZE:
            tlen = len(texts[end]) or 1
            if end > start and chars + tlen > MAX_BATCH_CHARS:
                break
            chars += tlen
            end += 1
        yield start, end
        start = end


# ── cache helpers ─────────────────────────────────────────────────────────────
# Embedding the chunks is the single most expensive step (paid OpenAI calls), and
# it depends ONLY on the chunk texts + the embedding model — never on distance
# weights, UMAP params, or clustering config.  We therefore cache the raw
# embeddings keyed on exactly those inputs, mirroring reducer.py's UMAP cache, so
# re-runs that only tweak downstream knobs reuse them instead of re-calling the API.

def _cache_key(chunks: list[Chunk], model: str) -> str:
    """sha256 of every embedded text (body / neighborhood / heading) + model name."""
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.text.encode("utf-8"));              h.update(b"\x00")
        h.update(c.neighborhood_text.encode("utf-8")); h.update(b"\x00")
        h.update(c.heading.encode("utf-8"));           h.update(b"\x01")
    h.update(model.encode("utf-8"))
    return h.hexdigest()


def _load_cache(cache_path: Path, expected_key: str) -> dict[str, np.ndarray] | None:
    """Return cached embeddings if both the .npz and matching .key exist, else None."""
    key_path = cache_path.with_suffix(".key")
    if not cache_path.exists() or not key_path.exists():
        return None
    if key_path.read_text().strip() != expected_key:
        return None
    data = np.load(cache_path)
    return {k: data[k] for k in data.files}


def _save_cache(embs: dict[str, np.ndarray], cache_path: Path, key: str) -> None:
    np.savez_compressed(cache_path, **embs)
    cache_path.with_suffix(".key").write_text(key)


@retry(
    wait=wait_random_exponential(multiplier=1, max=120),
    stop=stop_after_attempt(10),
    reraise=True,
)
def _embed_batch(
    client: OpenAI, texts: list[str], model: str, session_id: str
) -> np.ndarray:
    safe = [t if t.strip() else " " for t in texts]
    resp = client.embeddings.create(
        model=model,
        input=safe,
        extra_body={
            "metadata": {
                "tags": [
                    "is_multimodal:false",
                    "task_name:chunk_embedding",
                    f"session_id:{session_id}",
                ],
            }
        },
    )
    return np.array([d.embedding for d in resp.data], dtype=np.float32)


def embed_texts(
    client: OpenAI, texts: list[str], model: str, session_id: str
) -> np.ndarray:
    if not texts:
        return np.zeros((0, EMBED_DIM), dtype=np.float32)
    out = None
    for start, end in _batch_indices(texts):
        vecs = _embed_batch(client, texts[start:end], model, session_id)
        if out is None:
            out = np.zeros((len(texts), vecs.shape[1]), dtype=np.float32)
        out[start:end] = vecs
    return out


def embed_chunks(
    client: OpenAI,
    chunks: list[Chunk],
    model: str,
    session_id: str,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Embed body, neighborhood, and heading for every chunk.

    Args:
        client, model, session_id: API config.
        cache_path: if given, load from / save to this .npz (with a sibling .key)
                    to skip the paid API calls when the chunk texts + model are
                    unchanged.  The key is invalidated automatically if any chunk
                    text or the model changes; downstream knobs (distance weights,
                    UMAP params, clustering config) never invalidate it.

    Returns {"body": (N,D), "neighborhood": (N,D), "heading": (N,D)}.
    """
    if cache_path is not None:
        key    = _cache_key(chunks, model)
        cached = _load_cache(cache_path, key)
        if cached is not None:
            shapes = {k: cached[k].shape for k in cached}
            print(f"[embed] cache hit — reusing {cache_path.name} {shapes}")
            return cached
    else:
        key = None

    body  = embed_texts(client, [c.text for c in chunks], model, session_id)
    neigh = embed_texts(client, [c.neighborhood_text for c in chunks], model, session_id)
    head  = embed_texts(client, [c.heading for c in chunks], model, session_id)
    out   = {"body": body, "neighborhood": neigh, "heading": head}

    if cache_path is not None and key is not None:
        _save_cache(out, cache_path, key)
        print(f"[embed] saved to cache → {cache_path.name}")
    return out


def save_embeddings(embs: dict[str, np.ndarray], out_path: Path) -> Path:
    np.savez_compressed(out_path, **embs)
    return out_path


def save_chunks_with_embeddings_jsonl(
    chunks: list[Chunk], embs: dict[str, np.ndarray], out_path: Path
) -> Path:
    """One JSON object per line: chunk fields + body/neighborhood/heading embeddings."""
    with out_path.open("w", encoding="utf-8") as f:
        for i, c in enumerate(chunks):
            rec = asdict(c)
            rec["body_emb"]         = embs["body"][i].tolist()
            rec["neighborhood_emb"] = embs["neighborhood"][i].tolist()
            rec["heading_emb"]      = embs["heading"][i].tolist()
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path
