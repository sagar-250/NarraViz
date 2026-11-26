"""Embed sentences + facts with text-embedding-3-small via the LLM proxy.

Sentence embeddings are the expensive, reusable artefact: they depend only on
the (cleaned) sentence texts and the model, never on which facts JSON we score.
So they are cached in a shared cache dir keyed on a content hash — different
fact JSONs run against the same document reuse them with no API calls. Fact
embeddings are cached the same way (keyed on the fact texts) but are cheap.

Batching + retry + empty-string handling mirror baselines/clustering/embedder.py:
the proxy stalls on oversized requests, so batches are capped by item count and
an approximate character budget.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

BATCH_SIZE = 64
MAX_BATCH_CHARS = 100_000


def content_hash(texts: list[str], model: str) -> str:
    h = hashlib.sha256()
    for t in texts:
        h.update(t.encode("utf-8"))
        h.update(b"\x00")
    h.update(model.encode("utf-8"))
    return h.hexdigest()


def _batch_indices(texts: list[str]):
    start, n = 0, len(texts)
    while start < n:
        end, chars = start, 0
        while end < n and (end - start) < BATCH_SIZE:
            tlen = len(texts[end]) or 1
            if end > start and chars + tlen > MAX_BATCH_CHARS:
                break
            chars += tlen
            end += 1
        yield start, end
        start = end


@retry(wait=wait_random_exponential(multiplier=1, max=120),
       stop=stop_after_attempt(10), reraise=True)
def _embed_batch(client: OpenAI, texts: list[str], model: str, session_id: str) -> np.ndarray:
    safe = [t if t.strip() else " " for t in texts]
    resp = client.embeddings.create(
        model=model,
        input=safe,
        extra_body={"metadata": {"tags": [
            "is_multimodal:false",
            "task_name:fact_eval_embedding",
            f"session_id:{session_id}",
        ]}},
    )
    return np.array([d.embedding for d in resp.data], dtype=np.float32)


def _embed_texts(client: OpenAI, texts: list[str], model: str, session_id: str) -> np.ndarray:
    if not texts:
        return np.zeros((0, 1), dtype=np.float32)
    out = None
    done = 0
    for start, end in _batch_indices(texts):
        vecs = _embed_batch(client, texts[start:end], model, session_id)
        if out is None:
            out = np.zeros((len(texts), vecs.shape[1]), dtype=np.float32)
        out[start:end] = vecs
        done = end
        print(f"[embed]   {done}/{len(texts)}", end="\r", flush=True)
    print()
    return out


def embed_cached(
    client: OpenAI,
    texts: list[str],
    model: str,
    session_id: str,
    cache_dir: Path,
    tag: str,
) -> np.ndarray:
    """Embed `texts`, caching under cache_dir/{tag}_{hash}.npz."""
    key = content_hash(texts, model)
    cache_path = cache_dir / f"{tag}_{key[:16]}.npz"
    if cache_path.exists():
        data = np.load(cache_path)
        # guard against a hash prefix collision by re-checking stored count
        emb = data["emb"]
        if emb.shape[0] == len(texts):
            print(f"[embed] cache hit — {cache_path.name} {emb.shape}")
            return emb
    emb = _embed_texts(client, texts, model, session_id)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, emb=emb)
    (cache_dir / f"{tag}_{key[:16]}.json").write_text(
        json.dumps({"model": model, "n": len(texts), "hash": key}, indent=2)
    )
    print(f"[embed] saved → {cache_path.name} {emb.shape}")
    return emb
