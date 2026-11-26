"""Dimensionality reduction for chunk embeddings (UMAP / PCA / t-SNE).

Applies a fresh reducer independently to each embedding matrix
(body, neighborhood, heading), reducing from the original embedding
dimension down to n_components.  The reduction method is selected with
params["method"] ∈ {"umap" (default), "pca", "tsne"}; UMAP is the
production default while PCA and t-SNE are provided for side-by-side
comparison sweeps.

Fitting separately preserves the distinct semantic structure of each
embedding type rather than collapsing them into a shared low-dim space.

Reproducibility note
--------------------
UMAP's random_state seeds the Python-level RNG (kNN graph, spectral init)
but does NOT guarantee bitwise-identical outputs across separate process
invocations because the core SGD runs inside numba's JIT-compiled code
whose floating-point accumulation order varies at the CPU level.

To get stable distance stats across re-runs, reduced embeddings are cached
to disk (reduced_embeddings.npz) and reused whenever the input embeddings
AND the umap hyperparams are unchanged.  The cache is invalidated by a
sha256 of the raw embeddings concatenated with a canonical JSON repr of
the umap params block — any change to either forces a fresh UMAP run.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from umap import UMAP


# ── cache helpers ─────────────────────────────────────────────────────────────

def _cache_key(embs: dict[str, np.ndarray], params: dict) -> str:
    """sha256 of all embedding bytes + canonical umap params JSON."""
    h = hashlib.sha256()
    for key in sorted(embs):
        h.update(embs[key].tobytes())
    h.update(json.dumps(params, sort_keys=True).encode())
    return h.hexdigest()


def _load_cache(
    cache_path: Path, expected_key: str
) -> dict[str, np.ndarray] | None:
    """Return cached embeddings if the key matches, else None."""
    key_path = cache_path.with_suffix(".key")
    if not cache_path.exists() or not key_path.exists():
        return None
    if key_path.read_text().strip() != expected_key:
        return None
    data = np.load(cache_path)
    return {k: data[k] for k in data.files}


def _save_cache(
    reduced: dict[str, np.ndarray], cache_path: Path, key: str
) -> None:
    np.savez_compressed(cache_path, **reduced)
    cache_path.with_suffix(".key").write_text(key)


# ── per-field reducers ──────────────────────────────────────────────────────

def _reduce_umap(field: str, mat: np.ndarray, n_components: int, params: dict) -> np.ndarray:
    n, d = mat.shape
    # UMAP's spectral initialisation requires n_components < N.
    # When that condition isn't met keep the full requested dimensionality
    # and fall back to random init — that is the only thing that breaks.
    n_neighbors = min(params["n_neighbors"], n - 1) if n > 1 else 1
    init   = "random" if n <= n_components else params.get("init", "spectral")
    suffix = " [random init: N≤n_components]" if init == "random" else ""
    print(f"[umap] {field}: ({n}, {d}) → ({n}, {n_components}){suffix}")
    reducer = UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        min_dist=params["min_dist"],
        metric=params["metric"],
        random_state=params["random_state"],
        init=init,
        low_memory=False,
    )
    return reducer.fit_transform(mat).astype(np.float32)


def _reduce_pca(field: str, mat: np.ndarray, n_components: int, params: dict) -> np.ndarray:
    from sklearn.decomposition import PCA
    n, d = mat.shape
    # PCA cannot produce more components than min(N, D).
    k = min(n_components, n, d)
    print(f"[pca] {field}: ({n}, {d}) → ({n}, {k})"
          + ("" if k == n_components else f" [capped from {n_components}: k≤min(N,D)]"))
    out = PCA(n_components=k, random_state=params.get("random_state", 42)).fit_transform(mat)
    return out.astype(np.float32)


def _reduce_tsne(field: str, mat: np.ndarray, n_components: int, params: dict) -> np.ndarray:
    from sklearn.manifold import TSNE
    n, d = mat.shape
    # Barnes-Hut t-SNE only supports n_components ≤ 3; use the exact method above that.
    method = "barnes_hut" if n_components <= 3 else "exact"
    # perplexity must be < n_samples; keep it modest for small clusters.
    perplexity = float(min(params.get("perplexity", 30), max(2, (n - 1) / 3.0)))
    print(f"[tsne] {field}: ({n}, {d}) → ({n}, {n_components}) "
          f"[method={method}, perplexity={perplexity:.1f}]")
    out = TSNE(
        n_components=n_components,
        method=method,
        perplexity=perplexity,
        init="pca",
        random_state=params.get("random_state", 42),
    ).fit_transform(mat)
    return out.astype(np.float32)


def _reduce_none(field: str, mat: np.ndarray, n_components: int, params: dict) -> np.ndarray:
    """Passthrough: no dimensionality reduction — keep the raw embedding dims."""
    n, d = mat.shape
    print(f"[none] {field}: ({n}, {d}) → ({n}, {d}) [no reduction]")
    return mat.astype(np.float32)


_REDUCERS = {"umap": _reduce_umap, "pca": _reduce_pca, "tsne": _reduce_tsne, "none": _reduce_none}


# ── main API ──────────────────────────────────────────────────────────────────

def reduce_embeddings(
    embs: dict[str, np.ndarray],
    params: dict,
    cache_path: Path | None = None,
) -> dict[str, np.ndarray]:
    """Fit a fresh reducer on each embedding matrix and return reduced versions.

    Args:
        embs:        {"body": (N, D), "neighborhood": (N, D), "heading": (N, D)}
        params:      the reduction block from hyperparams.json (the "umap" block).
                     params["method"] selects umap (default) / pca / tsne; all three
                     read n_components, method-specific keys are read only by that path.
        cache_path:  if given, load from / save to this .npz path to avoid
                     UMAP's numba non-determinism across re-runs.  The cache key
                     hashes the full params block, so changing method or
                     n_components invalidates it automatically.

    Returns:
        Same keys, each matrix reduced to (N, n_components).
    """
    n_components = params["n_components"]
    method       = params.get("method", "umap").lower()
    if method not in _REDUCERS:
        raise ValueError(f"unknown reduction method {method!r}; expected one of {list(_REDUCERS)}")
    reduce_one = _REDUCERS[method]

    # Check cache first
    if cache_path is not None:
        key = _cache_key(embs, params)
        cached = _load_cache(cache_path, key)
        if cached is not None:
            shapes = {k: cached[k].shape for k in cached}
            print(f"[{method}] cache hit — reusing {cache_path.name} {shapes}")
            return cached
    else:
        key = None

    out: dict[str, np.ndarray] = {}
    for field, mat in embs.items():
        out[field] = reduce_one(field, mat, n_components, params)

    if cache_path is not None and key is not None:
        _save_cache(out, cache_path, key)
        print(f"[{method}] saved to cache → {cache_path.name}")

    return out


def save_reduced(reduced: dict[str, np.ndarray], out_path: Path) -> Path:
    np.savez_compressed(out_path, **reduced)
    return out_path
