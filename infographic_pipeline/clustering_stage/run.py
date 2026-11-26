"""End-to-end clustering pipeline CLI.

Usage:
    python -m clustering.run \\
        --input path/to/folder_of_docs/   # folder: all .md files inside are processed
        --input path/to/document.md       # single file also accepted
        --output-dir path/to/output \\
        [--hyperparams path/to/hyperparams.json] \\
        [--skip-vlm] \\
        [--vlm-workers 8] \\
        [--env-file .env]

Steps:
    1/8  VLM       replace image blocks with dense captions (per document)
    2/8  Chunk     section-aware markdown chunking; chunks tagged with doc_id
    3/8  Embed     OpenAI text-embedding-3-large (3072 dims) over all chunks
    4/8  UMAP      reduce each embedding matrix to 64 dims
    5/8  Distance  5 similarity matrices (body / neighborhood / heading /
                   position / tfidf) + combined; print per-metric stats
    6/8  Cluster   KMeans / GMM / HDBSCAN / Leiden / Spectral / Agglomerative
    7/8  Extract   LexRank+MMR and DivRank on every community
    8/8  Save      write all_clusters.json + per-variant JSON files
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from . import vlm, chunker, embedder, reducer, distance, metrics as metrics_module
from .cluster import run_all as cluster_run_all
from .cluster.base import ClusterResult
from .cluster import refine as refine_mod
from . import extractor, writer


# ── config loading ─────────────────────────────────────────────────────────────

@dataclass
class ApiConfig:
    api_key:         str
    endpoint:        str
    vlm_model:       str
    embedding_model: str


def _load_config(start_dir: Path, explicit_env: Path | None = None) -> ApiConfig:
    """Search for a .env file, load it, validate required vars.

    Search order:
      1. --env-file (if given)
      2. start_dir and each of its parents
      3. the clustering/ package root (so a single .env there always works)
    """
    pkg_root  = Path(__file__).resolve().parent
    candidates: list[Path] = []
    if explicit_env is not None:
        candidates.append(explicit_env)
    candidates.extend(d / ".env" for d in [start_dir, *start_dir.parents])
    candidates.append(pkg_root / ".env")
    candidates.append(pkg_root.parent / ".env")   # baselines/.env fallback

    seen: set[Path] = set()
    loaded_from: Path | None = None
    for env_path in candidates:
        resolved = env_path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.exists():
            load_dotenv(resolved)
            loaded_from = resolved
            break

    if loaded_from:
        print(f"[init] loaded env from {loaded_from}")

    required = {
        "OPENAI_API_KEY":         os.environ.get("OPENAI_API_KEY"),
        "OPENAI_ENDPOINT":        os.environ.get("OPENAI_ENDPOINT"),
        "OPENAI_VLM_MODEL":       os.environ.get("OPENAI_VLM_MODEL"),
        "OPENAI_EMBEDDING_MODEL": os.environ.get("OPENAI_EMBEDDING_MODEL"),
    }
    missing = [n for n, v in required.items() if not v]
    if missing:
        searched = "\n  ".join(str(p) for p in seen)
        sys.exit(
            "Missing required env vars: " + ", ".join(missing) + ".\n"
            "Searched for .env at:\n  " + searched + "\n"
            "Put them in baselines/.env, pass --env-file PATH, "
            "or export them in your shell."
        )
    return ApiConfig(
        api_key=required["OPENAI_API_KEY"],
        endpoint=required["OPENAI_ENDPOINT"],
        vlm_model=required["OPENAI_VLM_MODEL"],
        embedding_model=required["OPENAI_EMBEDDING_MODEL"],
    )


# ── document discovery ─────────────────────────────────────────────────────────

def _find_md_files(input_path: Path) -> list[Path]:
    """Return a sorted list of .md files from a file or folder."""
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(input_path.rglob("*.md"))
        if not files:
            sys.exit(f"No .md files found under {input_path}")
        return files
    sys.exit(f"--input does not exist: {input_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def _resolve_refine_targets(args, algo_results) -> list[tuple[str, str]]:
    """Return [(algo, variant_stem), ...] to refine."""
    targets: list[tuple[str, str]] = []
    if args.refine_all:
        for algo, results in algo_results.items():
            for r in results:
                targets.append((algo, writer.variant_filename(r).replace(".json", "")))
        return targets
    for tok in str(args.refine_targets).split(","):
        tok = tok.strip()
        if not tok:
            continue
        algo, _, variant = tok.partition(":")
        targets.append((algo.strip(), variant.strip()))
    return targets


def _apply_refinement(args, hp, out_dir, algo_results, reduced, sim_matrices,
                      all_chunks, combined_sim, combined_dist, feature_mat, ex_params):
    """Step 9 — LLM-free refinement of selected (algo, variant) targets.

    Writes refined results in the SAME layout as a normal algorithm so the
    existing eval pipeline can judge them directly:
        clustering/{algo}_refined/{variant}.json   (labels + communities)
        extraction/{algo}_refined/{variant}.json   (re-run extractor)
        clustering/{algo}_refined/{variant}_metrics.json
        refinement/{algo}/{variant}.json            (actions/merges/audit/guard)
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    refine_cfg = hp.get("refinement", {})
    reduced_views = {k: reduced[k] for k in ("body", "neighborhood", "heading") if k in reduced}

    # c-TF-IDF vocabulary (LLM-free representative terms); same params as distance.py
    tp = hp.get("tfidf", {})
    vect = TfidfVectorizer(
        ngram_range=tuple(tp.get("ngram_range", [1, 2])), min_df=tp.get("min_df", 1),
        max_df=tp.get("max_df", 0.90), sublinear_tf=tp.get("sublinear_tf", True),
        stop_words=tp.get("stop_words", "english") or None, analyzer="word",
    )
    tfidf_mat = vect.fit_transform([c.text if c.text.strip() else " " for c in all_chunks])
    vocab = vect.get_feature_names_out()

    print("[9/9] Refinement (LLM-free) targets:", _resolve_refine_targets(args, algo_results))
    for algo, variant in _resolve_refine_targets(args, algo_results):
        results = algo_results.get(algo, [])
        orig = next((r for r in results
                     if writer.variant_filename(r).replace(".json", "") == variant), None)
        if orig is None:
            print(f"      ! target {algo}:{variant} not found — skipping")
            continue

        X = refine_mod.select_embedding_space(algo, feature_mat, reduced_views)
        ref = refine_mod.refine_clusters(
            labels=orig.labels, X=X, combined_sim=combined_sim, combined_dist=combined_dist,
            reduced_views=reduced_views, tfidf_mat=tfidf_mat, tfidf_vocab=vocab,
            chunks=all_chunks, cfg=refine_cfg,
        )
        refined_algo = f"{algo}_refined"
        refined = ref.to_cluster_result(refined_algo, {**orig.params, "refined_from": algo})

        # clustering/{algo}_refined/{variant}.json (same schema as a normal variant)
        cdir = out_dir / "clustering" / refined_algo
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / f"{variant}.json").write_text(json.dumps({
            "algorithm": refined_algo, "params": refined.params,
            "n_clusters": refined.n_clusters, "labels": refined.labels,
            "communities": writer._communities_with_text(refined.communities, all_chunks),
        }, indent=2, ensure_ascii=False), encoding="utf-8")

        m = metrics_module.compute_metrics(refined, combined_dist, feature_mat)
        metrics_module.save_metrics(m, cdir, variant)

        # extraction/{algo}_refined/{variant}.json (re-run extractor on refined communities)
        extraction_data = {
            cid: extractor.extract_community(nodes, all_chunks, combined_sim, ex_params)
            for cid, nodes in refined.communities.items()
        }
        edir = out_dir / "extraction" / refined_algo
        edir.mkdir(parents=True, exist_ok=True)
        (edir / f"{variant}.json").write_text(json.dumps({
            "algorithm": refined_algo, "params": refined.params,
            "communities": extraction_data,
        }, indent=2, ensure_ascii=False), encoding="utf-8")

        # refinement/{algo}/{variant}.json (audit + guard panel)
        rdir = out_dir / "refinement" / algo
        rdir.mkdir(parents=True, exist_ok=True)
        report = ref.report()
        report["config"] = refine_cfg
        report["embedding_space"] = "feature_matrix" if algo not in {"leiden", "spectral", "hdbscan"} else "reduced_concat"
        report["n_clusters_before"] = orig.n_clusters
        report["n_clusters_after"] = refined.n_clusters
        (rdir / f"{variant}.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

        gp = ref.guard_panel
        print(f"      {algo}:{variant}  {orig.n_clusters}→{refined.n_clusters} clusters  "
              f"merges={len(ref.merges)} splits={sum(1 for a in ref.actions if a['action']=='SPLIT')} "
              f"over_merge={gp.get('over_merge_flag')}  "
              f"mod {gp['before']['knn_modularity']}→{gp['after']['knn_modularity']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-algorithm text clustering pipeline.")
    ap.add_argument(
        "--input", required=True,
        help="Path to a single .md file or a folder; folders are searched "
             "recursively for all .md files.",
    )
    ap.add_argument("--output-dir",  required=True, help="Directory for all generated artifacts.")
    ap.add_argument(
        "--hyperparams",
        type=Path,
        default=None,
        help="Path to hyperparams JSON. Defaults to clustering/hyperparams.json.",
    )
    ap.add_argument("--skip-vlm",    action="store_true", help="Skip VLM step (copy input directly).")
    ap.add_argument(
        "--vlm-workers", type=int, default=vlm.DEFAULT_MAX_WORKERS,
        help=f"Max concurrent VLM requests (default: {vlm.DEFAULT_MAX_WORKERS}).",
    )
    ap.add_argument("--env-file", type=Path, default=None, help="Explicit path to a .env file.")
    ap.add_argument(
        "--chunker", choices=["default", "filtered"], default="default",
        help="Which chunker to use: 'default' (chunker.py) or 'filtered' "
             "(chunker_filtered.py — footer stripping, expanded boilerplate "
             "skip list, table-aware splitting).",
    )
    ap.add_argument(
        "--refine", action="store_true",
        help="Run the LLM-free post-clustering refinement pass (Step 9) on the "
             "selected targets and write refined variants under {algo}_refined/.",
    )
    ap.add_argument(
        "--refine-targets", default="hdbscan:mcs5_ms3",
        help="Comma-separated algo:variant targets to refine (default hdbscan:mcs5_ms3). "
             "Ignored when --refine-all is set.",
    )
    ap.add_argument(
        "--refine-all", action="store_true",
        help="Refine every variant of every algorithm instead of --refine-targets.",
    )
    args = ap.parse_args()

    if args.chunker == "filtered":
        from . import chunker_filtered as active_chunker
    else:
        active_chunker = chunker
    print(f"[init] chunker = {args.chunker} ({active_chunker.__name__})")

    input_path = Path(args.input).resolve()
    out_dir    = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Sub-directories
    (out_dir / "vlm").mkdir(exist_ok=True)
    (out_dir / "clustering").mkdir(exist_ok=True)
    (out_dir / "extraction").mkdir(exist_ok=True)
    for algo in ("kmeans", "gmm", "hdbscan", "leiden", "spectral", "agglomerative"):
        (out_dir / "clustering" / algo).mkdir(exist_ok=True)
        (out_dir / "extraction" / algo).mkdir(exist_ok=True)

    # Load hyperparams
    hp_path = args.hyperparams or (Path(__file__).resolve().parent / "hyperparams.json")
    hp: dict = json.loads(hp_path.read_text(encoding="utf-8"))
    print(f"[init] hyperparams from {hp_path}")

    # Discover input documents
    md_files = _find_md_files(input_path)
    n_docs   = len(md_files)
    print(f"[init] {n_docs} document(s): {[f.name for f in md_files]}")

    cfg        = _load_config(md_files[0].parent, explicit_env=args.env_file)
    client     = OpenAI(api_key="Bearer " + cfg.api_key, base_url=cfg.endpoint,
                        timeout=90.0, max_retries=0)
    session_id = f"clustering-{uuid.uuid4().hex[:12]}"
    print(f"[init] endpoint={cfg.endpoint}  session_id={session_id}")

    # ── Step 1: VLM (per document) ────────────────────────────────────────────
    vlm_dir   = out_dir / "vlm"
    vlm_texts: list[str] = []

    for doc_id, md_path in enumerate(md_files):
        vlm_out = vlm_dir / f"{md_path.stem}.md"
        cache_p = vlm_dir / f"{md_path.stem}_cache.json"
        if args.skip_vlm:
            vlm_out.write_text(md_path.read_text(encoding="utf-8"), encoding="utf-8")
            print(f"  doc[{doc_id}] {md_path.name} — VLM skipped")
        else:
            vlm.process_markdown(
                md_path, vlm_out, client,
                model=cfg.vlm_model,
                session_id=session_id,
                cache_path=cache_p,
                max_workers=args.vlm_workers,
            )
            print(f"  doc[{doc_id}] {md_path.name} — VLM ({cfg.vlm_model}) → {vlm_out.name}")
        vlm_texts.append(vlm_out.read_text(encoding="utf-8"))

    # Backward compat: for single doc, also write the legacy vlm_replaced.md path
    if n_docs == 1:
        (out_dir / "vlm_replaced.md").write_text(vlm_texts[0], encoding="utf-8")

    print(f"[1/8] VLM complete ({n_docs} doc(s)) → {vlm_dir.relative_to(out_dir)}/")

    # ── Step 2: Chunk (all docs combined) ────────────────────────────────────
    all_chunks: list[chunker.Chunk] = []
    for doc_id, (md_path, text) in enumerate(zip(md_files, vlm_texts)):
        doc_chunks = active_chunker.chunk_markdown(text)
        for c in doc_chunks:
            c.doc_id   = doc_id
            c.doc_name = md_path.name
        all_chunks.extend(doc_chunks)

    # Assign globally unique sequential IDs (0-based position in all_chunks)
    for idx, c in enumerate(all_chunks):
        c.id = idx

    active_chunker.save_chunks(all_chunks, out_dir / "chunks.json")
    chunk_counts: dict[int, int] = {}
    for c in all_chunks:
        chunk_counts[c.doc_id] = chunk_counts.get(c.doc_id, 0) + 1
    for doc_id in sorted(chunk_counts):
        print(f"  doc[{doc_id}] {md_files[doc_id].name}: {chunk_counts[doc_id]} chunks")
    print(f"[2/8] Chunks (total={len(all_chunks)}) → chunks.json")

    # ── Step 3: Embed ─────────────────────────────────────────────────────────
    # embeddings.npz doubles as the cache: a re-run with unchanged chunk texts +
    # model reuses it instead of re-calling the (paid) embedding API.  Changing
    # distance weights / UMAP / clustering config never invalidates this cache.
    timings: dict[str, object] = {}
    embs_cache = out_dir / "embeddings.npz"
    _embed_existing = embs_cache.exists()
    _t = time.perf_counter()
    embs = embedder.embed_chunks(
        client, all_chunks, cfg.embedding_model, session_id, cache_path=embs_cache
    )
    timings["embed_seconds"]    = round(time.perf_counter() - _t, 4)
    timings["embed_cache_hit"]  = _embed_existing
    embedder.save_chunks_with_embeddings_jsonl(
        all_chunks, embs, out_dir / "chunks_with_embeddings.jsonl"
    )
    print(
        f"[3/8] Embeddings ({cfg.embedding_model},"
        f" dim={embs['body'].shape[1]}) → embeddings.npz"
        f"  [{timings['embed_seconds']}s{', cache' if _embed_existing else ''}]"
    )

    # ── Step 4: Dimensionality reduction (UMAP / PCA / t-SNE) ──────────────────
    red_method = hp["umap"].get("method", "umap")
    print(f"[4/8] Reduction [{red_method}] ({hp['umap']['n_components']} dims):")
    umap_cache = out_dir / "reduced_embeddings.npz"
    _reduce_existing = umap_cache.exists()
    _t = time.perf_counter()
    reduced = reducer.reduce_embeddings(embs, hp["umap"], cache_path=umap_cache)
    timings["reduce_seconds"]      = round(time.perf_counter() - _t, 4)
    timings["reduce_cache_hit"]    = _reduce_existing
    timings["reduce_method"]       = red_method
    timings["reduce_n_components"] = hp["umap"]["n_components"]
    reducer.save_reduced(reduced, umap_cache)
    print(f"      → {umap_cache.relative_to(out_dir)}  [{timings['reduce_seconds']}s"
          f"{', cache' if _reduce_existing else ''}]")

    # ── Step 5: Distance matrices ─────────────────────────────────────────────
    print("[5/8] Similarity/distance matrices (unweighted, per-metric stats):")

    if n_docs > 1:
        scale, x_sim = distance.resolve_position_params(hp.get("position", {}))
        doc_sep = distance.derive_doc_separation(x_sim)
        print(
            f"      position: {n_docs} docs, within-doc scale={scale:.1f}, "
            f"cross_doc_sim={x_sim:.3f} (doc_separation={doc_sep:.3f})"
        )

    sim_matrices = distance.compute_similarity_matrices(
        all_chunks, reduced,
        tfidf_params=hp.get("tfidf", {}),
        position_params=hp.get("position", {}),
        embedding_metrics=hp.get("embedding_metric", {}),
    )

    _tfidf_preview = sim_matrices.get("_tfidf_mat")
    dist_stats = distance.report_metric_stats(sim_matrices)
    distance.save_distance_stats(dist_stats, out_dir / "distance_stats.json")
    if _tfidf_preview is not None:
        print(f"      [tfidf] vocab={_tfidf_preview.shape[1]} terms")
    print(f"      → distance_stats.json")

    # ── Step 6: Cluster ───────────────────────────────────────────────────────
    print("[6/8] Clustering:")
    _t = time.perf_counter()
    all_results = cluster_run_all(reduced, sim_matrices, all_chunks, hp)
    timings["cluster_seconds_total"]  = round(time.perf_counter() - _t, 4)
    timings["cluster_seconds_by_algo"] = {
        k: round(v, 4) for k, v in all_results.get("_timings", {}).items()
    }

    combined_sim:  np.ndarray = all_results["_combined_sim"]
    combined_dist: np.ndarray = all_results["_combined_dist"]
    feature_mat:   np.ndarray = all_results["_feature_mat"]

    algo_results: dict[str, list[ClusterResult]] = {
        k: v for k, v in all_results.items() if not k.startswith("_")
    }
    for algo, results in algo_results.items():
        for result in results:
            algo_dir     = out_dir / "clustering" / algo
            variant_stem = writer.variant_filename(result).replace(".json", "")

            cluster_path = writer.save_clustering_variant(result, all_chunks, algo_dir)
            print(f"      {cluster_path.relative_to(out_dir)}")

            m            = metrics_module.compute_metrics(result, combined_dist, feature_mat)
            metrics_path = metrics_module.save_metrics(m, algo_dir, variant_stem)
            sil   = m["silhouette"]["score"]
            db    = m["davies_bouldin"]["score"]
            ch    = m["calinski_harabasz"]["score"]
            ratio = m["intra_inter_ratio"]
            print(
                f"      {metrics_path.relative_to(out_dir)}"
                f"  sil={sil}  db={db}  ch={ch}  intra/inter={ratio}"
            )

    # ── Step 7: Extract importance ────────────────────────────────────────────
    print("[7/8] Importance extraction (LexRank+MMR and DivRank):")
    _t = time.perf_counter()
    ex_params = hp.get("extraction", {})
    for algo, results in algo_results.items():
        for result in results:
            extraction_data: dict[str, dict] = {}
            for cid, node_ids in result.communities.items():
                extraction_data[cid] = extractor.extract_community(
                    node_ids, all_chunks, combined_sim, ex_params
                )
            path = writer.save_extraction_variant(
                result, extraction_data, out_dir / "extraction" / algo
            )
            print(f"      {path.relative_to(out_dir)}")
    timings["extract_seconds"] = round(time.perf_counter() - _t, 4)

    # ── Step 9: Optional LLM-free refinement ──────────────────────────────────
    if args.refine:
        _t = time.perf_counter()
        _apply_refinement(
            args, hp, out_dir, algo_results, reduced, sim_matrices,
            all_chunks, combined_sim, combined_dist, feature_mat, ex_params,
        )
        timings["refine_seconds"] = round(time.perf_counter() - _t, 4)

    # ── Step 8: Save master output ────────────────────────────────────────────
    final_path = writer.save_all_clusters(
        all_results, all_chunks, dist_stats, out_dir / "all_clusters.json"
    )
    print(f"[8/8] Master output → {final_path.relative_to(out_dir)}")

    # ── Timing log ─────────────────────────────────────────────────────────────
    timings["n_docs"]            = n_docs
    timings["n_chunks"]          = len(all_chunks)
    timings["embedding_model"]   = cfg.embedding_model
    timings["distance_weights"]  = hp.get("distance_weights", {})
    timings_path = out_dir / "timings.json"
    timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"[timing] embed={timings['embed_seconds']}s  reduce={timings['reduce_seconds']}s  "
          f"cluster={timings['cluster_seconds_total']}s  extract={timings['extract_seconds']}s "
          f"→ {timings_path.relative_to(out_dir)}")

    print("\nDone. Output layout:")
    for p in sorted(out_dir.rglob("*.json")):
        print(f"  {p.relative_to(out_dir)}")


if __name__ == "__main__":
    main()
