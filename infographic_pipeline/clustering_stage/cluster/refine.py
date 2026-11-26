"""LLM-free post-clustering refinement.

Coherence-driven pruning + structure-preserving merging + boundary cleanup for
any ``ClusterResult``.  **Zero LLM calls** — no LLM client is imported or used
anywhere in this module.  Representatives that a summary-based approach would
ask an LLM for are replaced by purely geometric/lexical substitutes: the MEDOID
(member with maximum mean ``combined_sim`` to the rest) and class-based TF-IDF
(c-TF-IDF) top terms.

The pass is explicitly designed to AVOID the over-merge collapse (e.g. 20→3
clusters) that naive centroid-similarity / silhouette / Davies–Bouldin merging
produces on semantically overlapping corpora.  Merging requires THREE
independent gates to pass (proximity, kNN-modularity interpenetration, GMM-BIC
unimodality); silhouette and DBI are reported but never authorise a merge.

Embedding space ``X``
---------------------
``X`` must be the feature space the variant was clustered in so the geometry
matches the partition:
  * KMeans / GMM / Agglomerative  → the feature matrix
  * Leiden / Spectral / HDBSCAN   → concatenated reduced body/neighborhood/
                                    heading embeddings (they clustered on
                                    ``combined_sim``, not a feature matrix)
``select_embedding_space`` resolves this from the algorithm name.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import networkx as nx
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture

from .base import ClusterResult

SEED = 42
NOISE = -1


# ── default config (mirrors hyperparams.json "refinement" block) ──────────────

DEFAULT_CONFIG: dict = {
    "knn_k": 15,
    "tau_centroid_prefilter": 0.5,
    "tau_centroid": 0.7,
    "sep_ratio_min": 1.0,
    "mod_gain_min": 0.0,
    "mod_gain_tol": 0.01,           # |dQ| below this is "modularity-neutral" (duplicate), still a pass
    "bic_margin": 0.0,
    "beta_containment": 0.5,
    "max_merge_rounds": 2,
    "max_merge_group_size": 4,
    "reassign_floor": 0.3,
    "boundary_sil_thresh": 0.0,
    "coherence_percentile": 25,
    "min_cluster_size": 5,
    "mod_drop_tol": 0.05,
    "collapse_frac": 0.5,
    "gain_loss_weights": {"w_sim": 1.0, "w_dbi": 0.2, "w_sil": 0.2},
    "gmm_min": 6,                 # min size to fit a 2-component GMM (Gate 3 / split)
    "split_gain_min": 0.40,         # 2-means silhouette floor required to confirm a SPLIT
    "dissolve_cohesion_abs": 0.15,  # absolute cohesion floor below which a cluster is incoherent
    "dissolve_sil_abs": 0.10,       # absolute silhouette floor for DISSOLVE
    "enable_stability": False,
}


# ── output container ──────────────────────────────────────────────────────────

@dataclass
class RefineOutput:
    labels: list[int]
    communities: dict[str, list[int]]
    metrics_per_cluster: dict[str, dict]
    actions: list[dict]
    merges: list[dict]
    relations: list[dict]
    audit_log: list[dict] = field(default_factory=list)
    guard_panel: dict = field(default_factory=dict)

    def to_cluster_result(self, algorithm: str, params: dict) -> ClusterResult:
        return ClusterResult(
            algorithm=algorithm,
            params=params,
            n_clusters=len({c for c in self.labels if c != NOISE}),
            labels=list(self.labels),
            communities={k: list(v) for k, v in self.communities.items()},
        )

    def report(self) -> dict:
        return {
            "metrics_per_cluster": self.metrics_per_cluster,
            "actions": self.actions,
            "merges": self.merges,
            "relations": self.relations,
            "audit_log": self.audit_log,
            "guard_panel": self.guard_panel,
        }


# ── small numeric helpers ─────────────────────────────────────────────────────

def _l2norm(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n = np.where(n == 0.0, 1.0, n)
    return X / n


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def select_embedding_space(
    algorithm: str,
    feature_mat: np.ndarray | None,
    reduced_views: dict[str, np.ndarray],
) -> np.ndarray:
    """Pick X to match the geometry the partition was produced in."""
    graph_based = {"leiden", "spectral", "hdbscan"}
    algo = (algorithm or "").lower()
    if algo not in graph_based and feature_mat is not None:
        return np.asarray(feature_mat, dtype=np.float64)
    parts = [reduced_views[k] for k in ("body", "neighborhood", "heading") if k in reduced_views]
    return np.hstack(parts).astype(np.float64)


# ── per-cluster geometry ──────────────────────────────────────────────────────

class _Geometry:
    """All cluster-level quantities derived from X / combined_sim / silhouette."""

    def __init__(self, labels: np.ndarray, X: np.ndarray, combined_sim: np.ndarray,
                 combined_dist: np.ndarray, view_sims: dict[str, np.ndarray]):
        self.labels = labels
        self.X = X
        self.sim = combined_sim
        self.dist = combined_dist
        self.view_sims = view_sims
        self.clusters = sorted(int(c) for c in np.unique(labels) if c != NOISE)
        self.members = {c: np.where(labels == c)[0] for c in self.clusters}
        self.mu = {c: X[idx].mean(axis=0) for c, idx in self.members.items()}
        self._sil = self._silhouette_samples()

    def _silhouette_samples(self) -> dict[int, float]:
        out: dict[int, float] = {}
        mask = self.labels != NOISE
        uniq = np.unique(self.labels[mask])
        if len(uniq) < 2 or mask.sum() <= len(uniq):
            return {i: 0.0 for i in np.where(mask)[0]}
        sub = self.dist[np.ix_(mask, mask)]
        sl = silhouette_samples(sub, self.labels[mask], metric="precomputed")
        for local, glob in enumerate(np.where(mask)[0]):
            out[int(glob)] = float(sl[local])
        return out

    def size(self, c: int) -> int:
        return len(self.members[c])

    def support(self, c: int) -> np.ndarray:
        """cos(X_i, mu_c) for each member i of cluster c."""
        mu = self.mu[c]
        return np.array([_cos(self.X[i], mu) for i in self.members[c]])

    def centroid_support(self, c: int) -> float:
        s = self.support(c)
        return float(s.mean()) if len(s) else 0.0

    def radius(self, c: int) -> float:
        s = self.support(c)
        return float((1.0 - s).mean()) if len(s) else 0.0

    def _pair_mean_sim(self, idx: np.ndarray, sim: np.ndarray) -> float:
        if len(idx) < 2:
            return 1.0
        sub = sim[np.ix_(idx, idx)]
        iu = np.triu_indices(len(idx), k=1)
        return float(sub[iu].mean())

    def cohesion(self, c: int, view: str | None = None) -> float:
        sim = self.view_sims[view] if view else self.sim
        return self._pair_mean_sim(self.members[c], sim)

    def sil(self, c: int) -> float:
        idx = self.members[c]
        vals = [self._sil.get(int(i), 0.0) for i in idx]
        return float(np.mean(vals)) if vals else 0.0

    def sil_of(self, i: int) -> float:
        return self._sil.get(int(i), 0.0)

    def split_gain(self, c: int) -> float:
        """Silhouette of a 2-means split over this cluster's members (X space).

        Reported as a bimodality hint.  Note: a 2-means split of even a single
        unimodal Gaussian yields a moderate silhouette, so this value is NOT used
        on its own to decide a SPLIT — that decision uses a GMM-BIC test
        (`is_bimodal`), which does not fire on unimodal data.
        """
        idx = self.members[c]
        if len(idx) < 4:
            return 0.0
        sub = self.X[idx]
        km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(sub)
        if len(np.unique(km.labels_)) < 2:
            return 0.0
        try:
            return float(silhouette_score(sub, km.labels_))
        except ValueError:
            return 0.0

    def is_bimodal(self, c: int, cfg: dict) -> bool:
        """True iff a 2-component GMM genuinely beats a 1-component fit (BIC).

        This is the SPLIT trigger: unlike a 2-means silhouette it does not fire
        on a single unimodal Gaussian, so DUPLICATE/PARENT halves are not split.
        """
        idx = self.members[c]
        if len(idx) < cfg.get("gmm_min", 6):
            return False
        sub = self.X[idx]
        try:
            g1 = GaussianMixture(n_components=1, covariance_type="full",
                                 random_state=SEED).fit(sub)
            g2 = GaussianMixture(n_components=2, covariance_type="full",
                                 random_state=SEED).fit(sub)
            return bool(g2.bic(sub) + cfg["bic_margin"] < g1.bic(sub))
        except Exception:
            return False

    def dispersion(self, c: int) -> float:
        radii = [self.radius(k) for k in self.clusters]
        med = float(np.median(radii)) if radii else 1.0
        med = med if med > 1e-9 else 1.0
        return self.radius(c) / med

    def view_gap(self, c: int) -> float:
        if not self.view_sims:
            return 0.0
        vals = [self.cohesion(c, v) for v in self.view_sims]
        return float(max(vals) - min(vals)) if vals else 0.0


# ── kNN graph + modularity (Gate 2 / guard panel) ────────────────────────────

def _build_knn_graph(combined_sim: np.ndarray, knn_k: int) -> nx.Graph:
    n = combined_sim.shape[0]
    k = max(1, min(knn_k, n - 1))
    g = nx.Graph()
    g.add_nodes_from(range(n))
    sim = combined_sim.copy()
    np.fill_diagonal(sim, -1.0)
    for i in range(n):
        nbrs = np.argpartition(sim[i], -k)[-k:]
        for j in nbrs:
            w = float(combined_sim[i, j])
            if w <= 0.0:
                continue
            if g.has_edge(i, j):
                g[i][j]["weight"] = max(g[i][j]["weight"], w)
            else:
                g.add_edge(int(i), int(j), weight=w)
    return g


def _partition_sets(labels: np.ndarray, graph_nodes) -> list[set]:
    """Communities covering ALL graph nodes; each noise node is its own singleton."""
    comm: dict[int, set] = {}
    singletons: list[set] = []
    for node in graph_nodes:
        lbl = int(labels[node])
        if lbl == NOISE:
            singletons.append({node})
        else:
            comm.setdefault(lbl, set()).add(node)
    return list(comm.values()) + singletons


def _modularity(graph: nx.Graph, labels: np.ndarray) -> float:
    if graph.number_of_edges() == 0:
        return 0.0
    parts = _partition_sets(labels, graph.nodes())
    try:
        return float(nx.algorithms.community.quality.modularity(graph, parts, weight="weight"))
    except Exception:
        return 0.0


# ── c-TF-IDF representative terms (LLM-free "label") ──────────────────────────

def _ctfidf_terms(member_idx, tfidf_mat, vocab, top_n: int = 8) -> list[str]:
    if tfidf_mat is None or vocab is None or len(member_idx) == 0:
        return []
    try:
        rows = tfidf_mat[member_idx]
        agg = np.asarray(rows.sum(axis=0)).ravel()
        if agg.sum() == 0:
            return []
        order = np.argsort(agg)[::-1][:top_n]
        return [str(vocab[j]) for j in order if agg[j] > 0]
    except Exception:
        return []


def _medoid(member_idx: np.ndarray, combined_sim: np.ndarray) -> int:
    if len(member_idx) == 1:
        return int(member_idx[0])
    sub = combined_sim[np.ix_(member_idx, member_idx)]
    mean_sim = sub.sum(axis=1) / max(len(member_idx) - 1, 1)
    return int(member_idx[int(np.argmax(mean_sim))])


# ── relation typing ───────────────────────────────────────────────────────────

def _nearest_other_centroid(c: int, geo: _Geometry) -> dict[int, int]:
    """For each member of c, the cluster id of its nearest OTHER centroid."""
    others = [k for k in geo.clusters if k != c]
    out: dict[int, int] = {}
    if not others:
        return out
    mus = np.array([geo.mu[k] for k in others])
    mus_n = _l2norm(mus)
    for i in geo.members[c]:
        xi = geo.X[i]
        nx_ = np.linalg.norm(xi)
        xin = xi / nx_ if nx_ > 0 else xi
        sims = mus_n @ xin
        out[int(i)] = others[int(np.argmax(sims))]
    return out


def _containment(a: int, b: int, geo: _Geometry) -> float:
    """Fraction of a-members whose nearest OTHER centroid is b."""
    nearest = _nearest_other_centroid(a, geo)
    if not nearest:
        return 0.0
    hits = sum(1 for v in nearest.values() if v == b)
    return hits / len(nearest)


# ── merge gates ────────────────────────────────────────────────────────────────

def _gate_proximity(a: int, b: int, geo: _Geometry, cfg: dict) -> tuple[bool, dict]:
    cab = _cos(geo.mu[a], geo.mu[b])
    ra, rb = geo.radius(a), geo.radius(b)
    sep = (1.0 - cab)
    sep_ratio = (ra + rb) / sep if sep > 1e-9 else float("inf")
    ok = (cab >= cfg["tau_centroid"]) and (sep_ratio > cfg["sep_ratio_min"])
    return ok, {"cos_centroid": round(cab, 4), "sep_ratio": round(sep_ratio, 4)}


def _gate_modularity(a: int, b: int, labels: np.ndarray, graph: nx.Graph,
                     base_mod: float, cfg: dict) -> tuple[bool, dict]:
    merged = labels.copy()
    merged[merged == b] = a
    new_mod = _modularity(graph, merged)
    dq = new_mod - base_mod
    # "merge only if it does NOT DECREASE modularity": dQ >= mod_gain_min, with a
    # small neutrality band (mod_gain_tol).  A thin-bridge ADJACENT pair destroys
    # real community structure → solidly negative dQ (blocked).  A true DUPLICATE
    # (one blob split arbitrarily) is modularity-indifferent → dQ ≈ 0 within the
    # band (allowed).  This is what makes the over-merge guard precise.
    return (dq >= cfg["mod_gain_min"] - cfg["mod_gain_tol"]), {"dQ": round(dq, 6)}


def _gate_unimodality(a: int, b: int, geo: _Geometry, cfg: dict) -> tuple[bool, dict]:
    idx = np.concatenate([geo.members[a], geo.members[b]])
    sub = geo.X[idx]
    n = len(idx)
    if n < cfg.get("gmm_min", 6):
        # too small to fit a 2-component GMM → treat as unimodal
        return True, {"bic1": None, "bic2": None, "note": "too_small_unimodal"}
    try:
        g1 = GaussianMixture(n_components=1, covariance_type="full",
                             random_state=SEED).fit(sub)
        g2 = GaussianMixture(n_components=2, covariance_type="full",
                             random_state=SEED).fit(sub)
        b1, b2 = g1.bic(sub), g2.bic(sub)
    except Exception:
        return True, {"bic1": None, "bic2": None, "note": "gmm_failed_unimodal"}
    unimodal = b1 <= b2 + cfg["bic_margin"]
    return unimodal, {"bic1": round(float(b1), 3), "bic2": round(float(b2), 3)}


def _classify_pair(a: int, b: int, geo: _Geometry, graph: nx.Graph,
                   base_mod: float, cfg: dict) -> dict:
    """Run all three gates + relation typing for an ordered pair (a, b)."""
    g1_ok, g1 = _gate_proximity(a, b, geo, cfg)
    g2_ok, g2 = _gate_modularity(a, b, geo.labels, graph, base_mod, cfg)
    g3_ok, g3 = _gate_unimodality(a, b, geo, cfg)
    gates = {"proximity": g1_ok, "interpenetration": g2_ok, "unimodality": g3_ok,
             **g1, **g2, **g3}

    cont_ab = _containment(a, b, geo)
    cont_ba = _containment(b, a, geo)
    ra, rb = geo.radius(a), geo.radius(b)
    beta = cfg["beta_containment"]

    relation = "ADJACENT"
    if cont_ab >= 0.5 and ra <= beta * rb:
        relation = "PARENT_CHILD"   # a ⊂ b
    elif cont_ba >= 0.5 and rb <= beta * ra:
        relation = "PARENT_CHILD"   # b ⊂ a
    elif g1_ok and g2_ok and g3_ok:
        relation = "DUPLICATE"
    elif g1_ok and not (g2_ok and g3_ok):
        relation = "ADJACENT"

    mergeable = (relation == "DUPLICATE") and g1_ok and g2_ok and g3_ok
    return {"a": a, "b": b, "relation": relation, "mergeable": mergeable,
            "containment_ab": round(cont_ab, 3), "containment_ba": round(cont_ba, 3),
            "gates": gates, "dQ": g2.get("dQ", 0.0)}


# ── the controller ─────────────────────────────────────────────────────────────

def refine_clusters(
    labels,
    X: np.ndarray,
    combined_sim: np.ndarray,
    combined_dist: np.ndarray,
    reduced_views: dict[str, np.ndarray],
    tfidf_mat=None,
    tfidf_vocab=None,
    chunks=None,
    cfg: dict | None = None,
) -> RefineOutput:
    """Run the full refinement controller and return the refined partition.

    Order: SPLIT → TRIM/DISSOLVE → ABSORB → MERGE(loop) → BOUNDARY → recompute.
    Never drops a chunk: removed members are routed to the nearest surviving
    cluster or marked -1 (noise).  All seeds fixed for determinism.
    """
    cfg = {**DEFAULT_CONFIG, **(cfg or {})}
    labels = np.asarray(labels, dtype=int).copy()
    X = np.asarray(X, dtype=np.float64)
    n = len(labels)

    # per-view cosine sims for view_gap (lazy, cheap on reduced dims)
    view_sims = {}
    for v, mat in (reduced_views or {}).items():
        view_sims[v] = _view_cosine(mat)

    graph = _build_knn_graph(combined_sim, cfg["knn_k"])
    chunk_id = (lambda i: int(chunks[i].id)) if chunks is not None else (lambda i: int(i))

    audit: list[dict] = []
    actions: list[dict] = []

    def log(i, op, frm, to):
        audit.append({"chunk_id": chunk_id(i), "op": op,
                      "from_cluster": (None if frm == NOISE else int(frm)),
                      "to_cluster": (None if to == NOISE else int(to))})

    # ── guard panel BEFORE ─────────────────────────────────────────────────────
    panel_before = _guard_panel(labels, X, combined_sim, graph)

    # ============================ STEP 1 — coherence diagnosis =================
    geo = _Geometry(labels, X, combined_sim, combined_dist, view_sims)
    metrics_per_cluster = _cluster_metrics(geo, tfidf_mat, tfidf_vocab)
    if geo.clusters:
        p = cfg["coherence_percentile"]
        cohes = np.array([geo.cohesion(c) for c in geo.clusters])
        sils = np.array([geo.sil(c) for c in geo.clusters])
        sgains = np.array([geo.split_gain(c) for c in geo.clusters])
        csupp = np.array([geo.centroid_support(c) for c in geo.clusters])

        def low(x, dist):
            return x <= np.percentile(dist, p)

        def high(x, dist):
            return x >= np.percentile(dist, 100 - p)

        for ci, c in enumerate(list(geo.clusters)):
            sg, ch, sl, cs = sgains[ci], cohes[ci], sils[ci], csupp[ci]
            sz = geo.size(c)
            # SPLIT — genuine bimodality: GMM-BIC says 2 comps beat 1 AND the
            # 2-means split is well-separated (silhouette floor).  Both guard
            # against splitting a single unimodal Gaussian.
            if geo.is_bimodal(c, cfg) and sg >= cfg["split_gain_min"]:
                actions.append({"cluster": c, "action": "SPLIT", "size": sz,
                                "split_gain": round(float(sg), 4)})
            # TRIM — tight core (high support) with a few stragglers below floor
            elif high(cs, csupp):
                supp = geo.support(c)
                members = geo.members[c]
                low_mask = supp < cfg["reassign_floor"]
                if 0 < low_mask.sum() <= max(1, int(0.2 * sz)):
                    trimmed = [int(members[j]) for j in np.where(low_mask)[0]]
                    actions.append({"cluster": c, "action": "TRIM", "size": sz,
                                    "trimmed": [chunk_id(t) for t in trimmed]})
                else:
                    actions.append({"cluster": c, "action": "KEEP", "size": sz})
            # DISSOLVE — diffuse: incoherent on BOTH relative (bad-tail) and
            # absolute grounds, and not bimodal (else it would SPLIT)
            elif (low(ch, cohes) and low(sl, sils)
                  and ch < cfg["dissolve_cohesion_abs"]
                  and sl < cfg["dissolve_sil_abs"]):
                actions.append({"cluster": c, "action": "DISSOLVE", "size": sz,
                                "cohesion": round(float(ch), 4),
                                "silhouette": round(float(sl), 4)})
            # ABSORB — too small AND not cohesive
            elif sz < cfg["min_cluster_size"] and low(ch, cohes):
                actions.append({"cluster": c, "action": "ABSORB", "size": sz})
            else:
                actions.append({"cluster": c, "action": "KEEP", "size": sz})

    next_label = (max(geo.clusters) + 1) if geo.clusters else 0

    # ---- apply SPLIT ----------------------------------------------------------
    for act in [a for a in actions if a["action"] == "SPLIT"]:
        c = act["cluster"]
        idx = np.where(labels == c)[0]
        if len(idx) < 4:
            continue
        km = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit(X[idx])
        sub = km.labels_
        new_for_one = next_label
        next_label += 1
        for j, i in enumerate(idx):
            if sub[j] == 1:
                labels[i] = new_for_one
                log(i, "SPLIT", c, new_for_one)
        act["into"] = [int(c), int(new_for_one)]

    # ---- apply TRIM / DISSOLVE (route orphans) --------------------------------
    geo = _Geometry(labels, X, combined_sim, combined_dist, view_sims)
    orphans: list[int] = []
    for act in actions:
        if act["action"] == "TRIM":
            c = act["cluster"]
            if c not in geo.members:
                continue
            supp = geo.support(c)
            members = geo.members[c]
            for j, i in enumerate(members):
                if supp[j] < cfg["reassign_floor"]:
                    orphans.append(int(i))
                    labels[i] = NOISE
                    log(i, "TRIM_REMOVE", c, NOISE)
        elif act["action"] == "DISSOLVE":
            c = act["cluster"]
            if c not in geo.members:
                continue
            for i in geo.members[c]:
                orphans.append(int(i))
                labels[i] = NOISE
                log(i, "DISSOLVE_REMOVE", c, NOISE)

    _route_orphans(orphans, labels, X, combined_sim, cfg, log)

    # ---- apply ABSORB (small + low cohesion → nearest cluster) ----------------
    geo = _Geometry(labels, X, combined_sim, combined_dist, view_sims)
    for act in [a for a in actions if a["action"] == "ABSORB"]:
        c = act["cluster"]
        if c not in geo.members:
            continue
        members = list(geo.members[c])
        for i in members:
            tgt = _nearest_cluster(i, c, labels, X, geo, exclude={c})
            if tgt is not None:
                labels[i] = tgt
                log(i, "ABSORB", c, tgt)
            else:
                labels[i] = NOISE
                log(i, "ABSORB_NOISE", c, NOISE)

    # ============================ STEP 2/3 — merge loop ========================
    merges: list[dict] = []
    relations: list[dict] = []
    _group_counts: dict[int, int] = {}   # surviving id → #original clusters fused
    for _round in range(cfg["max_merge_rounds"]):
        geo = _Geometry(labels, X, combined_sim, combined_dist, view_sims)
        if len(geo.clusters) < 2:
            break
        base_mod = _modularity(graph, labels)
        # group_count = number of ORIGINAL clusters fused into each surviving id
        # (the anti-cascade cap is on how many clusters chain together, not on
        # how many points a group holds).
        group_count = {c: _group_counts.get(c, 1) for c in geo.clusters}

        # candidate prefilter: centroid cos >= tau_prefilter (cheap K×K)
        eligible: dict[int, list[tuple[int, float]]] = {c: [] for c in geo.clusters}
        round_relations: list[dict] = []
        for ai in range(len(geo.clusters)):
            for bi in range(ai + 1, len(geo.clusters)):
                a, b = geo.clusters[ai], geo.clusters[bi]
                if _cos(geo.mu[a], geo.mu[b]) < cfg["tau_centroid_prefilter"]:
                    continue
                info = _classify_pair(a, b, geo, graph, base_mod, cfg)
                round_relations.append(info)
                if info["mergeable"]:
                    eligible[a].append((b, info["dQ"]))
                    eligible[b].append((a, info["dQ"]))
        relations.extend(round_relations)

        # reciprocal-best selection (each cluster merges at most once / round)
        best = {c: max(v, key=lambda t: t[1])[0] if v else None
                for c, v in eligible.items()}
        used: set[int] = set()
        did_merge = False
        for a in geo.clusters:
            b = best.get(a)
            if b is None or a in used or b in used:
                continue
            if best.get(b) != a:
                continue  # not reciprocal
            if group_count[a] + group_count[b] > cfg["max_merge_group_size"]:
                continue
            # re-check Gate 3 on the union before committing
            g3_ok, _ = _gate_unimodality(a, b, geo, cfg)
            if not g3_ok:
                continue
            info = next((r for r in round_relations
                         if {r["a"], r["b"]} == {a, b}), None)
            keep, drop = (a, b) if a < b else (b, a)
            for i in np.where(labels == drop)[0]:
                log(i, "MERGE", drop, keep)
            labels[labels == drop] = keep
            used.add(a); used.add(b)
            group_count[keep] = group_count[a] + group_count[b]
            _group_counts[keep] = group_count[keep]
            merges.append({"a": int(keep), "b": int(drop),
                           "relation": "DUPLICATE",
                           "gates": info["gates"] if info else {},
                           "dQ": info["dQ"] if info else None})
            did_merge = True
        if not did_merge:
            break

    # ============================ STEP 4 — boundary cleanup ====================
    _boundary_reassign(labels, X, combined_dist, view_sims, combined_sim, cfg, log)

    # ============================ STEP 5 — guard panel AFTER ===================
    labels = _relabel_contiguous(labels)
    panel_after = _guard_panel(labels, X, combined_sim, graph)
    over_merge = (
        (panel_before["knn_modularity"] - panel_after["knn_modularity"] > cfg["mod_drop_tol"])
        or (panel_after["n_clusters"] < cfg["collapse_frac"] * max(panel_before["n_clusters"], 1))
    )
    guard = {"before": panel_before, "after": panel_after,
             "over_merge_flag": bool(over_merge)}

    communities: dict[str, list[int]] = {}
    for i, lbl in enumerate(labels):
        communities.setdefault(str(int(lbl)), []).append(int(i))

    return RefineOutput(
        labels=[int(x) for x in labels],
        communities=communities,
        metrics_per_cluster=metrics_per_cluster,
        actions=actions,
        merges=merges,
        relations=relations,
        audit_log=audit,
        guard_panel=guard,
    )


# ── helpers used by the controller ────────────────────────────────────────────

def _view_cosine(mat: np.ndarray) -> np.ndarray:
    unit = _l2norm(np.asarray(mat, dtype=np.float64))
    sim = unit @ unit.T
    np.fill_diagonal(sim, 0.0)
    return sim


def _route_orphans(orphans, labels, X, combined_sim, cfg, log) -> None:
    """Reassign each orphan to nearest surviving cluster by cos(X_i, mu) ≥ floor."""
    if not orphans:
        return
    surviving = sorted(int(c) for c in np.unique(labels) if c != NOISE)
    if not surviving:
        return
    mus = {c: X[np.where(labels == c)[0]].mean(axis=0) for c in surviving}
    mus_arr = _l2norm(np.array([mus[c] for c in surviving]))
    for i in orphans:
        xi = X[i]
        nrm = np.linalg.norm(xi)
        xin = xi / nrm if nrm > 0 else xi
        sims = mus_arr @ xin
        j = int(np.argmax(sims))
        if sims[j] >= cfg["reassign_floor"]:
            labels[i] = surviving[j]
            log(i, "ROUTE", NOISE, surviving[j])
        else:
            labels[i] = NOISE  # stays noise


def _nearest_cluster(i, current, labels, X, geo, exclude) -> int | None:
    cands = [c for c in geo.clusters if c not in exclude]
    if not cands:
        return None
    mus = _l2norm(np.array([geo.mu[c] for c in cands]))
    xi = X[i]
    nrm = np.linalg.norm(xi)
    xin = xi / nrm if nrm > 0 else xi
    sims = mus @ xin
    return cands[int(np.argmax(sims))]


def _boundary_reassign(labels, X, combined_dist, view_sims, combined_sim, cfg, log) -> None:
    """Move low-silhouette members to a neighbour cluster iff it raises their sil."""
    thresh = cfg["boundary_sil_thresh"]
    mask = labels != NOISE
    uniq = np.unique(labels[mask])
    if len(uniq) < 2 or mask.sum() <= len(uniq):
        return
    idx_all = np.where(mask)[0]
    sub = combined_dist[np.ix_(idx_all, idx_all)]
    sl = silhouette_samples(sub, labels[mask], metric="precomputed")
    sil_map = {int(idx_all[k]): float(sl[k]) for k in range(len(idx_all))}

    clusters = sorted(int(c) for c in uniq)
    for i in idx_all:
        if sil_map[int(i)] >= thresh:
            continue
        cur = int(labels[i])
        # nearest OTHER cluster by mean combined_dist
        best_c, best_d = None, np.inf
        for c in clusters:
            if c == cur:
                continue
            members = np.where(labels == c)[0]
            if len(members) == 0:
                continue
            d = float(combined_dist[i, members].mean())
            if d < best_d:
                best_d, best_c = d, c
        if best_c is None:
            continue
        # would moving raise this member's silhouette? approximate a(i), b(i)
        own = np.where(labels == cur)[0]
        own = own[own != i]
        a_i = float(combined_dist[i, own].mean()) if len(own) else 0.0
        new_members = np.where(labels == best_c)[0]
        a_new = float(combined_dist[i, new_members].mean()) if len(new_members) else np.inf
        # second-best distance after the move (for the new b term)
        sil_new = (a_i - a_new) / max(a_i, a_new, 1e-9)
        if sil_new > sil_map[int(i)]:
            labels[i] = best_c
            log(i, "BOUNDARY", cur, best_c)


def _relabel_contiguous(labels: np.ndarray) -> np.ndarray:
    out = labels.copy()
    uniq = sorted(int(c) for c in np.unique(labels) if c != NOISE)
    remap = {c: k for k, c in enumerate(uniq)}
    for c, k in remap.items():
        out[labels == c] = k
    return out


def _cluster_metrics(geo: _Geometry, tfidf_mat, vocab) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for c in geo.clusters:
        idx = geo.members[c]
        out[str(c)] = {
            "size": int(geo.size(c)),
            "medoid_chunk_index": _medoid(idx, geo.sim),
            "cohesion": round(geo.cohesion(c), 4),
            "silhouette": round(geo.sil(c), 4),
            "radius": round(geo.radius(c), 4),
            "centroid_support": round(geo.centroid_support(c), 4),
            "split_gain": round(geo.split_gain(c), 4),
            "dispersion": round(geo.dispersion(c), 4),
            "view_gap": round(geo.view_gap(c), 4),
            "ctfidf_terms": _ctfidf_terms(idx, tfidf_mat, vocab),
        }
    return out


def _size_entropy(labels: np.ndarray) -> float:
    sizes = np.array([np.sum(labels == c) for c in np.unique(labels) if c != NOISE],
                     dtype=np.float64)
    if sizes.sum() == 0:
        return 0.0
    p = sizes / sizes.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


def _redundancy_index(labels: np.ndarray, X: np.ndarray) -> float:
    clusters = sorted(int(c) for c in np.unique(labels) if c != NOISE)
    if len(clusters) < 2:
        return 0.0
    mus = _l2norm(np.array([X[labels == c].mean(axis=0) for c in clusters]))
    sims = mus @ mus.T
    np.fill_diagonal(sims, -np.inf)
    return float(np.mean(np.max(sims, axis=1)))


def _guard_panel(labels: np.ndarray, X: np.ndarray, combined_sim: np.ndarray,
                 graph: nx.Graph) -> dict:
    clustered = labels != NOISE
    return {
        "redundancy_index": round(_redundancy_index(labels, X), 4),
        "knn_modularity": round(_modularity(graph, labels), 4),
        "coverage": round(float(clustered.mean()), 4),
        "n_clusters": int(len({int(c) for c in np.unique(labels) if c != NOISE})),
        "size_entropy": round(_size_entropy(labels), 4),
    }
