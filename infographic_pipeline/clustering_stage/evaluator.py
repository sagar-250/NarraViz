"""LLM-based evaluation of clustering and extraction results.

Evaluation passes:
  1. Cluster coherence    — is every community thematically consistent? (also emits a
                            standalone `cluster_summary` per cluster, reused below)
  2. Cluster redundancy   — inter-cluster: are multiple clusters the same/overlapping
                            topic? Tier 1 groups themes in ONE call; Tier 2 confirms each
                            flagged group from cluster summaries.
  3. Chunk reassignment   — inter-cluster: would a suspect chunk fit better in its nearest
                            alternative cluster? Candidates are chosen by silhouette/outlier
                            (pure numpy); each is checked against exactly ONE alternative.
  4. Extraction quality   — did LexRank+MMR / DivRank capture the key points?
  5. Global extraction    — sequential multi-call to surface document-level essentials

Inter-cluster passes (2, 3) reuse the Step-1 `dominant_theme` + `cluster_summary` as each
cluster's representative. They never send full cluster membership to an LLM, never compare
all K^2 cluster pairs, never compare all N chunks against all K clusters, and never read
extraction (lexrank_mmr / divrank) output.
"""

from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from openai import (OpenAI, APITimeoutError, APIConnectionError, RateLimitError,
                    InternalServerError)
from sklearn.metrics import silhouette_samples
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_random_exponential


def _parallel(fn, items: list, max_workers: int) -> list:
    """Map fn over items concurrently (order preserved), capped at max_workers.

    The OpenAI client is thread-safe, so independent judge calls run in parallel
    with at most `max_workers` in flight. Serial fallback for trivial inputs.
    """
    items = list(items)
    if max_workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=min(max_workers, len(items))) as ex:
        return list(ex.map(fn, items))


# ── constants ─────────────────────────────────────────────────────────────────

_MAX_CHUNK_CHARS = 4096*4   # truncate very long chunks to keep prompts tractable
_GLOBAL_BATCH    = 5     # communities per LLM call in global extraction step


# ── prompt templates ──────────────────────────────────────────────────────────

# ---------- Step 1: Cluster coherence ----------------------------------------

_COHERENCE_SYSTEM = """\
You are an expert evaluator of text clustering quality for technical and academic documents.
Your task is to assess whether the chunks inside a single cluster are semantically coherent —
that is, whether they all belong together and address the same topic or concept.

SCORING RUBRIC
  5 — Tight, unified cluster. Every chunk addresses a single, clearly defined topic or concept.
      A reader would not be surprised to find any chunk here. The cluster would make a coherent
      paragraph or section in a document.
  4 — Mostly coherent. Chunks share a dominant theme. Minor tangential content is present but
      understandable: it provides context or background for the main topic.
  3 — Mixed cluster. Two related but distinguishable sub-topics are merged. The cluster has a
      discernible dominant theme, but at least one sub-group of chunks is noticeably off-topic.
  2 — Weakly coherent. Chunks span 2-3 clearly different topics. At least one chunk clearly does
      not belong. A reader would question why these were grouped together.
  1 — Incoherent or random. Chunks are unrelated. There is no coherent theme; the cluster reads
      like an arbitrary selection from the document.

INSTRUCTIONS
- Read every chunk carefully before assigning a score.
- Identify the dominant theme (the concept that most chunks address).
- List specific chunk IDs that seem misplaced, with a brief per-chunk reason.
- Write a 2-4 sentence cluster_summary describing what the cluster is about. This summary
  is used as the cluster's STANDALONE representative — it must be specific and self-contained
  enough that another reader could (a) tell whether this cluster overlaps with a different
  cluster and (b) decide whether an outside chunk would belong here. Describe the actual
  content (topics, entities, claims), not the clustering quality.
- Apply the rubric strictly: a 5 should require genuinely tight semantic coherence,
  not merely "all chunks are from the same document."
- Return ONLY a valid JSON object — no markdown fences, no preamble, no trailing text.\
"""

_COHERENCE_USER = """\
The following {n} text chunks were grouped into one cluster by a clustering algorithm applied
to a long document. Each chunk is prefixed with its numeric ID.

{chunks_text}

Evaluate this cluster and respond with ONLY the following JSON structure
(no markdown, no extra keys, no trailing text):
{{
  "score": <integer 1–5 per the rubric above>,
  "reasoning": "<2–4 sentences: name the dominant theme, explain how tightly the chunks \
align, cite specific chunk IDs where relevant, and justify your score>",
  "outlier_chunk_ids": [<integer IDs of chunks that do NOT fit the dominant theme; \
empty list [] if all chunks belong>],
  "outlier_reasons": {{
    "<chunk_id_as_string>": "<one sentence explaining why this chunk does not fit>"
  }},
  "dominant_theme": "<one precise sentence stating what this cluster is primarily about>",
  "cluster_summary": "<2–4 sentences describing this cluster's content well enough to stand \
in as its representative: what topics/entities/claims it covers, specific enough to compare \
against other clusters and to judge whether an outside chunk belongs>"
}}\
"""


# ---------- Step 2: Extraction quality ----------------------------------------

_EXTRACTION_SYSTEM = """\
You are an expert evaluator of automated text importance extraction from document clusters.
Your task is to determine whether a small set of selected chunks faithfully represents all
of the important information present in the full cluster.

SCORING RUBRIC
  5 — Complete coverage. Every key concept, finding, argument, claim, or decision in the full
      cluster is represented in the extracted chunks. Nothing important is missing. A reader
      using only the extraction would have a complete picture of the cluster's content.
  4 — Near-complete. All major points are captured. Only minor details, illustrative examples,
      or supporting elaborations are absent. The extraction is a solid, reliable summary.
  3 — Partial coverage. Most important points are present, but at least one significant concept,
      finding, or sub-topic from the full cluster is clearly absent from the extraction.
  2 — Superficial. The extraction covers surface-level or prominent content but omits multiple
      important points, or entirely misses a distinct sub-topic present in the cluster.
  1 — Critically incomplete. The extraction is missing the most important content, or is so
      sparse that a reader would have a fundamentally wrong picture of the cluster.

INSTRUCTIONS
- First, read the FULL CLUSTER and enumerate every important point (concepts, findings,
  claims, key data, definitions, conclusions).
- Then check each point against the EXTRACTED CHUNKS.
- "Important" means: a reader relying solely on the extraction would need this to correctly
  understand the cluster's core content. Do not penalise for missing minor examples or
  background elaboration.
- In missed_points, describe the actual content that was missed (not vague categories like
  "some technical details"). Reference chunk IDs where possible.
- In redundant_extractions, name extracted chunks that add no new information because another
  selected chunk already covers the same concept.
- Return ONLY a valid JSON object — no markdown fences, no preamble, no trailing text.\
"""

_EXTRACTION_USER = """\
FULL CLUSTER — {n_full} chunks (complete content of the community):

{full_text}

---

EXTRACTED CHUNKS via {method} — {n_extracted} chunks selected as most important:

{extracted_text}

---

Evaluate whether the extracted chunks faithfully capture all important information from the
full cluster above. Respond with ONLY the following JSON structure
(no markdown, no extra keys, no trailing text):
{{
  "score": <integer 1–5 per the rubric above>,
  "reasoning": "<2–4 sentences: describe what the cluster is about, what the extraction \
captured well, what the method seems to have prioritised, and why you assigned this score>",
  "missed_points": [
    "<specific description of important content from the full cluster that is NOT covered \
by any extracted chunk — include chunk IDs from the full cluster where helpful>",
    "..."
  ],
  "redundant_extractions": [
    "<description of an extracted chunk whose content is already fully covered by another \
selected chunk — name both chunk IDs>",
    "..."
  ],
  "coverage_summary": "<one sentence quantifying coverage, e.g. \
'5 of 6 key concepts are represented; missing: X'>"
}}\
"""


# ---------- Step 3: Global extraction -----------------------------------------

_GLOBAL_SYSTEM = """\
You are an expert analyst identifying the most globally important chunks from a large document
that has been automatically clustered. The document was split into communities (clusters) and
you will receive ALL chunks from each community in batches. Your task is to maintain a running
shortlist of the chunks that are ESSENTIAL for understanding the document as a whole.

SELECTION CRITERIA — a chunk is globally essential if it:
  • Introduces or defines a core concept that recurs or underpins multiple sections
  • States a key finding, conclusion, recommendation, or decision
  • Bridges or contextualises multiple topics across the document
  • Provides critical evidence or data that supports other content
  • Is necessary for a reader to understand the document without reading everything else

REJECTION CRITERIA — do NOT select a chunk if it:
  • Merely elaborates, gives examples of, or repeats a concept already covered by a
    selected chunk
  • Is highly specific to one narrow sub-topic that is already well-represented
  • Is transitional, boilerplate, or metadata (e.g. headings with no content)

INSTRUCTIONS
- Prefer breadth over depth: aim to cover all major themes, even if briefly.
- If two chunks cover the same concept, keep only the more complete / informative one.
- Track "running_themes" as a compact list of the main topics you have seen — this helps
  you avoid duplication across batches.
- Return ONLY a valid JSON object — no markdown fences, no preamble, no trailing text.\
"""

_GLOBAL_INIT_USER = """\
You are building a global extraction of the most important chunks from a large document.
The document was partitioned into {total} communities. You are now seeing ALL chunks from
each community in batches — not a pre-filtered subset. Select only what is truly essential.

ALL CHUNKS from communities {start}–{end} of {total}:

{chunks_text}

---

From the chunks above, identify those that are GLOBALLY ESSENTIAL for understanding this
document (see selection/rejection criteria in your instructions).

Respond with ONLY the following JSON structure:
{{
  "selected_chunk_ids": [<integer chunk IDs that are globally essential>],
  "reasoning": "<2–4 sentences: what themes appeared in this batch, what you selected and \
why, what you deliberately did NOT select and why>",
  "running_themes": [
    "<concise label for theme 1>",
    "<concise label for theme 2>",
    "..."
  ]
}}\
"""

_GLOBAL_UPDATE_USER = """\
You are continuing to build a global extraction of the most important chunks from a large
document. You are seeing ALL chunks (not a pre-filtered subset) from each community.

CURRENT SELECTION STATE
  Chunk IDs selected so far : {prev_ids}
  Themes identified so far  : {prev_themes}

ALL CHUNKS from communities {start}–{end} of {total}:

{chunks_text}

---

Update your selection:
  ADD   — chunk IDs from this batch that introduce NEW essential content not already
           covered by your current selection.
  REMOVE — previously selected IDs that are now rendered redundant by a better chunk
           in this batch (keep the better one, drop the weaker duplicate).
  KEEP   — do NOT add chunks that merely repeat or elaborate on already-selected content.

Respond with ONLY the following JSON structure:
{{
  "selected_chunk_ids": [<COMPLETE updated list of all globally essential chunk IDs>],
  "added_ids":   [<IDs newly added in this batch>],
  "removed_ids": [<IDs removed from the previous selection, if any>],
  "reasoning": "<2–4 sentences: what new themes appeared, what changed in the selection \
and why, any notable trade-offs>",
  "running_themes": [
    "<updated complete list of all themes covered by current selection>"
  ]
}}\
"""


# ── helpers ───────────────────────────────────────────────────────────────────

def _fmt_chunk(c: dict, idx: int | None = None) -> str:
    """Format a chunk dict for inclusion in a prompt."""
    label   = f"[Chunk {c['id']}]" if idx is None else f"[{idx + 1}. Chunk {c['id']}]"
    heading = f"  heading: {c['heading']}" if c.get("heading") else ""
    text    = c["text"]
    if len(text) > _MAX_CHUNK_CHARS:
        text = text[:_MAX_CHUNK_CHARS] + "…[truncated]"
    lines = [label]
    if heading:
        lines.append(heading)
    lines.append(text)
    return "\n".join(lines)


def _parse_json(raw: str) -> dict:
    """Strip markdown fences then parse JSON from an LLM response."""
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.MULTILINE)
    raw = re.sub(r"\s*```$",          "", raw, flags=re.MULTILINE)
    return json.loads(raw.strip())


@retry(
    retry=retry_if_exception_type((APITimeoutError, APIConnectionError, RateLimitError,
                                   InternalServerError)),
    wait=wait_random_exponential(multiplier=2, max=60),
    stop=stop_after_attempt(6),
    reraise=True,
)
def _chat(
    client: OpenAI,
    model: str,
    session_id: str,
    system: str,
    user: str,
) -> str:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user",   "content": user},
        ],
        temperature=0.0,
        extra_body={
            "tags": [
                {"key": "session_id", "value": session_id},
                {"key": "pipeline",   "value": "clustering-eval"},
            ]
        },
    )
    return resp.choices[0].message.content or ""


# ── step 1: cluster coherence ─────────────────────────────────────────────────

def evaluate_coherence(
    community_id: str,
    chunks: list[dict],
    client: OpenAI,
    model: str,
    session_id: str,
) -> dict:
    """Evaluate whether chunks in one community are thematically coherent.

    Args:
        community_id: string key of the community (e.g. "0", "3").
        chunks:       list of full chunk dicts (id, text, heading, …).
        client:       OpenAI client (proxy-aware).
        model:        chat model name.
        session_id:   session tag for logging.

    Returns:
        Dict with keys: score (1-5), reasoning, outlier_chunk_ids,
        outlier_reasons, dominant_theme, plus community_id and n_chunks.
    """
    chunks_text = "\n\n".join(_fmt_chunk(c, i) for i, c in enumerate(chunks))
    user_msg    = _COHERENCE_USER.format(n=len(chunks), chunks_text=chunks_text)
    raw         = _chat(client, model, session_id, _COHERENCE_SYSTEM, user_msg)
    try:
        result = _parse_json(raw)
    except json.JSONDecodeError:
        result = {
            "score":             None,
            "reasoning":         raw,
            "outlier_chunk_ids": [],
            "outlier_reasons":   {},
            "dominant_theme":    "",
            "cluster_summary":   "",
        }
    result.setdefault("cluster_summary", "")
    result["community_id"] = community_id
    result["n_chunks"]     = len(chunks)
    return result


# ── step 2: extraction quality ────────────────────────────────────────────────

def evaluate_extraction(
    community_id: str,
    full_chunks: list[dict],
    extracted_chunks: list[dict],
    method: str,
    client: OpenAI,
    model: str,
    session_id: str,
) -> dict:
    """Evaluate how well extracted_chunks cover the important content in full_chunks.

    Args:
        community_id:     string key of the community.
        full_chunks:      all chunk dicts in the community.
        extracted_chunks: subset selected by the extraction method.
        method:           "lexrank_mmr" or "divrank" (shown in the prompt).
        client, model, session_id: API config.

    Returns:
        Dict with keys: score (1-5), reasoning, missed_points,
        redundant_extractions, coverage_summary, plus bookkeeping fields.
    """
    full_text      = "\n\n".join(_fmt_chunk(c, i) for i, c in enumerate(full_chunks))
    extracted_text = "\n\n".join(_fmt_chunk(c, i) for i, c in enumerate(extracted_chunks))
    user_msg       = _EXTRACTION_USER.format(
        n_full=len(full_chunks),
        full_text=full_text,
        method=method,
        n_extracted=len(extracted_chunks),
        extracted_text=extracted_text,
    )
    raw = _chat(client, model, session_id, _EXTRACTION_SYSTEM, user_msg)
    try:
        result = _parse_json(raw)
    except json.JSONDecodeError:
        result = {
            "score":                  None,
            "reasoning":              raw,
            "missed_points":          [],
            "redundant_extractions":  [],
            "coverage_summary":       "",
        }
    result["community_id"] = community_id
    result["n_full"]       = len(full_chunks)
    result["n_extracted"]  = len(extracted_chunks)
    return result


# ── step 3: global extraction ─────────────────────────────────────────────────

def evaluate_global(
    communities_extracted: list[dict],
    all_chunks_by_id: dict[int, dict],
    client: OpenAI,
    model: str,
    session_id: str,
    batch_size: int = _GLOBAL_BATCH,
) -> dict:
    """Sequentially feed extracted chunks from all communities to build a global shortlist.

    Each LLM call receives the previous selection state (selected IDs + themes) plus a
    new batch of communities, and returns an updated selection. This allows the model to
    add newly essential chunks and remove duplicates across the whole document.

    Args:
        communities_extracted: list of {"community_id": str, "chunks": [chunk_dict, …]}
                               where chunks = combined deduplicated extracted chunks.
        all_chunks_by_id:      mapping chunk_id → chunk_dict for resolving final IDs.
        client, model, session_id: API config.
        batch_size:            number of communities per LLM call.

    Returns:
        Dict with n_batches, final_themes, selected_chunk_ids,
        selected_chunks (full dicts), and batch_history.
    """
    total        = len(communities_extracted)
    prev_ids:    list[int] = []
    prev_themes: list[str] = []
    history:     list[dict] = []

    batches = [
        communities_extracted[i : i + batch_size]
        for i in range(0, total, batch_size)
    ]

    for batch_idx, batch in enumerate(batches):
        start = batch_idx * batch_size + 1
        end   = min(start + batch_size - 1, total)

        # Build chunk text for this batch
        batch_parts = []
        for entry in batch:
            cid    = entry["community_id"]
            chunks = entry["chunks"]
            header = f"=== Community {cid} ({len(chunks)} chunks) ==="
            body   = "\n\n".join(_fmt_chunk(c, i) for i, c in enumerate(chunks))
            batch_parts.append(f"{header}\n{body}")
        chunks_text = "\n\n".join(batch_parts)

        if batch_idx == 0:
            user_msg = _GLOBAL_INIT_USER.format(
                start=start, end=end, total=total, chunks_text=chunks_text
            )
        else:
            user_msg = _GLOBAL_UPDATE_USER.format(
                prev_ids=prev_ids,
                prev_themes=prev_themes,
                start=start, end=end, total=total,
                chunks_text=chunks_text,
            )

        raw = _chat(client, model, session_id, _GLOBAL_SYSTEM, user_msg)
        try:
            resp = _parse_json(raw)
        except json.JSONDecodeError:
            resp = {
                "selected_chunk_ids": list(prev_ids),
                "reasoning":          raw,
                "running_themes":     list(prev_themes),
            }

        prev_ids    = resp.get("selected_chunk_ids", prev_ids)
        prev_themes = resp.get("running_themes", prev_themes)

        log_entry = {
            "batch":      batch_idx + 1,
            "clusters":   f"{start}-{end}",
            **{k: v for k, v in resp.items() if k not in ("selected_chunk_ids", "running_themes")},
            "selected_chunk_ids": prev_ids,
            "running_themes":     prev_themes,
        }
        history.append(log_entry)
        print(
            f"    [global] batch {batch_idx + 1}/{len(batches)}: "
            f"{len(prev_ids)} chunk(s) selected  "
            f"added={len(resp.get('added_ids', []))}  "
            f"removed={len(resp.get('removed_ids', []))}"
        )

    # Resolve IDs → full chunk dicts (silently skip any ID not found in chunk_map)
    selected_chunks = [
        all_chunks_by_id[cid]
        for cid in prev_ids
        if cid in all_chunks_by_id
    ]

    return {
        "n_batches":          len(batches),
        "final_themes":       prev_themes,
        "selected_chunk_ids": prev_ids,
        "selected_chunks":    selected_chunks,
        "batch_history":      history,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  INTER-CLUSTER EVALUATION
#  Reuses Step-1 dominant_theme + cluster_summary as each cluster's representative.
#  No extraction (lexrank_mmr / divrank) output is read anywhere below.
# ══════════════════════════════════════════════════════════════════════════════

# ---------- Redundancy Tier 1: theme grouping (ONE call for the whole clustering) ----

_REDUNDANCY_T1_SYSTEM = """\
You are an expert evaluator of text-clustering quality. You are given the dominant theme of
every cluster produced for ONE document and must decide which clusters describe the SAME or
SUBSTANTIALLY OVERLAPPING topic and could be candidates for merging.

RELATION LABELS
  duplicate    — the clusters are about the same topic; one is redundant given the other.
  parent_child — one cluster is a broad topic and another is a sub-topic nested inside it.
  adjacent     — the clusters are closely related / overlapping but each has distinct content.

INSTRUCTIONS
- Only group clusters whose themes genuinely overlap. Do NOT group clusters merely because they
  come from the same document or share generic vocabulary.
- A group must contain at least 2 cluster IDs. A cluster may appear in at most one group.
- Be conservative: it is better to omit a borderline pair than to over-merge. Downstream
  verification will re-check every group you propose, so only propose plausible overlaps.
- Return ONLY a valid JSON object — no markdown fences, no preamble, no trailing text.\
"""

_REDUNDANCY_T1_USER = """\
The following {k} clusters were produced for a single document. Each line gives a cluster ID
and that cluster's dominant theme.

{themes_block}

Identify GROUPS of clusters that describe the same or substantially overlapping topic.
Respond with ONLY the following JSON structure (no markdown, no extra keys, no trailing text):
{{
  "groups": [
    {{
      "cluster_ids": [<two or more cluster IDs that overlap>],
      "relation":    "<one of: duplicate | parent_child | adjacent>",
      "confidence":  <float 0.0–1.0: how sure you are these overlap>,
      "reason":      "<one line: what topic they share>"
    }}
  ]
}}
If no clusters overlap, return {{"groups": []}}.\
"""


# ---------- Redundancy Tier 2: confirm a flagged group from cluster summaries -------

_REDUNDANCY_T2_SYSTEM = """\
You are an expert evaluator of text-clustering quality. You are given the descriptive summaries
of a small set of clusters that were FLAGGED as possibly redundant. Decide whether they should
be MERGED into one cluster or KEPT SEPARATE.

INSTRUCTIONS
- Merge only if the clusters truly cover the same topic such that keeping them apart adds no
  value — i.e. a reader would consider them one coherent group.
- Keep separate if each cluster carries distinct content, a distinct sub-focus, or a distinct
  purpose, even when they are topically related.
- Base your decision ONLY on the summaries provided.
- Return ONLY a valid JSON object — no markdown fences, no preamble, no trailing text.\
"""

_REDUNDANCY_T2_USER = """\
The following clusters were flagged as possibly redundant. Each block is a cluster ID and its
descriptive summary.

{summaries_block}

Should these clusters be merged into a single cluster, or kept separate?
Respond with ONLY the following JSON structure (no markdown, no extra keys, no trailing text):
{{
  "decision":   "<one of: merge | keep_separate>",
  "confidence": <float 0.0–1.0>,
  "reason":     "<one or two sentences justifying the decision>"
}}\
"""


# ---------- Chunk reassignment: one suspect chunk vs ONE alternative cluster --------

_REASSIGN_SYSTEM = """\
You are an expert evaluator of text-clustering quality. A single chunk was assigned to a
CURRENT cluster, but a geometric analysis suggests it might fit better in one specific
ALTERNATIVE cluster. Using the chunk's content and the two clusters' descriptions, decide
whether the chunk should STAY in its current cluster or MOVE to the alternative.

INSTRUCTIONS
- Judge purely on topical fit: which cluster's described content does this chunk belong with?
- Recommend "move" only if the alternative cluster is a clearly better thematic home.
- If the chunk fits the current cluster as well as or better than the alternative, choose "stay".
- You are comparing against exactly ONE alternative cluster; do not speculate about others.
- Return ONLY a valid JSON object — no markdown fences, no preamble, no trailing text.\
"""

_REASSIGN_USER = """\
CHUNK (id {chunk_id}){heading_line}:
{chunk_text}

---

CURRENT cluster (id {cur_id}):
  dominant theme: {cur_theme}
  summary: {cur_summary}

ALTERNATIVE cluster (id {alt_id}):
  dominant theme: {alt_theme}
  summary: {alt_summary}

Should this chunk stay in its current cluster or move to the alternative?
Respond with ONLY the following JSON structure (no markdown, no extra keys, no trailing text):
{{
  "decision":   "<one of: stay | move>",
  "confidence": <float 0.0–1.0>,
  "reason":     "<one or two sentences justifying the decision>"
}}\
"""


# ── inter-cluster LLM calls (one responsibility each) ──────────────────────────

def evaluate_redundancy_tier1(
    themes: list[dict],
    client: OpenAI,
    model: str,
    session_id: str,
) -> list[dict]:
    """Tier 1 — single batched call grouping clusters by overlapping dominant theme.

    Args:
        themes: list of {"cluster_id": str, "dominant_theme": str} for every cluster
                considered (after optional prefilter). Independent of N.

    Returns:
        list of group dicts: {cluster_ids, relation, confidence, reason}. Empty if none.
    """
    themes_block = "\n".join(
        f"  cluster {t['cluster_id']}: {t.get('dominant_theme', '') or '(no theme)'}"
        for t in themes
    )
    user_msg = _REDUNDANCY_T1_USER.format(k=len(themes), themes_block=themes_block)
    raw = _chat(client, model, session_id, _REDUNDANCY_T1_SYSTEM, user_msg)
    try:
        parsed = _parse_json(raw)
        groups = parsed.get("groups", []) if isinstance(parsed, dict) else []
    except json.JSONDecodeError:
        groups = []
    # Normalise cluster_ids to strings; keep only groups with >= 2 distinct ids.
    clean: list[dict] = []
    for g in groups:
        if not isinstance(g, dict):
            continue
        ids = [str(c) for c in g.get("cluster_ids", [])]
        ids = list(dict.fromkeys(ids))   # dedupe, preserve order
        if len(ids) < 2:
            continue
        clean.append({
            "cluster_ids": ids,
            "relation":    g.get("relation", ""),
            "confidence":  float(g.get("confidence", 0.0) or 0.0),
            "reason":      g.get("reason", ""),
        })
    return clean


def evaluate_redundancy_tier2(
    cluster_ids: list[str],
    summaries: dict[str, str],
    client: OpenAI,
    model: str,
    session_id: str,
) -> dict:
    """Tier 2 — confirm ONE flagged group using only the clusters' cluster_summary strings.

    Returns dict: {decision: merge|keep_separate, confidence, reason}.
    """
    summaries_block = "\n\n".join(
        f"=== cluster {cid} ===\n{summaries.get(cid, '') or '(no summary)'}"
        for cid in cluster_ids
    )
    user_msg = _REDUNDANCY_T2_USER.format(summaries_block=summaries_block)
    raw = _chat(client, model, session_id, _REDUNDANCY_T2_SYSTEM, user_msg)
    try:
        result = _parse_json(raw)
    except json.JSONDecodeError:
        result = {"decision": "keep_separate", "confidence": 0.0, "reason": raw}
    result.setdefault("decision", "keep_separate")
    result["confidence"] = float(result.get("confidence", 0.0) or 0.0)
    return result


def evaluate_reassignment_pair(
    chunk: dict,
    cur_id: str,
    cur_theme: str,
    cur_summary: str,
    alt_id: str,
    alt_theme: str,
    alt_summary: str,
    client: OpenAI,
    model: str,
    session_id: str,
) -> dict:
    """Single-pair check: should `chunk` stay in `cur_id` or move to `alt_id`?

    Only the one alternative cluster is tested — never all K. Returns dict:
    {decision: stay|move, confidence, reason}.
    """
    text = chunk.get("text", "")
    if len(text) > _MAX_CHUNK_CHARS:
        text = text[:_MAX_CHUNK_CHARS] + "…[truncated]"
    heading_line = f" heading: {chunk['heading']}" if chunk.get("heading") else ""
    user_msg = _REASSIGN_USER.format(
        chunk_id=chunk.get("id", "?"),
        heading_line=heading_line,
        chunk_text=text,
        cur_id=cur_id,
        cur_theme=cur_theme or "(no theme)",
        cur_summary=cur_summary or "(no summary)",
        alt_id=alt_id,
        alt_theme=alt_theme or "(no theme)",
        alt_summary=alt_summary or "(no summary)",
    )
    raw = _chat(client, model, session_id, _REASSIGN_SYSTEM, user_msg)
    try:
        result = _parse_json(raw)
    except json.JSONDecodeError:
        result = {"decision": "stay", "confidence": 0.0, "reason": raw}
    result.setdefault("decision", "stay")
    result["confidence"] = float(result.get("confidence", 0.0) or 0.0)
    return result


# ── numpy helpers (no LLM) ─────────────────────────────────────────────────────

def _cluster_centroids(
    reduced_body: np.ndarray,
    labels: np.ndarray,
    cluster_ids: list[str],
) -> dict[str, np.ndarray]:
    """Mean reduced-body embedding per cluster (noise clusters never passed in)."""
    cents: dict[str, np.ndarray] = {}
    for cid in cluster_ids:
        idx = np.where(labels == int(cid))[0]
        if len(idx) == 0:
            continue
        cents[cid] = reduced_body[idx].mean(axis=0)
    return cents


def _prefilter_redundancy_clusters(
    cluster_ids: list[str],
    reduced_body: np.ndarray,
    labels: np.ndarray,
    sim_prefilter: float,
) -> list[str]:
    """Return cluster IDs that have at least one centroid-cosine partner >= threshold."""
    cents = _cluster_centroids(reduced_body, labels, cluster_ids)
    ids   = list(cents)
    keep: set[str] = set()
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            va, vb = cents[ids[a]], cents[ids[b]]
            na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
            if na == 0.0 or nb == 0.0:
                continue
            cos = float(va @ vb) / (na * nb)
            if cos >= sim_prefilter:
                keep.add(ids[a])
                keep.add(ids[b])
    return [c for c in cluster_ids if c in keep]


def reassignment_candidates(
    combined_dist: np.ndarray,
    labels: np.ndarray,
    coherence: dict[str, dict],
    silhouette_threshold: float,
    reassign_cap: int,
) -> tuple[list[dict], int]:
    """Pure-numpy candidate generation for chunk reassignment (NO LLM).

    suspects = {i : per-sample silhouette(i) < threshold} ∪ (all coherence outlier_chunk_ids),
    restricted to non-noise chunks. For each suspect, alt(i) = the cluster (≠ its own, ≠ noise)
    with the smallest mean combined-distance to i. candidates = the `reassign_cap` suspects with
    the lowest silhouette (fixed budget, independent of N and K).

    Returns (candidates, n_suspects) where each candidate is
    {chunk_id, current_cluster, alt_cluster, silhouette}. alt_cluster is always != current.
    """
    labels = np.asarray(labels)
    n = len(labels)
    non_noise = labels >= 0
    valid = np.unique(labels[non_noise])
    if len(valid) < 2:
        return [], 0   # no alternative cluster exists → reassignment impossible

    idx_nn   = np.where(non_noise)[0]
    sub_dist = combined_dist[np.ix_(idx_nn, idx_nn)]
    sub_lbl  = labels[idx_nn]
    sil = np.full(n, np.nan, dtype=float)
    if len(np.unique(sub_lbl)) >= 2 and len(sub_lbl) >= 2:
        try:
            sil[idx_nn] = silhouette_samples(sub_dist, sub_lbl, metric="precomputed")
        except Exception:
            pass

    members = {int(l): np.where(labels == l)[0] for l in valid}

    def _alt(i: int) -> int:
        li = int(labels[i])
        best_c, best_d = None, float("inf")
        for c, idxs in members.items():
            if c == li:
                continue
            md = float(combined_dist[i, idxs].mean())
            if md < best_d:
                best_d, best_c = md, c
        return best_c

    sil_suspects = {
        int(i) for i in idx_nn
        if not np.isnan(sil[i]) and sil[i] < silhouette_threshold
    }
    outlier_suspects: set[int] = set()
    for cid, res in coherence.items():
        if cid == "-1":
            continue
        for oid in res.get("outlier_chunk_ids", []) or []:
            if isinstance(oid, bool):
                continue
            if isinstance(oid, int) and 0 <= oid < n and non_noise[oid]:
                outlier_suspects.add(int(oid))

    suspects = sil_suspects | outlier_suspects
    ordered  = sorted(
        suspects,
        key=lambda i: (sil[i] if not np.isnan(sil[i]) else float("inf")),
    )
    chosen = ordered[:reassign_cap]

    candidates = [
        {
            "chunk_id":        int(i),
            "current_cluster": int(labels[i]),
            "alt_cluster":     int(_alt(i)),
            "silhouette":      (None if np.isnan(sil[i]) else round(float(sil[i]), 6)),
        }
        for i in chosen
    ]
    return candidates, len(suspects)


# ── Step 2: cluster redundancy (Tier 1 + Tier 2) ───────────────────────────────

def evaluate_cluster_redundancy(
    coherence: dict[str, dict],
    client: OpenAI,
    model: str,
    session_id: str,
    *,
    reduced_body: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    sim_prefilter: float = 0.6,
    prefilter_min_k: int = 25,
    max_workers: int = 1,
) -> dict:
    """Detect redundant clusters via Tier-1 theme grouping + Tier-2 summary confirmation.

    Tier 1 issues exactly ONE LLM call (over the considered clusters' themes). Tier 2 issues
    one call per flagged group (its clusters' summaries only). For K >= prefilter_min_k a
    centroid-cosine prefilter restricts Tier 1 to clusters with a near neighbour.

    distinctness_score = 1 - (clusters_recommended_for_merge / K), where
    clusters_recommended_for_merge = Σ over confirmed merge groups of (group_size − 1)
    (the number of clusters that would be absorbed by merging). K == 1 → 1.0.
    """
    cluster_ids = [cid for cid in coherence if cid != "-1"]
    k = len(cluster_ids)
    empty = {
        "merge_groups":       [],
        "tier1_groups":       [],
        "distinctness_score": 1.0,
        "n_clusters":         k,
        "prefiltered":        False,
    }
    if k <= 1:
        return empty

    eligible    = cluster_ids
    prefiltered = False
    if k >= prefilter_min_k and reduced_body is not None and labels is not None:
        eligible    = _prefilter_redundancy_clusters(
            cluster_ids, reduced_body, np.asarray(labels), sim_prefilter
        )
        prefiltered = True
        if len(eligible) < 2:
            empty["prefiltered"] = True
            return empty

    themes = [
        {"cluster_id": cid, "dominant_theme": coherence[cid].get("dominant_theme", "")}
        for cid in eligible
    ]
    tier1_groups = evaluate_redundancy_tier1(themes, client, model, session_id)

    valid_groups = [g for g in tier1_groups
                    if len([c for c in g["cluster_ids"] if c in coherence and c != "-1"]) >= 2]

    def _tier2(g):
        ids = [c for c in g["cluster_ids"] if c in coherence and c != "-1"]
        summaries = {c: coherence[c].get("cluster_summary", "") for c in ids}
        verdict = evaluate_redundancy_tier2(ids, summaries, client, model, session_id)
        return g, ids, verdict

    merge_groups: list[dict] = []
    for g, ids, verdict in _parallel(_tier2, valid_groups, max_workers):
        if verdict.get("decision") == "merge":
            merge_groups.append({
                "cluster_ids":      ids,
                "relation":         g.get("relation", ""),
                "tier1_confidence": g.get("confidence", 0.0),
                "confidence":       verdict.get("confidence", 0.0),
                "reason":           verdict.get("reason", ""),
            })

    recommended  = sum(len(g["cluster_ids"]) - 1 for g in merge_groups)
    distinctness = max(0.0, min(1.0, 1.0 - recommended / k))
    return {
        "merge_groups":       merge_groups,
        "tier1_groups":       tier1_groups,
        "clusters_recommended_for_merge": recommended,
        "distinctness_score": round(distinctness, 6),
        "n_clusters":         k,
        "prefiltered":        prefiltered,
    }


# ── Step 3: chunk reassignment ─────────────────────────────────────────────────

def evaluate_chunk_reassignment(
    coherence: dict[str, dict],
    chunk_map: dict[int, dict],
    combined_dist: np.ndarray,
    labels: np.ndarray,
    client: OpenAI,
    model: str,
    session_id: str,
    *,
    silhouette_threshold: float = 0.0,
    reassign_cap: int = 25,
    max_workers: int = 1,
) -> dict:
    """Verify whether suspect chunks belong in their nearest alternative cluster.

    Candidates come from `reassignment_candidates` (pure numpy). Each candidate triggers ONE
    LLM call comparing it against exactly its one alternative cluster.

    boundary_purity = 1 - (confidence-weighted confirmed moves / candidates_evaluated);
    1.0 when no candidates are evaluated.
    """
    candidates, n_suspects = reassignment_candidates(
        combined_dist, np.asarray(labels), coherence, silhouette_threshold, reassign_cap
    )

    def _pair(cand):
        i     = cand["chunk_id"]
        cur   = cand["current_cluster"]
        alt   = cand["alt_cluster"]
        chunk = chunk_map.get(i, {"id": i, "text": "", "heading": ""})
        cur_r = coherence.get(str(cur), {})
        alt_r = coherence.get(str(alt), {})
        res = evaluate_reassignment_pair(
            chunk,
            str(cur), cur_r.get("dominant_theme", ""), cur_r.get("cluster_summary", ""),
            str(alt), alt_r.get("dominant_theme", ""), alt_r.get("cluster_summary", ""),
            client, model, session_id,
        )
        return cand, res

    evaluated: list[dict] = []
    confirmed_moves = 0
    weighted_moves  = 0.0
    for cand, res in _parallel(_pair, candidates, max_workers):
        decision = res.get("decision", "stay")
        conf     = float(res.get("confidence", 0.0) or 0.0)
        if decision == "move":
            confirmed_moves += 1
            weighted_moves  += conf
        evaluated.append({
            "chunk_id":        cand["chunk_id"],
            "current_cluster": cand["current_cluster"],
            "alt_cluster":     cand["alt_cluster"],
            "decision":        decision,
            "confidence":      conf,
            "reason":          res.get("reason", ""),
            "silhouette":      cand["silhouette"],
        })

    n_eval = len(candidates)
    purity = 1.0 if n_eval == 0 else max(0.0, 1.0 - weighted_moves / n_eval)
    return {
        "evaluated":            evaluated,
        "n_suspects":           n_suspects,
        "candidates_evaluated": n_eval,
        "confirmed_moves":      confirmed_moves,
        "boundary_purity":      round(purity, 6),
    }


# ── Step 4: aggregate quality ──────────────────────────────────────────────────

def compute_cluster_quality(
    coherence: dict[str, dict],
    redundancy: dict,
    reassignment: dict,
    weights: dict[str, float] | None = None,
) -> dict:
    """Combine coherence, distinctness, and boundary purity into one quality vector + score.

    mean_coherence_norm = mean(coherence score) / 5
    cluster_quality     = w_coh*mean_coherence_norm + w_dist*distinctness + w_pur*purity
    All three components are kept so they can drive variant ranking (many merges ⇒ k too
    high; many confirmed moves + low coherence ⇒ k too low / wrong geometry).
    """
    weights = weights or {}
    w_coh  = float(weights.get("coherence",    0.5))
    w_dist = float(weights.get("distinctness", 0.25))
    w_pur  = float(weights.get("purity",       0.25))

    coh_scores = [v["score"] for v in coherence.values() if isinstance(v.get("score"), int)]
    mean_coh_norm = (sum(coh_scores) / len(coh_scores) / 5.0) if coh_scores else 0.0
    distinctness  = float(redundancy.get("distinctness_score", 1.0))
    purity        = float(reassignment.get("boundary_purity", 1.0))

    quality = w_coh * mean_coh_norm + w_dist * distinctness + w_pur * purity
    quality = max(0.0, min(1.0, quality))
    return {
        "mean_coherence_norm": round(mean_coh_norm, 6),
        "distinctness_score":  round(distinctness, 6),
        "boundary_purity":     round(purity, 6),
        "cluster_quality":     round(quality, 6),
        "weights":             {"coherence": w_coh, "distinctness": w_dist, "purity": w_pur},
    }


# ── intrusion test: forced-choice odd-one-out ─────────────────────────────────
# A clustering-quality probe (adapted from the read-only scorecard framework).
# For one cluster we build several independent panels; each panel is a handful of
# genuine cluster members plus exactly ONE intruder chunk sampled from a DIFFERENT
# cluster, then shuffled.  The LLM must name the odd-one-out in every panel.  A high
# pass rate means the cluster is distinct enough that foreign chunks stand out; a
# low pass rate means the cluster is loose / over-merged.  All panels are judged in
# ONE call.  Purely diagnostic — nothing is moved or relabelled.

_INTRUSION_DEFAULT_MEMBERS = 4
_INTRUSION_DEFAULT_TRIALS  = 5

_INTRUSION_SYSTEM = """\
You are given several independent GROUPS of numbered text chunks. In each group, all but ONE
chunk were drawn from the same cluster; exactly one is an intruder from a different cluster.
For each group independently, identify the intruder. This is a forced choice — name exactly one
number per group even if the group looks loose. Treat each group separately; the numbering
restarts within each group.

Respond with ONLY a valid JSON object — no markdown fences, no preamble, no trailing text."""

_INTRUSION_USER = """\
{groups_text}

For each group above, exactly one chunk was drawn from a different cluster than the others.
Identify that intruder per group. Respond with ONLY this JSON structure:
{{
  "intrusion": [
    {{"group": <group number>, "reason": "<one short sentence>", "score": <the chunk number that does NOT belong>}}
  ]
}}"""


def _fmt_intrusion_chunk(c: dict, pos: int) -> str:
    """Format one panel chunk as a position-numbered item (id hidden so the model
    must judge by content, not by chunk identity)."""
    heading = f"  heading: {c['heading']}" if c.get("heading") else ""
    text    = c["text"]
    if len(text) > _MAX_CHUNK_CHARS:
        text = text[:_MAX_CHUNK_CHARS] + "…[truncated]"
    lines = [f"[{pos}]"]
    if heading:
        lines.append(heading)
    lines.append(text)
    return "\n".join(lines)


def evaluate_intrusion(
    community_id: str,
    member_chunks: list[dict],
    intruder_pool: list[dict],
    client: OpenAI,
    model: str,
    session_id: str,
    n_members: int | None = None,
    n_trials: int | None = None,
    seed: int = 42,
) -> dict:
    """Run the forced-choice intrusion test for one community.

    Args:
        community_id:  string key of the community under test.
        member_chunks: chunk dicts belonging to this community.
        intruder_pool: chunk dicts from OTHER communities (the intruder source).
        client, model, session_id: API config.
        n_members:     genuine members per panel (default 4, capped at cluster size).
        n_trials:      number of panels (default 5).
        seed:          RNG seed so panel construction is reproducible.

    Returns:
        Dict with keys: community_id, pass_rate (fraction of panels solved, or None
        if the test could not run), n_trials, and per-panel trials
        [{intruder_pos, picked, correct, reason}].
    """
    n_members = n_members or _INTRUSION_DEFAULT_MEMBERS
    n_trials  = n_trials  or _INTRUSION_DEFAULT_TRIALS
    if len(member_chunks) < 2 or not intruder_pool:
        return {"community_id": community_id, "pass_rate": None, "n_trials": 0, "trials": []}

    rng = random.Random(seed)
    m   = min(n_members, len(member_chunks))
    panels: list[tuple[list[dict], int]] = []   # (shuffled_chunks, intruder_pos_1based)
    for _ in range(n_trials):
        members  = rng.sample(member_chunks, m)
        intruder = rng.choice(intruder_pool)
        items    = members + [intruder]
        order    = list(range(len(items)))
        rng.shuffle(order)
        shuffled     = [items[i] for i in order]
        intruder_pos = order.index(len(items) - 1) + 1   # 1-based position of the intruder
        panels.append((shuffled, intruder_pos))

    groups_text = "\n\n".join(
        f"GROUP {g + 1}:\n" + "\n\n".join(_fmt_intrusion_chunk(sh[i], i + 1) for i in range(len(sh)))
        for g, (sh, _) in enumerate(panels)
    )
    raw = _chat(client, model, session_id, _INTRUSION_SYSTEM,
                _INTRUSION_USER.format(groups_text=groups_text))

    picked: dict[int, tuple] = {}   # group_number → (score, reason)
    try:
        parsed = _parse_json(raw)
        items  = parsed.get("intrusion", []) if isinstance(parsed, dict) else []
        for it in items if isinstance(items, list) else []:
            try:
                picked[int(it.get("group"))] = (it.get("score"), it.get("reason", ""))
            except (TypeError, ValueError):
                continue
    except json.JSONDecodeError:
        pass

    trials, passes = [], 0
    for g, (_, intruder_pos) in enumerate(panels, start=1):
        sc, reason = picked.get(g, (None, ""))
        try:
            correct = int(sc) == intruder_pos
        except (TypeError, ValueError):
            correct = False
        passes += int(correct)
        trials.append({"intruder_pos": intruder_pos, "picked": sc, "correct": correct, "reason": reason})

    return {
        "community_id": community_id,
        "pass_rate":    round(passes / len(panels), 4),
        "n_trials":     len(panels),
        "trials":       trials,
    }
