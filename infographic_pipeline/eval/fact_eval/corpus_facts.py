"""LLM fact extraction over the corpus (alternative to raw-sentence units).

Pipeline change: instead of using cleaned sentences as the units we compare the
reference infographic-facts against, we first pass the whole corpus through an
LLM (gpt-4.1-nano) and use the *extracted fact list* as the units.

Chunking (topic-aware, structural):
  * clean + sentence-split each file (reusing sentencize.py — keeps tables,
    drops fluff/footers), never crossing file boundaries;
  * a markdown heading starts a new section (topic edge);
  * greedily pack sentences of the SAME section into <=512-token chunks
    (o200k_base, matching gpt-4.1); a section longer than 512 tokens splits into
    several same-topic chunks at sentence boundaries.
So a chunk never mixes two heading-sections ⇒ topic-aware.

Extraction: one LLM call per chunk, 16 concurrent. Each call returns a JSON
fact list. Facts are concatenated in chunk order (document order preserved for
the downstream sliding window). The combined fact list is cached keyed on the
chunk texts + model + prompt version, so re-runs and different reference-fact
JSONs reuse it.
"""

from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import tiktoken
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_random_exponential

from .sentencize import sentences_from_markdown

_ENC = tiktoken.get_encoding("o200k_base")
CHUNK_TOKENS = 512
PROMPT_VERSION = "v1"

# ── extraction prompt ─────────────────────────────────────────────────────────

EXTRACT_SYSTEM = (
    "You are a meticulous information-extraction engine. You are given a CHUNK of a "
    "larger document. Extract every self-contained, useful piece of information in the "
    "chunk as an atomic \"fact\".\n\n"
    "A fact is any statement carrying real informational content a reader might need: "
    "claims, definitions, findings, numeric values / metrics / percentages / currency, "
    "dates, named entities and their relationships, causes and effects, methods, "
    "comparisons, and concrete results.\n\n"
    "Rules:\n"
    "1. ATOMIC: one discrete fact per item. Split compound sentences that carry several "
    "facts; never merge unrelated facts.\n"
    "2. SELF-CONTAINED: resolve pronouns and references using ONLY this chunk so each "
    "fact stands alone (e.g. 'It grew 12%' -> 'Adobe Digital Media ARR grew 12%'). Do "
    "not add context that is not in the chunk.\n"
    "3. FAITHFUL: extract only what the chunk states. No inference, no outside knowledge, "
    "no invented or extrapolated numbers. Preserve numbers, units, dates and proper "
    "nouns exactly as written.\n"
    "4. KEEP QUANTITATIVE DETAIL: every figure, metric, %, currency amount and table "
    "value is a fact, stated together with what it refers to.\n"
    "5. DROP FLUFF: skip marketing filler, transitions, rhetorical questions, generic "
    "boilerplate, navigation/footers, and citations with no informational content. If "
    "the chunk is entirely fluff, return an empty list.\n"
    "6. NO DUPLICATION within the chunk.\n\n"
    "Return STRICTLY a JSON object of the form {\"facts\": [\"fact 1\", \"fact 2\", ...]}, "
    "an ordered array of fact strings in the order the information appears. No commentary."
)

EXTRACT_USER = "CHUNK:\n\"\"\"\n{chunk}\n\"\"\"\n\nReturn the JSON fact list."


# ── chunking ──────────────────────────────────────────────────────────────────

@dataclass
class Chunk:
    chunk_id: int
    doc_id: int
    doc_name: str
    section: int
    n_sentences: int
    n_tokens: int
    text: str


def _find_md_files(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        files = sorted(input_path.rglob("*.md"))
        if not files:
            raise SystemExit(f"No .md files under {input_path}")
        return files
    raise SystemExit(f"--doc does not exist: {input_path}")


def build_chunks(input_path: Path, max_tokens: int = CHUNK_TOKENS,
                 min_words: int = 5) -> list[Chunk]:
    files = _find_md_files(input_path)
    chunks: list[Chunk] = []
    for doc_id, f in enumerate(files):
        sents = sentences_from_markdown(f.read_text(encoding="utf-8"), min_words=min_words)
        i, n = 0, len(sents)
        while i < n:
            sec = sents[i].section
            cur, toks = [], 0
            while i < n and sents[i].section == sec:
                t = len(_ENC.encode(sents[i].text))
                if cur and toks + t > max_tokens:
                    break
                cur.append(sents[i]); toks += t; i += 1
            chunks.append(Chunk(
                chunk_id=len(chunks), doc_id=doc_id, doc_name=f.name, section=sec,
                n_sentences=len(cur), n_tokens=toks,
                text="\n".join(x.text for x in cur),
            ))
    return chunks


# ── extraction ────────────────────────────────────────────────────────────────

@dataclass
class Unit:
    unit_id: int      # global order across the corpus (document order)
    fact: str
    chunk_id: int
    doc_id: int
    doc_name: str
    section: int


@retry(wait=wait_random_exponential(multiplier=1, max=120),
       stop=stop_after_attempt(6), reraise=True)
def _extract_chunk(client: OpenAI, chunk: Chunk, model: str, session_id: str) -> list[str]:
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": EXTRACT_SYSTEM},
            {"role": "user", "content": EXTRACT_USER.format(chunk=chunk.text)},
        ],
        response_format={"type": "json_object"},
        temperature=0,
        max_tokens=1800,
        extra_body={"metadata": {"tags": [
            "is_multimodal:false",
            "task_name:fact_extraction",
            f"session_id:{session_id}",
        ]}},
    )
    content = resp.choices[0].message.content or "{}"
    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        return []
    facts = data.get("facts", []) if isinstance(data, dict) else []
    return [str(x).strip() for x in facts if str(x).strip()]


def _cache_key(chunks: list[Chunk], model: str) -> str:
    h = hashlib.sha256()
    for c in chunks:
        h.update(c.text.encode("utf-8")); h.update(b"\x00")
    h.update(model.encode("utf-8")); h.update(PROMPT_VERSION.encode("utf-8"))
    return h.hexdigest()


def extract_corpus_facts(
    client: OpenAI,
    input_path: Path,
    model: str,
    session_id: str,
    cache_dir: Path,
    max_workers: int = 16,
    max_tokens: int = CHUNK_TOKENS,
) -> tuple[list[Unit], list[Chunk]]:
    """Chunk the corpus, extract facts per chunk (concurrent), return ordered units.

    Cached under cache_dir/facts_{hash}.json keyed on chunk texts + model + prompt.
    """
    chunks = build_chunks(input_path, max_tokens=max_tokens)
    key = _cache_key(chunks, model)
    cache_path = cache_dir / f"facts_{key[:16]}.json"

    if cache_path.exists():
        cached = json.loads(cache_path.read_text())
        units = [Unit(**u) for u in cached["units"]]
        print(f"[extract] cache hit — {cache_path.name} ({len(units)} facts, {len(chunks)} chunks)")
        return units, chunks

    print(f"[extract] {len(chunks)} chunks → gpt calls (model={model}, {max_workers} concurrent)")
    per_chunk: list[list[str]] = [[] for _ in chunks]
    done = 0
    from concurrent.futures import as_completed
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(_extract_chunk, client, c, model, session_id): c.chunk_id
                for c in chunks}
        for fut in as_completed(futs):
            cid = futs[fut]
            per_chunk[cid] = fut.result()
            done += 1
            print(f"[extract]   {done}/{len(chunks)} chunks", end="\r", flush=True)
    print()

    units: list[Unit] = []
    for c in chunks:
        for fact in per_chunk[c.chunk_id]:
            units.append(Unit(unit_id=len(units), fact=fact, chunk_id=c.chunk_id,
                              doc_id=c.doc_id, doc_name=c.doc_name, section=c.section))

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps({
        "model": model, "prompt_version": PROMPT_VERSION, "n_chunks": len(chunks),
        "chunks": [asdict(c) for c in chunks],
        "units": [asdict(u) for u in units],
    }, indent=2, ensure_ascii=False))
    print(f"[extract] {len(units)} facts extracted → cached {cache_path.name}")
    return units, chunks
