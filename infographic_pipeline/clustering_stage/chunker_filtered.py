"""Section-aware markdown chunker WITH aggressive boilerplate filtering.

This is an alternate chunker, selectable per run via `--chunker filtered`.
It follows the same structural rules as the default `chunker.py` but adds:

  * Footer stripping: everything from the first footer-sentinel line onwards
    (©, privacy/cookies statements, RSS, "Incorporated by Reference",
    "INDEX TO EXHIBITS", …) is dropped. Only the tail of the document is
    scanned so cover-page copyright lines do not trigger truncation.
  * An expanded boilerplate-header skip list (SEC 10-K/10-Q structural
    sections, exhibit indices, website/press-release footer boilerplate).
  * CSS/JS fragment headings (containing { } ;) are skipped.
  * Short fragments (< MIN_WORDS words) are dropped unless they are tables.
  * Table-aware splitting: [TABLE: …] blocks are atomic and never cut.
  * Per-chunk `embed_text`: for tables this is the structural labels only
    (numeric cells stripped); for prose it equals `text`. `is_table` flags
    table chunks.

Structural rules (shared with the default chunker):
  * Level-1 (#) and level-2 (##) headings force a chunk break.
  * Deeper headings (###+ ) stay inline inside their parent segment's body.
  * Target ~1000 tokens per chunk, hard cap 1024 (tiktoken cl100k_base).
  * position = section_idx*100 + subsection_idx*10 + chunk_idx_within_section
    section_idx  counts # headings in order of appearance (1-based).
    subsection_idx counts ## within the current # (1-based; 0 if no ## yet).
  * Each chunk stores its heading (most-recent ## title, else most-recent #
    title, else "" for any preamble before the first heading).
  * neighborhood_text = prev chunk text + this chunk text + next chunk text,
    where prev/next are the immediately adjacent chunks regardless of section.
  * HTML tables are converted to readable prose before chunking.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import tiktoken

from .html_table_to_text import html_table_to_text

_ENC = tiktoken.get_encoding("cl100k_base")

TARGET_TOKENS = 1000
MAX_TOKENS = 1024
MIN_WORDS = 20
TABLE_MAX_TOKENS = 5000
TABLE_OVERLAP_TOKENS = 1000

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


# ── Footer stripping ──────────────────────────────────────────────────────────

# Lines matching any of these patterns signal the start of a page footer.
# Everything from the first match to end-of-document is dropped.
_FOOTER_SENTINELS = re.compile(
    r"(?:"
    r"©\s*20\d\d"                          # © 2024 …
    r"|See\s+All\s+Articles"
    r"|Connect\s+With\s+Us"
    r"|Subscribe\s+to\s+our"
    r"|Global\s+Privacy\s+Statement"
    r"|Cookies\s+Statement"
    r"|Do\s+Not\s+Sell\s+My\s+Information"
    r"|Modern\s+Slavery"
    r"|Web\s+Accessibility"
    r"|RSS\s+Feed"
    r"|Incorporated\s+by\s+Reference"
    r"|INDEX\s+TO\s+EXHIBITS"
    r")",
    re.IGNORECASE,
)


def _strip_footer(md_text: str) -> str:
    """Remove everything from the first footer-sentinel line onwards.

    Only scans the last 40% of the document (or last 60 lines, whichever is
    larger) so that cover-page copyright lines don't trigger truncation.
    """
    lines = md_text.splitlines()
    n = len(lines)
    scan_from = max(0, min(n - 60, int(n * 0.60)))
    for i in range(scan_from, n):
        if _FOOTER_SENTINELS.search(lines[i]):
            return "\n".join(lines[:i])
    return md_text


# ── Boilerplate filter ────────────────────────────────────────────────────────

_SKIP_HEADERS = {
    "table of contents", "mark one", "documents incorporated", "page no",
    "signature", "summary of trademarks",
    "securities registered", "for the quarterly period", "for the transition",
    "commission file", "item 6", "item 4. mine",
    "item 9b", "item 9c", "item 16", "item 1b",
    # SEC 10-K/10-Q structural sections (exhibit index, cover-page items)
    "part iv", "part iii", "item 15", "item 16",
    "index to exhibits", "exhibit index", "exhibit number",
    "incorporated by reference",
    # press-release / website footer boilerplate
    "stay updated", "rss feed", "about hilton",
    "global privacy statement", "cookies statement", "site usage agreement",
    "do not sell my information", "personal data requests",
    "web accessibility", "modern slavery", "corporate responsibility",
    "media contact", "© 2024", "© 2025",
}

_CSS_RE = re.compile(r"[{};]")   # CSS/JS fragments that end up as headings


def _is_boilerplate(title: str) -> bool:
    t = title.lower()
    if _CSS_RE.search(title):
        return True
    return any(s in t for s in _SKIP_HEADERS)


# ── HTML table → readable prose ───────────────────────────────────────────────

def _clean_body(raw: str) -> str:
    """Convert HTML tables to prose (pandas), strip remaining tags/noise."""
    body = re.sub(
        r"<table.*?</table>",
        lambda m: f" [TABLE: {html_table_to_text(m.group(0))}] ",
        raw, flags=re.DOTALL | re.IGNORECASE,
    )
    body = re.sub(r"<[^>]+>", " ", body)
    body = re.sub(r"[☒☐●•]", " ", body)
    body = re.sub(r"https?://\S+", " ", body)
    return re.sub(r"\s+", " ", body).strip()


# ── Chunk dataclass ───────────────────────────────────────────────────────────

@dataclass
class Chunk:
    id: int
    section_idx: int
    subsection_idx: int
    chunk_idx_within_section: int
    position: int
    heading: str
    text: str
    embed_text: str = ""   # body embedding input; for tables: headers+context; else == text
    is_table: bool = False
    neighborhood_text: str = ""
    token_count: int = 0
    doc_id: int = 0
    doc_name: str = ""


_TABLE_INNER_RE = re.compile(r"^\[TABLE:\s*(.*)\]$", re.DOTALL)


def _table_embed_text(table_prose: str, heading: str, context_above: str) -> str:
    """Build embed text for a table using only its structural labels.

    Keeps: column/row headings and caption words only.
    Strips: numeric cell values, context above, section prefix.
    """
    m = _TABLE_INNER_RE.match(table_prose.strip())
    inner = m.group(1).strip() if m else table_prose

    # Remove numeric/symbol cells, keep label words only
    label_words = re.sub(r"[$\d,.()\-%]+", " ", inner)
    label_words = re.sub(r"\s+", " ", label_words).strip()[:300]
    return label_words


def _count_tokens(s: str) -> int:
    return len(_ENC.encode(s, disallowed_special=()))


def _split_large_table(table_text: str) -> list[str]:
    """Split an oversized [TABLE: ...] into overlapping token-window pieces.

    Encodes the inner content to token IDs, slices windows of TABLE_MAX_TOKENS
    with TABLE_OVERLAP_TOKENS overlap, then decodes each window and re-wraps it
    as [TABLE: ...] so downstream code treats all pieces as table chunks.
    """
    m = _TABLE_INNER_RE.match(table_text.strip())
    inner = m.group(1).strip() if m else table_text.strip()

    token_ids = _ENC.encode(inner, disallowed_special=())
    total = len(token_ids)
    step = TABLE_MAX_TOKENS - TABLE_OVERLAP_TOKENS  # advance per window

    pieces: list[str] = []
    start = 0
    while start < total:
        end = min(start + TABLE_MAX_TOKENS, total)
        window_text = _ENC.decode(token_ids[start:end])
        pieces.append(f"[TABLE: {window_text}]")
        if end == total:
            break
        start += step

    return pieces


def _split_long_block(block: str) -> list[str]:
    """Split a text block into ~TARGET_TOKENS pieces.

    [TABLE: ...] blocks are atomic — never cut inside one. If a table would
    straddle the cap, flush the current chunk first and start a new one with
    the whole table.
    """
    if _count_tokens(block) <= MAX_TOKENS:
        return [block.strip()] if block.strip() else []

    # Tokenise into atomic units: TABLE blocks stay whole, everything else
    # splits on blank lines.
    _TABLE_RE = re.compile(r"(\[TABLE:.*?\])", re.DOTALL)
    raw_units: list[str] = []
    for part in _TABLE_RE.split(block):
        if part.startswith("[TABLE:"):
            raw_units.append(part.strip())
        else:
            raw_units.extend(p for p in re.split(r"\n\s*\n", part) if p.strip())

    pieces: list[str] = []
    cur: list[str] = []
    cur_tok = 0

    def _flush_cur():
        if cur:
            pieces.append("\n\n".join(cur))
        cur.clear()

    for unit in raw_units:
        u_tok = _count_tokens(unit)

        if unit.startswith("[TABLE:"):
            # Split oversized tables into overlapping windows; normal-sized
            # tables remain atomic so subsequent paragraphs can still join them.
            table_pieces = (
                _split_large_table(unit) if u_tok > TABLE_MAX_TOKENS else [unit]
            )
            for tpiece in table_pieces:
                tp_tok = _count_tokens(tpiece)
                if cur_tok + tp_tok > TARGET_TOKENS and cur:
                    _flush_cur()
                    cur_tok = 0
                cur.append(tpiece)
                cur_tok += tp_tok
        elif u_tok > MAX_TOKENS:
            # Paragraph too long — split at sentence boundaries
            if cur:
                _flush_cur()
                cur_tok = 0
            sentences = re.split(r"(?<=[.!?])\s+", unit)
            buf: list[str] = []
            buf_tok = 0
            for s in sentences:
                s_tok = _count_tokens(s)
                if buf_tok + s_tok > TARGET_TOKENS and buf:
                    pieces.append(" ".join(buf))
                    buf, buf_tok = [], 0
                buf.append(s)
                buf_tok += s_tok
            if buf:
                pieces.append(" ".join(buf))
        else:
            if cur_tok + u_tok > TARGET_TOKENS and cur:
                _flush_cur()
                cur_tok = 0
            cur.append(unit)
            cur_tok += u_tok

    _flush_cur()
    return [p.strip() for p in pieces if p.strip()]


# ── Public interface ──────────────────────────────────────────────────────────

def chunk_markdown(md_text: str, doc_name: str = "") -> list[Chunk]:
    """Walk the markdown, emit chunks per the rules above."""
    md_text = _strip_footer(md_text)
    lines = md_text.splitlines()

    segments: list[tuple[int, str, list[str]]] = []
    cur_level = 0
    cur_title = ""
    cur_body: list[str] = []

    def _flush() -> None:
        if cur_body or cur_title:
            segments.append((cur_level, cur_title, cur_body[:]))

    for line in lines:
        m = _HEADING_RE.match(line)
        if m and len(m.group(1)) <= 2:
            _flush()
            cur_level = len(m.group(1))
            cur_title = m.group(2).strip()
            cur_body = []
        else:
            cur_body.append(line)
    _flush()

    chunks: list[Chunk] = []
    section_idx = 0
    subsection_idx = 0
    next_id = 0

    for level, title, body_lines in segments:
        # skip boilerplate sections entirely
        if _is_boilerplate(title):
            continue

        if level == 0:
            section_idx = 0
            subsection_idx = 0
            heading = ""
        elif level == 1:
            section_idx += 1
            subsection_idx = 0
            heading = title
        else:
            if section_idx == 0:
                section_idx = 1
            subsection_idx += 1
            heading = title

        # clean HTML tables and strip tags before splitting
        body_text = _clean_body("\n".join(body_lines))
        if not body_text:
            continue

        pieces = _split_long_block(body_text)
        if not pieces:
            continue

        for j, piece in enumerate(pieces):
            is_tbl = piece.startswith("[TABLE:")
            if not is_tbl and len(piece.split()) < MIN_WORDS:
                continue
            position = section_idx * 100 + subsection_idx * 10 + j
            if is_tbl:
                embed = _table_embed_text(piece, heading, "")
            else:
                embed = piece
            chunks.append(
                Chunk(
                    id=next_id,
                    section_idx=section_idx,
                    subsection_idx=subsection_idx,
                    chunk_idx_within_section=j,
                    position=position,
                    heading=heading,
                    text=piece,
                    embed_text=embed,
                    is_table=is_tbl,
                    token_count=_count_tokens(piece),
                    doc_name=doc_name,
                )
            )
            next_id += 1

    _NEIGH_MAX_TOKENS = 8000
    for i, c in enumerate(chunks):
        parts: list[str] = []
        if i > 0:
            parts.append(chunks[i - 1].text)
        parts.append(c.text)
        if i + 1 < len(chunks):
            parts.append(chunks[i + 1].text)
        neigh = "\n\n".join(p for p in parts if p).strip()
        # Clamp to stay within the embedding model's 8192-token limit.
        neigh_ids = _ENC.encode(neigh, disallowed_special=())
        if len(neigh_ids) > _NEIGH_MAX_TOKENS:
            neigh = _ENC.decode(neigh_ids[:_NEIGH_MAX_TOKENS])
        c.neighborhood_text = neigh

    return chunks


def save_chunks(chunks: list[Chunk], out_path: Path) -> Path:
    out_path.write_text(
        json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path
