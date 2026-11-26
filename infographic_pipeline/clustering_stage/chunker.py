"""Section-aware markdown chunker.

Rules:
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
  * Boilerplate sections (ToC, signatures, SEC cover items) are skipped.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from html.parser import HTMLParser
from pathlib import Path

import tiktoken

_ENC = tiktoken.get_encoding("cl100k_base")

TARGET_TOKENS = 1000
MAX_TOKENS = 1024

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*\S)\s*$")


# ── Boilerplate filter ────────────────────────────────────────────────────────

_SKIP_HEADERS = {
    "table of contents", "mark one", "documents incorporated", "page no",
    "signature", "summary of trademarks",
    "securities registered", "for the quarterly period", "for the transition",
    "commission file", "item 6", "item 4. mine",
    "item 9b", "item 9c", "item 16", "item 1b",
}

def _is_boilerplate(title: str) -> bool:
    t = title.lower()
    return any(s in t for s in _SKIP_HEADERS)


# ── HTML table → readable prose ───────────────────────────────────────────────

class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows, self._row, self._cell, self._in = [], [], [], False

    def handle_starttag(self, tag, attrs):
        if tag == "tr":           self._row = []
        elif tag in ("td", "th"): self._cell = []; self._in = True

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self._row.append(" ".join(self._cell).strip()); self._in = False
        elif tag == "tr":
            if self._row: self.rows.append(self._row)

    def handle_data(self, data):
        if self._in: self._cell.append(data.strip())


def _table_to_prose(html: str) -> str:
    p = _TableParser(); p.feed(html)
    rows = [r for r in p.rows if any(c.strip() for c in r)]
    if not rows: return ""
    header = rows[0] if not any(re.search(r"[\$%]|\d{3,}", c) for c in rows[0]) else None
    data   = rows[1:] if header else rows
    parts  = []
    for row in data[:50]:
        cells = [c for c in row if c.strip()]
        if not cells: continue
        label, values = cells[0], cells[1:]
        if header and len(header) > 1:
            paired = ", ".join(
                f"{header[i+1]}: {v}" for i, v in enumerate(values)
                if i + 1 < len(header) and v.strip()
            )
        else:
            paired = " | ".join(v for v in values if v.strip())
        parts.append(f"{label} — {paired}" if paired else label)
    return ". ".join(parts) + "." if parts else ""


def _clean_body(raw: str) -> str:
    """Convert HTML tables to prose, strip remaining tags/noise."""
    body = re.sub(
        r"<table.*?</table>",
        lambda m: f" [TABLE: {_table_to_prose(m.group(0))}] ",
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
    neighborhood_text: str = ""
    token_count: int = 0
    doc_id: int = 0
    doc_name: str = ""


def _count_tokens(s: str) -> int:
    return len(_ENC.encode(s, disallowed_special=()))


def _split_long_block(block: str) -> list[str]:
    """Split a text block that exceeds MAX_TOKENS into ~TARGET_TOKENS pieces."""
    if _count_tokens(block) <= MAX_TOKENS:
        return [block.strip()] if block.strip() else []

    paras = [p for p in re.split(r"\n\s*\n", block) if p.strip()]
    pieces: list[str] = []
    cur: list[str] = []
    cur_tok = 0
    for p in paras:
        p_tok = _count_tokens(p)
        if p_tok > MAX_TOKENS:
            if cur:
                pieces.append("\n\n".join(cur))
                cur, cur_tok = [], 0
            sentences = re.split(r"(?<=[.!?])\s+", p)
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
            continue
        if cur_tok + p_tok > TARGET_TOKENS and cur:
            pieces.append("\n\n".join(cur))
            cur, cur_tok = [], 0
        cur.append(p)
        cur_tok += p_tok
    if cur:
        pieces.append("\n\n".join(cur))
    return [p.strip() for p in pieces if p.strip()]


# ── Public interface ──────────────────────────────────────────────────────────

def chunk_markdown(md_text: str) -> list[Chunk]:
    """Walk the markdown, emit chunks per the rules above."""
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
            position = section_idx * 100 + subsection_idx * 10 + j
            chunks.append(
                Chunk(
                    id=next_id,
                    section_idx=section_idx,
                    subsection_idx=subsection_idx,
                    chunk_idx_within_section=j,
                    position=position,
                    heading=heading,
                    text=piece,
                    token_count=_count_tokens(piece),
                )
            )
            next_id += 1

    for i, c in enumerate(chunks):
        parts: list[str] = []
        if i > 0:
            parts.append(chunks[i - 1].text)
        parts.append(c.text)
        if i + 1 < len(chunks):
            parts.append(chunks[i + 1].text)
        c.neighborhood_text = "\n\n".join(p for p in parts if p).strip()

    return chunks


def save_chunks(chunks: list[Chunk], out_path: Path) -> Path:
    out_path.write_text(
        json.dumps([asdict(c) for c in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return out_path
