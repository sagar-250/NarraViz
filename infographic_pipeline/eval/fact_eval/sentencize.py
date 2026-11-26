"""Markdown -> clean sentence chunks.

Goal: turn a (possibly multi-file, concatenated) markdown document into a list
of prose/numeric sentences suitable for embedding, filtering out as much
structural noise as possible: author/affiliation front-matter, headings, image
tags, HTML wrappers (<details>/<summary>/raw tags), code fences, footnote/URL
lines, and short symbol-only fragments.

Design notes:
  * We deliberately KEEP table content. Many extracted facts are numeric
    (ASRs from Table 1, CLIP scores, etc.), so dropping tables would leave
    those facts ungrounded. Markdown pipe-table rows and `[TABLE: ...]` blocks
    are linearised into one candidate sentence per row (pipes -> ", ") so the
    numbers survive as text.
  * Sentence splitting uses spaCy's rule-based `sentencizer` (no model download
    needed) which handles abbreviations / decimals better than a bare regex.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from pathlib import Path

import spacy

# ── sentence segmenter (rule-based, no model weights) ──────────────────────────
_NLP = spacy.blank("en")
_NLP.add_pipe("sentencizer")
_NLP.max_length = 5_000_000


@dataclass
class Sentence:
    idx: int          # 0-based order in the cleaned stream
    text: str
    kind: str         # "prose" | "table"
    source_line: int  # 1-based line in the concatenated markdown (best effort)
    section: int = 0  # increments at each markdown heading (topic-aware chunking)


# ── line-level filters ─────────────────────────────────────────────────────────

_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+")
_IMAGE_RE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_HTML_TAG_LINE_RE = re.compile(r"^\s*</?(details|summary|table|thead|tbody|div|span|img|figure|figcaption)\b", re.I)
_TR_OPEN_RE = re.compile(r"<tr\b", re.I)
_TR_CLOSE_RE = re.compile(r"</tr>", re.I)
_CELL_RE = re.compile(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", re.I | re.S)
_URL_ONLY_RE = re.compile(r"^\s*(https?://\S+|www\.\S+)\s*$", re.I)
_EMAIL_RE = re.compile(r"^\s*\S+@\S+\.\S+\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
_TABLE_SEP_RE = re.compile(r"^\s*\|?[\s:|-]+\|?\s*$")  # |---|:--:|
_TABLE_TAG_RE = re.compile(r"^\s*\[TABLE:")
_FENCE_RE = re.compile(r"^\s*```")

# Front-matter / affiliation noise that shows up before the abstract in papers.
_AFFILIATION_HINTS = re.compile(
    r"\b(university|institute|department|school of|reviewed on|openreview|"
    r"corresponding author|equal contribution)\b",
    re.I,
)


def _strip_md_inline(text: str) -> str:
    """Remove inline markdown decorations that add embedding noise."""
    text = _IMAGE_RE.sub(" ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)   # [label](url) -> label
    text = re.sub(r"[*_`]{1,3}", "", text)                  # bold/italic/code ticks
    text = re.sub(r"\\([%_&#$])", r"\1", text)              # unescape \% \_ etc.
    text = re.sub(r"<[^>]+>", " ", text)                    # stray inline html
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _parse_md_cells(line: str) -> list[str]:
    return [_strip_md_inline(c) for c in line.strip().strip("|").split("|")]


def _parse_html_cells(html: str) -> list[str]:
    return [_strip_md_inline(m.group(1)) for m in _CELL_RE.finditer(html)]


def _detect_header_idx(rows: list[list[str]]) -> int | None:
    """Decide whether row 0 is a column-header row (return 0) or not (None).

    Conservative so layout tables (e.g. exec-bio lists) are NOT mis-headered:
    header only if the first row has ≥2 cells AND either its first (stub) cell is
    empty — the classic financial corner cell — or the whole first row is
    digit-free while the body below carries digits.
    """
    if len(rows) < 2:
        return None
    first = rows[0]
    if len(first) < 2:
        return None
    if not first[0].strip():
        return 0
    def _has_digit(cells):
        return any(any(ch.isdigit() for ch in c) for c in cells)
    if not _has_digit(first) and any(_has_digit(r) for r in rows[1:]):
        return 0
    return None


def _linearise_table(rows: list[list[str]], header_idx: int | None) -> list[str]:
    """One linear string per data row; prepend the column header to each cell so
    the row is self-describing (e.g. 'Subscription, 2023: $18,284, 2022: $16,388').
    The header row itself is not emitted (its labels live inside every data row)."""
    header = rows[header_idx] if header_idx is not None else None
    out: list[str] = []
    for ri, cells in enumerate(rows):
        if ri == header_idx:
            continue
        parts: list[str] = []
        for ci, val in enumerate(cells):
            val = val.strip()
            if not val:
                continue
            h = header[ci].strip() if (header and ci < len(header)) else ""
            parts.append(f"{h}: {val}" if h else val)
        if parts:
            out.append(", ".join(parts))
    return out


def _is_noise_sentence(s: str, min_words: int) -> bool:
    """Drop fragments that are too short / mostly non-alphanumeric."""
    if not s:
        return True
    letters = sum(c.isalpha() for c in s)
    if letters == 0 and not any(c.isdigit() for c in s):
        return True
    # symbol soup: fewer than 40% alnum characters
    alnum = sum(c.isalnum() for c in s)
    if alnum / max(len(s), 1) < 0.4:
        return True
    words = s.split()
    has_digit = any(c.isdigit() for c in s)
    # keep short lines only if they carry numbers (e.g. table cells / metrics)
    if len(words) < min_words and not has_digit:
        return True
    return False


# ── main entry ──────────────────────────────────────────────────────────────

def read_and_concat(input_path: Path) -> tuple[str, list[str]]:
    """Return (concatenated_markdown, [source file names]).

    A folder is concatenated in sorted order with a blank-line separator.
    """
    if input_path.is_file():
        return input_path.read_text(encoding="utf-8"), [input_path.name]
    if input_path.is_dir():
        files = sorted(input_path.rglob("*.md"))
        if not files:
            raise SystemExit(f"No .md files under {input_path}")
        parts = [f.read_text(encoding="utf-8") for f in files]
        return "\n\n".join(parts), [f.name for f in files]
    raise SystemExit(f"--doc does not exist: {input_path}")


def sentences_from_markdown(md: str, min_words: int = 5) -> list[Sentence]:
    """Clean + sentence-split a markdown string."""
    lines = md.splitlines()

    # Pass 1: classify lines into prose paragraphs and table rows, dropping noise.
    # We accumulate prose lines into blocks separated by blank lines, so spaCy
    # sentence-splits over natural paragraph boundaries.
    blocks: list[tuple[str, str, int]] = []  # (kind, text, source_line)
    buf: list[str] = []
    buf_start = 0
    in_fence = False

    # Table accumulation: whole tables are buffered so a column-header row can be
    # detected and prepended to every data row before emission.
    tbl_rows: list[list[str]] = []
    tbl_start = 0
    tbl_sep_hdr: int | None = None      # md: index of row before the |---| separator
    tr_buf: list[str] = []              # in-progress HTML <tr>...</tr> (may span lines)
    tr_start = 0
    cur_section = 0                     # increments on each heading → topic boundary

    def flush_prose():
        nonlocal buf, buf_start
        if buf:
            blocks.append(("prose", " ".join(buf), buf_start, cur_section))
            buf = []

    def flush_table():
        nonlocal tbl_rows, tbl_sep_hdr
        if tbl_rows:
            hdr = tbl_sep_hdr if tbl_sep_hdr is not None else _detect_header_idx(tbl_rows)
            for row_text in _linearise_table(tbl_rows, hdr):
                blocks.append(("table", row_text, tbl_start, cur_section))
        tbl_rows = []
        tbl_sep_hdr = None

    for ln, raw in enumerate(lines, start=1):
        line = raw.rstrip()

        # HTML table row (possibly multi-line): collect until </tr>, then buffer.
        if tr_buf or _TR_OPEN_RE.search(line):
            if not tr_buf:
                flush_prose()
                if not tbl_rows:
                    tbl_start = ln
                tr_start = ln
            tr_buf.append(line)
            if _TR_CLOSE_RE.search(line):
                tbl_rows.append(_parse_html_cells(" ".join(tr_buf)))
                tr_buf = []
            continue
        # </table> closes an HTML table; <thead>/<tbody> etc. are ignored but
        # must NOT flush the table mid-way.
        if re.match(r"^\s*</table>", line, re.I):
            flush_table()
            continue
        if _HTML_TAG_LINE_RE.match(line):
            if not tbl_rows:
                flush_prose()
            continue

        if _FENCE_RE.match(line):
            flush_table(); flush_prose()
            in_fence = not in_fence
            continue
        if in_fence:
            continue

        stripped = line.strip()
        if not stripped:
            flush_table(); flush_prose()
            continue

        # Markdown table separator / rows (stay inside the table; don't flush).
        if _TABLE_SEP_RE.match(line) and "|" in line:
            if tbl_rows:
                tbl_sep_hdr = len(tbl_rows) - 1   # row above the separator is the header
            continue
        if _TABLE_ROW_RE.match(line):
            flush_prose()
            if not tbl_rows:
                tbl_start = ln
            tbl_rows.append(_parse_md_cells(line))
            continue

        # Any other content ends an open table.
        flush_table()

        if _HEADING_RE.match(line):
            flush_prose()
            cur_section += 1               # heading starts a new topical section
            continue
        if _URL_ONLY_RE.match(line) or _EMAIL_RE.match(line):
            flush_prose()
            continue
        if _AFFILIATION_HINTS.search(stripped) and len(stripped.split()) <= 12:
            flush_prose()
            continue
        if _TABLE_TAG_RE.match(line):
            flush_prose()
            body = _strip_md_inline(re.sub(r"^\s*\[TABLE:\s*", "", stripped).rstrip("]"))
            if body:
                blocks.append(("table", body, ln, cur_section))
            continue

        cleaned = _strip_md_inline(line)
        if cleaned:
            if not buf:
                buf_start = ln
            buf.append(cleaned)
    flush_table()
    flush_prose()

    # Pass 2: sentence-split prose blocks; table rows are atomic "sentences".
    out: list[Sentence] = []
    seen: set[str] = set()

    def _add(text: str, kind: str, src: int, section: int):
        text = text.strip()
        if _is_noise_sentence(text, min_words):
            return
        key = text.lower()
        if key in seen:
            return
        seen.add(key)
        out.append(Sentence(idx=len(out), text=text, kind=kind, source_line=src, section=section))

    for kind, text, src, section in blocks:
        if kind == "table":
            _add(text, "table", src, section)
            continue
        for sent in _NLP(text).sents:
            _add(sent.text, "prose", src, section)

    return out


def load_facts(json_path: Path) -> list[dict]:
    """Flatten a both.json-style file into [{fact, infographic_index, ...}].

    Handles both the infographic layout (`infographics[].facts[].fact`) and a
    plain list / {"facts": [...]} of fact strings or objects.
    """
    import json

    data = json.loads(json_path.read_text(encoding="utf-8"))
    facts: list[dict] = []

    def _push(fact_obj, **meta):
        if isinstance(fact_obj, str):
            facts.append({"fact": fact_obj, **meta})
        elif isinstance(fact_obj, dict) and "fact" in fact_obj:
            rec = {"fact": fact_obj["fact"], **meta}
            if "source_chunk_ids" in fact_obj:
                rec["source_chunk_ids"] = fact_obj["source_chunk_ids"]
            facts.append(rec)

    if isinstance(data, dict) and "infographics" in data:
        for info in data["infographics"]:
            for f in info.get("facts", []):
                _push(f, infographic_index=info.get("index"))
    elif isinstance(data, dict) and "facts" in data:
        for f in data["facts"]:
            _push(f)
    elif isinstance(data, list):
        for f in data:
            _push(f)
    else:
        raise SystemExit(f"Unrecognised facts JSON shape in {json_path}")

    # global fact index
    for i, f in enumerate(facts):
        f["fact_index"] = i
    return facts


def save_sentences_jsonl(sents: list[Sentence], out_path: Path) -> None:
    import json

    with out_path.open("w", encoding="utf-8") as f:
        for s in sents:
            f.write(json.dumps(asdict(s), ensure_ascii=False) + "\n")
