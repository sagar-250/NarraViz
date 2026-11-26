"""
html_table_to_text(html) → plain-text pipe-delimited table

Pipeline:
  1. BS4 pre-pass  — collapse full-span rows, inline nested tables
  2. pandas         — reliable colspan/rowspan grid building
  3. post-process   — flatten MultiIndex headers, clean NaN / whitespace
"""

from __future__ import annotations
import io, re
import pandas as pd
from bs4 import BeautifulSoup


def html_table_to_text(html: str) -> str:
    html = _bs4_preprocess(html)
    try:
        # Two-pass: first pass to get column count, second with all-string converters
        # so numbers keep their original formatting (commas, $ signs, parentheses)
        _tmp = pd.read_html(io.StringIO(html), flavor="lxml")[0]
        n = len(_tmp.columns)
        df = pd.read_html(io.StringIO(html), flavor="lxml",
                          converters={i: str for i in range(n)})[0]
    except Exception:
        return html  # fall back to raw HTML if pandas can't parse
    return _df_to_text(df)


# ── BS4 pre-pass ──────────────────────────────────────────────────────────────

def _direct_rows(tbl) -> list:
    rows = []
    for child in tbl.children:
        if not hasattr(child, "name"):
            continue
        if child.name == "tr":
            rows.append(child)
        elif child.name in ("thead", "tbody", "tfoot"):
            for tr in child.children:
                if hasattr(tr, "name") and tr.name == "tr":
                    rows.append(tr)
    return rows


def _bs4_preprocess(html: str) -> str:
    """Only inlines nested tables — everything else (colspan/rowspan) is left
    for pandas to handle natively."""
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if not table:
        return html

    for tr in _direct_rows(table):
        for cell in tr.find_all(["th", "td"], recursive=False):
            for nested in cell.find_all("table"):
                parts = []
                for ntr in _direct_rows(nested):
                    tds = [td.get_text(" ", strip=True)
                           for td in ntr.find_all(["th", "td"], recursive=False)]
                    parts.append(" | ".join(t for t in tds if t))
                nested.replace_with("[ " + "  /  ".join(parts) + " ]")

    return str(table)


# ── DataFrame → text ──────────────────────────────────────────────────────────

def _df_to_text(df: pd.DataFrame) -> str:
    # Flatten MultiIndex columns (from multi-row headers) into "A / B / C"
    if isinstance(df.columns, pd.MultiIndex):
        # If all values at a MultiIndex level are identical, that level is a
        # spanning group label — keep it only on the first column of the group
        # so it doesn't repeat across every column.
        levels = list(zip(*df.columns))   # transpose: list of tuples per level
        deduped_levels = []
        for level in levels:
            deduped = []
            for i, v in enumerate(level):
                s = str(v).strip()
                if not s or s in ("nan",) or re.match(r"Unnamed", s):
                    deduped.append("")
                elif i > 0 and level[i] == level[i - 1]:
                    deduped.append("")   # same as previous → suppress repeat
                else:
                    deduped.append(s)
            deduped_levels.append(deduped)

        def _join(col_idx):
            parts = [lv[col_idx] for lv in deduped_levels if lv[col_idx]]
            return " / ".join(parts)

        df.columns = [_join(i) for i in range(len(df.columns))]
    else:
        # Replace auto-numbered (int) or "Unnamed" columns with ""
        # Both arise when the table has no real header in that column
        df.columns = [
            "" if (isinstance(c, int) or re.match(r"Unnamed", str(c))) else str(c).strip()
            for c in df.columns
        ]

    # Replace NaN with empty string, strip whitespace from all cells
    df = df.fillna("").astype(str).map(str.strip)
    # "nan" strings left over from NaN conversion → blank
    df = df.map(lambda v: "" if v == "nan" else v)

    # Remove entirely empty rows
    df = df[~df.apply(lambda r: r.str.strip().eq("").all(), axis=1)]

    rows = [list(df.columns)] + df.values.tolist()

    # Collapse rows where every non-empty cell is identical (section headers
    # from colspan-all rows): keep value in col[0], blank the rest
    def _collapse(row):
        vals = [str(v).strip() for v in row]
        non_empty = [v for v in vals if v]
        if non_empty and len(set(non_empty)) == 1 and len(non_empty) > 1:
            return [non_empty[0]] + [""] * (len(row) - 1)
        return row
    rows = [_collapse(r) for r in rows]

    # Column widths
    col_w = [max(len(str(rows[r][c])) for r in range(len(rows)))
             for c in range(len(rows[0]))]

    lines = [
        " | ".join(str(rows[r][c]).ljust(col_w[c]) for c in range(len(rows[0])))
        for r in range(len(rows))
    ]
    return "\n".join(lines)
