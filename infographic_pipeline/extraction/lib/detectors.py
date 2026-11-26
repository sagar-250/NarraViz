"""Part A — LLM-free detector primitives. Pure regex + numpy.

Each detector works at SPAN level (lines / sentences) and exposes a pooled score
in [0,1]. The KEY correctness point is the numeric-vs-machinery GATE: the
discriminator is MARKUP TYPE, not the mere presence of digits. A results/value
table or eval-config (numbers, no equations/code) scores POSITIVE on numeric
saliency and is NOT penalized as machinery; a derivation/pseudocode chunk
(numbers + equation/code markup) scores as machinery (negative).
"""

from __future__ import annotations

import re

# ── tokenization / spans ─────────────────────────────────────────────────────

_SENT = re.compile(r"(?<=[.!?])\s+")


def spans(text: str) -> list[str]:
    """Split into spans: lines first, then sentences within a line."""
    out = []
    for line in (text or "").split("\n"):
        line = line.strip()
        if not line:
            continue
        for s in _SENT.split(line):
            s = s.strip()
            if s:
                out.append(s)
    return out


def _tok(s: str) -> list[str]:
    return re.findall(r"\S+", s)


def _frac(num: int, den: int) -> float:
    return num / den if den else 0.0


def _clip(x: float) -> float:
    return max(0.0, min(1.0, x))


def _pool_max(scores: list[float]) -> float:
    return max(scores) if scores else 0.0


# ── compiled patterns ─────────────────────────────────────────────────────────

PCT = re.compile(r"\d+(?:\.\d+)?\s?%|\bpercent(?:age)?\b")
CURRENCY = re.compile(r"[$€£]\s?\d|\b(?:USD|EUR|GBP)\b")
UNIT = re.compile(r"\b\d+(?:\.\d+)?\s?(?:billion|million|thousand|trillion|bn|mn|bps|"
                  r"[BMK]|kg|km|mph|GB|MB|TB|hrs?|years?|months?|days?)\b", re.I)
DELTA = re.compile(r"\b(?:YoY|QoQ|CAGR|year[- ]over[- ]year|quarter[- ]over[- ]quarter|"
                   r"up|down|increased?|decreased?|grew|rose|fell|declined?|growth|"
                   r"gain|loss)\b", re.I)
NXP = re.compile(r"\b\d+(?:\.\d+)?\s?(?:x|times|percentage points|pp|ppt)\b", re.I)
DIGITTOK = re.compile(r"\d")
RANGE = re.compile(r"\d\s?(?:to|–|-|—)\s?\d")

# table markup
PIPEROW = re.compile(r"\|.*\|")
DOTLEAD = re.compile(r"\.{3,}\s*\d|…\s*\d|\.\s\.\s\.")
TABLETOK = re.compile(r"\[?TABLE", re.I)

# machinery: equation / code / param (NOT table pipes, NOT plain values)
CODE = re.compile(r"\b(?:def|return|emit|map|reduce|function|for each|foreach|while|"
                  r"Require|Ensure|Algorithm\s+\d|procedure|argmax|argmin|softmax|"
                  r"gradient|backprop|PGD|epoch|optimizer|loss|learning rate|"
                  r"hyperparameter)\b")
EQUATION = re.compile(r"\\(?:sum|prod|int|frac|nabla|partial|alpha|beta|theta|sigma)|"
                      r"[∑∏∫√≤≥≈≠←→]|\^\{|_\{|=\s*[a-zA-Z]\s*[-+*/]")
CODEPUNCT = re.compile(r"[{}();=<>\[\]\\]")
NAMEVAL = re.compile(r"^\s*[A-Za-z_][\w ]{0,20}\s*[:=]\s*\S")  # name: value / name = value
CLIFLAG = re.compile(r"(?:^|\s)--?[a-zA-Z]")

# boilerplate subtypes
CITE = re.compile(r"arXiv:|doi[:.]|\bpp\.\b|\bvol\.\b|\bno\.\b\s*\d|\bed(?:s)?\.\b|"
                  r"\b(19|20)\d{2}\b\)?[.,;]|^\[\d+\]|et al\.|Press,|Journal of|"
                  r"Proceedings|Conference on", re.I)
URL = re.compile(r"https?://|www\.|\.com\b|\.org\b|\.edu\b")
ACK = re.compile(r"\backnowledg|we (?:are )?(?:grateful|thank)|grant(?:ed)? (?:no|number)|"
                 r"funded by|financial support|we (?:would like to )?thank", re.I)
BIO = re.compile(r"\bis a (?:consultant|partner|principal|director|professor|manager|"
                 r"researcher|fellow|analyst)\b|\b(?:office|practice)\.\b|focuses on|"
                 r"serves .* clients|leads the|based in the .* office|expert in", re.I)
NAV = re.compile(r"Read More|Related Articles|Related Content|Table of Contents|"
                 r"\bPART\s+[IVX]+\b|click here|see (?:section|page)", re.I)
LEADIN = re.compile(r"\bbelow is\b|the following (?:discussion|section|table|analysis)|"
                    r"in this section|this section (?:covers|presents|describes)|"
                    r"covering\b|provides? an overview|presents? an overview|"
                    r"this (?:report|chapter) (?:covers|presents)", re.I)

# propositional / claim frames
DEFN = re.compile(r"\bis defined as\b|\brefers to\b|\bis the\b|\bconsists of\b|"
                  r"\bis a\b|\bare a\b|\bwe define\b|\bdefined to be\b|\bmeans that\b", re.I)
FINDING = re.compile(r"\bwe find\b|\bwe show\b|\bwe observe\b|results? in\b|\bleads? to\b|"
                     r"\bthe key\b|\bis essential\b|\bdemonstrates?\b|\bconcludes?\b|"
                     r"\bsuggests?\b|\bindicates?\b|\bshows that\b|\bkey takeaway\b|"
                     r"\bimportant(?:ly)?\b|\bcritical\b", re.I)
CONTRAST = re.compile(r"\bunlike\b|\bwhereas\b|in contrast\b|compared (?:to|with)\b|"
                      r"\bhowever\b|\bdespite\b|\bon the other hand\b", re.I)
NAMEDCONC = re.compile(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+){0,2})\s+(?:is|are|refers|denotes)\b")

# self-containment / fragmentation
CONNECTIVE_START = re.compile(r"^(?:and|or|but|so|yes|no|right|well|because|thus|hence|"
                              r"therefore|also|then|however|moreover)[,.\s]", re.I)
UNRESOLVED = re.compile(r"^(?:this|that|these|those|such|it|they|as (?:shown|above|"
                        r"described|noted)|the (?:former|latter))\b", re.I)
LEADNUM = re.compile(r"^\d+\s+(?:and|,)")

# scope markers (inter)
PERIOD = re.compile(r"\b(?:Q[1-4]\s?\d{4}|FY\s?\d{2,4}|H[12]\s?\d{4}|\b(19|20)\d{2}\b)")
REGION = re.compile(r"\b(?:North|South|East|West|Central|Southern|Northern|Eastern|"
                    r"Western)\s+(?:America|Africa|Asia|Europe|Macedonia)\b|"
                    r"\b(?:U\.?S\.?|U\.?K\.?|India|China|Japan|Germany|Sri Lanka)\b")


# ── D1 numeric value density ─────────────────────────────────────────────────

def _numeric_span_score(s: str) -> float:
    toks = _tok(s)
    if not toks:
        return 0.0
    if PIPEROW.search(s) or TABLETOK.search(s):           # table row: cell-based
        cells = [c.strip() for c in s.split("|") if c.strip()]
        if cells:
            pop = sum(1 for c in cells if DIGITTOK.search(c))
            return _clip(_frac(pop, len(cells)) * 1.2)
    digit_toks = sum(1 for t in toks if DIGITTOK.search(t))
    dens = _frac(digit_toks, len(toks))
    bonus = 0.2 * bool(PCT.search(s)) + 0.2 * bool(CURRENCY.search(s)) \
        + 0.15 * bool(DELTA.search(s)) + 0.15 * bool(UNIT.search(s)) \
        + 0.1 * bool(NXP.search(s)) + 0.1 * bool(RANGE.search(s))
    return _clip(dens / 0.3 * 0.8 + bonus)


def numeric_value_density(text: str) -> float:
    return _pool_max([_numeric_span_score(s) for s in spans(text)])


# ── D2 propositional claim density ────────────────────────────────────────────

def _prop_span_score(s: str) -> float:
    hits = (bool(DEFN.search(s)) + bool(FINDING.search(s)) + bool(CONTRAST.search(s))
            + bool(NAMEDCONC.search(s)))
    return _clip(hits / 2.0)


def propositional_claim_density(text: str) -> float:
    return _pool_max([_prop_span_score(s) for s in spans(text)])


# ── D4 machinery / procedural (eq/code/param markup only) ────────────────────

def machinery_procedural(text: str) -> float:
    sp = spans(text)
    if not sp:
        return 0.0
    scores = []
    for s in sp:
        toks = _tok(s)
        n = max(len(toks), 1)
        code = len(CODE.findall(s))
        eq = len(EQUATION.findall(s))
        punct = _frac(len(CODEPUNCT.findall(s)), len(s) or 1)
        nameval = 1.0 if NAMEVAL.search(s) else 0.0
        cli = 1.0 if CLIFLAG.search(s) else 0.0
        sc = _clip(0.5 * _clip(code / 2) + 0.6 * _clip(eq / 2) + 0.8 * punct
                   + 0.4 * nameval + 0.3 * cli)
        scores.append(sc)
    return _pool_max(scores)


# ── D5 table scaffolding only ─────────────────────────────────────────────────

def table_scaffolding_only(text: str) -> bool:
    has_table = bool(TABLETOK.search(text or "")) or any(PIPEROW.search(s) for s in spans(text))
    if not has_table:
        return False
    return numeric_value_density(text) < 0.35


# ── GATING: effective numeric / machinery ────────────────────────────────────

def effective_numeric(text: str) -> float:
    return numeric_value_density(text)


def effective_machinery(text: str) -> float:
    """D4, suppressed when the numerics are RESULTS/VALUES (high D1, low eq/code).
    The discriminator is markup type, not number presence."""
    d4 = machinery_procedural(text)
    d1 = numeric_value_density(text)
    # eq/code evidence independent of plain values / table pipes
    eqcode = any(EQUATION.search(s) or CODE.search(s) for s in spans(text))
    if d1 >= 0.4 and not eqcode:        # value/results chunk -> not machinery
        return 0.0
    return d4


# ── D3 boilerplate / meta ─────────────────────────────────────────────────────

def boilerplate_meta(text: str, section_heading: str = "") -> tuple[float, str]:
    sp = spans(text)
    head = (section_heading or "").lower()
    if not sp:
        return 0.0, "none"
    n = len(sp)
    cite_lines = sum(1 for s in sp if CITE.search(s) or URL.search(s))
    refs = _frac(cite_lines, n)
    ack = max(1.0 if ACK.search(text or "") else 0.0,
              0.8 if ("acknowledg" in head or "fund" in head) else 0.0)
    bio_lines = sum(1 for s in sp if BIO.search(s))
    bio = _clip(_frac(bio_lines, n) * 2.0)
    nav_lines = sum(1 for s in sp if NAV.search(s) or DOTLEAD.search(s))
    nav = _clip(_frac(nav_lines, n) * 2.0)
    if NAV.search(head) or "content" in head or "reference" in head:
        nav = max(nav, 0.7)
    leadin = 0.0
    if any(LEADIN.search(s) for s in sp) and numeric_value_density(text) < 0.25:
        leadin = 0.7
    # references need to dominate the chunk, not a single inline citation
    refscore = _clip(refs * 1.3) if cite_lines >= max(2, 0.4 * n) else _clip(refs * 0.5)
    subs = {"references": refscore, "acknowledgments": ack, "bio": bio,
            "nav_toc": nav, "lead_in": leadin}
    win = max(subs, key=subs.get)
    return _clip(subs[win]), win


# ── D6 self-containment (positive); penalty = 1 - D6 ─────────────────────────

def self_containment(text: str) -> float:
    sp = spans(text)
    if not sp:
        return 0.0
    first = sp[0]
    ev = 0.0
    if first[:1].islower():
        ev += 0.35
    if CONNECTIVE_START.search(first):
        ev += 0.35
    if UNRESOLVED.search(first) or LEADNUM.search(first):
        ev += 0.3
    if not re.search(r"[.!?\"')\]]$", (text or "").strip()):
        ev += 0.25
    # missing subject/verb proxy: very short first span with no verb-ish token
    if len(_tok(first)) < 4:
        ev += 0.15
    return _clip(1.0 - ev)


# ── D7 specific scope markers (inter helper) ─────────────────────────────────

def scope_markers(text: str) -> set[str]:
    out = set()
    for m in PERIOD.findall(text or ""):
        out.add(("period", m if isinstance(m, str) else m[0]))
    for m in REGION.findall(text or ""):
        out.add(("region", m if isinstance(m, str) else m))
    return {f"{k}:{v}" for k, v in out}


# ── D8 entity/number tokens (redundancy helper) ──────────────────────────────

_CAP = re.compile(r"\b[A-Z][a-zA-Z]{2,}(?:\s[A-Z][a-zA-Z]+){0,2}\b")
_NUMVAL = re.compile(r"[$€£]?\d[\d,\.]*%?")


def entity_number_tokens(text: str) -> set[str]:
    t = text or ""
    toks = set()
    for m in _NUMVAL.findall(t):
        m = m.strip(".,")
        if any(ch.isdigit() for ch in m):
            toks.add(m.lower())
    for m in _CAP.findall(t):
        if m.lower() not in {"the", "this", "we", "table"}:
            toks.add(m.lower())
    return toks


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 0.0
    u = len(a | b)
    return len(a & b) / u if u else 0.0
