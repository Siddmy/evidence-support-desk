"""Small, dependency-free text utilities: tokenising, light stemming, sentence splitting."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into is it its
    me my of on or our shall should so than that the their them then there these they this to us was we were what
    when where which who whom why will with would you your am any about also get gets got im ive dont
    please tell know want need like just""".split()
)

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"])")
_DOUBLE = ("ll", "tt", "pp", "nn", "rr", "dd", "gg", "mm")


def clean_question(text: str) -> str:
    """Canonical form of user input: NFKC-normalised, control and invisible characters removed, whitespace collapsed.

    NFKC folds full-width letters, ligatures and non-breaking spaces into their plain forms. Characters in
    the Unicode categories Cc (control), Cf (format, e.g. zero-width space, bidi overrides), Cs and Co are
    dropped so they can neither split a word nor hide text from the person reading the question.
    """
    text = unicodedata.normalize("NFKC", text)
    text = "".join(" " if ch.isspace() else ch for ch in text if ch.isspace() or unicodedata.category(ch) not in {"Cc", "Cf", "Cs", "Co"})
    return " ".join(text.split())


def stem(token: str) -> str:
    """Very light suffix stripper (not Porter). Deterministic and symmetric for queries and documents."""
    t = token
    if t.isdigit() or len(t) <= 3:
        return t
    for suf in ("ations", "ation", "ings", "ing", "ions", "ion", "ed", "s"):
        if t.endswith(suf) and len(t) - len(suf) >= 3:
            if suf == "s" and t.endswith("ss"):
                continue
            t = t[: -len(suf)]
            break
    if t.endswith(_DOUBLE):
        t = t[:-1]
    if len(t) > 3 and t.endswith("e"):
        t = t[:-1]
    return t


def raw_tokens(text: str) -> list[str]:
    """Lower-cased alphanumeric tokens, stopwords kept."""
    return _TOKEN_RE.findall(text.lower().replace("'", "").replace("\u2019", ""))


def content_tokens(text: str) -> list[tuple[str, str]]:
    """Return (surface, stem) pairs for non-stopword tokens."""
    return [(tok, stem(tok)) for tok in raw_tokens(text) if tok not in STOPWORDS]


def analyze(text: str) -> list[str]:
    """Stems of the non-stopword tokens (the lexical analyser used by BM25 and word TF-IDF)."""
    return [s for _, s in content_tokens(text)]


def analyze_with_bigrams(text: str) -> list[str]:
    stems = analyze(text)
    return stems + [f"{a} {b}" for a, b in zip(stems, stems[1:])]


def split_sentences(text: str) -> list[tuple[int, int, str]]:
    """Split text into sentences, returning (start, end, sentence) with exact character offsets."""
    out: list[tuple[int, int, str]] = []
    pos = 0
    for m in _SENT_RE.finditer(text):
        seg = text[pos : m.start()]
        if seg.strip():
            out.append((pos, m.start(), seg))
        pos = m.end()
    if text[pos:].strip():
        out.append((pos, len(text), text[pos:]))
    return out
