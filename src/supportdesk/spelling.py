"""Spelling-tolerant query normalisation against the corpus vocabulary (local, no network).

A question word is only ever replaced when ALL of the following hold:
  * it is not a stopword, has no digit and is at least ``MIN_LENGTH`` characters long;
  * neither the word nor its stem occurs in the current policy text;
  * it is not in the general-English word list (so "weather" is never turned into "whether");
  * exactly one best corpus word with the same first letter lies within the allowed edit distance
    (1 edit for words shorter than ``LONG_WORD`` characters, 2 edits from there on). "Best" is the smallest distance, then the
    most frequent corpus word; a tie on both is treated as ambiguous and left alone.

The candidate search is SymSpell-style: every vocabulary word is indexed under the strings obtained
by deleting up to two of its characters, the question word is expanded the same way, and candidates
that share a deletion are verified with the optimal-string-alignment distance (insert, delete,
substitute, swap of two neighbouring characters).

The original question is never discarded: the engine reports both the question as typed and the
corrections that were applied, so the user can see what was searched for.
"""
from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .text import STOPWORDS, stem

MIN_LENGTH = 4
LONG_WORD = 8
LEXICON_PATH = Path(__file__).resolve().parent / "resources" / "english_words.txt"
_WORD_RE = re.compile(r"[A-Za-z]+")
_VOCAB_RE = re.compile(r"[a-z]+")
_MISSING = object()


def osa_distance(a: str, b: str, limit: int = 2) -> int:
    """Optimal-string-alignment distance; returns ``limit + 1`` as soon as the distance exceeds ``limit``."""
    if a == b:
        return 0
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] = []
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return min(prev[-1], limit + 1)


def _deletes(word: str, depth: int) -> set[str]:
    """The word itself plus every string reachable by deleting up to ``depth`` characters."""
    out = {word}
    frontier = {word}
    for _ in range(depth):
        frontier = {w[:i] + w[i + 1:] for w in frontier for i in range(len(w)) if len(w) > 1}
        out |= frontier
    return out


def max_edits(word: str) -> int:
    return 2 if len(word) >= LONG_WORD else 1


def load_lexicon(path: Path | str | None = None) -> frozenset[str]:
    """General-English word list (one lower-case word per line). Empty when the file is absent."""
    p = Path(path) if path else LEXICON_PATH
    if not p.exists():
        return frozenset()
    return frozenset(w for w in p.read_text(encoding="utf-8").split() if w and not w.startswith("#"))


@dataclass(frozen=True)
class Correction:
    original: str
    corrected: str
    distance: int


class SpellingNormaliser:
    """Maps unknown question words onto the closest word of the corpus vocabulary."""

    def __init__(self, texts: Iterable[str], lexicon: Iterable[str] | None = None):
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(_VOCAB_RE.findall(text.lower()))
        self.all_words = frozenset(counts)
        self.stems = frozenset(stem(w) for w in counts)
        # correction targets: content words only, long enough to be worth matching
        self.vocab = {w: c for w, c in counts.items() if w not in STOPWORDS and len(w) >= MIN_LENGTH}
        self.lexicon = frozenset(lexicon) if lexicon is not None else load_lexicon()
        self._index: dict[str, list[str]] = {}
        for w in sorted(self.vocab):
            for d in _deletes(w, max_edits(w)):
                self._index.setdefault(d, []).append(w)
        self._memo: dict[str, str | None] = {}  # bounded cache of suggestions

    def is_known(self, word: str) -> bool:
        return word in self.all_words or stem(word) in self.stems or word in self.lexicon

    def suggest(self, word: str) -> str | None:
        """The corpus word to use instead of ``word`` (lower case), or None to leave it unchanged."""
        if len(word) < MIN_LENGTH or len(word) > 40 or word in STOPWORDS or self.is_known(word):
            return None
        memo = self._memo.get(word, _MISSING)  # one read: safe when another thread clears the memo
        if memo is not _MISSING:
            return memo  # type: ignore[return-value]
        limit = max_edits(word)
        candidates = {c for d in _deletes(word, limit) for c in self._index.get(d, ())}
        scored = []
        for cand in candidates:
            if cand[0] != word[0]:  # misspellings rarely change the first letter; "bake" is not "take"
                continue
            dist = osa_distance(word, cand, limit)
            if dist <= min(limit, max_edits(cand)):
                scored.append((dist, -self.vocab[cand], cand))
        scored.sort()
        best: str | None = None
        if scored and (len(scored) == 1 or scored[0][:2] != scored[1][:2]):
            best = scored[0][2]
        if len(self._memo) > 10_000:
            self._memo.clear()
        self._memo[word] = best
        return best

    def normalise(self, question: str) -> tuple[str, list[Correction]]:
        """Return the question with unknown words replaced, plus the list of replacements made."""
        corrections: list[Correction] = []

        def repl(m: re.Match[str]) -> str:
            # leave words glued to digits alone (order numbers, "p1", "oauth2")
            before = question[m.start() - 1] if m.start() > 0 else " "
            after = question[m.end()] if m.end() < len(question) else " "
            if before.isdigit() or after.isdigit():
                return m.group(0)
            word = m.group(0).lower()
            best = self.suggest(word)
            if best is None:
                return m.group(0)
            corrections.append(Correction(word, best, osa_distance(word, best, 2)))
            return best

        return _WORD_RE.sub(repl, question), corrections
