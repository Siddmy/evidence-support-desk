"""Spelling normalisation: unit tests, engine integration and property-based tests."""
import re
import string

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supportdesk.engine import SHORT_QUESTION_TERMS, Thresholds, term_set
from supportdesk.spelling import LEXICON_PATH, SpellingNormaliser, load_lexicon, max_edits, osa_distance
from supportdesk.text import STOPWORDS

TEXTS = ["Password reset. A reset link stays valid for 60 minutes.",
         "Refund policy. Customers may request a full refund within 14 days.",
         "Webhooks. A webhook endpoint that keeps failing is disabled. Authentication uses a password."]
words = st.text(alphabet=string.ascii_lowercase, min_size=0, max_size=12)


@pytest.fixture(scope="module")
def speller():
    return SpellingNormaliser(TEXTS, lexicon={"weather", "window", "passport"})


@pytest.mark.parametrize("a, b, expected", [
    ("password", "password", 0), ("pasword", "password", 1), ("passwrod", "password", 1),  # swap of neighbours = 1
    ("refnd", "refund", 1), ("authentcaton", "authentication", 2), ("abc", "xyz", 3), ("", "ab", 2), ("kitten", "sitting", 3),
])
def test_osa_distance_known_values(a, b, expected):
    assert osa_distance(a, b, limit=5) == expected


def test_osa_distance_stops_at_the_limit():
    assert osa_distance("abcdefgh", "zyxwvuts", limit=2) == 3
    assert osa_distance("ab", "abcdefgh", limit=2) == 3


@given(words, words)
def test_osa_distance_is_symmetric_and_zero_only_for_equal_words(a, b):
    d = osa_distance(a, b, limit=20)
    assert d == osa_distance(b, a, limit=20)
    assert (d == 0) == (a == b)
    assert abs(len(a) - len(b)) <= d <= max(len(a), len(b))


@given(words, st.integers(min_value=0, max_value=11), st.sampled_from(string.ascii_lowercase))
def test_one_edit_is_never_more_than_distance_one(word, pos, ch):
    pos = min(pos, len(word))
    assert osa_distance(word, word[:pos] + ch + word[pos:], limit=5) == 1  # insertion
    if word:
        p = min(pos, len(word) - 1)
        assert osa_distance(word, word[:p] + word[p + 1:], limit=5) == 1  # deletion
        assert osa_distance(word, word[:p] + ch + word[p + 1:], limit=5) <= 1  # substitution


def test_corrects_misspellings_towards_corpus_words(speller):
    text, corrections = speller.normalise("how do i reset my pasword")
    assert text == "how do i reset my password"
    assert [(c.original, c.corrected, c.distance) for c in corrections] == [("pasword", "password", 1)]
    assert speller.normalise("webhok disabled")[0] == "webhook disabled"
    assert speller.normalise("authentcaton failing")[0] == "authentication failing"  # 2 edits allowed for long words


def test_leaves_known_and_unrelated_words_alone(speller):
    for q in ["What is the weather today?",       # in the English word list -> never corrected
              "refunds and webhooks",              # stems occur in the corpus
              "passport rules",                    # English word one edit from 'password' -> untouched
              "xqzvjk blorptang",                  # nothing close in the corpus
              "what is it",                        # stopwords and short words
              "order 4455 and oauth2 token"]:      # digits and words glued to digits
        assert speller.normalise(q) == (q, []), q


def test_first_letter_must_match_and_ambiguous_candidates_are_left_alone():
    sp = SpellingNormaliser(["take cake lake"], lexicon=set())
    assert sp.suggest("bake") is None            # different first letter from every candidate
    sp2 = SpellingNormaliser(["cart card"], lexicon=set())
    assert sp2.suggest("carx") is None           # 'cart' and 'card' tie on distance and frequency
    sp3 = SpellingNormaliser(["cart card card"], lexicon=set())
    assert sp3.suggest("carx") == "card"         # the more frequent corpus word wins


def test_original_capitalisation_and_punctuation_are_kept_around_corrections(speller):
    assert speller.normalise("Pasword reset, please!")[0] == "password reset, please!"
    assert speller.normalise("  two   spaces pasword ")[0] == "  two   spaces password "


@given(st.text(max_size=300))
@settings(max_examples=200, deadline=None)
def test_normalise_never_fails_and_only_swaps_whole_words(text):
    sp = _SHARED
    out, corrections = sp.normalise(text)
    assert isinstance(out, str)
    if not corrections:
        assert out == text
    for c in corrections:
        assert c.corrected in sp.vocab and c.original not in sp.all_words and c.original not in STOPWORDS
        assert 1 <= c.distance <= max_edits(c.original) and c.original[0] == c.corrected[0]
    again, more = sp.normalise(out)  # idempotent: corrected text contains only known words
    assert again == out and more == []


_SHARED = SpellingNormaliser(TEXTS, lexicon={"weather", "window"})


def test_lexicon_file_is_present_and_plain():
    lex = load_lexicon()
    assert LEXICON_PATH.exists() and len(lex) > 15000
    assert {"weather", "chart", "bread"} <= lex and "pasword" not in lex
    assert all(w.isalpha() and w.islower() for w in list(lex)[:500])
    assert load_lexicon("/nonexistent/words.txt") == frozenset()


# ---------------------------------------------------------------- engine integration
def test_engine_reports_what_it_searched_for(engine):
    r = engine.ask("how do i resett my pasword")
    assert r["question"] == "how do i resett my pasword"          # as typed
    assert r["searched_as"] == "how do i resett my password"
    assert r["corrections"] == [{"original": "pasword", "corrected": "password", "distance": 1}]
    assert r["evidence"][0]["section_id"] == "POL-ACCT-001-S1"
    clean = engine.ask("How long is the refund window?")
    assert clean["corrections"] == [] and clean["searched_as"] == clean["question"]


def test_typo_question_scores_like_its_clean_version(engine):
    typo, clean = engine.ask("webhok disabled after failing"), engine.ask("webhook disabled after failing")
    assert typo["confidence"]["top_score"] == clean["confidence"]["top_score"]
    assert typo["evidence"][0]["section_id"] == clean["evidence"][0]["section_id"] == "POL-PROD-002-S3"


def test_off_topic_words_are_not_bent_towards_policy_words(engine):
    for q in ["What is the weather in Paris today?", "How do I bake sourdough bread?", "Does Tallyfern offer a Gantt chart view?"]:
        r = engine.ask(q)
        assert r["corrections"] == [] and r["outcome"] == "clarification", q


def test_spelling_can_be_switched_off(engine):
    engine.spelling_enabled = False
    try:
        r = engine.ask("how do i resett my pasword")
        assert r["corrections"] == [] and r["searched_as"] == r["question"]
    finally:
        engine.spelling_enabled = True


def test_correction_targets_come_from_current_sections_only(engine):
    """A word that only a retired or draft version uses can never be a correction target."""
    def letters(text):
        return set(re.findall(r"[a-z]+", text.lower()))

    current = set().union(*(letters(r.index_text) for r in engine.records if r.is_current))
    filtered_only = set().union(*(letters(r.index_text) for r in engine.records if not r.is_current)) - current
    assert filtered_only, "the corpus should contain words that only filtered-out versions use"
    assert set(engine.speller.vocab) <= current
    assert filtered_only.isdisjoint(engine.speller.vocab)


# ---------------------------------------------------------------- short-question tier
def test_thresholds_bar_depends_on_question_length():
    th = Thresholds(min_score=0.3, min_margin=0.05, stale_delta=0.0, min_terms=2, short_min_score=0.5, short_min_margin=0.2)
    assert th.bar(SHORT_QUESTION_TERMS) == (0.3, 0.05) and th.bar(7) == (0.3, 0.05)
    assert th.bar(2) == (0.5, 0.2)
    legacy = Thresholds(min_score=0.3, min_margin=0.05, stale_delta=0.0, min_terms=3)
    assert legacy.bar(2) == (0.3, 0.05)  # no short tier configured: same bar (and min_terms still applies)


def test_short_question_needs_stronger_evidence(engine):
    spec = engine.systems["hybrid_tfidf"]
    q = "refund window"
    scores = engine.index.score(spec, q)
    easy = Thresholds(min_score=0.05, min_margin=0.0, stale_delta=0.0, min_terms=2, short_min_score=0.05, short_min_margin=0.0)
    d = engine.decide(scores, easy, "GLOBAL", term_set(q))
    assert d.outcome == "answer" and engine.records[d.target].section_id == "POL-BILL-001-S1"
    strict = Thresholds(min_score=0.05, min_margin=0.0, stale_delta=0.0, min_terms=2, short_min_score=0.99, short_min_margin=0.0)
    d2 = engine.decide(scores, strict, "GLOBAL", term_set(q))
    assert d2.outcome == "clarification" and d2.reason == "question_too_vague"
    margin = Thresholds(min_score=0.05, min_margin=0.0, stale_delta=0.0, min_terms=2, short_min_score=0.05, short_min_margin=0.99)
    assert engine.decide(scores, margin, "GLOBAL", term_set(q)).reason == "question_too_vague"
    never = Thresholds(min_score=0.05, min_margin=0.0, stale_delta=0.0, min_terms=3)
    assert engine.decide(scores, never, "GLOBAL", term_set(q)).reason == "question_too_vague"
    long_q = "How long is the refund window for annual plans?"
    d3 = engine.decide(engine.index.score(spec, long_q), strict, "GLOBAL", term_set(long_q))
    assert d3.outcome == "answer"  # the short bar does not apply to longer questions


def test_default_system_answers_clear_short_questions_and_declines_vague_ones(engine):
    assert engine.ask("reset password")["outcome"] == "answer"
    assert engine.ask("refund window")["answer"]["citation"]["section_id"] == "POL-BILL-001-S1"
    for q in ["How do I cancel?", "access expired", "Who can change it?", "email"]:
        assert engine.ask(q)["outcome"] == "clarification", q
