import numpy as np
import pytest

from supportdesk.retrieval import DEFAULT_SYSTEMS, EmbeddingUnavailable, SystemSpec
from supportdesk.text import analyze, split_sentences, stem

LEXICAL_SYSTEMS = ["bm25", "tfidf_word", "tfidf_char", "hybrid_tfidf", "hybrid_rrf", "hybrid_lsa"]


def test_stemmer_maps_word_forms_together():
    assert stem("refunds") == stem("refunded") == stem("refund")
    assert stem("cancellation") == stem("cancelled") == stem("cancel")
    assert stem("deleting") == stem("deletion") == stem("delete")
    assert stem("14") == "14"


def test_analyzer_drops_stopwords_and_lowercases():
    assert analyze("How do I RESET the Password?") == ["reset", "password"]


def test_sentence_split_offsets_are_exact():
    text = 'First rule applies. A quoted "Second. Part" stays whole? Third: 5 to 7 days.'
    parts = split_sentences(text)
    assert len(parts) >= 2
    for start, end, sent in parts:
        assert text[start:end] == sent


def test_index_statistics_are_fitted_on_current_sections_only(engine):
    assert len(engine.index.fit_texts) == engine.summary["sections_current"]
    assert len(engine.index.all_texts) == engine.summary["sections_total"]


@pytest.mark.parametrize("system", LEXICAL_SYSTEMS)
def test_scores_are_bounded_and_exact_wording_ranks_first(engine, system):
    spec = engine.systems[system]
    res = engine.index.score(spec, "Lockout after failed sign-ins: account locked for 30 minutes after 10 failed attempts")
    assert res.confidence.min() >= 0.0 and res.confidence.max() <= 1.0 + 1e-9
    best = int(np.argmax(res.order_key))
    assert engine.records[best].section_id == "POL-ACCT-001-S2"


def test_bm25_out_of_vocabulary_question_scores_zero(engine):
    assert engine.index.score(engine.systems["bm25"], "zebra xylophone quasar").confidence.max() == 0.0
    assert engine.index.score(engine.systems["bm25"], "the of and").confidence.max() == 0.0


def test_out_of_vocabulary_words_lower_the_bm25_score(engine):
    spec = engine.systems["bm25"]
    clean = engine.index.score(spec, "refund window").confidence.max()
    noisy = engine.index.score(spec, "refund window zebra xylophone").confidence.max()
    assert noisy < clean


def test_character_ngrams_survive_typos(engine):
    res = engine.index.score(engine.systems["tfidf_char"], "pasword resett")
    assert engine.records[int(np.argmax(res.order_key))].policy_id == "POL-ACCT-001"
    word = engine.index.score(engine.systems["tfidf_word"], "pasword resett")
    assert res.confidence.max() > word.confidence.max()


@pytest.mark.parametrize("system", ["bm25", "tfidf_word", "tfidf_char", "hybrid_tfidf", "hybrid_rrf"])
def test_term_contributions_add_up_to_the_score(engine, system):
    spec = engine.systems[system]
    q = "how many failed payment retries before the workspace is suspended"
    res = engine.index.score(spec, q)
    idx = int(np.argmax(res.confidence))
    rows = engine.index.explain(spec, q, idx)
    assert rows and rows[0]["contribution"] > 0
    assert sum(r["contribution"] for r in rows) == pytest.approx(res.confidence[idx], abs=2e-3)
    assert engine.index.explanation_is_exact(spec)


def test_fusion_weights_are_normalised():
    spec = SystemSpec("x", {"bm25": 2.0, "tfidf_char": 6.0})
    assert spec.normalised_weights() == {"bm25": 0.25, "tfidf_char": 0.75}


def test_rrf_orders_by_rank_not_raw_score(engine):
    spec = engine.systems["hybrid_rrf"]
    res = engine.index.score(spec, "storage quota by plan")
    assert spec.fusion == "rrf"
    assert res.order_key.max() < 0.05  # reciprocal-rank scale, not a cosine
    assert 0 < res.confidence.max() <= 1


def test_embedding_systems_report_unavailable_when_disabled(engine):
    assert "embed" not in engine.available_systems()
    with pytest.raises(EmbeddingUnavailable):
        engine.resolve_system("hybrid_embed")
    with pytest.raises(KeyError):
        engine.resolve_system("no-such-system")


def test_at_least_three_systems_are_defined_and_available(engine):
    assert len(DEFAULT_SYSTEMS) >= 3
    assert len(engine.available_systems()) >= 3
