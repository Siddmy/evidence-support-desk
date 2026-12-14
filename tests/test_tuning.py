"""The tuning script: its vectorised answer rule must equal the engine's, and it must never read the test split."""
import importlib.util
import json

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from supportdesk.engine import Thresholds
from supportdesk.evaluate import EVAL_DIR, component_cache, load_questions, run_system


def _load_script(root, name):
    spec = importlib.util.spec_from_file_location(f"script_{name}", root / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tune(root):
    return _load_script(root, "tune")


@pytest.fixture(scope="module")
def dev_table(tune, engine):
    questions = load_questions(EVAL_DIR / "dev.jsonl") + load_questions(EVAL_DIR / "dev_short_probe.jsonl")
    spec = engine.systems["hybrid_tfidf"]
    cache = component_cache(engine, questions, spec.weights)
    return questions, spec, tune.build_table(engine, spec, 0.0, questions, cache, [True] * len(questions)), cache


@given(ms=st.floats(0.0, 0.7), mm=st.floats(0.0, 0.3), mt=st.integers(1, 3),
       sms=st.one_of(st.none(), st.floats(0.0, 0.8)), smm=st.one_of(st.none(), st.floats(0.0, 0.5)))
@settings(max_examples=25, deadline=None)
def test_vectorised_rule_equals_engine_decision(tune, engine, dev_table, ms, mm, mt, sms, smm):
    questions, spec, table, cache = dev_table
    th = Thresholds(ms, mm, 0.0, mt, sms, smm)
    engine_answers = np.array([r["outcome"] == "answer" for r in run_system(engine, spec, th, questions, cache)])
    assert (tune.answered_mask(table, th) == engine_answers).all()


def _table(tune, rows):
    """rows: (top, margin, n_terms, cite_ok, should_abstain)"""
    cols = list(zip(*rows))
    return tune.Table(np.array(cols[0], float), np.array(cols[1], float), np.array(cols[2]), np.array(cols[3], bool),
                      np.array(cols[4], bool), np.ones(len(rows), bool), np.ones(len(rows), bool))


def test_fit_separates_good_from_bad_and_prices_wrong_answers_higher(tune):
    rows = [(0.8, 0.3, 5, True, False), (0.7, 0.3, 5, True, False), (0.6, 0.3, 5, True, False),
            (0.2, 0.3, 5, False, True), (0.1, 0.3, 5, False, True)]
    t = _table(tune, rows)
    th, _ = tune.fit_thresholds(t, 0.0)
    assert 0.2 < th.min_score <= 0.6
    assert tune.question_cost(t, tune.answered_mask(t, th)).sum() == 0
    # one answerable question hidden among two that must be declined: answering all three costs more than declining all
    mixed = _table(tune, [(0.5, 0.3, 5, True, False), (0.5, 0.3, 5, False, True), (0.5, 0.3, 5, False, True)])
    th2, _ = tune.fit_thresholds(mixed, 0.0)
    assert not tune.answered_mask(mixed, th2).any()
    assert tune.question_cost(mixed, np.array([True, True, True])).sum() == 2 * tune.COST_WRONG_ANSWER
    assert tune.question_cost(mixed, np.array([False, False, False])).sum() == tune.COST_ABSTAIN


def test_short_tier_is_only_opened_when_it_pays(tune):
    long_rows = [(0.6, 0.3, 5, True, False), (0.1, 0.0, 5, False, True)]
    good_short = [(0.7, 0.4, 2, True, False), (0.7, 0.4, 2, True, False), (0.4, 0.1, 2, False, True)]
    th, _ = tune.fit_thresholds(_table(tune, long_rows + good_short), 0.0)
    assert th.min_terms == 2 and th.short_min_score > 0.4
    bad_short = [(0.7, 0.4, 2, False, True), (0.7, 0.4, 2, False, True)]
    th2, _ = tune.fit_thresholds(_table(tune, long_rows + bad_short), 0.0)
    assert th2.min_terms == 3 and th2.short_min_score is None


def test_cross_validation_is_deterministic(tune, dev_table):
    _, _, table, _ = dev_table
    a, b = tune.cross_validate(table, 0.0), tune.cross_validate(table, 0.0)
    assert a == b and 0 <= a["cv_dev_accuracy"] <= 1 and a["cv_cost"] >= 0


@pytest.mark.parametrize("script", ["tune", "dev_analysis"])
def test_dev_only_scripts_never_mention_the_test_split(root, script):
    source = (root / "scripts" / f"{script}.py").read_text()
    assert "test_frozen" not in source and "questions.jsonl" not in source


def test_short_probe_is_separate_from_the_frozen_questions(engine):
    probe = load_questions(EVAL_DIR / "dev_short_probe.jsonl")
    official = {q["question"].lower() for q in load_questions(EVAL_DIR / "questions.jsonl")}
    current = {r.section_id for r in engine.records if r.is_current}
    assert len(probe) == 26 and len({q["id"] for q in probe}) == 26
    assert all(q["id"].startswith("P") and q["category"] == "short_probe" for q in probe)
    assert not {q["question"].lower() for q in probe} & official
    assert all(q["expect_abstain"] == (not q["expected_sections"]) and set(q["expected_sections"]) <= current for q in probe)


def test_config_records_cost_model_and_cross_validation(root):
    cfg = json.loads((root / "config" / "systems.json").read_text())
    assert cfg["cost"] == {"wrong_answer": 2.0, "abstain_on_answerable": 1.0}
    assert cfg["spelling_normalisation"] is True
    for entry in cfg["systems"].values():
        assert {"cv_cost", "cv_dev_accuracy", "dev_wrong_answers"} <= set(entry)
        th = Thresholds(**entry["thresholds"])
        if th.short_min_score is not None:
            assert th.short_min_score >= th.min_score and th.short_min_margin >= th.min_margin
