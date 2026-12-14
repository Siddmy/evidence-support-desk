import hashlib
import json

from supportdesk.evaluate import EVAL_DIR, bootstrap_ci, compute_metrics, load_questions, metrics_by_category, run_system
from supportdesk.tracking import log_run

CATEGORIES = {"direct", "paraphrase", "typo", "stale", "regional", "ambiguous", "no_answer"}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_test_split_hash_matches_recorded_value():
    rec = json.loads((EVAL_DIR / "SPLIT_SHA256.json").read_text())
    assert _sha(EVAL_DIR / "test_frozen.jsonl") == rec["files"]["test_frozen.jsonl"]["sha256"]
    assert _sha(EVAL_DIR / "dev.jsonl") == rec["files"]["dev.jsonl"]["sha256"]
    assert _sha(EVAL_DIR / "questions.jsonl") == rec["questions_sha256"]


def test_splits_are_disjoint_and_cover_all_questions():
    allq = {q["id"] for q in load_questions(EVAL_DIR / "questions.jsonl")}
    dev = {q["id"] for q in load_questions(EVAL_DIR / "dev.jsonl")}
    test = {q["id"] for q in load_questions(EVAL_DIR / "test_frozen.jsonl")}
    assert not dev & test
    assert dev | test == allq
    assert len(allq) >= 60 and len(test) >= 30


def test_question_labels_are_valid(engine):
    current = {r.section_id for r in engine.records if r.is_current}
    for q in load_questions(EVAL_DIR / "questions.jsonl"):
        assert q["category"] in CATEGORIES
        assert q["expect_abstain"] == (not q["expected_sections"])
        assert set(q["expected_sections"]) <= current
    cats = {q["category"] for q in load_questions(EVAL_DIR / "test_frozen.jsonl")}
    assert cats == CATEGORIES


def test_tuning_config_was_built_from_dev_only():
    cfg = json.loads((EVAL_DIR.parents[1] / "config" / "systems.json").read_text())
    assert cfg["tuned_on"] == ["data/eval/dev.jsonl", "data/eval/dev_short_probe.jsonl"]
    assert cfg["selected_system"] in cfg["systems"] and cfg["fallback_system"] in cfg["systems"]
    for entry in cfg["systems"].values():
        assert 0 <= entry["thresholds"]["min_score"] <= 1
        assert abs(sum(entry["weights"].values()) - 1) < 1e-6


def _rec(cat, expected, outcome, cited, rank, notice=False, expect_notice=False):
    abstain = not expected
    return {"category": cat, "expected_sections": expected, "expect_abstain": abstain, "expect_retired_notice": expect_notice,
            "outcome": outcome, "cited": cited, "rank_of_expected": rank, "retired_notice": notice,
            "correct": (outcome == "clarification") if abstain else (cited in expected)}


def test_compute_metrics_on_hand_made_records():
    recs = [
        _rec("direct", ["A"], "answer", "A", 1),
        _rec("direct", ["B"], "answer", "X", 2),
        _rec("typo", ["C"], "clarification", None, 4),
        _rec("stale", ["D"], "answer", "D", 1, notice=True, expect_notice=True),
        _rec("no_answer", [], "clarification", None, None),
        _rec("no_answer", [], "answer", "Z", None),
    ]
    m = compute_metrics(recs)
    assert m["n"] == 6 and m["n_answerable"] == 4 and m["n_should_abstain"] == 2
    assert m["recall_at_3"] == 0.75
    assert m["mrr"] == round((1 + 0.5 + 0.25 + 1) / 4, 4)
    assert m["citation_correct"] == 0.5
    assert m["citation_precision_when_answered"] == round(2 / 3, 4)
    assert m["abstained_when_should_answer"] == 1 and m["answered_when_should_abstain"] == 1
    assert m["end_to_end_accuracy"] == 0.5
    assert m["retired_notice_recall"] == 1.0 and m["retired_notice_false_alarms"] == 0
    by = metrics_by_category(recs)
    assert by["no_answer"]["false_answer_rate"] == 0.5 and by["no_answer"]["recall_at_3"] is None


def test_bootstrap_interval_is_ordered_and_bounded():
    recs = [_rec("direct", ["A"], "answer", "A" if i % 3 else "X", 1) for i in range(30)]
    lo, hi = bootstrap_ci(recs, "end_to_end_accuracy", n_boot=200)
    assert 0 <= lo <= hi <= 1
    assert lo < compute_metrics(recs)["end_to_end_accuracy"] < hi


def test_run_system_produces_one_record_per_question(engine):
    qs = load_questions(EVAL_DIR / "dev.jsonl")[:10]
    name = engine.default_system
    recs = run_system(engine, engine.systems[name], engine.thresholds[name], qs)
    assert [r["id"] for r in recs] == [q["id"] for q in qs]
    assert all(r["outcome"] in {"answer", "clarification"} for r in recs)


def test_metrics_report_matches_frozen_split(root):
    path = root / "reports" / "metrics.json"
    report = json.loads(path.read_text())
    assert report["test_sha256"] == _sha(EVAL_DIR / "test_frozen.jsonl")
    assert len(report["systems"]) >= 3
    sel = report["systems"][report["selected_system"]]
    assert sel["test"]["overall"]["n"] == len(load_questions(EVAL_DIR / "test_frozen.jsonl"))
    assert len(sel["test"]["errors"]) >= 2  # real failure cases are kept in the report


def test_json_run_log(tmp_path):
    log = tmp_path / "runs.jsonl"
    log_run("unit-test", {"system": "bm25"}, {"acc": 0.5, "note": "ignored"}, run_log=log)
    log_run("unit-test", {"system": "bm25"}, {"acc": 0.75}, run_log=log)
    rows = [json.loads(line) for line in log.read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["metrics"] == {"acc": 0.5} and rows[1]["params"]["system"] == "bm25"
