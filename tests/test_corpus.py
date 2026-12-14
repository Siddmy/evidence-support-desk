import datetime as dt

import pytest
from pydantic import ValidationError

from conftest import make_doc
from supportdesk.corpus import CorpusError, PolicyDoc, build_section_records, corpus_summary, resolve_current, validate_cross_references


def test_corpus_loads_and_has_at_least_30_policies(docs):
    s = corpus_summary(docs)
    assert s["policies"] >= 30
    assert s["policies_with_current_version"] >= 30
    assert s["sections_current"] >= 100


def test_every_document_has_complete_metadata(docs):
    for d in docs:
        assert d.policy_id and d.doc_id.startswith(d.policy_id + ".")
        assert d.status in {"current", "retired", "draft"}
        assert isinstance(d.effective_date, dt.date)
        assert d.authority in {"company_policy", "department_standard", "team_guideline"}
        assert len(d.sections) >= 1
        assert all(len(s.text) >= 20 for s in d.sections)


def test_corpus_contains_retired_draft_conflicting_and_regional_versions(docs):
    reasons = corpus_summary(docs)["filtered_by_reason"]
    assert reasons["retired"] >= 5
    assert reasons["draft"] >= 1
    assert reasons["conflict_older_effective_date"] >= 1
    assert reasons["conflict_lower_authority"] >= 1
    assert any(d.region == "EU" for d in docs)


def test_current_section_ids_are_unique(docs):
    current = [r.section_id for r in build_section_records(docs) if r.is_current]
    assert len(current) == len(set(current))


@pytest.mark.parametrize(
    "bad",
    [
        {"policy_id": "REFUNDS", "doc_id": "REFUNDS.v1"},
        {"status": "retired"},  # retired without a retired_date
        {"status": "current", "retired_date": "2025-06-01"},
        {"status": "archived"},
        {"version": 0},
        {"effective_date": "not-a-date"},
        {"unexpected_field": 1},
        {"doc_id": "POL-OTHER-001.v1"},
        {"sections": []},
        {"sections": [{"section_id": "POL-WRONG-001-S1", "heading": "Rule", "text": "This is long enough to pass the text check."}]},
        {"sections": [{"section_id": "POL-TEST-001-S1", "heading": "Rule", "text": "too short"}]},
        {"sections": [{"section_id": "POL-TEST-001-S1", "heading": "Rule", "text": "A global section may not override anything.",
                       "overrides": "POL-TEST-001-S1"}]},
    ],
)
def test_schema_rejects_invalid_documents(bad):
    with pytest.raises(ValidationError):
        PolicyDoc.model_validate(make_doc(**bad))


def test_cross_reference_checks():
    a = PolicyDoc.model_validate(make_doc())
    with pytest.raises(CorpusError, match="duplicate doc_id"):
        validate_cross_references([a, a])
    b = PolicyDoc.model_validate(make_doc(doc_id="POL-TEST-001.v2", version=2, supersedes="POL-TEST-001.v9"))
    with pytest.raises(CorpusError, match="supersedes unknown"):
        validate_cross_references([a, b])
    c = PolicyDoc.model_validate(make_doc(doc_id="POL-TEST-001.v2", version=2, effective_date="2024-01-01", supersedes="POL-TEST-001.v1"))
    with pytest.raises(CorpusError, match="must be newer"):
        validate_cross_references([a, c])
    d = PolicyDoc.model_validate(make_doc(status="retired", retired_date="2025-05-01", replaced_by="POL-NONE-999"))
    with pytest.raises(CorpusError, match="replaced_by unknown"):
        validate_cross_references([d])


def _winner(docs, policy_id, region="GLOBAL", as_of=None):
    return resolve_current(docs, as_of).winners.get((policy_id, region))


def test_latest_current_version_wins_and_retired_is_filtered(docs):
    assert _winner(docs, "POL-BILL-001").doc_id == "POL-BILL-001.v2"
    losers = {d.doc_id: reason for d, reason, _ in resolve_current(docs).losers}
    assert losers["POL-BILL-001.v1"] == "retired"


def test_draft_is_never_current(docs):
    losers = {d.doc_id: reason for d, reason, _ in resolve_current(docs).losers}
    assert losers["POL-BILL-008.v3-draft"] == "draft"
    assert _winner(docs, "POL-BILL-008").doc_id == "POL-BILL-008.v2"


def test_conflict_resolved_by_effective_date(docs):
    """Two documents are both marked current; the newer effective date wins."""
    assert _winner(docs, "POL-DATA-002").doc_id == "POL-DATA-002.v2"
    losers = {d.doc_id: (reason, w) for d, reason, w in resolve_current(docs).losers}
    assert losers["POL-DATA-002.guideline-v1"] == ("conflict_older_effective_date", "POL-DATA-002.v2")


def test_conflict_resolved_by_authority_on_date_tie(docs):
    """Same effective date: company policy outranks a team guideline."""
    assert _winner(docs, "POL-SUP-002").doc_id == "POL-SUP-002.v3"
    losers = {d.doc_id: reason for d, reason, _ in resolve_current(docs).losers}
    assert losers["POL-SUP-002.guideline-v2"] == "conflict_lower_authority"


def test_fully_retired_policy_has_no_winner(docs):
    assert _winner(docs, "POL-SUP-004") is None


def test_regional_addendum_is_resolved_separately(docs):
    assert _winner(docs, "POL-BILL-001", "EU").doc_id == "POL-BILL-001.EU-v1"
    assert _winner(docs, "POL-BILL-001", "GLOBAL").doc_id == "POL-BILL-001.v2"


def test_future_dated_document_is_not_yet_effective():
    old = PolicyDoc.model_validate(make_doc())
    new = PolicyDoc.model_validate(make_doc(doc_id="POL-TEST-001.v2", version=2, effective_date="2030-01-01"))
    res = resolve_current([old, new], as_of=dt.date(2026, 1, 1))
    assert res.winners[("POL-TEST-001", "GLOBAL")].doc_id == "POL-TEST-001.v1"
    assert [(d.doc_id, r) for d, r, _ in res.losers] == [("POL-TEST-001.v2", "not_yet_effective")]
    later = resolve_current([old, new], as_of=dt.date(2030, 6, 1))
    assert later.winners[("POL-TEST-001", "GLOBAL")].doc_id == "POL-TEST-001.v2"


def test_full_tie_falls_back_to_version_number():
    a = PolicyDoc.model_validate(make_doc())
    b = PolicyDoc.model_validate(make_doc(doc_id="POL-TEST-001.v2", version=2))
    res = resolve_current([a, b], as_of=dt.date(2026, 1, 1))
    assert res.winners[("POL-TEST-001", "GLOBAL")].doc_id == "POL-TEST-001.v2"
    assert res.losers[0][1] == "conflict_lower_version"


def test_section_records_keep_filtered_text_visible(docs):
    recs = build_section_records(docs)
    retired = [r for r in recs if r.doc_id == "POL-BILL-001.v1"]
    assert retired and all(not r.is_current and r.filter_reason == "retired" for r in retired)
    assert "30 days" in retired[0].text
    assert retired[0].superseded_by == "POL-BILL-001.v2"
