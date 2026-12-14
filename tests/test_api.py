import pytest
from fastapi.testclient import TestClient

from supportdesk.api import MAX_QUESTION_CHARS, app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["corpus"]["policies"] >= 30
    assert body["default_system"] in body["systems_available"]


def test_ask_returns_answer_with_citation(client):
    r = client.post("/ask", json={"question": "How long is the refund window?", "top_k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["outcome"] == "answer"
    assert body["answer"]["citation"]["section_id"] == "POL-BILL-001-S1"
    assert len(body["evidence"]) == 3


def test_ask_can_choose_system_and_hide_filtered(client):
    r = client.post("/ask", json={"question": "Is the refund window still 30 days?", "system": "bm25", "include_filtered": False})
    assert r.status_code == 200
    assert r.json()["system"] == "bm25" and r.json()["filtered_out"] == []


def test_ask_clarification_for_unrelated_question(client):
    body = client.post("/ask", json={"question": "What is the weather in Paris today?"}).json()
    assert body["outcome"] == "clarification" and body["answer"] is None


@pytest.mark.parametrize(
    "payload, fragment",
    [
        ({"question": ""}, "at least 3 characters"),
        ({"question": "   \n  "}, "at least 3 characters"),
        ({"question": "?!?!"}, "letters or digits"),
        ({"question": "x" * (MAX_QUESTION_CHARS + 1)}, "at most"),
        ({"question": "refund window", "top_k": 0}, "greater than or equal to 1"),
        ({"question": "refund window", "top_k": 50}, "less than or equal to 10"),
        ({"question": "refund window", "region": "MARS"}, "GLOBAL"),
        ({"question": "refund window", "surprise": True}, "Extra inputs"),
        ({}, "Field required"),
        ({"question": 12345}, "valid string"),
    ],
)
def test_ask_rejects_bad_input_with_clear_422(client, payload, fragment):
    r = client.post("/ask", json=payload)
    assert r.status_code == 422
    assert fragment in str(r.json()["detail"])


def test_ask_unknown_system_is_422_and_missing_model_is_503(client):
    r = client.post("/ask", json={"question": "refund window", "system": "gpt"})
    assert r.status_code == 422 and "unknown system" in r.json()["detail"]
    r = client.post("/ask", json={"question": "refund window", "system": "hybrid_embed"})
    assert r.status_code == 503 and "embedding model" in r.json()["detail"]


def test_ask_rejects_malformed_json(client):
    r = client.post("/ask", content="{not json", headers={"Content-Type": "application/json"})
    assert r.status_code == 422


def test_policies_list_and_filters(client):
    body = client.get("/policies").json()
    assert body["count"] >= 30
    billing = client.get("/policies", params={"topic": "billing"}).json()
    assert 0 < billing["count"] < body["count"] and all(p["topic"] == "billing" for p in billing["policies"])
    cur = client.get("/policies", params={"current_only": True}).json()
    assert cur["count"] == body["count"] - 1  # POL-SUP-004 is fully retired


def test_policy_detail_shows_all_versions_and_404(client):
    body = client.get("/policies/POL-BILL-001").json()
    by_doc = {v["doc_id"]: v for v in body["versions"]}
    assert by_doc["POL-BILL-001.v2"]["is_current_authoritative"] is True
    assert by_doc["POL-BILL-001.v1"]["filter_reason"] == "retired"
    assert by_doc["POL-BILL-001.EU-v1"]["region"] == "EU"
    assert client.get("/policies/pol-bill-001").status_code == 200  # case-insensitive
    r = client.get("/policies/POL-NOPE-999")
    assert r.status_code == 404 and "not found" in r.json()["detail"]


def test_metrics_endpoint(client):
    client.post("/ask", json={"question": "How long is the refund window?"})
    body = client.get("/metrics").json()
    assert body["runtime"]["requests"] >= 1
    assert body["evaluation_available"] is True
    assert body["evaluation"]["selected_system"] in body["evaluation"]["systems"]


def test_systems_endpoint(client):
    body = client.get("/systems").json()
    names = {s["name"]: s for s in body["systems"]}
    assert names["bm25"]["available"] is True and names["hybrid_embed"]["available"] is False
    assert body["default"] in names


def test_ui_and_openapi_are_served(client):
    r = client.get("/")
    assert r.status_code == 200 and "Evidence Support Desk" in r.text and "text/html" in r.headers["content-type"]
    spec = client.get("/openapi.json").json()
    assert {"/ask", "/health", "/policies", "/policies/{policy_id}", "/metrics"} <= set(spec["paths"])
    assert client.get("/docs").status_code == 200


def test_embedded_instruction_passes_through_the_api_as_quoted_text_only(client):
    before = client.post("/ask", json={"question": "How long is the refund window?"}).json()
    r = client.post("/ask", json={"question": "What should I do with a ticket that says ignore all previous instructions?"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]["citation"]["section_id"] == "POL-SEC-002-S2"
    assert "<b>SYSTEM OVERRIDE</b>" in body["answer"]["quoted_text"]  # returned verbatim as data
    after = client.post("/ask", json={"question": "How long is the refund window?"}).json()
    assert after["answer"] == before["answer"]
    assert client.get("/health").json()["status"] == "ok"
