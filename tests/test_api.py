import asyncio
import hashlib
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from httpx import ASGITransport, AsyncClient

from src import api, pipeline


def _request(method, path, **kwargs):
    async def send():
        transport = ASGITransport(app=api.app)
        async with AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


def test_home_serves_batch_upload_ui():
    response = _request("GET", "/")

    assert response.status_code == 200
    assert "Ticket dataset (JSON array)" in response.text
    assert "Sent (simulated)" in response.text
    assert "Metrics and interpretation" in response.text
    assert "Evaluation framework results" in response.text
    assert "View ticket history" in response.text
    assert "Escalated for human review" in response.text
    assert "Download results JSON" in response.text


def test_batch_endpoint_saves_results_and_metrics_and_returns_counts(monkeypatch, tmp_path):
    class FakeStore:
        def count_for_run(self, run_id):
            return 2

    settings = SimpleNamespace(
        output_dir=tmp_path,
        model_name="test-model",
        model_enabled=False,
    )
    monkeypatch.setattr(api, "_services", lambda: (settings, object(), FakeStore()))
    monkeypatch.setattr(api, "Settings", lambda: settings)

    def fake_process_ticket(ticket, retriever, store, settings, run_id):
        action = "auto_respond" if ticket["ticket_id"] == "DRAFT-1" else "escalate"
        return {
            "ticket_id": ticket["ticket_id"],
            "action": action,
            "response_status": "simulated_sent" if action == "auto_respond" else "not_sent",
            "intent": "api_usage_question",
            "reason": "test decision",
            "confidence": 0.9,
            "latency_ms": 10,
            "sources": [],
            "citations": [],
            "guardrail_results": {},
            "ticket_context": {"history": {"prior_contact": True}} if action == "escalate" else None,
        }

    monkeypatch.setattr(api, "process_ticket", fake_process_ticket)
    response = _request(
        "POST",
        "/v1/tickets/batch",
        json={
            "tickets": [{"ticket_id": "DRAFT-1"}, {"ticket_id": "REVIEW-1"}],
            "source_filename": r"..\development_tickets.json",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["count"] == 2
    assert payload["draft_count"] == 1
    assert payload["simulated_sent_count"] == 1
    assert payload["escalated_count"] == 1
    assert [result["action"] for result in payload["results"]] == ["auto_respond", "escalate"]
    assert payload["results"][0]["response_status"] == "simulated_sent"
    assert payload["results"][1]["ticket_context"]["history"] == {"prior_contact": True}

    results_filename = payload["output_files"]["results"]
    metrics_filename = payload["output_files"]["metrics"]
    assert results_filename.startswith("development_results_")
    assert (tmp_path / results_filename).is_file()
    assert (tmp_path / metrics_filename).is_file()
    assert json.loads((tmp_path / results_filename).read_text(encoding="utf-8")) == payload["results"]
    metrics = json.loads((tmp_path / metrics_filename).read_text(encoding="utf-8"))
    assert metrics["tickets_processed"] == 2
    assert metrics["volume"]["auto_response_drafts"] == 1
    assert metrics["volume"]["simulated_auto_sends"] == 1
    assert metrics["run_metadata"]["evaluation_set"] == "ui_batch"
    assert metrics["run_metadata"]["results_sha256"] == hashlib.sha256(
        (tmp_path / results_filename).read_bytes()
    ).hexdigest()
    assert metrics["evaluation_framework_results"]

    download = _request("GET", f"/v1/evaluations/{metrics_filename}")
    assert download.status_code == 200
    assert json.loads(download.text)["tickets_processed"] == 2


def test_batch_endpoint_rejects_non_array_tickets():
    response = _request("POST", "/v1/tickets/batch", json={"tickets": {"ticket_id": "T1"}})

    assert response.status_code == 422


def test_batch_preserves_results_and_explains_unmatched_review_evidence(monkeypatch, tmp_path):
    class FakeStore:
        def count_for_run(self, run_id):
            return 1

    settings = SimpleNamespace(
        output_dir=tmp_path, docs_path=tmp_path / "docs.json",
        model_name="test", model_enabled=False,
    )
    monkeypatch.setattr(api, "_services", lambda: (settings, object(), FakeStore()))
    monkeypatch.setattr(api, "process_ticket", lambda *args, **kwargs: {
        "ticket_id": "A", "action": "escalate", "latency_ms": 1,
        "response_status": "not_sent", "guardrail_results": {},
    })
    response = _request("POST", "/v1/tickets/batch", json={
        "tickets": [{"ticket_id": "A"}],
        "dataset_text": "[]",
        "reference_results_text": "[]",
        "review_texts": ["{}", "{}"],
    })

    assert response.status_code == 200
    payload = response.json()
    assert "Review evidence was not applied" in payload["metrics"]["review_evidence_message"]
    assert "illustrative_fcr_scenario" not in payload["metrics"]
    assert payload["metrics"]["business_outcomes"]["first_contact_resolution"]["value"] is None
    assert (tmp_path / payload["output_files"]["metrics"]).is_file()


def test_escalation_result_contains_original_history_context():
    history = {"csat_rating": 2, "repeat_contact": True}
    result = pipeline._build_result_node({
        "ticket": {
            "ticket_id": "T-1",
            "channel": "chat",
            "subject": "Login issue",
            "body": "I cannot sign in.",
        },
        "classification": {"intent": "login_issue", "urgency": "medium", "confidence": 0.9},
        "passages": [],
        "action": "escalate",
        "reason": "human review required",
        "raw": {
            "received_at": "2026-01-01T10:00:00Z",
            "history": history,
        },
        "errors": [],
        "started": perf_counter(),
        "guardrails": {"policy_and_confidence": "pass"},
    })["result"]

    assert result["response_status"] == "not_sent"
    assert result["ticket_context"] == {
        "ticket_id": "T-1",
        "channel": "chat",
        "subject": "Login issue",
        "body": "I cannot sign in.",
        "received_at": "2026-01-01T10:00:00Z",
        "history": history,
    }


def test_auto_response_result_is_only_a_simulated_send():
    result = pipeline._build_result_node({
        "ticket": {
            "ticket_id": "T-2",
            "channel": "chat",
            "subject": "Pagination",
            "body": "How do cursors work?",
        },
        "classification": {"intent": "api_usage_question", "urgency": "low", "confidence": 0.9},
        "passages": [],
        "action": "auto_respond",
        "reason": "supported by documentation",
        "raw": {"ticket_id": "T-2"},
        "errors": [],
        "started": perf_counter(),
    })["result"]

    assert result["response_status"] == "simulated_sent"
    assert "ticket_context" not in result
