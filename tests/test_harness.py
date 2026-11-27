import json
from pathlib import Path
from evaluation.harness import run_evaluation
from evaluation.metrics import build_metrics
from src.retrieve import BM25Retriever


def test_harness_accepts_arbitrary_paths_and_writes_metrics(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr(
        "evaluation.harness.HybridRetriever",
        lambda documents, model_name: BM25Retriever(documents),
    )
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps([{"doc_id":"DOC-API-001", "title":"Pagination", "content":"Pagination uses a cursor."}]))
    tickets = tmp_path / "unseen-input.json"
    tickets.write_text(json.dumps([{"ticket_id":"X1", "channel":"docs_comment", "body":"How does pagination use a cursor?"}]))
    output = tmp_path / "nested" / "results.json"
    summary = run_evaluation(tickets, output, docs, tmp_path / "log.db")
    assert output.exists()
    assert Path(summary["metrics_path"]).exists()
    assert summary["metrics"]["tickets_processed"] == 1


def test_answerability_metric_requires_an_expected_document_hit():
    tickets = [
        {"labels": {"answerable_from_docs": True, "expected_doc_ids": ["DOC-EXPECTED"]}},
        {"labels": {"answerable_from_docs": False, "expected_doc_ids": []}},
    ]
    results = [
        {"action": "auto_respond", "sources": [{"doc_id": "DOC-UNRELATED"}], "citations": []},
        {"action": "escalate", "sources": [{"doc_id": "DOC-UNRELATED"}], "citations": []},
    ]
    metrics = build_metrics(tickets, results, [], 0, "test")
    assert metrics["technical"]["retrieval_answerability_agreement"] == 0.5
    assert metrics["technical"]["expected_document_retrieval_rate"] == 0.0


def test_metrics_do_not_mislabel_drafts_as_resolution_or_reply_time():
    metrics = build_metrics(
        [{"labels": {"first_contact_resolution": True}}],
        [{"action": "auto_respond", "guardrail_blocked": False, "latency_ms": 12}],
        [12],
        1,
        "test",
    )
    assert metrics["volume"]["auto_response_drafts"] == 1
    assert metrics["volume"]["simulated_auto_sends"] == 1
    assert metrics["business_outcomes"]["simulated_auto_sends"] == 1
    assert metrics["business_outcomes"]["simulated_auto_send_rate"] == 1.0
    assert metrics["volume"]["automatically_answered"]["status"] == "unavailable"
    assert metrics["business_outcomes"]["first_contact_resolution"]["value"] is None
    assert metrics["business_outcomes"]["first_reply_time_minutes"]["mean"] is None
    assert metrics["technical"]["latency_ms"]["median"] == 12


def test_metrics_report_guardrail_blocks_by_type():
    metrics = build_metrics(
        [{}],
        [{
            "action": "escalate",
            "guardrail_blocked": True,
            "guardrail_results": {"pii": "block", "citation": "pass"},
        }],
        [20],
        1,
        "test",
    )
    assert metrics["volume"]["guardrail_blocked"] == 1
    assert metrics["governance"]["guardrail_activations_by_type"] == {"pii": 1}


def test_framework_metrics_use_observed_outcomes_and_review_annotations():
    tickets = [
        {
            "ticket_id": "A",
            "received_at": "2026-01-01T10:00:00Z",
            "customer_tier": "standard",
            "language_fluency": "fluent",
            "history": {"first_contact_resolution": True, "repeat_contact": False},
            "labels": {"intent": "api_usage_question"},
        },
        {
            "ticket_id": "B",
            "received_at": "2026-01-01T10:00:00Z",
            "customer_tier": "enterprise",
            "language_fluency": "limited",
            "history": {"first_contact_resolution": False, "repeat_contact": True},
            "labels": {"intent": "billing_query"},
        },
    ]
    results = [
        {
            "ticket_id": "A",
            "action": "auto_respond",
            "intent": "api_usage_question",
            "confidence": 0.9,
            "answer": "Thanks for asking. Contact user@example.com.",
            "citations": ["DOC-A"],
            "sources": [{"doc_id": "DOC-A"}],
            "closed": True,
            "escalated": False,
            "delivery_confirmed": True,
            "replied_at": "2026-01-01T10:02:00Z",
        },
        {
            "ticket_id": "B",
            "action": "escalate",
            "intent": "billing_query",
            "confidence": 0.9,
            "answer": "",
            "citations": [],
            "sources": [],
            "closed": False,
            "escalated": True,
        },
    ]
    reviews = {
        "rubric": "Score warmth, accuracy, and usefulness from 1 to 5.",
        "assessments": [
            {
                "ticket_id": "A",
                "assessor_id": "reviewer-1",
                "satisfaction_score": 4,
                "hallucination": False,
                "citation_checks": [{"citation_id": "DOC-A", "supported": True}],
            },
            {
                "ticket_id": "A",
                "assessor_id": "reviewer-2",
                "satisfaction_score": 5,
                "hallucination": False,
                "citation_checks": [{"citation_id": "DOC-A", "supported": True}],
            },
        ],
    }

    metrics = build_metrics(tickets, results, [100, 200], 2, "framework", reviews)

    assert metrics["business_outcomes"]["first_contact_resolution"]["value"] == 0.5
    assert metrics["business_outcomes"]["first_reply_time_minutes"]["mean"] == 2.0
    assert metrics["business_outcomes"]["first_reply_time_minutes"]["median"] == 2.0
    assert metrics["business_outcomes"]["repeat_contact_rate_historical"]["value"] == 0.5
    assert metrics["business_outcomes"]["customer_satisfaction_proxy"]["value"] == 4.5
    assert metrics["technical"]["intent"]["confusion_matrix"]["rows_actual_columns_predicted"]["api_usage_question"]["api_usage_question"] == 1
    assert metrics["technical"]["latency_ms"]["p95"] == 200
    assert metrics["governance"]["private_data_scan"]["occurrences_detected"] == 1
    assert metrics["governance"]["hallucination_rate"]["assessor_agreement_rate"] == 1.0
    assert metrics["governance"]["citation_semantic_accuracy"]["value"] == 1.0
    assert metrics["governance"]["quality_variation_by_customer_tier"]["variation"]["percentage_points"] == 100
    assert len(metrics["evaluation_framework_results"]) >= 14
    assert any(
        row["measure"] == "95th percentile time to first reply (minutes)"
        for row in metrics["evaluation_framework_results"]
    )
    targets = {
        row["measure"]: row["target_status"]
        for row in metrics["evaluation_framework_results"]
    }
    assert targets["First contact resolution"] == "does_not_meet_target"
    assert targets["Escalation rate"] == "does_not_meet_target"
    assert targets["Processing latency p95 (ms)"] == "meets_target"
    assert targets["Confidence calibration"] == "does_not_meet_target"
    assert metrics["report_interpretation"].startswith("the figures above should be treated with caution because")


def test_simulated_reply_does_not_count_as_first_reply_time():
    metrics = build_metrics(
        [{"received_at": "2026-01-01T10:00:00Z"}],
        [{
            "action": "auto_respond",
            "response_status": "simulated_sent",
            "delivery_confirmed": False,
            "replied_at": "2026-01-01T10:01:00Z",
        }],
        [100],
        1,
        "simulated",
    )

    assert metrics["business_outcomes"]["first_reply_time_minutes"]["status"] == "unavailable"
    assert metrics["business_outcomes"]["first_contact_resolution"]["status"] == "unavailable"


def test_harness_loads_reviews_and_counts_explicit_hidden_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr(
        "evaluation.harness.HybridRetriever",
        lambda documents, model_name: BM25Retriever(documents),
    )
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps([]), encoding="utf-8")
    tickets = tmp_path / "hidden.json"
    tickets.write_text(json.dumps([{"ticket_id": "H1", "channel": "chat", "body": "Hello"}]), encoding="utf-8")
    reviews = tmp_path / "reviews.json"
    reviews.write_text(json.dumps({
        "rubric": "Warmth, accuracy, usefulness",
        "assessments": [
            {"ticket_id": "H1", "assessor_id": "A", "satisfaction_score": 4, "hallucination": False},
            {"ticket_id": "H1", "assessor_id": "B", "satisfaction_score": 4, "hallucination": False},
        ],
    }), encoding="utf-8")

    first = run_evaluation(
        tickets, tmp_path / "first.json", docs, tmp_path / "first.db",
        reviews_path=reviews, evaluation_set="hidden",
    )
    second = run_evaluation(
        tickets, tmp_path / "second.json", docs, tmp_path / "second.db",
        evaluation_set="hidden",
    )

    assert first["metrics"]["human_review"]["assessors"] == ["A", "B"]
    assert first["metrics"]["human_review"]["hallucination_rate"]["reviewed_responses"] == 1
    assert first["metrics"]["hidden_evaluation_runs"] == 1
    assert second["metrics"]["hidden_evaluation_runs"] == 2
