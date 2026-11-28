import json
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

from evaluation.harness import run_evaluation
from evaluation.metrics import build_metrics, review_assessments
from evaluation.outcomes import apply_outcomes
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


def test_harness_includes_handoff_when_processing_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "evaluation.harness.HybridRetriever",
        lambda documents, model_name: BM25Retriever(documents),
    )

    def fail_processing(*args):
        raise RuntimeError("internal detail")

    monkeypatch.setattr("evaluation.harness.process_ticket", fail_processing)
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps([{"doc_id": "DOC-API-001", "content": "API guidance."}]))
    tickets = tmp_path / "tickets.json"
    tickets.write_text(json.dumps([{
        "ticket_id": "X1", "channel": "chat", "subject": "Login issue", "body": "Cannot sign in.",
        "history": {"repeat_contact": True},
    }]))
    output = tmp_path / "results.json"
    summary = run_evaluation(tickets, output, docs, tmp_path / "log.db")
    result = json.loads(output.read_text(encoding="utf-8"))[0]
    assert result["action"] == "escalate"
    assert result["answer"] == ""
    assert result["reason"] == "processing error: RuntimeError"
    assert "Cannot sign in." in result["handoff_summary"]
    assert "none retrieved" in result["handoff_summary"]
    assert result["ticket_context"]["history"] == {"repeat_contact": True}
    assert summary["metrics"]["decision_log_coverage"] == 0


def test_harness_reads_per_ticket_review_assessments(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr(
        "evaluation.harness.HybridRetriever",
        lambda documents, model_name: BM25Retriever(documents),
    )
    docs = tmp_path / "docs.json"
    docs.write_text(json.dumps([{"doc_id": "DOC-API-001", "content": "API guidance."}]))
    tickets = tmp_path / "tickets.json"
    tickets.write_text(json.dumps([{"ticket_id": "X1", "channel": "chat", "body": "API help"}]))
    reviews = tmp_path / "reviews.json"
    reviews.write_text(json.dumps({
        "rubric": "Score from 1 to 5.",
        "tickets": [
            {"ticket_id": "X1", "assessment": {
                "ticket_id": "X1", "assessor_id": reviewer, "satisfaction_score": 4,
                "hallucination": False, "citation_checks": [{"citation_id": "DOC-API-001", "supported": True}],
            }}
            for reviewer in ("reviewer-1", "reviewer-2")
        ],
    }))
    summary = run_evaluation(
        tickets, tmp_path / "results.json", docs, tmp_path / "log.db", reviews_path=reviews,
    )
    human_review = summary["metrics"]["human_review"]
    assert human_review["hallucination_rate"]["reviewed_responses"] == 1
    assert human_review["hallucination_rate"]["assessor_agreement_rate"] == 1.0
    assert human_review["citation_semantic_accuracy"]["reviewed_citations"] == 1


def test_per_ticket_review_rejects_mismatched_ticket_ids():
    with pytest.raises(ValueError, match="IDs must match"):
        review_assessments({"tickets": [{"ticket_id": "X1", "assessment": {"ticket_id": "X2"}}]})


def test_review_rejects_mixed_flat_and_per_ticket_assessments():
    with pytest.raises(ValueError, match="cannot mix"):
        review_assessments({
            "assessments": [],
            "tickets": [{"ticket_id": "X1", "assessment": {"ticket_id": "X1"}}],
        })


def test_harness_rejects_unreadable_ticket_input_without_fake_results(tmp_path):
    missing_input = tmp_path / "missing.json"
    docs = tmp_path / "docs.json"
    docs.write_text("[]", encoding="utf-8")
    output = tmp_path / "results.json"

    try:
        run_evaluation(missing_input, output, docs, tmp_path / "log.db")
    except ValueError as exc:
        assert "ticket input could not be loaded" in str(exc)
    else:
        raise AssertionError("an unreadable ticket input must fail explicitly")

    assert not output.exists()


def test_harness_rejects_unreadable_documentation_corpus(tmp_path):
    tickets = tmp_path / "tickets.json"
    tickets.write_text("[]", encoding="utf-8")
    output = tmp_path / "results.json"

    try:
        run_evaluation(tickets, output, tmp_path / "missing-docs.json", tmp_path / "log.db")
    except ValueError as exc:
        assert "documentation corpus could not be loaded" in str(exc)
    else:
        raise AssertionError("an unreadable documentation corpus must fail explicitly")

    assert not output.exists()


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
            "resolved_on_first_contact": True,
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
            "resolved_on_first_contact": False,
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


@pytest.fixture
def outcome_run(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "")
    monkeypatch.setattr(
        "evaluation.harness.HybridRetriever",
        lambda documents, model_name: BM25Retriever(documents),
    )
    docs = tmp_path / "docs.json"
    docs.write_text("[]", encoding="utf-8")
    tickets = tmp_path / "tickets.json"
    tickets.write_text(json.dumps([
        {"ticket_id": name, "channel": "chat", "body": "Hello",
         "received_at": "2026-01-01T10:00:00Z", "customer_tier": tier}
        for name, tier in (("A", "standard"), ("B", "enterprise"), ("C", "enterprise"))
    ]), encoding="utf-8")
    results = tmp_path / "results.json"
    summary = run_evaluation(tickets, results, docs, tmp_path / "log.db")
    metrics = Path(summary["metrics_path"])
    evidence = {
        "run_id": summary["metrics"]["run_id"],
        "results_sha256": hashlib.sha256(results.read_bytes()).hexdigest(),
        "outcomes": [],
    }
    return tickets, results, metrics, evidence


def _import_outcomes(tmp_path, outcome_run, evidence):
    tickets, results, metrics, _ = outcome_run
    outcomes = tmp_path / "outcomes.json"
    outcomes.write_text(json.dumps(evidence), encoding="utf-8")
    return apply_outcomes(tickets, results, metrics, outcomes, tmp_path / "updated.metrics.json")


def test_outcome_import_calculates_metrics_without_changing_original_run(tmp_path, outcome_run):
    tickets, results, metrics_path, evidence = outcome_run
    original_results = results.read_bytes()
    original_metrics = metrics_path.read_bytes()
    evidence["outcomes"] = [
        {"ticket_id": "A", "closed": True, "escalated": False, "resolved_on_first_contact": True,
         "delivery_confirmed": True, "replied_at": "2026-01-01T10:02:00Z"},
        {"ticket_id": "B", "closed": False, "escalated": True, "resolved_on_first_contact": False,
         "delivery_confirmed": True, "replied_at": "2026-01-01T10:06:00Z"},
        {"ticket_id": "C", "closed": True, "escalated": False, "resolved_on_first_contact": False,
         "delivery_confirmed": True, "replied_at": "2026-01-01T10:04:00Z"},
    ]
    updated = _import_outcomes(tmp_path, outcome_run, evidence)
    assert updated["business_outcomes"]["first_contact_resolution"]["value"] == 0.3333
    assert updated["business_outcomes"]["first_reply_time_minutes"]["mean"] == 4.0
    assert updated["governance"]["quality_variation_by_customer_tier"]["variation"]["percentage_points"] == 100
    assert results.read_bytes() == original_results
    assert metrics_path.read_bytes() == original_metrics
    assert updated["technical"] == json.loads(original_metrics)["technical"]
    assert tickets.exists()


def test_partial_outcomes_do_not_establish_population_targets(tmp_path, outcome_run):
    evidence = outcome_run[3]
    evidence["outcomes"] = [
        {"ticket_id": "A", "closed": True, "delivery_confirmed": True,
         "replied_at": "2026-01-01T10:02:00Z"},
        {"ticket_id": "B", "closed": True, "escalated": False},
    ]
    updated = _import_outcomes(tmp_path, outcome_run, evidence)
    assert updated["business_outcomes"]["first_contact_resolution"]["status"] == "unavailable"
    assert updated["business_outcomes"]["first_reply_time_minutes"]["status"] == "partial_sample"
    assert updated["governance"]["quality_variation_by_customer_tier"]["variation"]["status"] == "unavailable"
    rows = {row["measure"]: row for row in updated["evaluation_framework_results"]}
    assert rows["Mean time to first reply (minutes)"]["target_status"] == "partial_sample"


@pytest.mark.parametrize("entries, error", [
    ([{"ticket_id": "Z", "closed": True}], "not found"),
    ([{"ticket_id": "A", "closed": True}, {"ticket_id": "A", "closed": False}], "duplicate"),
    ([{"ticket_id": "A", "closed": "true"}], "must be a boolean"),
    ([{"ticket_id": "A", "closed": False, "resolved_on_first_contact": True}], "conflicts"),
    ([{"ticket_id": "A", "delivery_confirmed": True, "replied_at": "2026-01-01T09:00:00Z"}], "precedes"),
    ([{"ticket_id": "A", "delivery_confirmed": True, "replied_at": "2026-01-01T10:01:00"}], "timezone"),
    ([{"ticket_id": "A", "delivery_confirmed": False, "replied_at": "2026-01-01T10:01:00Z"}], "requires"),
])
def test_outcome_import_rejects_bad_evidence(tmp_path, outcome_run, entries, error):
    evidence = outcome_run[3]
    evidence["outcomes"] = entries
    with pytest.raises(ValueError, match=error):
        _import_outcomes(tmp_path, outcome_run, evidence)
    assert not (tmp_path / "updated.metrics.json").exists()


def test_outcome_import_rejects_wrong_run_or_changed_results(tmp_path, outcome_run):
    evidence = outcome_run[3]
    evidence["run_id"] = "another-run"
    with pytest.raises(ValueError, match="run_id"):
        _import_outcomes(tmp_path, outcome_run, evidence)
    evidence["run_id"] = json.loads(outcome_run[2].read_text(encoding="utf-8"))["run_id"]
    outcome_run[1].write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="hashes"):
        _import_outcomes(tmp_path, outcome_run, evidence)


def test_outcome_import_cli_writes_new_metrics(tmp_path, outcome_run):
    tickets, results, metrics_path, evidence = outcome_run
    evidence["outcomes"] = [
        {"ticket_id": "A", "delivery_confirmed": True, "replied_at": "2026-01-01T10:03:00Z"},
    ]
    evidence_path = tmp_path / "outcomes.json"
    evidence_path.write_text(json.dumps(evidence), encoding="utf-8")
    output = tmp_path / "updated.metrics.json"
    subprocess.run(
        [sys.executable, "-m", "evaluation.outcomes", "--input", str(tickets),
         "--results", str(results), "--metrics", str(metrics_path),
         "--outcomes", str(evidence_path), "--output", str(output)],
        check=True, capture_output=True, text=True,
    )
    updated = json.loads(output.read_text(encoding="utf-8"))
    assert updated["business_outcomes"]["first_reply_time_minutes"]["mean"] == 3
    assert updated["business_outcomes"]["first_reply_time_minutes"]["status"] == "partial_sample"


def test_group_variation_requires_multiple_complete_known_groups():
    def variation(tickets, results):
        return build_metrics(tickets, results, [], 0, "test")["governance"]["quality_variation_by_customer_tier"]["variation"]

    outcome = {"closed": True, "escalated": False, "resolved_on_first_contact": True}
    assert variation([{"customer_tier": "standard"}], [outcome])["status"] == "unavailable"
    assert variation([{"customer_tier": "standard"}, {}], [outcome, outcome])["status"] == "unavailable"
    assert variation(
        [{"customer_tier": "standard"}, {"customer_tier": "enterprise"}],
        [outcome, {"closed": True, "action": "auto_respond"}],
    )["status"] == "unavailable"
