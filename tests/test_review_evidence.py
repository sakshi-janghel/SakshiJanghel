import hashlib
import json

import pytest

from evaluation.metrics import build_metrics
from evaluation.review_evidence import verified_review_evidence


@pytest.fixture
def evidence(tmp_path):
    tickets = [{"ticket_id": name} for name in ("A", "B", "C")]
    results = [
        {"ticket_id": "A", "action": "auto_respond", "answer": "Answer A", "citations": ["DOC-A"]},
        {"ticket_id": "B", "action": "auto_respond", "answer": "Answer B", "citations": ["DOC-B"]},
        {"ticket_id": "C", "action": "escalate", "answer": "", "citations": []},
    ]
    dataset = json.dumps(tickets)
    reference = json.dumps(results)
    docs = tmp_path / "docs.json"
    docs.write_text("[]", encoding="utf-8")
    digest = lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    packets = []
    for assessor in ("one", "two"):
        packets.append({
            "source_dataset_sha256": digest(dataset),
            "source_results_sha256": digest(reference),
            "source_documentation_sha256": digest("[]"),
            "rubric": "Score quality from 1 to 5.",
            "eligible_drafts": 2,
            "sample_size": 2,
            "selection_seed": 123,
            "tickets": [
                {
                    "ticket_id": item["ticket_id"],
                    "action": item["action"],
                    "draft": item["answer"],
                    "citations": item["citations"],
                    "assessment": {
                        "ticket_id": item["ticket_id"],
                        "assessor_id": assessor,
                        "satisfaction_score": 4 if item["ticket_id"] == "A" else 2,
                        "hallucination": False,
                        "route_correct": item["ticket_id"] == "A",
                        "citation_checks": [{"citation_id": item["citations"][0], "supported": True}],
                    },
                }
                for item in results[:2]
            ],
        })
    return tickets, results, dataset, reference, packets, docs


def verify(evidence):
    tickets, results, dataset, reference, packets, docs = evidence
    return verified_review_evidence(
        tickets, results, dataset, reference, [json.dumps(p) for p in packets], docs
    )


def test_scenario_and_review_score_are_separate_from_actual_fcr(evidence):
    reviews, scenario = verify(evidence)
    tickets, results, *_ = evidence
    metrics = build_metrics(tickets, results, [], 3, "test", human_reviews=reviews)
    assert scenario["value"] == 0.3333
    assert (scenario["passing_drafts"], scenario["reviewed_drafts"]) == (1, 2)
    assert scenario["status"] == "illustrative_assumption"
    assert metrics["business_outcomes"]["customer_satisfaction_proxy"]["value"] == 3.0
    assert metrics["business_outcomes"]["first_contact_resolution"]["value"] is None


@pytest.mark.parametrize("change", ["draft", "routing", "reviewer", "source", "citation", "malformed_citation"])
def test_rejects_mismatched_or_unverifiable_evidence(evidence, change):
    _, results, _, _, packets, _ = evidence
    if change == "draft":
        results[0]["answer"] = "Different answer"
    elif change == "routing":
        results[2]["action"] = "auto_respond"
    elif change == "reviewer":
        for item in packets[1]["tickets"]:
            item["assessment"]["assessor_id"] = "one"
    elif change == "source":
        packets[0]["source_results_sha256"] = "wrong"
    elif change == "citation":
        packets[0]["tickets"][0]["assessment"]["citation_checks"] = []
    else:
        packets[0]["tickets"][0]["assessment"]["citation_checks"][0]["citation_id"] = []
    with pytest.raises(ValueError):
        verify(evidence)
