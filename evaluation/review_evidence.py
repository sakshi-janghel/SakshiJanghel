"""Verify previously reviewed drafts before applying their assessments to a batch."""
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import random
from typing import Any


def _load_object(text: str, name: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{name} is not valid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be a JSON object")
    return value


def _digest(text: str) -> str:
    return sha256(text.encode("utf-8")).hexdigest()


def verified_review_evidence(
    tickets: list[dict[str, Any]],
    results: list[dict[str, Any]],
    dataset_text: str,
    reference_text: str,
    review_texts: list[str],
    docs_path: Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if len(review_texts) != 2:
        raise ValueError("Select exactly two independent review files")
    try:
        dataset = json.loads(dataset_text)
        reference = json.loads(reference_text)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Dataset or reference results are not valid JSON") from exc
    if dataset != tickets:
        raise ValueError("The reviewed dataset does not match the submitted tickets")
    if not isinstance(reference, list) or not all(isinstance(item, dict) for item in reference):
        raise ValueError("Reference results must be a JSON array")
    reviews = [_load_object(text, "Review file") for text in review_texts]
    reference_hash = _digest(reference_text)
    dataset_hash = _digest(dataset_text)
    try:
        docs_hash = sha256(docs_path.read_bytes()).hexdigest()
    except OSError as exc:
        raise ValueError(f"Cannot verify the documentation corpus: {exc}") from exc
    for review in reviews:
        if review.get("source_results_sha256") != reference_hash:
            raise ValueError("Review source hash does not match the selected reference results")
        if review.get("source_dataset_sha256") != dataset_hash:
            raise ValueError("Review dataset hash does not match the selected ticket dataset")
        if review.get("source_documentation_sha256") != docs_hash:
            raise ValueError("Review documentation hash does not match the current corpus")
    rubric = reviews[0].get("rubric")
    if not isinstance(rubric, str) or not rubric.strip() or reviews[1].get("rubric") != rubric:
        raise ValueError("The two review files must use the same stated rubric")

    def index_rows(rows: list[dict[str, Any]], name: str) -> dict[str, dict[str, Any]]:
        indexed: dict[str, dict[str, Any]] = {}
        for item in rows:
            ticket_id = item.get("ticket_id")
            if not isinstance(ticket_id, str) or not ticket_id or ticket_id in indexed:
                raise ValueError(f"{name} must contain unique ticket IDs")
            indexed[ticket_id] = item
        return indexed

    original = index_rows(reference, "Reference results")
    current = index_rows(results, "Current results")
    if set(original) != set(current) or any(
        original[ticket_id].get("action") != result.get("action")
        for ticket_id, result in current.items()
    ):
        raise ValueError("The current batch has a different ticket set or routing population")
    indexed_reviews = []
    assessor_ids = []
    for review in reviews:
        rows = review.get("tickets")
        if not isinstance(rows, list) or not rows or not all(isinstance(item, dict) for item in rows):
            raise ValueError("Each review must contain reviewed tickets")
        by_ticket = index_rows(rows, "Review")
        assessors = set()
        for ticket_id, item in by_ticket.items():
            assessment = item.get("assessment")
            if not isinstance(assessment, dict) or assessment.get("ticket_id") != ticket_id:
                raise ValueError("Each review must contain an assessment for the matching ticket")
            assessor = assessment.get("assessor_id")
            if not isinstance(assessor, str) or not assessor.strip():
                raise ValueError("Each assessment must identify its reviewer")
            assessors.add(assessor)
            source = original.get(ticket_id)
            result = current.get(ticket_id)
            if source is None or result is None or result.get("action") != "auto_respond":
                raise ValueError("Reviewed tickets must match automatic drafts in this batch")
            if any(
                item.get(review_key) != source.get(result_key)
                or item.get(review_key) != result.get(result_key)
                for review_key, result_key in (
                    ("action", "action"), ("draft", "answer"), ("citations", "citations")
                )
            ):
                raise ValueError("A reviewed draft, action, or citation differs from this batch")
            score = assessment.get("satisfaction_score")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not isfinite(score) or not 1 <= score <= 5:
                raise ValueError("Every assessment must contain a valid 1-5 review score")
            checks = assessment.get("citation_checks")
            citations = item.get("citations")
            if (
                not isinstance(citations, list) or not citations
                or any(not isinstance(citation, str) or not citation for citation in citations)
                or len(set(citations)) != len(citations)
                or not isinstance(checks, list)
                or any(not isinstance(check, dict) for check in checks)
                or any(not isinstance(check.get("citation_id"), str) for check in checks)
                or len(checks) != len(citations)
                or {check.get("citation_id") for check in checks} != set(citations)
                or any(not isinstance(check.get("supported"), bool) for check in checks)
                or not isinstance(assessment.get("route_correct"), bool)
                or not isinstance(assessment.get("hallucination"), bool)
            ):
                raise ValueError("Every assessment must contain route, hallucination and citation verdicts")
        if len(assessors) != 1:
            raise ValueError("Each review file must belong to one reviewer")
        assessor_ids.append(next(iter(assessors)))
        indexed_reviews.append(by_ticket)
    if assessor_ids[0] == assessor_ids[1] or set(indexed_reviews[0]) != set(indexed_reviews[1]):
        raise ValueError("The same sample must be reviewed by two different reviewers")

    eligible = [item["ticket_id"] for item in reference if item.get("action") == "auto_respond"]
    seed = reviews[0].get("selection_seed")
    if (
        isinstance(seed, bool) or not isinstance(seed, int)
        or reviews[1].get("selection_seed") != seed
        or any(review.get("eligible_drafts") != len(eligible) for review in reviews)
        or any(review.get("sample_size") != len(indexed_reviews[0]) for review in reviews)
        or len(indexed_reviews[0]) > len(eligible)
        or set(random.Random(seed).sample(eligible, len(indexed_reviews[0]))) != set(indexed_reviews[0])
    ):
        raise ValueError("The reviews do not match the recorded random sample of eligible drafts")

    passing = sum(
        all(
            by_ticket[ticket_id]["assessment"]["route_correct"]
            and all(check["supported"] for check in by_ticket[ticket_id]["assessment"]["citation_checks"])
            for by_ticket in indexed_reviews
        )
        for ticket_id in indexed_reviews[0]
    )
    reviewed = len(indexed_reviews[0])
    drafts = sum(item.get("action") == "auto_respond" for item in results)
    scenario = {
        "value": round((drafts / len(results)) * (passing / reviewed), 4),
        "drafts": drafts,
        "tickets": len(results),
        "reviewed_drafts": reviewed,
        "passing_drafts": passing,
        "status": "illustrative_assumption",
        "reference_results_sha256": reference_hash,
        "dataset_sha256": dataset_hash,
        "documentation_sha256": docs_hash,
        "assessors": assessor_ids,
        "selection_seed": seed,
        "notes": (
            "Assumes each draft passing both reviewers' route and citation checks resolves "
            "the issue without follow-up and escalations are not automatically resolved. "
            "Reviewers did not verify resolution; this is not observed FCR."
        ),
    }
    return {
        "rubric": rubric,
        "tickets": [item for review in indexed_reviews for item in review.values()],
    }, scenario
