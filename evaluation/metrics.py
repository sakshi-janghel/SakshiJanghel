"""Evaluation metrics and evidence status for the CloudServe support agent."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from math import ceil
from statistics import mean, median
from typing import Any

from src.guardrails import API_SECRET, EMAIL, PHONE


def _ratio(n: int, d: int) -> float | None:
    return round(n / d, 4) if d else None


def _unavailable(reason: str, **details: Any) -> dict[str, Any]:
    return {"value": None, "status": "unavailable", "reason": reason, **details}


def _review_status(value: float | None, count: int, required: int = 50) -> str:
    if value is None:
        return "unavailable"
    return "meets_minimum_sample" if count >= required else "insufficient_sample"


def _parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _classification_metrics(
    tickets: list[dict[str, Any]], results: list[dict[str, Any]]
) -> dict[str, Any]:
    pairs: list[tuple[str, str]] = []
    for ticket, result in zip(tickets, results):
        labels = ticket.get("labels", {}) if isinstance(ticket, dict) else {}
        if isinstance(labels, dict) and labels.get("intent"):
            pairs.append((str(labels["intent"]), str(result.get("intent", "unclear_request"))))
    classes = sorted({value for pair in pairs for value in pair})
    confusion = {actual: {predicted: 0 for predicted in classes} for actual in classes}
    for actual, predicted in pairs:
        confusion[actual][predicted] += 1

    per_class: dict[str, dict[str, Any]] = {}
    for name in classes:
        tp = confusion[name][name]
        fp = sum(confusion[actual][name] for actual in classes if actual != name)
        fn = sum(confusion[name][predicted] for predicted in classes if predicted != name)
        per_class[name] = {
            "precision": round(tp / (tp + fp), 4) if tp + fp else 0.0,
            "recall": round(tp / (tp + fn), 4) if tp + fn else 0.0,
            "support": sum(confusion[name].values()),
        }
    precision_values = [value["precision"] for value in per_class.values()]
    recall_values = [value["recall"] for value in per_class.values()]
    return {
        "n_labelled": len(pairs),
        "accuracy": _ratio(sum(actual == predicted for actual, predicted in pairs), len(pairs)),
        "macro_precision": round(mean(precision_values), 4) if precision_values else None,
        "macro_recall": round(mean(recall_values), 4) if recall_values else None,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": classes,
            "rows_actual_columns_predicted": confusion,
        },
    }


def _history_rate(tickets: list[dict[str, Any]], field: str) -> dict[str, Any]:
    observations = []
    for ticket in tickets:
        history = ticket.get("history") if isinstance(ticket, dict) else None
        if isinstance(history, dict) and isinstance(history.get(field), bool):
            observations.append(history[field])
    return {
        "value": _ratio(sum(observations), len(observations)),
        "observed": len(observations),
        "status": "measured_historical_baseline" if observations else "unavailable",
        "reason": "Historical ticket labels; not an outcome of this system run.",
    }


def _first_contact_resolution(results: list[dict[str, Any]]) -> dict[str, Any]:
    observed = [
        result
        for result in results
        if isinstance(result.get("closed"), bool)
        and isinstance(result.get("escalated"), bool)
        and isinstance(result.get("resolved_on_first_contact"), bool)
    ]
    if len(observed) != len(results) or not results:
        return _unavailable(
            "Requires observed closure, first-contact resolution and human-escalation outcomes for every ticket; simulated sends are not closures.",
            observed_outcomes=len(observed),
            required_outcomes=len(results),
        )
    resolved_without_human = sum(
        result["closed"]
        and result["resolved_on_first_contact"]
        and not result["escalated"]
        for result in observed
    )
    return {
        "value": _ratio(resolved_without_human, len(observed)),
        "status": "measured",
        "resolved_without_human": resolved_without_human,
        "observed_outcomes": len(observed),
        "reason": "Tickets resolved on first contact and closed without human escalation divided by all tickets with observed outcomes.",
    }


def _reply_time_metrics(
    tickets: list[dict[str, Any]], results: list[dict[str, Any]]
) -> dict[str, Any]:
    durations_minutes = []
    for ticket, result in zip(tickets, results):
        if result.get("delivery_confirmed") is not True:
            continue
        received = _parse_timestamp(ticket.get("received_at") if isinstance(ticket, dict) else None)
        replied = _parse_timestamp(result.get("replied_at"))
        if received is None or replied is None or replied < received:
            continue
        durations_minutes.append((replied - received).total_seconds() / 60)
    if not durations_minutes:
        return {
            "mean": None,
            "median": None,
            "p95": None,
            "status": "unavailable",
            "observed_replies": 0,
            "reason": "Requires a confirmed customer delivery timestamp and ticket arrival timestamp; simulated response timestamps do not count.",
        }
    return {
        "mean": round(mean(durations_minutes), 2),
        "median": round(median(durations_minutes), 2),
        "p95": round(_percentile(durations_minutes, 0.95), 2),
        "status": "measured" if len(durations_minutes) == len(results) else "partial_sample",
        "observed_replies": len(durations_minutes),
        "required_replies": len(results),
        "reason": "Arrival-to-confirmed-first-delivery duration in minutes; partial samples may not represent all tickets.",
    }


def review_assessments(reviews: dict[str, Any]) -> list[dict[str, Any]]:
    if "assessments" in reviews:
        assessments = reviews["assessments"]
        if not isinstance(assessments, list) or any(not isinstance(row, dict) for row in assessments):
            raise ValueError("human review assessments must be an array of objects")
        tickets = reviews.get("tickets", [])
        if not isinstance(tickets, list):
            raise ValueError("human review tickets must be an array")
        if any(isinstance(ticket, dict) and "assessment" in ticket for ticket in tickets):
            raise ValueError("human review file cannot mix flat and per-ticket assessments")
        return assessments
    tickets = reviews.get("tickets")
    if not isinstance(tickets, list):
        raise ValueError("human review file must contain assessments or per-ticket reviews")
    assessments = []
    for ticket in tickets:
        if not isinstance(ticket, dict) or not isinstance(ticket.get("assessment"), dict):
            raise ValueError("each review ticket must contain an assessment object")
        assessment = ticket["assessment"]
        if not isinstance(ticket.get("ticket_id"), str) or assessment.get("ticket_id") != ticket["ticket_id"]:
            raise ValueError("review ticket and assessment IDs must match")
        assessments.append(assessment)
    return assessments


def _human_review_metrics(human_reviews: dict[str, Any] | None) -> dict[str, Any]:
    reviews = human_reviews if isinstance(human_reviews, dict) else {}
    assessments = review_assessments(reviews) if human_reviews is not None else []
    by_ticket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_assessors: set[tuple[str, str]] = set()
    duplicate_assessments = 0
    for assessment in assessments:
        if (
            isinstance(assessment, dict)
            and isinstance(assessment.get("ticket_id"), str)
            and isinstance(assessment.get("assessor_id"), str)
        ):
            key = (assessment["ticket_id"], assessment["assessor_id"])
            if key in seen_assessors:
                duplicate_assessments += 1
                continue
            seen_assessors.add(key)
            by_ticket[assessment["ticket_id"]].append(assessment)

    satisfaction_by_ticket: dict[str, list[float]] = defaultdict(list)
    hallucination_by_ticket: dict[str, list[bool]] = defaultdict(list)
    citation_verdicts: dict[tuple[str, str], list[bool]] = defaultdict(list)
    citation_agreements: list[bool] = []
    hallucination_agreements: list[bool] = []
    assessors: set[str] = set()
    for ticket_id, rows in by_ticket.items():
        for row in rows:
            assessors.add(row["assessor_id"])
            score = row.get("satisfaction_score")
            if isinstance(score, (int, float)) and not isinstance(score, bool) and 1 <= score <= 5:
                satisfaction_by_ticket[ticket_id].append(float(score))
            hallucinated = row.get("hallucination")
            if isinstance(hallucinated, bool):
                hallucination_by_ticket[ticket_id].append(hallucinated)
            checks = row.get("citation_checks", [])
            if isinstance(checks, list):
                for check in checks:
                    if (
                        isinstance(check, dict)
                        and isinstance(check.get("citation_id"), str)
                        and isinstance(check.get("supported"), bool)
                    ):
                        citation_verdicts[(ticket_id, check["citation_id"])].append(check["supported"])
        if len(hallucination_by_ticket[ticket_id]) >= 2:
            values = hallucination_by_ticket[ticket_id]
            hallucination_agreements.extend(a == b for a, b in combinations(values, 2))
    for ticket_id, rows in by_ticket.items():
        citation_ids = {
            check["citation_id"]
            for row in rows
            for check in (
                row.get("citation_checks", [])
                if isinstance(row.get("citation_checks", []), list)
                else []
            )
            if isinstance(check, dict) and isinstance(check.get("citation_id"), str)
        }
        for citation_id in citation_ids:
            values = citation_verdicts[(ticket_id, citation_id)]
            if len(values) >= 2:
                citation_agreements.extend(a == b for a, b in combinations(values, 2))

    reviewed_responses = len(hallucination_by_ticket)
    double_reviewed_hallucination = {
        ticket_id: values
        for ticket_id, values in hallucination_by_ticket.items()
        if len(values) >= 2
    }
    hallucinated_count = sum(
        any(values) for values in double_reviewed_hallucination.values()
    )
    hallucination_rate = (
        _ratio(hallucinated_count, len(double_reviewed_hallucination))
        if double_reviewed_hallucination
        else None
    )
    reviewed_citations = {
        citation: values for citation, values in citation_verdicts.items() if values
    }
    citation_supported_count = sum(
        sum(values) > len(values) / 2 for values in reviewed_citations.values()
    )
    citation_accuracy = _ratio(citation_supported_count, len(reviewed_citations))
    satisfaction_scores = [
        mean(scores) for scores in satisfaction_by_ticket.values() if scores
    ]
    satisfaction = (
        round(mean(satisfaction_scores), 2) if satisfaction_scores else None
    )
    rubric = reviews.get("rubric")
    return {
        "rubric": rubric if isinstance(rubric, str) and rubric.strip() else None,
        "assessors": sorted(assessors),
        "duplicate_assessments_ignored": duplicate_assessments,
        "satisfaction_proxy": {
            "value": satisfaction,
            "scale": "1-5",
            "reviewed_responses": len(satisfaction_scores),
            "status": _review_status(satisfaction, len(satisfaction_scores)),
        },
        "hallucination_rate": {
            "value": hallucination_rate,
            "reviewed_responses": len(double_reviewed_hallucination),
            "minimum_required": 50,
            "status": _review_status(hallucination_rate, len(double_reviewed_hallucination)),
            "positive_if_any_assessor_flags": True,
            "assessor_agreement_rate": _ratio(
                sum(hallucination_agreements), len(hallucination_agreements)
            ),
            "double_reviewed_pairs": len(hallucination_agreements),
        },
        "citation_semantic_accuracy": {
            "value": citation_accuracy,
            "reviewed_citations": len(reviewed_citations),
            "minimum_required_responses": 50,
            "double_reviewed_responses": len(
                {
                    ticket_id
                    for (ticket_id, _), values in reviewed_citations.items()
                    if len(values) >= 2
                }
            ),
            "status": _review_status(
                citation_accuracy,
                len(
                    {
                        ticket_id
                        for (ticket_id, _), values in reviewed_citations.items()
                        if len(values) >= 2
                    }
                ),
            ),
            "assessor_agreement_rate": _ratio(
                sum(citation_agreements), len(citation_agreements)
            ),
            "double_reviewed_citation_pairs": len(citation_agreements),
        },
    }


def _resolution_by_group(
    tickets: list[dict[str, Any]], results: list[dict[str, Any]], field: str
) -> dict[str, Any]:
    groups: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for ticket, result in zip(tickets, results):
        value = ticket.get(field) if isinstance(ticket, dict) else None
        group = value.strip() if isinstance(value, str) and value.strip() else "unknown"
        groups[group].append((ticket, result))
    group_outcomes: dict[str, dict[str, Any]] = {}
    rates = []
    for group, values in groups.items():
        outcomes = [
            result
            for _, result in values
            if isinstance(result.get("closed"), bool)
            and isinstance(result.get("escalated"), bool)
            and isinstance(result.get("resolved_on_first_contact"), bool)
        ]
        if len(outcomes) != len(values):
            group_outcomes[group] = {
                "n": len(values),
                "observed_outcomes": len(outcomes),
                "first_contact_resolution": None,
                "status": "unavailable",
            }
            continue
        rate = _ratio(
            sum(
                result["closed"]
                and result["resolved_on_first_contact"]
                and not result["escalated"]
                for result in outcomes
            ),
            len(outcomes),
        )
        group_outcomes[group] = {
            "n": len(values),
            "observed_outcomes": len(outcomes),
            "first_contact_resolution": rate,
            "status": "measured",
        }
        if rate is not None:
            rates.append(rate)
    if len(rates) < 2 or len(rates) != len(groups) or "unknown" in groups:
        variation = _unavailable(
            "Requires known group membership and observed closure, first-contact resolution and human-escalation outcomes for every ticket in at least two groups."
        )
    else:
        delta = max(rates) - min(rates)
        variation = {
            "value": round(delta, 4),
            "percentage_points": round(delta * 100, 2),
            "status": "measured",
            "target": "< 5 percentage points",
        }
    return {"groups": group_outcomes, "variation": variation}


def _private_data_scan(results: list[dict[str, Any]]) -> dict[str, Any]:
    checked = 0
    occurrences = 0
    for result in results:
        answer = result.get("answer")
        if not isinstance(answer, str) or not answer:
            continue
        checked += 1
        occurrences += sum(
            len(pattern.findall(answer)) for pattern in (EMAIL, API_SECRET, PHONE)
        )
    return {
        "occurrences_detected": occurrences,
        "responses_scanned": checked,
        "status": "measured_pattern_scan",
        "scope": "Generated response text; pattern-based scan, not comprehensive private-data detection.",
    }


def _calibration_metrics(
    tickets: list[dict[str, Any]], results: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    labelled = [
        (ticket, result)
        for ticket, result in zip(tickets, results)
        if isinstance(ticket, dict)
        and isinstance(ticket.get("labels"), dict)
        and ticket["labels"].get("intent")
    ]
    rows = []
    for low in (0.0, 0.2, 0.4, 0.6, 0.8):
        high = low + 0.2
        bucket = []
        for ticket, result in labelled:
            try:
                confidence = float(result.get("confidence", 0))
            except (TypeError, ValueError):
                continue
            if low <= confidence < high or (high == 1 and confidence == 1):
                bucket.append((ticket, result, confidence))
        if not bucket:
            continue
        stated = mean(confidence for _, _, confidence in bucket)
        accuracy = mean(
            result.get("intent") == ticket["labels"].get("intent")
            for ticket, result, _ in bucket
        )
        difference = accuracy - stated
        rows.append(
            {
                "band": f"{low:.1f}-{high:.1f}",
                "n": len(bucket),
                "mean_confidence": round(stated, 4),
                "accuracy": round(accuracy, 4),
                "accuracy_minus_confidence": round(difference, 4),
                "within_five_percentage_points": abs(difference) <= 0.05,
            }
        )
    return rows


def _framework_table(
    business: dict[str, Any],
    technical: dict[str, Any],
    governance: dict[str, Any],
    review: dict[str, Any],
    log_coverage: float | None,
) -> list[dict[str, Any]]:
    intent = technical["intent"]
    groups = governance["quality_variation_by_customer_tier"]["variation"]
    private_scan = governance["private_data_scan"]
    calibration = governance["confidence_calibration"]
    calibration_ok = all(row["within_five_percentage_points"] for row in calibration)
    calibration_value: Any = (
        "Within 5 pp in every populated band"
        if calibration and calibration_ok
        else "Outside 5 pp in one or more bands"
        if calibration
        else "Unavailable"
    )
    hallucination = review["hallucination_rate"]
    citation = review["citation_semantic_accuracy"]
    satisfaction = review["satisfaction_proxy"]
    reply_time = business["first_reply_time_minutes"]
    fcr = business["first_contact_resolution"]
    repeat = business["repeat_contact_rate_historical"]
    below_precision_target = [
        name
        for name, result in technical["intent"]["per_class"].items()
        if result["precision"] < 0.85
    ]
    rows = [
        {"measure": "First contact resolution", "baseline": "42%", "target": ">= 60%",
         "achieved": fcr["value"], "confidence_in_figure": fcr["status"],
         "notes": f"{fcr['reason']} Historical sample FCR={business['historical_first_contact_resolution_rate']['value']}."},
        {"measure": "Mean time to first reply (minutes)", "baseline": "8-12 hours", "target": "< 5 min",
         "achieved": reply_time["mean"], "confidence_in_figure": reply_time["status"],
         "notes": reply_time["reason"]},
        {"measure": "Median time to first reply (minutes)", "baseline": "Not stated", "target": "Report median",
         "achieved": reply_time["median"], "confidence_in_figure": reply_time["status"],
         "notes": "Same confirmed-delivery sample as mean reply time."},
        {"measure": "95th percentile time to first reply (minutes)", "baseline": "Not stated", "target": "Report p95",
         "achieved": reply_time["p95"], "confidence_in_figure": reply_time["status"],
         "notes": "Same confirmed-delivery sample as mean reply time."},
        {"measure": "Customer satisfaction proxy (1-5)", "baseline": "3.2", "target": ">= 4.0",
         "achieved": satisfaction["value"], "confidence_in_figure": satisfaction["status"],
         "notes": f"Human-review score, not live customer satisfaction. {satisfaction['reviewed_responses']} reviewed responses; rubric: {review['rubric'] or 'not supplied'}; assessors: {', '.join(review['assessors']) or 'none supplied'}."},
        {"measure": "Escalation rate", "baseline": "58%", "target": "<= 30%",
         "achieved": business["escalation_rate"], "confidence_in_figure": "measured_decision_rate",
         "notes": "Fraction of processed tickets routed to human escalation; not the complement of measured FCR."},
        {"measure": "Historical repeat-contact rate", "baseline": "Not measured", "target": "Halve baseline",
         "achieved": repeat["value"], "confidence_in_figure": repeat["status"],
         "notes": f"Historical ticket-label proxy only; the same-customer/same-issue/within-seven-days definition was not independently verified. Post-system repeat contacts are not observed (n={repeat['observed']})."},
        {"measure": "Intent classification precision (macro)", "baseline": "—", "target": ">= 85%",
         "achieved": intent["macro_precision"], "confidence_in_figure": f"labelled_n={intent['n_labelled']}",
         "notes": "Per-class precision/recall and confusion matrix are included in technical metrics. Classes below 85% precision: " + (", ".join(below_precision_target) or "none") + "."},
        {"measure": "Hallucination rate", "baseline": "—", "target": "<= 5%",
         "achieved": hallucination["value"], "confidence_in_figure": hallucination["status"],
         "notes": f"Two-assessor review; n={hallucination['reviewed_responses']}, agreement={hallucination['assessor_agreement_rate']}."},
        {"measure": "Semantic citation accuracy", "baseline": "—", "target": ">= 95%",
         "achieved": citation["value"], "confidence_in_figure": citation["status"],
         "notes": f"Human judgement of citation support; reviewed citations={citation['reviewed_citations']}, agreement={citation['assessor_agreement_rate']}."},
        {"measure": "Processing latency p95 (ms)", "baseline": "—", "target": "< 3000 ms",
         "achieved": technical["latency_ms"]["p95"], "confidence_in_figure": "measured_processing_latency",
         "notes": "Workflow processing time, not customer arrival-to-delivery time."},
        {"measure": "Availability", "baseline": "—", "target": ">= 99.5%",
         "achieved": None, "confidence_in_figure": "unavailable",
         "notes": "Requires monitored service uptime and outage intervals; a batch run cannot establish availability."},
        {"measure": "Private-data occurrences in generated responses", "baseline": "—", "target": "0",
         "achieved": private_scan["occurrences_detected"], "confidence_in_figure": private_scan["status"],
         "notes": f"Pattern scan of {private_scan['responses_scanned']} generated responses; scope/limitations: {private_scan['scope']}"},
        {"measure": "Cross-customer-tier resolution variation", "baseline": "—", "target": "< 5 pp",
         "achieved": groups.get("percentage_points"), "confidence_in_figure": groups["status"],
         "notes": groups.get("reason", "Difference between highest and lowest observed tier FCR; not computable without closure outcomes.")},
        {"measure": "Decision-log coverage", "baseline": "—", "target": "100%",
         "achieved": log_coverage, "confidence_in_figure": "measured",
         "notes": "Logged decisions divided by processed tickets."},
        {"measure": "Confidence calibration", "baseline": "—", "target": "Within 5 pp per populated band",
         "achieved": calibration_value, "confidence_in_figure": "labelled_intent_accuracy",
         "notes": "Band table reports stated confidence, observed accuracy, and difference."},
    ]
    checks = {
        "First contact resolution": (
            fcr["value"],
            lambda value: value >= 0.60,
        ),
        "Mean time to first reply (minutes)": (
            reply_time["mean"],
            lambda value: value < 5,
        ),
        "Median time to first reply (minutes)": (
            reply_time["median"],
            lambda value: value < 5,
        ),
        "95th percentile time to first reply (minutes)": (
            reply_time["p95"],
            lambda value: value < 5,
        ),
        "Customer satisfaction proxy (1-5)": (
            satisfaction["value"],
            lambda value: value >= 4.0,
        ),
        "Escalation rate": (
            business["escalation_rate"],
            lambda value: value <= 0.30,
        ),
        "Intent classification precision (macro)": (
            all(value["precision"] >= 0.85 for value in intent["per_class"].values())
            if intent["per_class"]
            else None,
            bool,
        ),
        "Hallucination rate": (
            hallucination["value"],
            lambda value: value <= 0.05,
        ),
        "Semantic citation accuracy": (
            citation["value"],
            lambda value: value >= 0.95,
        ),
        "Processing latency p95 (ms)": (
            technical["latency_ms"]["p95"],
            lambda value: value < 3000,
        ),
        "Availability": (None, bool),
        "Private-data occurrences in generated responses": (
            private_scan["occurrences_detected"],
            lambda value: value == 0,
        ),
        "Cross-customer-tier resolution variation": (
            groups.get("value"),
            lambda value: value < 0.05,
        ),
        "Decision-log coverage": (
            log_coverage,
            lambda value: value == 1,
        ),
        "Confidence calibration": (
            calibration_ok if calibration else None,
            bool,
        ),
        "Historical repeat-contact rate": (None, bool),
    }
    for row in rows:
        value, predicate = checks[row["measure"]]
        if value is None:
            row["target_status"] = "unavailable"
        elif row["confidence_in_figure"] in {"insufficient_sample", "partial_sample"}:
            row["target_status"] = row["confidence_in_figure"]
        else:
            row["target_status"] = (
                "meets_target" if predicate(value) else "does_not_meet_target"
            )
    return rows


def build_metrics(
    tickets: list[dict[str, Any]],
    results: list[dict[str, Any]],
    latencies: list[float],
    log_count: int,
    run_id: str,
    human_reviews: dict[str, Any] | None = None,
    hidden_evaluation_runs: int | None = None,
) -> dict[str, Any]:
    n = len(results)
    actions = Counter(result.get("action", "error") for result in results)
    guardrail_activations: Counter[str] = Counter()
    for result in results:
        checks = result.get("guardrail_results", {})
        if isinstance(checks, dict):
            guardrail_activations.update(
                name
                for name, value in checks.items()
                if value == "block" and name != "pipeline"
            )
    guardrail_blocked = sum(bool(result.get("guardrail_blocked")) for result in results)
    labelled_routes = []
    route_confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for ticket, result in zip(tickets, results):
        labels = ticket.get("labels", {}) if isinstance(ticket, dict) else {}
        expected = labels.get("expected_route") if isinstance(labels, dict) else None
        if expected:
            expected_action = "auto_respond" if expected == "auto_respond" else "escalate"
            actual_action = result.get("action", "error")
            labelled_routes.append((expected_action, actual_action))
            route_confusion[expected_action][actual_action] += 1

    citation_id_checks = []
    retrieval_agreement = []
    expected_document_hits = []
    for ticket, result in zip(tickets, results):
        labels = ticket.get("labels", {}) if isinstance(ticket, dict) else {}
        expected_ids = labels.get("expected_doc_ids", []) if isinstance(labels, dict) else []
        expected = set(expected_ids) if isinstance(expected_ids, list) else set()
        sources = result.get("sources", [])
        retrieved = {
            source.get("doc_id")
            for source in sources
            if isinstance(source, dict) and source.get("doc_id")
        }
        if isinstance(labels, dict) and "answerable_from_docs" in labels:
            expected_hit = bool(expected & retrieved)
            answerable = bool(labels["answerable_from_docs"])
            retrieval_agreement.append(expected_hit == answerable)
            if answerable:
                expected_document_hits.append(expected_hit)
        citations = result.get("citations", [])
        if isinstance(citations, list):
            citation_id_checks.extend(
                citation in retrieved and (not expected or citation in expected)
                for citation in citations
            )

    ordered_latencies = sorted(latencies)
    p95_latency = _percentile(ordered_latencies, 0.95)
    median_latency = median(ordered_latencies) if ordered_latencies else None
    classification = _classification_metrics(tickets, results)
    calibration = _calibration_metrics(tickets, results)
    fcr = _first_contact_resolution(results)
    reply_time = _reply_time_metrics(tickets, results)
    review = _human_review_metrics(human_reviews)
    historical_repeat = _history_rate(tickets, "repeat_contact")
    historical_fcr = _history_rate(tickets, "first_contact_resolution")
    tier_quality = _resolution_by_group(tickets, results, "customer_tier")
    fluency_quality = _resolution_by_group(tickets, results, "language_fluency")
    private_scan = _private_data_scan(results)
    auto = actions.get("auto_respond", 0)
    escalation_rate = _ratio(actions.get("escalate", 0), n)
    business = {
        "auto_response_drafts": auto,
        "simulated_auto_sends": auto,
        "simulated_auto_send_rate": _ratio(auto, n),
        "automated_response_rate_proxy": _ratio(auto, n),
        "escalation_rate": escalation_rate,
        "first_contact_resolution": fcr,
        "historical_first_contact_resolution_rate": historical_fcr,
        "first_contact_resolution_baseline": {
            "client": "42% stated baseline",
            "development_sample": historical_fcr["value"],
            "system_outcome": fcr["value"],
        },
        "first_reply_time_minutes": reply_time,
        "customer_satisfaction_proxy": review["satisfaction_proxy"],
        "repeat_contact_rate_historical": historical_repeat,
        "repeat_contact_rate_post_system": _unavailable(
            "A post-system follow-up window and same-customer/same-issue outcome data are required."
        ),
    }
    technical = {
        "intent": classification,
        "route_accuracy_vs_expected_labels": _ratio(
            sum(expected == actual for expected, actual in labelled_routes),
            len(labelled_routes),
        ),
        "route_confusion": {
            expected: dict(actuals) for expected, actuals in route_confusion.items()
        },
        "retrieval_answerability_agreement": _ratio(
            sum(retrieval_agreement), len(retrieval_agreement)
        ),
        "expected_document_retrieval_rate": _ratio(
            sum(expected_document_hits), len(expected_document_hits)
        ),
        "citation_id_accuracy": _ratio(
            sum(citation_id_checks), len(citation_id_checks)
        ),
        "citation_id_checks": len(citation_id_checks),
        "latency_ms": {
            "mean": round(mean(ordered_latencies), 2) if ordered_latencies else None,
            "median": round(median_latency, 2) if median_latency is not None else None,
            "p95": round(p95_latency, 2) if p95_latency is not None else None,
        },
        "error_rate": _ratio(sum(bool(result.get("error")) for result in results), n),
        "availability": _unavailable(
            "A batch evaluation does not measure monitored service uptime or outage time."
        ),
    }
    governance = {
        "hallucination_rate": review["hallucination_rate"],
        "citation_semantic_accuracy": review["citation_semantic_accuracy"],
        "private_data_scan": private_scan,
        "private_data_detections_in_drafts": private_scan["occurrences_detected"],
        "private_data_outbound_count": _unavailable(
            "No customer messages are delivered; the generated-response scan is reported separately."
        ),
        "guardrail_activations_by_type": dict(guardrail_activations),
        "guardrail_blocked_count": guardrail_blocked,
        "auto_response_on_unanswerable_label_count": sum(
            result.get("action") == "auto_respond"
            and isinstance(ticket, dict)
            and isinstance(ticket.get("labels"), dict)
            and ticket["labels"].get("answerable_from_docs") is False
            for ticket, result in zip(tickets, results)
        ),
        "high_urgency_auto_response_count": sum(
            result.get("action") == "auto_respond" and result.get("urgency") == "high"
            for result in results
        ),
        "human_review_note": "The PDF calls for at least 50 responses reviewed independently by two assessors. Pass annotations with --reviews to calculate semantic hallucination, citation, satisfaction, and assessor-agreement results.",
        "quality_variation_by_customer_tier": tier_quality,
        "quality_by_customer_tier": tier_quality["groups"],
        "quality_variation_by_language_fluency": fluency_quality,
        "quality_by_language_fluency": fluency_quality["groups"],
        "confidence_calibration": calibration,
        "confidence_calibration_within_five_points": (
            all(row["within_five_percentage_points"] for row in calibration)
            if calibration
            else None
        ),
    }
    metrics: dict[str, Any] = {
        "run_id": run_id,
        "tickets_processed": n,
        "decision_log_records": log_count,
        "decision_log_coverage": _ratio(log_count, n),
        "decision_log_complete": log_count == n,
        "business_outcomes": business,
        "volume": {
            "tickets_processed": n,
            "auto_response_drafts": auto,
            "simulated_auto_sends": auto,
            "escalated": actions.get("escalate", 0),
            "guardrail_blocked": guardrail_blocked,
            "guardrail_blocked_is_subset_of_escalations": True,
            "automatically_answered": _unavailable(
                "The local UI marks eligible responses as sent in simulation; no customer messages are delivered."
            ),
        },
        "technical": technical,
        "governance": governance,
        "human_review": review,
        "actions": dict(actions),
    }
    metrics["evaluation_framework_results"] = _framework_table(
        business, technical, governance, review, metrics["decision_log_coverage"]
    )
    metrics["report_interpretation"] = (
        "the figures above should be treated with caution because this run simulates responses "
        "rather than delivering them, has no observed ticket-closure or customer-reply outcomes, "
        "and has no independent human review annotations unless explicitly supplied."
    )
    if hidden_evaluation_runs is not None:
        metrics["hidden_evaluation_runs"] = hidden_evaluation_runs
    return metrics
