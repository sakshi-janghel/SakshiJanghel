"""Apply verified ticket outcomes to an existing evaluation without rerunning it."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.metrics import (
    _first_contact_resolution,
    _framework_table,
    _reply_time_metrics,
    _resolution_by_group,
)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not load JSON from {path}: {exc}") from exc


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _timestamp(value: Any, description: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{description} must be an ISO 8601 timestamp with timezone")
    try:
        timestamp = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{description} must be an ISO 8601 timestamp with timezone") from exc
    if timestamp.utcoffset() is None:
        raise ValueError(f"{description} must include a timezone")
    return timestamp


def apply_outcomes(
    input_path: str | Path,
    results_path: str | Path,
    metrics_path: str | Path,
    outcomes_path: str | Path,
    output_path: str | Path,
) -> dict[str, Any]:
    input_path, results_path, metrics_path, outcomes_path, output_path = map(
        Path, (input_path, results_path, metrics_path, outcomes_path, output_path)
    )
    if output_path.resolve() in {
        path.resolve() for path in (input_path, results_path, metrics_path, outcomes_path)
    }:
        raise ValueError("output must be a separate file; input files cannot be overwritten")
    tickets = _read_json(input_path)
    results = _read_json(results_path)
    metrics = _read_json(metrics_path)
    evidence = _read_json(outcomes_path)
    if not isinstance(tickets, list) or not isinstance(results, list):
        raise ValueError("ticket input and results must be JSON arrays")
    if not isinstance(metrics, dict) or not isinstance(evidence, dict):
        raise ValueError("metrics and outcomes files must be JSON objects")
    metadata = metrics.get("run_metadata")
    if not isinstance(metadata, dict) or not metadata.get("results_sha256") or not metadata.get("input_sha256"):
        raise ValueError("metrics lack input and result hashes; use a new evaluation run")
    result_hash = _sha256(results_path)
    if metadata["results_sha256"] != result_hash or metadata["input_sha256"] != _sha256(input_path):
        raise ValueError("input or results do not match the recorded evaluation hashes")
    if evidence.get("run_id") != metrics.get("run_id") or not metrics.get("run_id"):
        raise ValueError("outcomes run_id must match the evaluation metrics run_id")
    if evidence.get("results_sha256") != result_hash:
        raise ValueError("outcomes results_sha256 must match the evaluation results")
    if len(tickets) != len(results) or metrics.get("tickets_processed") != len(results):
        raise ValueError("ticket, result, and metrics counts must match")

    by_id: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    for ticket, result in zip(tickets, results):
        if not isinstance(ticket, dict) or not isinstance(result, dict):
            raise ValueError("tickets and results must contain objects")
        ticket_id = ticket.get("ticket_id")
        if not isinstance(ticket_id, str) or not ticket_id.strip() or ticket_id in by_id:
            raise ValueError("ticket IDs must be unique non-empty strings")
        if result.get("ticket_id") != ticket_id:
            raise ValueError("ticket and result IDs must match in order")
        for field in ("closed", "escalated", "resolved_on_first_contact", "delivery_confirmed", "replied_at"):
            result.pop(field, None)
        by_id[ticket_id] = (ticket, result)

    entries = evidence.get("outcomes")
    if not isinstance(entries, list):
        raise ValueError("outcomes must be an array of objects")
    seen: set[str] = set()
    allowed = {"ticket_id", "closed", "escalated", "resolved_on_first_contact", "delivery_confirmed", "replied_at"}
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) - allowed:
            raise ValueError("outcome entries must be objects with supported fields only")
        ticket_id = entry.get("ticket_id")
        if not isinstance(ticket_id, str) or ticket_id not in by_id:
            raise ValueError(f"outcome ticket_id not found in this run: {ticket_id!r}")
        if ticket_id in seen:
            raise ValueError(f"duplicate outcome ticket_id: {ticket_id}")
        seen.add(ticket_id)
        if not (set(entry) - {"ticket_id"}):
            raise ValueError(f"outcome for {ticket_id} contains no evidence")
        for field in ("closed", "escalated", "resolved_on_first_contact", "delivery_confirmed"):
            if field in entry and not isinstance(entry[field], bool):
                raise ValueError(f"{field} for {ticket_id} must be a boolean")
        if entry.get("resolved_on_first_contact") is True and entry.get("closed") is False:
            raise ValueError(f"resolved_on_first_contact for {ticket_id} conflicts with closed=false")
        ticket, result = by_id[ticket_id]
        if entry.get("delivery_confirmed") is True:
            received = _timestamp(ticket.get("received_at"), f"received_at for {ticket_id}")
            replied = _timestamp(entry.get("replied_at"), f"replied_at for {ticket_id}")
            if replied < received:
                raise ValueError(f"replied_at for {ticket_id} precedes received_at")
        elif "replied_at" in entry:
            raise ValueError(f"replied_at for {ticket_id} requires delivery_confirmed=true")
        result.update({key: value for key, value in entry.items() if key != "ticket_id"})

    business = metrics["business_outcomes"]
    governance = metrics["governance"]
    business["first_contact_resolution"] = _first_contact_resolution(results)
    business["first_contact_resolution_baseline"]["system_outcome"] = business["first_contact_resolution"]["value"]
    business["first_reply_time_minutes"] = _reply_time_metrics(tickets, results)
    tier = _resolution_by_group(tickets, results, "customer_tier")
    governance["quality_variation_by_customer_tier"] = tier
    governance["quality_by_customer_tier"] = tier["groups"]
    updated_rows = _framework_table(
        business, metrics["technical"], governance, metrics["human_review"], metrics["decision_log_coverage"]
    )
    measures = {
        "First contact resolution",
        "Mean time to first reply (minutes)",
        "Median time to first reply (minutes)",
        "95th percentile time to first reply (minutes)",
        "Cross-customer-tier resolution variation",
    }
    replacements = {row["measure"]: row for row in updated_rows if row["measure"] in measures}
    metrics["evaluation_framework_results"] = [
        replacements.get(row["measure"], row) for row in metrics["evaluation_framework_results"]
    ]
    metrics["outcome_import"] = {
        "outcomes_file": outcomes_path.name,
        "outcomes_sha256": _sha256(outcomes_path),
        "records": len(entries),
        "note": "Caller-supplied outcomes are not independently verified; simulated drafts are not deliveries.",
    }
    metrics["report_interpretation"] = (
        "This evaluation generated simulated drafts, not customer deliveries. Outcome metrics use "
        "caller-supplied evidence that has not been independently verified; assess completeness and "
        "human-review coverage before reporting conclusions."
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Original ticket JSON file")
    parser.add_argument("--results", required=True, help="Original per-ticket results JSON file")
    parser.add_argument("--metrics", required=True, help="Original metrics JSON file")
    parser.add_argument("--outcomes", required=True, help="JSON file of verified outcome observations")
    parser.add_argument("--output", required=True, help="New metrics JSON file")
    args = parser.parse_args()
    metrics = apply_outcomes(args.input, args.results, args.metrics, args.outcomes, args.output)
    print(json.dumps({"metrics_path": args.output, "outcome_records": metrics["outcome_import"]["records"]}, indent=2))


if __name__ == "__main__":
    main()
