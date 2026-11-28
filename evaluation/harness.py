"""Run all tickets unattended: python -m evaluation.harness --input ... --output ..."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from src.config import Settings
from src.ingest import normalize_ticket
from src.logging_store import DecisionLogStore
from src.model_client import ModelClient
from src.pipeline import build_handoff_summary, process_ticket
from src.retrieve import HybridRetriever, load_documents
from evaluation.metrics import build_metrics, review_assessments


def run_evaluation(
    input_path: str | Path,
    output_path: str | Path,
    docs_path: str | Path | None = None,
    database_path: str | Path | None = None,
    reviews_path: str | Path | None = None,
    evaluation_set: str = "unspecified",
) -> dict:
    input_path, output_path = Path(input_path), Path(output_path)
    settings = Settings()
    docs_path = Path(docs_path) if docs_path else settings.docs_path
    db_path = Path(database_path) if database_path else settings.database_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    run_id = str(uuid4())
    try:
        tickets = json.loads(input_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"ticket input could not be loaded from {input_path}: {exc}") from exc
    if not isinstance(tickets, list):
        raise ValueError(f"ticket input must be a JSON array: {input_path}")
    human_reviews = None
    if reviews_path:
        reviews_path = Path(reviews_path)
        try:
            human_reviews = json.loads(reviews_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"human review file could not be loaded: {exc}") from exc
        if not isinstance(human_reviews, dict):
            raise ValueError("human review file must be an object")
        review_assessments(human_reviews)
    try:
        documents = load_documents(docs_path)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"documentation corpus could not be loaded from {docs_path}: {exc}") from exc
    retriever = HybridRetriever(documents, model_name=settings.embedding_model)
    store = DecisionLogStore(db_path)
    client = ModelClient(settings)
    started = perf_counter()
    results = []
    for index, ticket in enumerate(tickets, 1):
        try:
            results.append(process_ticket(ticket, retriever, store, settings, client, run_id))
        except Exception as exc:  # one bad ticket must not abort the unattended set
            normalized, _ = normalize_ticket(ticket, f"INVALID-{index:04d}")
            classification = {"intent": "unclear_request", "urgency": "medium"}
            reason = f"processing error: {type(exc).__name__}"
            history = ticket.get("history") if isinstance(ticket, dict) else None
            received_at = ticket.get("received_at") if isinstance(ticket, dict) else None
            results.append({
                "ticket_id": normalized["ticket_id"], "channel": normalized["channel"],
                "action": "escalate", "response_status": "not_sent", "reason": reason, "error": reason,
                "answer": "", "citations": [], "sources": [], "confidence": 0.0,
                **classification, "latency_ms": 0.0,
                "handoff_summary": build_handoff_summary(normalized, classification, [], reason),
                "ticket_context": {
                    "ticket_id": normalized["ticket_id"], "channel": normalized["channel"],
                    "subject": normalized["subject"], "body": normalized["body"],
                    "received_at": received_at if isinstance(received_at, str) else None, "history": history,
                },
                "guardrail_results": {"pipeline": "block"}, "guardrail_blocked": False,
            })
    elapsed = perf_counter() - started
    log_count = store.count_for_run(run_id)
    ledger_path = output_path.parent / ".evaluation-run-ledger.json"
    try:
        ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"evaluation run ledger could not be read: {exc}") from exc
    if not isinstance(ledger, dict):
        raise ValueError("evaluation run ledger must contain a JSON object")
    hidden_runs = int(ledger.get("hidden", 0))
    if evaluation_set == "hidden":
        hidden_runs += 1
        ledger["hidden"] = hidden_runs
    metrics = build_metrics(
        tickets,
        results,
        [float(r.get("latency_ms", 0)) for r in results],
        log_count,
        run_id,
        human_reviews=human_reviews,
        hidden_evaluation_runs=hidden_runs,
    )
    metrics["elapsed_seconds"] = round(elapsed, 3)
    metrics["run_metadata"] = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": input_path.name,
        "evaluation_set": evaluation_set,
        "model": settings.model_name if client.enabled else "local-fallback",
        "system_version": "0.1.0",
        "hidden_evaluation_runs_tracking": (
            "Counted by this harness ledger; prior manual or unlabelled hidden-set runs cannot be inferred."
        ),
        "evaluation_set_provenance": "caller-supplied; identify set before reporting",
    }
    results_json = json.dumps(results, ensure_ascii=False, indent=2)
    output_path.write_text(results_json, encoding="utf-8")
    metrics["run_metadata"]["results_sha256"] = hashlib.sha256(output_path.read_bytes()).hexdigest()
    metrics["run_metadata"]["input_sha256"] = hashlib.sha256(input_path.read_bytes()).hexdigest()
    metrics_path = output_path.with_name(output_path.stem + ".metrics.json")
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if evaluation_set == "hidden":
        temporary_ledger = ledger_path.with_name(ledger_path.name + ".tmp")
        temporary_ledger.write_text(
            json.dumps(ledger, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temporary_ledger.replace(ledger_path)
    return {"results_path": str(output_path), "metrics_path": str(metrics_path), "metrics": metrics}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the CloudServe support agent against any schema-compatible ticket file.")
    parser.add_argument("--input", required=True, help="Path to a JSON array of tickets")
    parser.add_argument("--output", required=True, help="Path for per-ticket JSON results; a metrics file is written beside it")
    parser.add_argument("--docs", help="Optional documentation.json path")
    parser.add_argument("--database", help="Optional SQLite decision-log path")
    parser.add_argument("--reviews", help="Optional JSON file containing independent human review assessments")
    parser.add_argument(
        "--evaluation-set",
        choices=("development", "validation", "hidden", "other"),
        default="other",
        help="Dataset split; hidden-set runs are counted in an output-folder ledger",
    )
    args = parser.parse_args()
    summary = run_evaluation(
        args.input,
        args.output,
        args.docs,
        args.database,
        args.reviews,
        args.evaluation_set,
    )
    print(json.dumps({"results_path": summary["results_path"], "metrics_path": summary["metrics_path"],
                      "tickets_processed": summary["metrics"]["tickets_processed"],
                      "decision_log_coverage": summary["metrics"]["decision_log_coverage"]}, indent=2))


if __name__ == "__main__":
    main()
