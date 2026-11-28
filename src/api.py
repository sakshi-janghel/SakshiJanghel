"""FastAPI interface for locally simulated responses and human handoffs."""
from functools import lru_cache
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from prometheus_client import make_asgi_app

from evaluation.metrics import build_metrics
from evaluation.review_evidence import verified_review_evidence
from src.config import Settings
from src.retrieve import HybridRetriever, load_documents
from src.logging_store import DecisionLogStore
from src.pipeline import process_ticket

app = FastAPI(title="CloudServe Support Agent", version="0.1.0",
              description="Simulated sent responses and local human handoffs for support tickets.")
app.mount("/metrics", make_asgi_app())


@app.get("/", include_in_schema=False)
def home():
    page = Path(__file__).resolve().parents[1] / "static" / "index.html"
    return FileResponse(page)


class BatchRequest(BaseModel):
    tickets: list[dict[str, Any]] = Field(default_factory=list)
    source_filename: str | None = None
    dataset_text: str | None = None
    reference_results_text: str | None = None
    review_texts: list[str] | None = None


def _output_stem(source_filename: str | None) -> str:
    filename = (source_filename or "batch.json").replace("\\", "/").rsplit("/", 1)[-1]
    stem = Path(filename).stem
    if stem.lower().endswith("_tickets"):
        stem = stem[:-8]
    return re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:48] or "batch"


def _write_json(path: Path, value: Any) -> None:
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary_path.replace(path)


@lru_cache(maxsize=1)
def _services():
    settings = Settings()
    try:
        documents = load_documents(settings.docs_path)
    except (OSError, ValueError):
        documents = []
    retriever = HybridRetriever(documents, model_name=settings.embedding_model)
    return settings, retriever, DecisionLogStore(settings.database_path)


@app.get("/health")
def health():
    settings, retriever, _ = _services()
    return {"status": "ok", "knowledge_passages": len(retriever.passages),
            "model_configured": settings.model_enabled}


@app.post("/v1/tickets/process")
def process_one(ticket: dict[str, Any]):
    settings, retriever, store = _services()
    return process_ticket(ticket, retriever, store, settings, run_id="api")


@app.post("/v1/tickets/batch")
def process_batch(request: BatchRequest):
    settings, retriever, store = _services()
    run_id = str(uuid4())
    started = perf_counter()
    results = [
        process_ticket(ticket, retriever, store, settings, run_id=run_id)
        for ticket in request.tickets
    ]
    elapsed_seconds = perf_counter() - started
    human_reviews = None
    scenario = None
    review_message = "No review files were supplied; review-based figures are unavailable."
    if request.review_texts is not None:
        try:
            if request.dataset_text is None or request.reference_results_text is None:
                raise ValueError("The dataset and reference results are required to verify reviews")
            human_reviews, scenario = verified_review_evidence(
                request.tickets, results, request.dataset_text, request.reference_results_text,
                request.review_texts, settings.docs_path,
            )
            review_message = (
                f"Verified two independent reviews of {scenario['reviewed_drafts']} matching drafts. "
                "The FCR scenario is illustrative, and the score is not live customer satisfaction."
            )
        except ValueError as exc:
            review_message = f"Review evidence was not applied: {exc}"
    metrics = build_metrics(
        request.tickets,
        results,
        [float(result.get("latency_ms", 0)) for result in results],
        store.count_for_run(run_id),
        run_id,
        human_reviews=human_reviews,
    )
    metrics["elapsed_seconds"] = round(elapsed_seconds, 3)
    metrics["review_evidence_message"] = review_message
    if scenario is not None:
        metrics["illustrative_fcr_scenario"] = scenario
        metrics["evaluation_framework_results"].append({
            "measure": "Illustrative automated-resolution scenario (not actual FCR)",
            "baseline": "Not applicable",
            "target": "Not an actual FCR target",
            "achieved": scenario["value"],
            "target_status": "not_actual_fcr",
            "confidence_in_figure": scenario["status"],
            "notes": scenario["notes"],
        })

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    metrics["run_metadata"] = {
        "evaluation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "input_file": request.source_filename or "browser-upload",
        "evaluation_set": "ui_batch",
        "model": settings.model_name if settings.model_enabled else "local-fallback",
        "system_version": app.version,
        "hidden_evaluation_runs": "not tracked by UI batch processing",
    }
    stem = f"{_output_stem(request.source_filename)}_results_{timestamp}_{run_id[:8]}"
    results_path = settings.output_dir / f"{stem}.json"
    metrics_path = settings.output_dir / f"{stem}.metrics.json"
    try:
        settings.output_dir.mkdir(parents=True, exist_ok=True)
        _write_json(results_path, results)
        metrics["run_metadata"]["results_sha256"] = sha256(results_path.read_bytes()).hexdigest()
        _write_json(metrics_path, metrics)
    except OSError as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Batch completed but evaluation outputs could not be saved: {exc}",
        ) from exc

    return {
        "count": len(results),
        "draft_count": sum(result.get("action") == "auto_respond" for result in results),
        "simulated_sent_count": sum(result.get("response_status") == "simulated_sent" for result in results),
        "escalated_count": sum(result.get("action") == "escalate" for result in results),
        "results": results,
        "metrics": metrics,
        "output_files": {
            "results": results_path.name,
            "metrics": metrics_path.name,
        },
    }


@app.get("/v1/evaluations/{filename}", include_in_schema=False)
def download_evaluation_file(filename: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]+(?:\.metrics)?\.json", filename):
        raise HTTPException(status_code=404, detail="Evaluation output not found")
    settings = Settings()
    output_root = settings.output_dir.resolve()
    output_path = (output_root / filename).resolve()
    if output_path.parent != output_root or not output_path.is_file():
        raise HTTPException(status_code=404, detail="Evaluation output not found")
    return FileResponse(output_path, media_type="application/json", filename=filename)
