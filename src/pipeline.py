"""LangGraph ticket flow: normalize, classify, retrieve, route, validate, and log."""
import math
import sqlite3
from datetime import datetime, timezone
from time import perf_counter
from typing import Any, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph

from src.classify import classify_ticket
from src.config import Settings
from src.generate import generate_answer
from src.guardrails import input_instruction_risk, scrub_for_log, validate_response
from src.ingest import normalize_ticket
from src.logging_store import DecisionLogStore
from src.model_client import ModelClient
from monitoring import record_ticket
from src.route import decide_route
from src.retrieve import PassageRetriever

PROMPT_VERSION = "PR-01 v1.1; PR-02 v1.3"


class PipelineState(TypedDict, total=False):
    raw: Any
    retriever: PassageRetriever
    store: DecisionLogStore
    settings: Settings
    client: ModelClient
    run_id: str
    started: float
    ticket: dict[str, Any]
    errors: list[str]
    classification: dict[str, Any]
    passages: list[dict[str, Any]]
    route: dict[str, Any]
    action: str
    reason: str
    answer: str
    citations: list[str]
    guardrails: dict[str, str]
    guardrail_blocked: bool
    result: dict[str, Any]


def _normalize_node(state: PipelineState) -> dict[str, Any]:
    ticket, errors = normalize_ticket(state["raw"], f"MALFORMED-{uuid4().hex[:8]}")
    if input_instruction_risk(ticket):
        errors.append("instruction-integrity risk detected in customer text")
    return {"ticket": ticket, "errors": errors}


def _classify_node(state: PipelineState) -> dict[str, Any]:
    classification = classify_ticket(state["ticket"], state["client"])
    confidence = classification.get("confidence")
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        classification["confidence"] = 0.0
        return {"classification": classification,
                "errors": state["errors"] + ["classification confidence is missing or invalid"]}
    fluency = state["ticket"].get("language_fluency", "unknown").strip().lower().replace("_", "-")
    if not state["client"].enabled and fluency in {"non-fluent", "limited", "unknown"}:
        classification["confidence"] = min(float(classification.get("confidence", 0)), 0.64)
        classification["method"] = "local_rules_language_fallback"
    return {"classification": classification}


def _retrieve_node(state: PipelineState) -> dict[str, Any]:
    ticket = state["ticket"]
    query = f"{ticket.get('subject', '')} {ticket.get('body', '')}".strip()
    return {"passages": state["retriever"].search(query, top_k=3)}


def _route_node(state: PipelineState) -> dict[str, Any]:
    settings = state["settings"]
    route = decide_route(
        state["ticket"],
        state["classification"],
        state["passages"],
        settings.confidence_threshold,
        settings.retrieval_min_score,
        state["errors"],
    )
    updates = {
        "route": route,
        "action": route["action"],
        "reason": route["reason"],
    }
    if state["errors"]:
        updates["guardrails"] = {"input_validation": "block"}
        updates["guardrail_blocked"] = True
    return updates


def _generate_validate_node(state: PipelineState) -> dict[str, Any]:
    route = state["route"]
    if route["action"] != "auto_respond":
        if state["errors"]:
            return {
                "guardrails": {"input_validation": "block"},
                "guardrail_blocked": True,
            }
        return {"guardrails": {"policy_and_confidence": "pass"}}

    supporting_ids = set(route.get("supporting_doc_ids", []))
    sources = [p for p in state["passages"] if p.get("doc_id") in supporting_ids]
    draft = generate_answer(state["ticket"], sources, state["client"])
    answer, citations = draft.get("answer", ""), draft.get("citations", [])
    check = validate_response(answer, citations, sources, state["ticket"])
    updates: dict[str, Any] = {
        "answer": answer,
        "citations": citations,
        "guardrails": check["results"],
    }
    if not check["passed"]:
        updates.update(
            action="escalate",
            reason="guardrail blocked the draft: " + "; ".join(check["reasons"]),
            answer="",
            citations=[],
            guardrail_blocked=True,
        )
    return updates


def _build_result_node(state: PipelineState) -> dict[str, Any]:
    ticket = state["ticket"]
    classification = state["classification"]
    passages = state["passages"]
    action = state.get("action", "escalate")
    reason = state["reason"]
    raw_ticket = state.get("raw")
    result = {
        "ticket_id": ticket["ticket_id"],
        "channel": ticket["channel"],
        "action": action,
        "response_status": "simulated_sent" if action == "auto_respond" else "not_sent",
        "intent": classification["intent"],
        "urgency": classification["urgency"],
        "confidence": round(float(classification["confidence"]), 4),
        "reason": reason,
        "answer": state.get("answer", ""),
        "citations": state.get("citations", []),
        "handoff_summary": build_handoff_summary(ticket, classification, passages, reason) if action == "escalate" else "",
        "sources": [
            {"doc_id": p["doc_id"], "title": p["title"], "score": p["score"]}
            for p in passages
        ],
        "guardrail_results": state.get("guardrails", {"preflight": "pass"}),
        "guardrail_blocked": state.get("guardrail_blocked", False),
        "classification_method": classification.get("method", "unknown"),
        "latency_ms": round((perf_counter() - state["started"]) * 1000, 2),
        "error": "; ".join(state["errors"]) if state["errors"] else None,
    }
    if action == "escalate":
        history = raw_ticket.get("history") if isinstance(raw_ticket, dict) else None
        received_at = raw_ticket.get("received_at") if isinstance(raw_ticket, dict) else None
        result["ticket_context"] = {
            "ticket_id": ticket["ticket_id"],
            "channel": ticket["channel"],
            "subject": ticket["subject"],
            "body": ticket["body"],
            "received_at": received_at if isinstance(received_at, str) else None,
            "history": history,
        }
    return {"result": result}


def _log_node(state: PipelineState) -> dict[str, Any]:
    settings = state["settings"]
    client = state["client"]
    result = state["result"]
    record = {
        "decision_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "run_id": state["run_id"],
        "ticket_id": result["ticket_id"],
        "stage": "pipeline",
        "input_summary": scrub_for_log(
            f"{state['ticket'].get('subject', '')} {state['ticket'].get('body', '')}"
        ),
        "model": {
            "name": settings.model_name if client.enabled else "local-fallback",
            "version": "configured",
        },
        "prediction": {
            "intent": result["intent"],
            "urgency": result["urgency"],
            "confidence": result["confidence"],
        },
        "alternatives": [],
        "sources_used": result["sources"],
        "threshold_applied": settings.confidence_threshold,
        "policy": {
            "must_escalate": state["ticket"]["policy_must_escalate"],
        },
        "action_taken": result["action"],
        "reason": result["reason"],
        "guardrail_results": result["guardrail_results"],
        "prompt_version": PROMPT_VERSION,
        "requirement_ids": [
            "FR-01", "FR-02", "FR-03", "FR-04", "FR-05",
            "FR-06", "FR-07", "FR-08", "FR-09", "FR-10",
        ],
    }
    try:
        state["store"].log_decision(record)
    except (sqlite3.Error, OSError, KeyError) as exc:
        result["error"] = (
            (result["error"] + "; ") if result["error"] else ""
        ) + f"decision log write failed: {type(exc).__name__}"
    return {"result": result}


def _next_after_route(state: PipelineState) -> str:
    return "generate_validate" if state["action"] == "auto_respond" else "build_result"


def _build_pipeline():
    graph = StateGraph(PipelineState)
    graph.add_node("normalize", _normalize_node)
    graph.add_node("classify", _classify_node)
    graph.add_node("retrieve", _retrieve_node)
    graph.add_node("routing", _route_node)
    graph.add_node("generate_and_validate", _generate_validate_node)
    graph.add_node("build_result", _build_result_node)
    graph.add_node("log", _log_node)
    graph.add_edge(START, "normalize")
    graph.add_edge("normalize", "classify")
    graph.add_edge("classify", "retrieve")
    graph.add_edge("retrieve", "routing")
    graph.add_conditional_edges(
        "routing",
        _next_after_route,
        {
            "generate_validate": "generate_and_validate",
            "build_result": "build_result",
        },
    )
    graph.add_edge("generate_and_validate", "build_result")
    graph.add_edge("build_result", "log")
    graph.add_edge("log", END)
    return graph.compile()


_PIPELINE = _build_pipeline()


def process_ticket(raw: Any, retriever: PassageRetriever, store: DecisionLogStore,
                   settings: Settings, client: ModelClient | None = None,
                   run_id: str = "api") -> dict[str, Any]:
    result = _PIPELINE.invoke({
        "raw": raw,
        "retriever": retriever,
        "store": store,
        "settings": settings,
        "client": client or ModelClient(settings),
        "run_id": run_id,
        "started": perf_counter(),
        "answer": "",
        "citations": [],
        "guardrail_blocked": False,
    })
    ticket_result = result["result"]
    record_ticket(
        ticket_result["channel"],
        ticket_result["action"],
        float(ticket_result["latency_ms"]) / 1000,
        ticket_result["guardrail_results"],
    )
    return ticket_result


def build_handoff_summary(ticket: dict[str, Any], classification: dict[str, Any],
                          passages: list[dict[str, Any]], reason: str) -> str:
    sources = ", ".join(p["doc_id"] for p in passages) or "none retrieved"
    subject = ticket.get("subject") or "(not provided)"
    body = ticket.get("body") or "(not provided)"
    if len(body) > 500:
        body = body[:500].rstrip() + "..."
    return (
        f"Ticket {ticket['ticket_id']} via {ticket['channel']}; "
        f"subject={subject}; customer issue={body}; "
        f"likely intent={classification['intent']}; urgency={classification['urgency']}; "
        f"reason={reason}; retrieved sources={sources}; "
        "review the original ticket and history for full context and steps already tried."
    )
