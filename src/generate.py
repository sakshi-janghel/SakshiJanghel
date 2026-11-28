"""Grounded answer generation with a safe extractive fallback."""
from pathlib import Path
from typing import Any

from src.grounding import extractive_draft
from src.guardrails import scrub_for_log
from src.model_client import ModelClient, ProviderError


def _prompt() -> str:
    p = Path(__file__).resolve().parents[1] / "prompts" / "build" / "PR-02-grounded-answer.md"
    return p.read_text(encoding="utf-8") if p.exists() else "Use only supplied passages; cite source IDs; escalate if unsure. Return JSON."


def _warm_opening(answer: str) -> str:
    answer = answer.strip()
    if answer and answer[0].isalpha() and answer.lower().startswith(
            ("thanks for", "thank you for", "i'm sorry", "i am sorry")):
        return answer
    return "Thanks for reaching out. I'm sorry you're running into this. " + answer


def _extractive(ticket: dict[str, Any], passages: list[dict[str, Any]]) -> dict[str, Any]:
    if not passages:
        return {"answer": "", "citations": [], "method": "no_source"}
    for passage in passages:
        draft = extractive_draft(passage)
        if draft:
            return draft
    return {"answer": "", "citations": [], "method": "no_resolution_guidance"}


def generate_answer(ticket: dict[str, Any], passages: list[dict[str, Any]], client: ModelClient | None = None) -> dict[str, Any]:
    if not passages:
        return {"answer": "", "citations": [], "method": "no_source"}
    if client and client.enabled:
        safe_ticket = {"subject": scrub_for_log(ticket.get("subject", "")),
                       "body": scrub_for_log(ticket.get("body", "")),
                       "language_fluency": ticket.get("language_fluency", "unknown")}
        safe_passages = [{k: p.get(k) for k in ("doc_id", "title", "text")} for p in passages]
        try:
            data = client.complete_json(_prompt(), {"ticket": safe_ticket, "retrieved_passages": safe_passages})
            answer = data.get("answer", "")
            citations = data.get("citations", [])
            if isinstance(answer, str) and isinstance(citations, list) and all(isinstance(x, str) for x in citations):
                return {"answer": _warm_opening(answer), "citations": citations, "method": "openrouter"}
        except (ProviderError, TypeError, ValueError):
            pass
    return _extractive(ticket, passages)
