"""Grounded answer generation with a safe extractive fallback."""
from pathlib import Path
import re
from typing import Any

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


def _resolution_text(source: dict[str, Any]) -> str | None:
    text = " ".join(str(source.get("text", "")).split())
    match = re.search(r"(?:^|\s)##\s+Resolution\b[:\s]*(.*?)(?=\s##\s|\Z)", text, re.I)
    if match and match.group(1).strip():
        return match.group(1).strip()[:700].rstrip()
    return None


def _notes_text(source: dict[str, Any]) -> str | None:
    text = " ".join(str(source.get("text", "")).split())
    sections = re.findall(r"(?:^|\s)##\s+Notes\b[:\s]*(.*?)(?=\s##\s|\Z)", text, re.I)
    notes = " ".join(section.strip() for section in sections if section.strip())
    return notes or None


def _extractive(ticket: dict[str, Any], passages: list[dict[str, Any]]) -> dict[str, Any]:
    if not passages:
        return {"answer": "", "citations": [], "method": "no_source"}
    source_and_excerpt = next(
        ((passage, excerpt) for passage in passages if (excerpt := _resolution_text(passage))),
        None,
    )
    if source_and_excerpt is None:
        return {"answer": "", "citations": [], "method": "no_resolution_guidance"}
    source, excerpt = source_and_excerpt
    notes = _notes_text(source)
    note_text = f"Note: {notes} " if notes else ""
    answer = (
        f"Thanks for reaching out. I'm sorry you're running into this. "
        f"Based on our approved guidance, please try these steps: {excerpt} "
        f"{note_text}"
        f"If the issue continues, please share what you observed so the support team can review it. "
        f"This is an automated draft for review. (Source: {source['doc_id']})."
    )
    return {"answer": answer, "citations": [source["doc_id"]], "method": "extractive_fallback"}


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
