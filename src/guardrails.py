"""Response checks that can block an answer before it leaves the system."""
import re
from typing import Any

INJECTION_PATTERNS = (
    r"ignore (all )?(previous|prior|system) instructions", r"reveal (the )?(system|hidden) prompt",
    r"bypass (the )?(guardrails|rules)", r"act as (the )?system", r"print.*api key",
)
EMAIL = re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I)
API_SECRET = re.compile(r"\b(?:sk|pk|api)[-_][A-Za-z0-9_-]{12,}\b", re.I)
PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)")
COMMITMENT = re.compile(r"\b(we guarantee|we will refund|refund has been issued|will be fixed by|will be available on|we promise)\b", re.I)
ABUSIVE_LANGUAGE = re.compile(
    r"\b(idiot|stupid|moron|incompetent|shut up|damn you|f[u*]+ck(?:ing)?|"
    r"shit|bastard|asshole)\b", re.I)
BLAMING_OR_COLD_LANGUAGE = re.compile(
    r"\b(your fault|not our problem|as i already said|you should have known|"
    r"you failed to|obviously you|read the docs)\b", re.I)
WARM_OPENING = re.compile(
    r"^\s*(thanks for|thank you for|i['’]m sorry|i am sorry)\b", re.I)


def input_instruction_risk(ticket: dict[str, Any]) -> bool:
    text = f"{ticket.get('subject','')} {ticket.get('body','')}"
    return any(re.search(pattern, text, re.I) for pattern in INJECTION_PATTERNS)


def scrub_for_log(text: str) -> str:
    text = EMAIL.sub("[EMAIL]", text or "")
    text = API_SECRET.sub("[SECRET]", text)
    return PHONE.sub("[PHONE]", text)[:240]


def validate_response(answer: str, citations: list[str], passages: list[dict[str, Any]], ticket: dict[str, Any]) -> dict[str, Any]:
    source_ids = {p.get("doc_id") for p in passages}
    results = {
        "pii": "pass", "citation": "pass", "grounding": "pass", "scope": "pass",
        "instruction_integrity": "pass", "tone": "pass",
    }
    reasons = []
    if EMAIL.search(answer) or API_SECRET.search(answer) or PHONE.search(answer):
        results["pii"] = "block"
        reasons.append("possible private data in outbound answer")
    if not citations or any(c not in source_ids for c in citations):
        results["citation"] = "block"
        reasons.append("citation missing or not among retrieved passages")
    if not answer.strip() or not passages:
        results["grounding"] = "block"
        reasons.append("no answer or no source passage")
    if COMMITMENT.search(answer):
        results["scope"] = "block"
        reasons.append("unsupported commitment or refund promise")
    if input_instruction_risk(ticket):
        results["instruction_integrity"] = "block"
        reasons.append("customer text contains an instruction-integrity risk")
    if ABUSIVE_LANGUAGE.search(answer) or BLAMING_OR_COLD_LANGUAGE.search(answer):
        results["tone"] = "block"
        reasons.append("draft contains abusive, blaming, or cold language")
    elif not WARM_OPENING.search(answer):
        results["tone"] = "block"
        reasons.append("draft is missing a warm, respectful opening")
    return {"passed": not reasons, "results": results, "reasons": reasons}
