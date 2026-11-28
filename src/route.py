"""Pure routing policy: same classification/context always yields the same action."""
import math
import re
from typing import Any

from src.classify import HIGH_IMPACT_PATTERN

HIGH_RISK_INTENTS = {
    "compliance_request", "data_residency", "feature_request", "security_incident", "unclear_request",
}
ACCOUNT_RISK = re.compile(r"\b(compromised|hacked|account takeover|unauthori[sz]ed access|stolen credentials)\b", re.I)
BILLING_RISK = re.compile(
    r"\b(dispute|disputing|refund|chargeback|contractual charge|incorrect charge|"
    r"unrecogni[sz]ed charge)\b|"
    r"\b(?:invoice|charges?).{0,100}\bservice\b.{0,80}\b(?:do not believe we use|"
    r"don't believe we use|do not think we use|don't think we use|do not use|don't use)\b",
    re.I,
)
DATA_RISK = re.compile(r"\b(data residency|data location|where (?:is|are) .* stored|data region)\b", re.I)
FEATURE_RISK = re.compile(
    r"\b(feature request|roadmap|when will you support|could you add|please add|"
    r"would be (?:very |really )?(?:useful|helpful|great|nice) to|"
    r"(?:wish|hope) (?:we|you|i) could)\b", re.I
)
NOVEL_RISK = re.compile(
    r"\b(?:never[- ]before[- ]seen|never (?:seen|encountered)|"
    r"first time (?:we|i)(?:'ve| have) (?:seen|encountered)|novel incident)\b", re.I
)
SECURITY_RISK = re.compile(
    r"\b(public repositor\w*|exposed key|key.*(?:leaked|exposed)|credentials?.*exposed|"
    r"data breach|suspicious login|unrecognised address|unrecognized address|"
    r"address none of us recognis\w*|address none of us recogniz\w*|suspicious activity|"
    r"former employee.*access|secret.*(?:printed|logged))\b", re.I)
REMEDIATION_EXHAUSTED = re.compile(
    r"\b(?:already|twice|several times|multiple times)\b.{0,60}"
    r"\b(?:tried|attempted|changed|increased|restarted|regenerated)\b|"
    r"\b(?:tried|attempted|changed|increased|restarted|regenerated)\b.{0,60}"
    r"\b(?:already|twice|several times|multiple times|again|but it (?:still|doesn't|didn't))\b|"
    r"\b(?:no difference|didn't help|did not help|still (?:fails|failing|broken|not working)|"
    r"continues? to fail)\b|"
    r"\b(?:as|according to) (?:the )?documentation\b.{0,60}\b(?:fail|error|not working)\b",
    re.I,
)

INTENT_SOURCE_DOCS = {
    "account_access": {"DOC-ACCT-001"},
    "api_key_issue": {"DOC-AUTH-004", "DOC-SEC-002"},
    "api_usage_question": {"DOC-API-002"},
    "authentication_failure": {"DOC-AUTH-001", "DOC-AUTH-002"},
    "billing_query": {"DOC-BILL-001", "DOC-BILL-002"},
    "compliance_request": {"DOC-SEC-003"},
    "configuration_help": {"DOC-DEPLOY-004"},
    "data_export": {"DOC-DATA-001"},
    "data_residency": {"DOC-DATA-003"},
    "database_issue": {"DOC-DATA-002", "DOC-PERF-003"},
    "deployment_failure": {"DOC-DEPLOY-001", "DOC-DEPLOY-003"},
    "feature_request": set(),
    "integration_help": {"DOC-INT-001", "DOC-INT-002"},
    "onboarding": {"DOC-ACCT-002", "DOC-ONB-001", "DOC-ONB-002"},
    "performance_degradation": {"DOC-PERF-001", "DOC-PERF-002"},
    "quota_or_overage": {"DOC-API-001", "DOC-BILL-003"},
    "rate_limit": {"DOC-API-001"},
    "rollback_request": {"DOC-DEPLOY-002"},
    "security_incident": {"DOC-SEC-001", "DOC-SEC-002"},
    "sso_configuration": {"DOC-AUTH-003"},
    "unclear_request": set(),
    "webhook_issue": {"DOC-API-003"},
}


def requires_human(ticket: dict[str, Any], classification: dict[str, Any]) -> tuple[bool, str]:
    intent = classification.get("intent", "unclear_request")
    text = f"{ticket.get('subject','')} {ticket.get('body','')}"
    if ticket.get("policy_must_escalate"):
        return True, "trusted policy flag requires human review"
    if HIGH_IMPACT_PATTERN.search(text):
        return True, "high-impact ticket requires human review"
    if intent in HIGH_RISK_INTENTS:
        return True, f"{intent} requires human review"
    if ACCOUNT_RISK.search(text):
        return True, "possible account compromise requires human review"
    if SECURITY_RISK.search(text):
        return True, "possible security exposure requires human review"
    if BILLING_RISK.search(text):
        return True, "billing dispute/commitment requires human review"
    if REMEDIATION_EXHAUSTED.search(text):
        return True, "documented remediation already tried without resolution"
    if DATA_RISK.search(text):
        return True, "data-location question requires human review"
    if FEATURE_RISK.search(text):
        return True, "feature or roadmap request requires human review"
    if NOVEL_RISK.search(text):
        return True, "novel incident requires human review"
    if classification.get("must_escalate"):
        return True, "classifier marked the ticket for human review"
    return False, "no mandatory human-review rule matched"


def decide_route(ticket: dict[str, Any], classification: dict[str, Any], passages: list[dict[str, Any]],
                 threshold: float = 0.60, retrieval_min_score: float = 0.08,
                 validation_errors: list[str] | None = None) -> dict[str, Any]:
    if validation_errors:
        return {"action": "escalate", "reason": "malformed ticket: " + "; ".join(validation_errors)}
    required, reason = requires_human(ticket, classification)
    if required:
        return {"action": "escalate", "reason": reason}
    confidence = classification.get("confidence")
    if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence) or not 0 <= confidence <= 1):
        return {"action": "escalate", "reason": "confidence is missing or invalid"}
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        return {"action": "escalate", "reason": "configured confidence threshold is invalid"}
    if confidence < threshold:
        return {"action": "escalate", "reason": "confidence is below configured threshold"}
    intent = classification.get("intent", "unclear_request")
    accepted_doc_ids = INTENT_SOURCE_DOCS.get(intent, set())
    if intent == "deployment_failure":
        text = f"{ticket.get('subject', '')} {ticket.get('body', '')}"
        if re.search(r"\bhealth[\s-]?check\b", text, re.I):
            accepted_doc_ids = {"DOC-DEPLOY-001"}
        elif re.search(r"\bdependency resolution\b", text, re.I):
            accepted_doc_ids = {"DOC-DEPLOY-003"}
    supporting = [
        passage for passage in passages
        if passage.get("doc_id") in accepted_doc_ids
        and float(passage.get("score", 0)) >= retrieval_min_score
    ]
    if not supporting:
        return {"action": "escalate", "reason": "no sufficiently relevant document for the classified intent"}
    supporting.sort(key=lambda passage: (float(passage.get("score", 0)), passage.get("doc_id", "")), reverse=True)
    return {
        "action": "auto_respond",
        "reason": "confidence and intent-matched source thresholds passed",
        "supporting_doc_ids": [passage.get("doc_id") for passage in supporting],
    }
