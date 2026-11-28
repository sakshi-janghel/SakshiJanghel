"""Intent/urgency classification; deterministic local fallback keeps runs available."""
import json
import re
from pathlib import Path
from typing import Any

from src.model_client import ModelClient, ProviderError

INTENTS = (
    "account_access", "api_key_issue", "api_usage_question", "authentication_failure",
    "billing_query", "compliance_request", "configuration_help", "data_export",
    "data_residency", "database_issue", "deployment_failure", "feature_request",
    "integration_help", "onboarding", "performance_degradation", "quota_or_overage",
    "rate_limit", "rollback_request", "security_incident", "sso_configuration",
    "unclear_request", "webhook_issue",
)
KEYWORDS = {
    "account_access": ("cannot see project", "cannot access a project", "access to project", "role not",
                       "permission", "user access", "team member left", "remove access", "role grant"),
    "api_key_issue": ("api key", "production key", "key expired", "key returns 401", "returning 401",
                      "rotate key", "token revoked", "key scope", "permission error"),
    "api_usage_question": ("pagination", "cursor", "endpoint", "api request", "how do i call", "sdk",
                           "page through", "large result", "page size", "records twice"),
    "authentication_failure": ("cannot log in", "cannot login", "invalid credential", "password", "sign in",
                               "locked out", "authenticator", "mfa code", "two-factor"),
    "billing_query": ("invoice", "billing", "charged", "overage charge", "higher bill", "payment",
                      "unexpected charges", "usage breakdown"),
    "compliance_request": ("auditor", "compliance", "audit log", "retention policy", "soc 2",
                           "access records", "compliance review"),
    "configuration_help": ("configuration", "environment variable", "environment variables", "config setting",
                           "configure", "secrets in logs", "staging environment", "production configuration"),
    "data_export": ("export", "download link", "export file", "download records", "export job"),
    "data_residency": ("data residency", "data location", "where is data stored", "region is data",
                       "data region", "physically stored", "backup regions", "replicated outside"),
    "database_issue": ("database", "connection refused", "query timeout", "connection pool",
                       "restore taking", "restore is still running", "no connection is available"),
    "deployment_failure": ("deployment fails", "deployment failing", "health check", "deploy failed",
                           "container starts", "crashloop", "dependency resolution", "builds are failing",
                           "build fails in the pipeline"),
    "feature_request": ("feature request", "could you add", "please add", "roadmap", "when will you support"),
    "integration_help": ("integration", "integrate with", "connect to", "ci pipeline", "log forwarding",
                         "monitoring integration"),
    "onboarding": ("getting started", "new account setup", "onboarding", "first project",
                   "right starting place", "migrate existing application"),
    "performance_degradation": ("slow", "latency", "performance", "response time", "degraded",
                                "p95 latency", "slow during", "response times have doubled"),
    "quota_or_overage": ("quota", "over quota", "usage limit", "overage", "spend cap", "usage allowance",
                         "traffic increase", "raised immediately"),
    "rate_limit": ("rate limit", "429", "too many requests", "throttled"),
    "rollback_request": ("rollback", "roll back", "revert to an earlier", "earlier revision",
                         "pre-release version", "previous version"),
    "security_incident": ("security incident", "compromised", "unauthorized access", "unauthorised access",
                          "suspicious login", "data breach", "public repository", "exposed key",
                          "unrecognised address", "unrecognized address", "former employee"),
    "sso_configuration": ("sso", "saml", "single sign-on", "oidc", "identity provider"),
    "webhook_issue": ("webhook", "callback", "web hook", "signature verification", "duplicate deliveries"),
}

PRIORITY_PATTERNS = (
    ("security_incident", re.compile(
        r"\b(compromised|data breach|suspicious login|public repositor\w*|exposed key|"
        r"unrecognis\w* address|unrecogniz\w* address|former employee.*access|"
        r"address none of us recognis\w*|address none of us recogniz\w*|suspicious activity|"
        r"credentials?.*exposed|secret.*(?:printed|logged))\b", re.I)),
    ("data_residency", re.compile(
        r"\b(data residency|data location|where (?:is|are) .*stored|physically stored|"
        r"backup regions|replicated outside .*region)\b", re.I)),
    ("feature_request", re.compile(r"\b(feature request|roadmap|when will you support|could you add|please add)\b", re.I)),
    ("compliance_request", re.compile(r"\b(auditor|compliance review|retention period|access records)\b", re.I)),
)

HIGH_IMPACT_PATTERN = re.compile(
    r"\b(?:production|prod)\s+(?:outage|down|unavailable)\b|"
    r"\b(?:major|widespread|service[- ]wide|regional)\s+outage\b|"
    r"\b(?:production\s+)?data loss\b|"
    r"\b(?:broken|failing|unavailable|down)\b.{0,40}\b(?:checkout|payments?)\b|"
    r"\b(?:checkout|payments?)\b.{0,40}\b(?:broken|failing|unavailable|down)\b|"
    r"\b(?:release|deployment)\b.{0,100}\b(?:causing|caused)\s+(?:errors?|failures?)\b"
    r".{0,100}\b(?:roll back|rollback|revert)\b|"
    r"\bmultiple customers\b.{0,40}\b(?:unable to|cannot|can't|affected|down)\b",
    re.I,
)
EXPLICIT_HIGH_URGENCY_PATTERN = re.compile(
    r"\b(?:urgent(?:ly)?|critical|emergency|asap|immediately|right now|time[- ]sensitive)\b",
    re.I,
)
DATA_INTEGRITY_PATTERN = re.compile(
    r"\b(?:data|records?)\b.{0,40}\b(?:lost|missing|corrupt\w*|duplicat\w*)\b|"
    r"\b(?:lost|missing|corrupt\w*|duplicat\w*)\b.{0,40}\b(?:data|records?)\b",
    re.I,
)
SECURITY_URGENCY_PATTERN = re.compile(
    r"\bformer employee\b.{0,80}\b(?:still have access|api calls?|resources? created)\b|"
    r"\b(?:activity|login)\b.{0,80}\b"
    r"(?:unrecognis\w*|unrecogniz\w*|recognis\w*|recogniz\w*|suspicious)\b"
    r".{0,80}\b(?:resources? (?:were )?created|access|calls?)\b|"
    r"\b(?:keys?|tokens?|credentials?|secrets?)\b.{0,80}\b"
    r"(?:public repositor\w*|exposed|leaked|printed|logged)\b|"
    r"\b(?:public repositor\w*|logs?)\b.{0,80}\b(?:keys?|tokens?|credentials?|secrets?)\b",
    re.I,
)
MEDIUM_URGENCY_PATTERN = re.compile(
    r"\b(?:stopped|fail(?:ed|ing|s)?|errors?|cannot|can't|unable to|not able|broken|unavailable|"
    r"not working|not responding|not receiving|not arriving|not resumed|not recovered|"
    r"not available|timed? out|timeout|stuck|blocked|queued|connection refused|"
    r"no connection is available|pool exhausted|not being read|not being received|"
    r"slow(?:er|ly)?|degrad(?:ed|ation)|invalid credentials?|still running|"
    r"response times? (?:have|has) doubled|latency (?:has been )?(?:climbing|increasing|high))\b|"
    r"\b(?:getting|received|receiving|seeing)\s+(?:http\s*)?(?:401|403|404|429|5\d\d)\b|"
    r"\brestore\b.{0,50}\b(?:still running|taking hours|taking too long)\b|"
    r"\b(?:team member left|departing team member)\b.{0,80}\baccess\b|"
    r"\b(?:started\s+)?returning\s+(?:http\s*)?(?:401|403|404|429|5\d\d)\b",
    re.I,
)


def _has_positive_match(pattern: re.Pattern[str], text: str) -> bool:
    negation = re.compile(
        r"\b(?:not|isn't|is not|wasn't|was not|never|no longer)"
        r"(?:\s+(?:very|particularly|at all))?\s*$",
        re.I,
    )
    return any(
        not negation.search(text[max(0, match.start() - 40):match.start()])
        for match in pattern.finditer(text)
    )


def _urgency_from_text(text: str, proposed: str | None = None) -> str:
    high_evidence = (
        _has_positive_match(HIGH_IMPACT_PATTERN, text)
        or _has_positive_match(EXPLICIT_HIGH_URGENCY_PATTERN, text)
        or _has_positive_match(DATA_INTEGRITY_PATTERN, text)
        or _has_positive_match(SECURITY_URGENCY_PATTERN, text)
    )
    if high_evidence or proposed == "high":
        return "high"
    if _has_positive_match(MEDIUM_URGENCY_PATTERN, text) or proposed == "medium":
        return "medium"
    return "low"


def _prompt() -> str:
    p = Path(__file__).resolve().parents[1] / "prompts" / "build" / "PR-01-triage.md"
    return p.read_text(encoding="utf-8") if p.exists() else "Classify only from the ticket. Return JSON intent, urgency, confidence, must_escalate."


def _fallback(ticket: dict[str, Any]) -> dict[str, Any]:
    text = f"{ticket.get('subject','')} {ticket.get('body','')}".lower()
    priority_intent = next((name for name, pattern in PRIORITY_PATTERNS if pattern.search(text)), None)
    scores = []
    for candidate, phrases in KEYWORDS.items():
        score = sum(2 if " " in phrase and phrase in text else 1 for phrase in phrases if phrase in text)
        if score:
            scores.append((score, candidate))
    scores.sort(reverse=True)
    if priority_intent:
        intent = priority_intent
        score = next((value for value, name in scores if name == intent), 2)
        confidence = min(0.52 + 0.09 * max(score, 2), 0.83)
    elif not scores:
        intent, confidence = "unclear_request", 0.30
    else:
        best = scores[0][0]
        tied = len(scores) > 1 and scores[1][0] == best
        intent = scores[0][1]
        confidence = min(0.52 + 0.09 * best, 0.83)
        if tied:
            confidence = min(confidence, 0.55)
    urgency = _urgency_from_text(text)
    return {"intent": intent, "urgency": urgency, "confidence": confidence,
            "must_escalate": intent == "unclear_request", "method": "local_rules"}


def classify_ticket(ticket: dict[str, Any], client: ModelClient | None = None) -> dict[str, Any]:
    if client and client.enabled:
        safe_ticket = {k: ticket.get(k) for k in ("channel", "subject", "body", "customer_tier", "language_fluency")}
        # Keep obvious identifiers/secrets out of provider requests.
        safe_ticket["subject"] = _scrub(str(safe_ticket.get("subject") or ""))
        safe_ticket["body"] = _scrub(str(safe_ticket.get("body") or ""))
        try:
            value = client.complete_json(_prompt(), {"ticket": safe_ticket, "allowed_intents": list(INTENTS)})
            intent = value.get("intent")
            urgency = value.get("urgency")
            raw_confidence = value.get("confidence")
            confidence = float(raw_confidence)
            if isinstance(raw_confidence, bool):
                raise ValueError("classification confidence must be numeric")
            if intent in INTENTS and urgency in {"high", "medium", "low"} and 0 <= confidence <= 1:
                urgency = _urgency_from_text(
                    f"{safe_ticket.get('subject', '')} {safe_ticket.get('body', '')}",
                    proposed=urgency,
                )
                return {"intent": intent, "urgency": urgency, "confidence": confidence,
                        "must_escalate": bool(value.get("must_escalate", False)), "method": "openrouter"}
            raise ValueError("invalid classification result")
        except (TypeError, ValueError):
            fallback = _fallback(ticket)
            fallback["must_escalate"] = True
            fallback["method"] = "local_rules_after_invalid_provider_result"
            return fallback
        except ProviderError:
            pass
    fallback = _fallback(ticket)
    if client and client.enabled:
        # A provider failure should make automatic routing more conservative.
        fallback["confidence"] = min(fallback["confidence"], 0.64)
        fallback["method"] = "local_rules_after_provider_failure"
    return fallback


def _scrub(text: str) -> str:
    text = re.sub(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", "[EMAIL]", text, flags=re.I)
    text = re.sub(r"\b(?:sk|pk|api)[-_][A-Za-z0-9_-]{12,}\b", "[SECRET]", text, flags=re.I)
    return re.sub(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)", "[PHONE]", text)
