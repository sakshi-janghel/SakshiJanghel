"""Normalize the four supported ticket channels to one internal shape."""
from typing import Any

CHANNELS = {"email", "chat", "docs_comment", "forum"}
ALIASES = {
    "live_chat": "chat", "documentation_comment": "docs_comment",
    "api_comment": "docs_comment", "community_forum": "forum",
}


def normalize_ticket(raw: Any, fallback_id: str = "INVALID-0000") -> tuple[dict[str, Any], list[str]]:
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ({"ticket_id": fallback_id, "channel": "unknown", "subject": "", "body": "",
                 "customer_tier": "unknown", "customer_region": "unknown",
                 "language_fluency": "unknown", "policy_must_escalate": False},
                ["ticket must be a JSON object"])

    ticket_id = raw.get("ticket_id")
    if not isinstance(ticket_id, str) or not ticket_id.strip():
        ticket_id = fallback_id
        errors.append("ticket_id is missing or invalid")
    channel = raw.get("channel", "")
    channel = channel.strip().lower() if isinstance(channel, str) else ""
    channel = ALIASES.get(channel, channel)
    if channel not in CHANNELS:
        errors.append("channel must be email, chat, docs_comment, or forum")
        channel = "unknown"
    subject = raw.get("subject", "")
    body = raw.get("body", "")
    if not isinstance(subject, str):
        errors.append("subject must be text")
        subject = ""
    if not isinstance(body, str) or not body.strip():
        errors.append("body must be non-empty text")
        body = body if isinstance(body, str) else ""

    tier = raw.get("customer_tier", "unknown")
    fluency = raw.get("language_fluency", "unknown")
    region = raw.get("customer_region", "unknown")
    policy = raw.get("policy_flags") if isinstance(raw.get("policy_flags"), dict) else {}
    must_escalate = bool(policy.get("must_escalate", False))
    return ({
        "ticket_id": ticket_id.strip(), "channel": channel, "subject": subject.strip(),
        "body": body.strip(), "customer_tier": tier if isinstance(tier, str) else "unknown",
        "customer_region": region if isinstance(region, str) else "unknown",
        "language_fluency": fluency if isinstance(fluency, str) else "unknown",
        "policy_must_escalate": must_escalate,
    }, errors)
