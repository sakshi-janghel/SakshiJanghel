"""Prometheus metrics for local operational visibility."""
from prometheus_client import Counter, Histogram

CHANNELS = {"email", "chat", "docs_comment", "forum", "unknown"}
OUTCOMES = {"auto_respond", "escalate", "unknown"}
GUARDRAILS = {
    "input_validation", "pii", "citation", "grounding", "scope",
    "instruction_integrity", "tone",
}

TICKETS = Counter(
    "cloudserve_tickets_processed",
    "Tickets processed by the support workflow; auto_respond means a draft, not a sent reply.",
    ["channel", "outcome"],
)
LATENCY = Histogram(
    "cloudserve_ticket_processing_seconds",
    "Support workflow processing time in seconds, measured before decision logging.",
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 15, 30, 60),
)
GUARDRAIL = Counter(
    "cloudserve_guardrail_blocks",
    "Drafts blocked by each output guardrail.",
    ["guardrail"],
)


def record_ticket(
    channel: str,
    outcome: str,
    latency_seconds: float,
    guardrail_results: dict[str, str] | None = None,
) -> None:
    channel_label = channel if channel in CHANNELS else "unknown"
    outcome_label = outcome if outcome in OUTCOMES else "unknown"
    TICKETS.labels(channel=channel_label, outcome=outcome_label).inc()
    LATENCY.observe(max(0.0, latency_seconds))
    for name, result in (guardrail_results or {}).items():
        if name in GUARDRAILS and result == "block":
            GUARDRAIL.labels(guardrail=name).inc()
