from prometheus_client import REGISTRY

from monitoring import record_ticket


def _sample_value(sample_name, labels):
    for metric in REGISTRY.collect():
        for sample in metric.samples:
            if sample.name == sample_name and sample.labels == labels:
                return sample.value
    return 0


def test_record_ticket_tracks_bounded_labels_latency_and_guardrail_blocks():
    tickets_before = _sample_value(
        "cloudserve_tickets_processed_total",
        {"channel": "email", "outcome": "auto_respond"},
    )
    latency_count_before = _sample_value("cloudserve_ticket_processing_seconds_count", {})
    latency_sum_before = _sample_value("cloudserve_ticket_processing_seconds_sum", {})
    blocks_before = _sample_value(
        "cloudserve_guardrail_blocks_total",
        {"guardrail": "tone"},
    )

    record_ticket(
        "email",
        "auto_respond",
        0.125,
        {"tone": "block", "citation": "pass", "unknown": "block"},
    )

    assert _sample_value(
        "cloudserve_tickets_processed_total",
        {"channel": "email", "outcome": "auto_respond"},
    ) == tickets_before + 1
    assert _sample_value("cloudserve_ticket_processing_seconds_count", {}) == latency_count_before + 1
    assert _sample_value("cloudserve_ticket_processing_seconds_sum", {}) == latency_sum_before + 0.125
    assert _sample_value(
        "cloudserve_guardrail_blocks_total",
        {"guardrail": "tone"},
    ) == blocks_before + 1


def test_record_ticket_normalizes_unknown_metric_labels():
    labels = {"channel": "unknown", "outcome": "unknown"}
    before = _sample_value("cloudserve_tickets_processed_total", labels)

    record_ticket("customer-specific-channel", "unexpected", -1)

    assert _sample_value("cloudserve_tickets_processed_total", labels) == before + 1


def test_pipeline_records_the_completed_ticket(monkeypatch):
    from src import pipeline

    ticket_result = {
        "channel": "forum",
        "action": "escalate",
        "latency_ms": 250,
        "guardrail_results": {"tone": "block"},
    }
    recorded = []

    class FakePipeline:
        def invoke(self, state):
            return {"result": ticket_result}

    monkeypatch.setattr(pipeline, "_PIPELINE", FakePipeline())
    monkeypatch.setattr(pipeline, "record_ticket", lambda *args: recorded.append(args))

    result = pipeline.process_ticket({}, object(), object(), object())

    assert result is ticket_result
    assert recorded == [("forum", "escalate", 0.25, {"tone": "block"})]
