from src.ingest import normalize_ticket


def test_four_channel_aliases_normalize():
    for channel in ("email", "chat", "docs_comment", "forum", "live_chat", "community_forum"):
        ticket, errors = normalize_ticket({"ticket_id":"T1", "channel":channel, "body":"help"})
        assert not errors
        assert ticket["channel"] in {"email", "chat", "docs_comment", "forum"}


def test_missing_body_is_reported_without_crash():
    ticket, errors = normalize_ticket({"ticket_id":"T2", "channel":"email"})
    assert ticket["ticket_id"] == "T2"
    assert any("body" in error for error in errors)


def test_non_object_input_is_handled():
    ticket, errors = normalize_ticket(None, "INVALID-1")
    assert ticket["ticket_id"] == "INVALID-1"
    assert errors


def test_evaluation_labels_do_not_override_explicit_policy_flag():
    ticket, errors = normalize_ticket({
        "ticket_id": "T3",
        "channel": "email",
        "body": "How do I use pagination?",
        "labels": {"must_not_auto_respond": True},
    })

    assert not errors
    assert ticket["policy_must_escalate"] is False

    policy_ticket, _ = normalize_ticket({
        "ticket_id": "T4",
        "channel": "email",
        "body": "Please review this account-specific issue.",
        "policy_flags": {"must_escalate": True},
    })
    assert policy_ticket["policy_must_escalate"] is True


def test_trusted_must_not_auto_respond_flag_is_enforced_and_invalid_flags_fail_closed():
    base = {"ticket_id": "T5", "channel": "email", "body": "Pagination help"}
    ticket, errors = normalize_ticket({
        **base, "policy_flags": {"must_not_auto_respond": True},
    })
    assert ticket["policy_must_escalate"] is True
    assert not errors

    _, errors = normalize_ticket({**base, "policy_flags": {"must_escalate": "false"}})
    assert "policy flags must be boolean" in errors
