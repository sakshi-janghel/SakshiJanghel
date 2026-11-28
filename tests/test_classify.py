import pytest

from src.classify import classify_ticket


def test_common_documented_support_phrasing_gets_a_specific_intent():
    ticket = {
        "subject": "Build fails in the pipeline",
        "body": "Builds that worked last week now fail during dependency resolution.",
    }
    result = classify_ticket(ticket)
    assert result["intent"] == "deployment_failure"
    assert result["confidence"] >= 0.6


def test_security_signals_take_priority_over_general_audit_terms():
    ticket = {
        "subject": "Possible account compromise",
        "body": "We found activity in the audit log from an address none of us recognise.",
    }
    assert classify_ticket(ticket)["intent"] == "security_incident"


def test_data_location_question_is_classified_as_high_risk():
    ticket = {
        "subject": "Question about backup regions",
        "body": "Where is our data physically stored?",
    }
    assert classify_ticket(ticket)["intent"] == "data_residency"


def test_blocked_release_with_broken_checkout_is_high_urgency():
    ticket = {
        "subject": "Bad release in production",
        "body": "We shipped a release that has broken checkout for several customers.",
    }
    result = classify_ticket(ticket)
    assert result["urgency"] == "high"


def test_single_user_access_problem_is_not_mislabeled_high_urgency():
    ticket = {
        "subject": "User cannot access the console",
        "body": "One developer cannot sign in while her colleague can; it does not appear to be a general outage.",
    }
    assert classify_ticket(ticket)["urgency"] != "high"


def test_explicit_urgent_language_is_classified_as_high():
    ticket = {
        "subject": "Config differs between environments",
        "body": "The application cannot see the environment variable. This is urgent for us.",
    }
    assert classify_ticket(ticket)["urgency"] == "high"


def test_unresolved_integration_failure_is_classified_as_medium():
    ticket = {
        "subject": "Monitoring integration setup",
        "body": "Log forwarding stopped earlier today and has not resumed. The destination is healthy.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_dependency_resolution_failure_is_not_classified_as_low():
    ticket = {
        "subject": "Build fails in the pipeline",
        "body": "Builds that worked last week now fail during dependency resolution.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_active_authentication_error_is_classified_as_medium():
    ticket = {
        "subject": "Production key stopped working",
        "body": "Our production key started returning 401 yesterday.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_failing_release_with_rollback_request_is_high_urgency():
    ticket = {
        "subject": "How do I revert to the previous revision",
        "body": "The release we put out this morning is causing errors and I would rather roll back than try to fix forward.",
    }
    assert classify_ticket(ticket)["urgency"] == "high"


def test_suspicious_account_activity_is_high_urgency():
    ticket = {
        "subject": "Suspicious activity in audit log",
        "body": "We found activity from an address none of us recognise. Resources were created that nobody on the team claims.",
    }
    assert classify_ticket(ticket)["urgency"] == "high"


def test_secret_printed_in_logs_is_high_urgency():
    ticket = {
        "subject": "Secrets printed at startup",
        "body": "Our secrets are being printed at startup and I am not comfortable with that.",
    }
    assert classify_ticket(ticket)["urgency"] == "high"


def test_prolonged_authentication_failure_is_classified_as_medium():
    ticket = {
        "subject": "Cannot sign in",
        "body": "I keep getting an invalid credentials message and nothing has changed.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_active_performance_degradation_is_classified_as_medium():
    ticket = {
        "subject": "Response times have doubled",
        "body": "Latency has been climbing gradually over most of the morning.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_stalled_database_restore_is_classified_as_medium():
    ticket = {
        "subject": "Database restore taking hours",
        "body": "A restore we started earlier today is still running. The database is about four hundred gigabytes.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_active_rate_limit_responses_are_classified_as_medium():
    ticket = {
        "subject": "Hitting the rate limit unexpectedly",
        "body": "We started getting 429 responses two days ago. Our traffic has not increased noticeably.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_departing_team_member_access_removal_is_classified_as_medium():
    ticket = {
        "subject": "Remove a departing team member",
        "body": "A team member left earlier today and I want to make sure their access is fully removed.",
    }
    assert classify_ticket(ticket)["urgency"] == "medium"


def test_negated_urgency_does_not_raise_a_routine_ticket():
    ticket = {
        "subject": "Routine configuration question",
        "body": "This is not urgent; users can log in and there is no service outage.",
    }
    assert classify_ticket(ticket)["urgency"] == "low"


def test_evaluation_urgency_label_is_not_used_for_prediction():
    ticket = {
        "subject": "How do I configure an environment variable?",
        "body": "Where should this setting be placed?",
        "labels": {"urgency": "high"},
    }
    assert classify_ticket(ticket)["urgency"] == "low"


def test_provider_low_urgency_is_raised_by_explicit_urgent_evidence():
    class LowUrgencyClient:
        enabled = True

        def complete_json(self, _prompt, _payload):
            return {
                "intent": "configuration_help",
                "urgency": "low",
                "confidence": 0.9,
                "must_escalate": False,
            }

    ticket = {
        "subject": "Config differs between environments",
        "body": "The application cannot see the environment variable. This is urgent for us.",
    }
    assert classify_ticket(ticket, LowUrgencyClient())["urgency"] == "high"


@pytest.mark.parametrize("confidence", [None, "invalid", float("nan"), True])
def test_invalid_provider_confidence_requires_human_review(confidence):
    class InvalidClient:
        enabled = True

        def complete_json(self, _prompt, _payload):
            return {
                "intent": "api_usage_question", "urgency": "low",
                "confidence": confidence, "must_escalate": False,
            }

    classification = classify_ticket(
        {"subject": "Pagination", "body": "How do I use pagination and a cursor?"},
        InvalidClient(),
    )
    assert classification["must_escalate"] is True
    assert classification["method"] == "local_rules_after_invalid_provider_result"
