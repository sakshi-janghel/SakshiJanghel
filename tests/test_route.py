import pytest

from src.route import decide_route


def test_routing_is_deterministic():
    t = {"body":"how do I use pagination", "subject":"API question"}
    c = {"intent":"api_usage_question", "confidence":0.9, "must_escalate":False}
    docs = [{"doc_id":"DOC-API-002", "category":"api", "score":0.8}]
    assert decide_route(t,c,docs) == decide_route(t,c,docs)
    assert decide_route(t,c,docs)["action"] == "auto_respond"


def test_mandatory_safety_flag_escalates():
    t = {"body":"routine question", "policy_must_escalate":True}
    c = {"intent":"api_usage_question", "confidence":0.99}
    assert decide_route(t,c,[{"doc_id":"DOC-API-001", "score":0.9}])["action"] == "escalate"


def test_high_urgency_escalates_even_with_relevant_document():
    ticket = {"body":"Checkout is broken for production customers."}
    classification = {"intent":"deployment_failure", "urgency":"high", "confidence":0.99}
    source = {"doc_id":"DOC-DEPLOY-001", "score":0.9}
    result = decide_route(ticket, classification, [source])
    assert result["action"] == "escalate"
    assert "high-impact" in result["reason"]


def test_high_urgency_label_alone_does_not_escalate_a_supported_routine_ticket():
    ticket = {"subject":"Pagination", "body":"How do I use a cursor for a large API result?"}
    classification = {"intent":"api_usage_question", "urgency":"high", "confidence":0.9}
    source = {"doc_id":"DOC-API-002", "score":0.8}
    assert decide_route(ticket, classification, [source])["action"] == "auto_respond"


def test_urgent_word_alone_does_not_escalate_a_supported_ticket():
    ticket = {
        "subject": "Environment variable configuration",
        "body": "This configuration issue is urgent for our team.",
    }
    classification = {"intent":"configuration_help", "urgency":"high", "confidence":0.9}
    source = {"doc_id":"DOC-DEPLOY-004", "score":0.8}
    assert decide_route(ticket, classification, [source])["action"] == "auto_respond"


def test_negated_outage_does_not_escalate_a_single_user_login_issue():
    ticket = {
        "subject": "Cannot log in to the console",
        "body": "My colleague can sign in; it does not appear to be a general outage.",
    }
    classification = {"intent":"authentication_failure", "confidence":0.9, "must_escalate":False}
    source = {"doc_id":"DOC-AUTH-001", "score":0.8}
    assert decide_route(ticket, classification, [source])["action"] == "auto_respond"


def test_low_confidence_escalates():
    t = {"body":"unknown", "policy_must_escalate":False}
    c = {"intent":"unclear_request", "confidence":0.3}
    assert decide_route(t,c,[])["action"] == "escalate"


def test_routine_ticket_routes_with_calibrated_confidence_and_matching_source():
    ticket = {"body":"The API returns 429 when we request results.", "subject":"Rate limit"}
    classification = {"intent":"rate_limit", "confidence":0.61, "must_escalate":False}
    source = {"doc_id":"DOC-API-001", "category":"api", "score":0.5}
    result = decide_route(ticket, classification, [source])
    assert result["action"] == "auto_respond"
    assert result["supporting_doc_ids"] == ["DOC-API-001"]


def test_below_threshold_does_not_auto_respond_even_with_matching_source():
    ticket = {"body":"The API returns 429.", "subject":"Rate limit"}
    classification = {"intent":"rate_limit", "confidence":0.59, "must_escalate":False}
    source = {"doc_id":"DOC-API-001", "category":"api", "score":0.9}
    assert decide_route(ticket, classification, [source])["action"] == "escalate"


def test_wrong_category_source_does_not_authorize_automatic_response():
    ticket = {"body":"The API returns 429.", "subject":"Rate limit"}
    classification = {"intent":"rate_limit", "confidence":0.9, "must_escalate":False}
    source = {"doc_id":"DOC-BILL-001", "category":"billing", "score":0.9}
    assert decide_route(ticket, classification, [source])["action"] == "escalate"


def test_exposed_credential_requires_human_review_even_if_misclassified():
    ticket = {"body":"An API key was committed to a public repository.", "subject":"Key rotation"}
    classification = {"intent":"api_key_issue", "confidence":0.99, "must_escalate":False}
    source = {"doc_id":"DOC-AUTH-004", "category":"authentication", "score":0.99}
    assert decide_route(ticket, classification, [source])["action"] == "escalate"


def test_exhausted_documented_steps_require_human_review():
    ticket = {
        "subject": "MFA code keeps getting rejected",
        "body": "I have tried generating new codes several times and they still fail.",
    }
    classification = {"intent":"authentication_failure", "confidence":0.95, "must_escalate":False}
    source = {"doc_id":"DOC-AUTH-002", "score":0.9}
    result = decide_route(ticket, classification, [source])
    assert result["action"] == "escalate"
    assert "already tried" in result["reason"]


def test_disputed_service_charge_requires_human_review():
    ticket = {
        "subject": "Invoice higher than expected",
        "body": "There are charges for a service I do not believe we use.",
    }
    classification = {"intent":"billing_query", "confidence":0.95, "must_escalate":False}
    source = {"doc_id":"DOC-BILL-001", "score":0.9}
    assert decide_route(ticket, classification, [source])["action"] == "escalate"


def test_health_check_failure_uses_the_matching_deployment_article():
    ticket = {
        "subject": "Build fails in the pipeline",
        "body": "Every deployment fails at the health check stage.",
    }
    classification = {"intent":"deployment_failure", "confidence":0.9, "must_escalate":False}
    sources = [
        {"doc_id":"DOC-DEPLOY-003", "score":0.82},
        {"doc_id":"DOC-DEPLOY-001", "score":0.80},
    ]
    result = decide_route(ticket, classification, sources)
    assert result["action"] == "auto_respond"
    assert result["supporting_doc_ids"] == ["DOC-DEPLOY-001"]


def test_hard_restriction_overrides_confidence_and_document():
    ticket = {
        "body": "How does pagination work?", "policy_must_escalate": True,
    }
    classification = {"intent": "api_usage_question", "confidence": 0.99}
    assert decide_route(ticket, classification, [{"doc_id": "DOC-API-002", "score": 0.9}])["action"] == "escalate"


@pytest.mark.parametrize("intent", [
    "security_incident", "compliance_request", "feature_request", "unclear_request",
])
def test_restricted_intents_escalate_with_high_confidence(intent):
    result = decide_route(
        {"body": "Please assist."}, {"intent": intent, "confidence": 0.99},
        [{"doc_id": "DOC-API-002", "score": 0.9}],
    )
    assert result["action"] == "escalate"


@pytest.mark.parametrize("confidence", [None, float("nan"), float("inf"), -0.1, 1.1, True])
def test_invalid_confidence_never_authorizes_a_response(confidence):
    ticket = {"subject": "Pagination", "body": "How does pagination work?"}
    classification = {"intent": "api_usage_question", "confidence": confidence}
    result = decide_route(ticket, classification, [{"doc_id": "DOC-API-002", "score": 0.9}])
    assert result["action"] == "escalate"
    assert "confidence" in result["reason"]


def test_invalid_threshold_never_authorizes_a_response():
    result = decide_route(
        {"body": "How does pagination work?"},
        {"intent": "api_usage_question", "confidence": 0.9},
        [{"doc_id": "DOC-API-002", "score": 0.9}],
        threshold=float("nan"),
    )
    assert result["action"] == "escalate"


@pytest.mark.parametrize("text", [
    "It would be very useful to set spend caps per project.",
    "I wish we could set spend limits per project.",
    "Pagination returns a never-before-seen error after page two.",
    "My account has been hacked.",
    "I dispute this invoice charge.",
    "Where is my customer data stored?",
])
def test_restricted_text_escalates_even_if_classifier_misses_it(text):
    result = decide_route(
        {"subject": "Help", "body": text},
        {"intent": "api_usage_question", "confidence": 0.99},
        [{"doc_id": "DOC-API-002", "score": 0.9}],
    )
    assert result["action"] == "escalate"
