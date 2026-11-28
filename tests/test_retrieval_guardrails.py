import json

import pytest

from src.guardrails import validate_response
from src.generate import generate_answer
from src.retrieve import BM25Retriever, HybridRetriever, load_documents


def test_retriever_returns_real_document_ids():
    docs = [{"doc_id":"DOC-AUTH-001", "title":"Login credentials", "content":"Resolve invalid credential errors on login."}]
    hits = BM25Retriever(docs).search("invalid credential login")
    assert hits and hits[0]["doc_id"] == "DOC-AUTH-001"


@pytest.mark.parametrize(
    ("documents", "message"),
    [
        ([{"doc_id": "DOC-AUTH-001", "content": ""}], "non-empty ID and content"),
        (
            [
                {"doc_id": "DOC-AUTH-001", "content": "first"},
                {"doc_id": "DOC-AUTH-001", "content": "duplicate"},
            ],
            "duplicate documentation ID",
        ),
        ([None], "must be an object"),
    ],
)
def test_document_loader_rejects_invalid_corpus_records(tmp_path, documents, message):
    path = tmp_path / "docs.json"
    path.write_text(json.dumps(documents), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_documents(path)


def test_hybrid_retriever_returns_source_ids_and_resolution_context():
    class KeywordEmbedding:
        terms = ("database", "restore", "pagination", "cursor")

        def __call__(self, input):
            return [[float(term in text.lower()) for term in self.terms] for text in input]

    documents = [
        {
            "doc_id": "DOC-DATA-002",
            "title": "Database restore",
            "content": (
                "## Symptoms\nThe database restore is taking too long.\n"
                "## Resolution\nCheck restore progress.\n"
                "## Notes\nA restore can take longer during peak usage."
            ),
        },
        {
            "doc_id": "DOC-API-002",
            "title": "API pagination",
            "content": "## Symptoms\nPagination uses a cursor.\n## Resolution\nUse a cursor for the next page.",
        },
    ]
    retriever = HybridRetriever(documents, embedding_function=KeywordEmbedding())
    hits = retriever.search("database restore is too slow")
    assert hits[0]["doc_id"] == "DOC-DATA-002"
    assert "Check restore progress" in hits[0]["text"]
    assert "A restore can take longer during peak usage." in hits[0]["text"]


def test_retrieval_keeps_resolution_steps_with_the_matching_document():
    docs = [{
        "doc_id": "DOC-DEPLOY-003",
        "title": "Build failures caused by dependency resolution",
        "category": "deployment",
        "content": (
            "# Build failures caused by dependency resolution\n\n"
            "## Symptoms\nBuilds fail during dependency resolution.\n\n"
            "## Resolution\n1. Pin dependencies and commit the lock file."
        ),
    }]
    hits = BM25Retriever(docs).search("build fails during dependency resolution")
    draft = generate_answer({}, hits)
    assert hits[0]["doc_id"] == "DOC-DEPLOY-003"
    assert "Pin dependencies" in draft["answer"]
    assert draft["citations"] == ["DOC-DEPLOY-003"]


def test_retrieval_and_extractive_answer_include_kb_notes():
    docs = [{
        "doc_id": "DOC-AUTH-003",
        "title": "Single sign-on configuration with SAML providers",
        "content": (
            "## Symptoms\nUsers are redirected to an error page after SAML sign-in.\n\n"
            "## Resolution\nCompare the assertion consumer service URL with the configured value.\n\n"
            "## Notes\nSAML changes take effect immediately for new sessions but existing sessions remain valid until they expire."
        ),
    }]
    hits = BM25Retriever(docs).search("SAML sign-in error")
    draft = generate_answer({}, hits)

    assert "SAML changes take effect immediately for new sessions" in hits[0]["text"]
    assert "Note: SAML changes take effect immediately for new sessions" in draft["answer"]
    assert draft["citations"] == ["DOC-AUTH-003"]


def test_guardrail_blocks_unknown_citation():
    source = [{"doc_id":"DOC-AUTH-001", "text":"login steps"}]
    check = validate_response("Use the login steps.", ["DOC-FAKE"], source, {"body":"help"})
    assert not check["passed"]
    assert check["results"]["citation"] == "block"


def test_guardrail_blocks_private_email():
    source = [{"doc_id":"DOC-AUTH-001", "text":"login steps"}]
    check = validate_response("Email user@example.com.", ["DOC-AUTH-001"], source, {"body":"help"})
    assert not check["passed"]
    assert check["results"]["pii"] == "block"


def test_guardrail_rejects_unsupported_model_claim_despite_valid_citation():
    source = [{"doc_id": "DOC-API-002", "text": "## Resolution\nUse a cursor for the next page."}]
    answer = "Thanks for reaching out. The service guarantees quantum encryption."
    check = validate_response(answer, ["DOC-API-002"], source, {"body": "help"})
    assert not check["passed"]
    assert check["results"]["grounding"] == "block"


@pytest.mark.parametrize("private_text", [
    "Contact: Alex Smith",
    "19 Pine Street",
])
def test_extractive_draft_containing_private_data_is_blocked(private_text):
    source = [{"doc_id": "DOC-API-002", "text": f"## Resolution\nContact support at {private_text}."}]
    draft = generate_answer({}, source)
    check = validate_response(draft["answer"], draft["citations"], source, {})
    assert not check["passed"]
    assert check["results"]["pii"] == "block"
