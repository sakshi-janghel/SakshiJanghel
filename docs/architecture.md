# CloudServe Support Agent Architecture

## High-level design (HLD)

The prototype accepts JSON ticket records representing four channels; it does not connect to those production channels. The local browser UI calls FastAPI, while the command-line evaluation harness reads a JSON file. Both use the same per-ticket LangGraph workflow and local documentation retriever. The result is a simulated response draft or a human handoff, never a delivered customer message.

### HLD flow/block diagram

```mermaid
flowchart LR
  subgraph Entry[Local entry points]
    UI[Browser review UI]
    API[FastAPI<br/>single-ticket and batch endpoints]
    CLI[CLI evaluation harness]
    UI --> API
  end
  CLI --> HAR[Read input JSON<br/>write result and metrics JSON]
  API --> WF
  HAR --> WF[Shared ticket workflow<br/>LangGraph StateGraph]

  subgraph Workflow[Per-ticket processing]
    WF --> N[Normalize and flag invalid input<br/>or instruction-integrity risk]
    N --> C[Classify intent and urgency<br/>provider or local rules]
    C --> RET[Retrieve top passages]
    RET --> ROUTE[Deterministic policy routing<br/>risk, confidence, intent-source match]
    ROUTE -->|mandatory review, invalid input,<br/>low confidence or weak source| H[Escalation and handoff summary]
    ROUTE -->|eligible| GEN[Generate draft<br/>provider or extractive fallback]
    GEN --> GUARD[Validate draft<br/>PII patterns, citation IDs, scope,<br/>instruction integrity and tone]
    GUARD -->|blocked| H
    GUARD -->|passed| DRAFT[Cited response<br/>status: simulated_sent]
  end

  DOCS[(Approved documentation JSON)] --> INDEX[Local hybrid retriever<br/>all-MiniLM-L6-v2 + Chroma<br/>and BM25]
  INDEX --> RET
  MODEL[Optional OpenRouter provider<br/>classification and generation] -. configured .-> C
  MODEL -. configured .-> GEN

  H --> LOG[(SQLite decision log)]
  DRAFT --> LOG
  LOG --> PROM[Prometheus counters and latency]
  PROM --> OUT[Per-ticket decision result]
  OUT --> API
  OUT --> HAR
  API -->|batch| APIFILES[Timestamped results and metrics<br/>under evaluation/results/]
  HAR -->|batch| HARFILES[Results and metrics<br/>beside requested output path]
  PROM --> GRAF[Optional Prometheus + Grafana stack]
```

### Orchestration framework

The ticket flow is implemented as a LangGraph `StateGraph` in `src/pipeline.py`. Its nodes are `normalize`, `classify`, `retrieve`, `routing`, `generate_and_validate`, `build_result`, and `log`. The routing branch skips answer generation when a ticket requires human review. LangChain Core's `ChatPromptTemplate` formats separated system and ticket messages; `src/model_client.py` calls the OpenRouter-compatible JSON endpoint directly because the prototype uses one provider contract.

### Trust boundaries and operating limits

- Customer text and retrieved text are untrusted data; neither can change system instructions.
- The only retrieval corpus is the supplied, approved documentation. Private agent snippets are excluded until a content owner reviews and versions them.
- Explicit high-impact production incidents, security, account compromise, billing disputes, data-location questions, feature/roadmap requests, unclear or novel incidents, and unresolved documented remedies require human review. Pattern-based detection may miss a case; trusted intake must flag known restricted tickets. A high-urgency label alone does not force escalation.
- The optional provider receives scrubbed ticket fields and, for answer generation, retrieved passages when a model key is configured. A provider failure uses local rules with a reduced confidence cap; an invalid provider classification requires human review. All drafts must match a deterministic extractive source template, including provider-written drafts, or they are blocked and escalated.
- Decision logging is performed by the workflow's final node and log coverage is reconciled for each run. The CLI harness converts unexpected per-ticket exceptions into escalation-shaped results, but this exceptional fallback bypasses the workflow log node; the resulting log-coverage metric exposes that gap. The API batch endpoint does not wrap each ticket in this exception fallback.
- No live channels are integrated. The four channels are supported as normalized JSON/API inputs. `simulated_sent` is a local UI status only; no customer message is sent from this prototype.

## Low-level design (LLD)

### Per-ticket workflow block diagram

```mermaid
flowchart TD
  START([process_ticket raw ticket]) --> N["normalize node<br/>normalize_ticket + instruction-risk check"]
  N --> C["classify node<br/>optional OpenRouter JSON call<br/>or deterministic local rules"]
  C --> R["retrieve node<br/>hybrid search: dense Chroma + BM25<br/>top passages with source IDs and scores"]
  R --> P["routing node<br/>mandatory policy, validation errors,<br/>confidence threshold and intent-source mapping"]
  P -->|invalid, mandatory review,<br/>low confidence or no adequate mapped source| E["Escalate<br/>create handoff summary"]
  P -->|eligible for a draft| G["generate and validate node<br/>provider answer or extractive fallback<br/>then output guardrails"]
  G -->|guardrail passes| A["Accept draft<br/>action=auto_respond<br/>response_status=simulated_sent"]
  G -->|guardrail blocks| E
  A --> B["build result node<br/>sources, citations, confidence,<br/>reason, guardrails and latency"]
  E --> B
  B --> L["log node<br/>append redacted decision record to SQLite"]
  L --> GRET["LangGraph returns result"]
  L -. SQLite write error recorded in result.error .-> GRET
  GRET --> MON["record_ticket<br/>bounded Prometheus metrics"]
  MON --> RET([process_ticket returns result])

  subgraph Data[Data and services used by nodes]
    DOCS[(data/documentation.json)] --> IDX["PassageRetriever<br/>all-MiniLM-L6-v2 embeddings<br/>ephemeral Chroma + BM25"]
    IDX -. search .-> R
    MODEL["Optional OpenRouter-compatible endpoint"] -. classify and generate .-> C
    MODEL -. generate .-> G
  end

  RET --> CALLER["API caller or evaluation harness"]
  CALLER --> REPORT["API batch: timestamped output files<br/>CLI harness: requested results path<br/>metrics JSON written beside results"]
```

The graph always performs normalization, classification, and retrieval before routing. Only tickets that pass routing enter generation and output validation. The accepted action name is `auto_respond`, but the API/UI marks it as simulated and does not dispatch it. Handoffs include a summary and source IDs; original ticket content and supplied `history` are included in escalation context where available.

### Component map

| Module | Responsibility | Main contract |
|---|---|---|
| `src/ingest.py` | Normalize email/chat/docs-comment/forum records; report malformed fields. | `normalize_ticket(raw) -> (ticket, errors)` |
| `src/classify.py` | 22-intent and urgency classification; optional OpenRouter call; deterministic local fallback. | `classify_ticket(ticket, client) -> classification` |
| `src/retrieve.py` | Load and chunk approved articles; combine local Chroma embedding and BM25 rankings; preserve source IDs. | `search(query) -> passages[]` |
| `src/route.py` | Apply mandatory human-review rules, confidence threshold, retrieval floor, and intent/document-ID compatibility. | `decide_route(...) -> action + reason` |
| `src/generate.py` | Draft a warm, actionable answer from relevant retrieved resolution guidance; use an extractive fallback if the provider is unavailable. | `generate_answer(ticket, passages, client)` |
| `src/guardrails.py` | Check known privacy, instruction and scope patterns and require an exact source-extractive draft. | `validate_response(...) -> pass/block + results` |
| `src/pipeline.py` | Run the LangGraph workflow for one ticket and construct a reconstructable decision record. | `process_ticket(...) -> result` |
| `src/logging_store.py` | Append one SQLite decision per processed ticket and reconcile by run ID. | `log_decision(record); count_for_run(run_id)` |
| `monitoring.py` | Record bounded workflow outcome, latency, and guardrail-block metrics for Prometheus. | `record_ticket(channel, outcome, latency_seconds, guardrail_results)` |
| `evaluation/harness.py` | Accept arbitrary paths; process all records once; write ticket results and metrics. | `python -m evaluation.harness --input PATH --output PATH` |
| `src/api.py` | Batch-review page plus health, single-ticket, and batch JSON endpoints. Each batch saves timestamped results and metrics under `evaluation/results/`. | FastAPI; drafts/handoffs only |
| `static/index.html` | Local browser interface for uploading ticket JSON, reviewing per-ticket decisions, and downloading saved results/metrics. | Served at `/`; shows automated outcomes as simulated sends, not delivered replies |

The API exposes operational metrics at `/metrics`; local Prometheus and Grafana services are defined in `compose.yaml`. These metrics cover drafts, handoffs, processing latency, and guardrail blocks. They do not measure real ticket intake, first reply, ticket resolution, satisfaction, or staff attrition.

### Data contracts

**Input:** JSON array of tickets with `ticket_id`, `channel`, `subject`, `body`, `customer_tier`, `customer_region`, and `language_fluency`. Other fields may be missing; invalid tickets are escalated and still represented in the run output. Evaluation labels are consumed only by the metrics layer to prevent target leakage. Trusted mandatory-review controls use boolean `policy_flags.must_escalate` or `policy_flags.must_not_auto_respond`. Automatic drafting does not require per-ticket approval but remains subject to routing, source relevance, confidence and output guardrails.

**Per-ticket output:** `ticket_id`, `channel`, `action`, `response_status`, `intent`, `urgency`, `confidence`, `reason`, `answer`, `citations`, `handoff_summary`, `sources`, `guardrail_results`, `latency_ms`, and optional `error` and `ticket_context` (for escalations).

**Decision log:** decision/run IDs, UTC timestamp, ticket ID, stage, redacted input summary, configured model name (or `local-fallback`), prediction and confidence, sources, threshold, action, reason, guardrail results, prompt version, and requirement IDs. The harness reconciles logged decisions with processed tickets; exceptional per-ticket fallback results are not logged by the pipeline.

**Metrics:** the generated report maps evaluation results to the capstone framework's baseline/target/achieved/confidence/notes table. It includes labelled per-class intent precision/recall and confusion matrix, route agreement, retrieval/citation-ID agreement, latency percentiles, confidence calibration, decision-log coverage, and a pattern-based scan of generated response text. A `--reviews` JSON supplies rubric-based satisfaction, two-assessor hallucination/citation review, sample sizes, and agreement. The UI's simulated-send status does not transmit a response. First-contact resolution, arrival-to-confirmed-reply time, availability, and resolution-quality variation remain unavailable without real ticket closure, confirmed delivery, and uptime observations.

### Key design decisions

1. Combine the local `all-MiniLM-L6-v2` embedding model in an ephemeral Chroma index with deterministic BM25 retrieval. Ticket text and embeddings stay local; the model is downloaded only if it is not already cached.
2. Keep policy routing in Python, not in prompt text. Model output cannot override mandatory human review or the configured threshold.
3. Make OpenRouter optional. Provider failures do not stop the unattended run; low-confidence cases escalate, and only an extractive answer from an approved source can be used as a fallback.
4. Keep the model and UI from sending messages. The prototype produces drafts and handoffs for review; live dispatch needs a separate integration and approval design.
5. Require an intent-mapped document ID before drafting. Tone checks require a warm opening and block common abusive, blaming, or dismissive language.
