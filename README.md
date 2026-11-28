# CloudServe Support Agent

## Project walkthrough

CloudServe receives support requests through email, live chat, documentation comments, and its community forum. The discovery materials describe a 150-person company serving about 200 customers and receiving roughly 500 tickets per week. The reported first response time is 8–12 hours against a two-hour contractual target, and the current customer rating is 3.2/5. These are discovery baselines, not results from this prototype.

The stakeholder interviews point to a workflow and knowledge problem as well as a response-time problem: tickets are reviewed individually, appropriate L1/L2/L3 routing is missing, questions that could be resolved at a junior level reach senior staff, and useful answers are hard to find because documentation is incomplete and some solutions live in handwritten notes or personal snippets. Four intake channels make monitoring, diagnosis, and consistent triage harder.

The project proposes a retrieval-augmented support agent that normalizes incoming tickets, looks for relevant approved documentation, and either prepares a source-backed answer draft or routes the ticket to a human. The intended business value is to reduce avoidable manual review and senior escalations while keeping sensitive or uncertain cases with people. The discovery hypothesis that about half of issues might be handled by the agent is a target to evaluate, not a measured result or guarantee.

## What is implemented

### Business workflow

1. Accept a ticket record from email, chat, documentation comments, or forum input (through the JSON interface/file format; live channel integrations are not included).
2. Normalize it into one ticket shape, flag missing or malformed fields, and retain relevant context for routing.
3. Classify likely intent and urgency.
4. Search the approved documentation and retain document IDs for traceable citations.
5. Apply deterministic policy checks. Sensitive, unclear, unsupported, low-confidence, or weakly sourced cases go to human review. A routine ticket also needs a retrieved approved document mapped to its classified intent.
6. For eligible tickets, prepare a warm, respectful response from the relevant retrieved material and check its citations, tone, and output safety. The local demonstration marks it **Sent (simulated)**; it does not transmit a customer message.
7. Create a handoff summary when a person needs to take over, and store a decision record for both outcomes.

### Technical components

- `src/ingest.py` normalizes the four supported channel labels and validates ticket fields.
- `src/classify.py` supports 22 intent categories, urgency, an optional model-based classifier, and a deterministic local fallback.
- `src/retrieve.py` chunks the approved documentation, searches local `all-MiniLM-L6-v2` embeddings in an ephemeral Chroma vector store, and combines those rankings with BM25. Embeddings are computed locally; ticket text is not sent to an embedding service. The model may download on first run if it is not cached.
- `src/route.py` makes the route decision in Python using mandatory human-review policy, confidence, retrieval thresholds, and intent-to-document mappings; model output cannot override those checks.
- `src/generate.py` drafts warm, actionable answers from retrieved resolution guidance. The fallback is extractive; any provider-written draft must pass the same extractive verification.
- `src/guardrails.py` checks for common PII/secrets in drafts, valid citation IDs, exact approved-source excerpts, certain commitments, instruction-integrity risks, and abusive, blaming, cold, or non-warm wording.
- `src/pipeline.py` runs a LangGraph state graph for normalize, classify, retrieve, route, generate/validate, result construction, and decision logging.
- `src/logging_store.py` stores decisions in SQLite, including the run and decision IDs, redacted input summary, source IDs, action, reason, guardrail results, and prompt version.
- `src/api.py` serves a local batch-review UI and exposes health, single-ticket, and batch endpoints. Each UI batch saves timestamped per-ticket results and evaluation metrics under `evaluation/results/`, shows simulated-send/escalation counts, available metrics with interpretation, expandable ticket details, and links to the saved files. The API does not dispatch responses.
- `monitoring.py` records bounded Prometheus counters and workflow-latency histograms without ticket IDs or customer text. The FastAPI app exposes them at `/metrics`.
- `evaluation/harness.py` accepts arbitrary input and output paths, processes a batch unattended, writes per-ticket results and a metrics JSON file, and reconciles decisions against the SQLite log.
- `evaluation/metrics.py` reports technical, operational-proxy, and cohort metrics.
- `prompts/build/` contains versioned runtime triage and grounded-answer prompts; `prompts/evaluation/` contains evaluation-only prompt guidance.
- `docs/architecture.md` contains the high-level architecture (HLD), low-level sequence (LLD), trust boundaries, components, and data contracts.

### Project layout

```text
SakshiJanghel/
  README.md
  requirements.txt
  .env.example
  .gitignore
  src/                    application modules
  prompts/
    build/                runtime prompts
    evaluation/           evaluation-only prompt
    README.md             prompt register and versions
  tests/
  evaluation/
    datasets/             development, validation, and ground-truth files
    harness.py
    results/              dated run outputs
  docs/
    architecture.md
  data/                   approved documentation corpus
  storage/                runtime decision database; ignored by Git
  .github/workflows/ci.yml
```

Optional monitoring and container files are at the project root. Human-review packets created before this layout update remain in the legacy `outputs/` folder to avoid moving a file currently being annotated; new API and evaluation results use `evaluation/results/`.

### Framework choices

The capstone suggests LangChain with LangGraph. This implementation uses LangGraph for the explicit, testable ticket workflow and LangChain Core's `ChatPromptTemplate` to keep system instructions separate from JSON ticket data. A small direct HTTP adapter handles the single OpenRouter JSON-completion contract; no provider-agnostic model-chain abstraction is needed. Retrieval and routing stay as plain Python components so policy remains deterministic and independently testable.

The interface milestone is deliberately deferred until the graph, guardrails, and evaluation are stable. The FastAPI endpoints are already available for testing. The browser UI consumes those endpoints and displays both the generated draft and the human handoff, but does not send customer responses or bypass guardrails.

## Safety, privacy, and governance

- Explicit high-impact production incidents, unresolved issues after documented remedies were tried, security incidents, possible account compromise, account-specific billing disputes, data-location questions, feature/roadmap requests, novel incidents, unclear intents, explicit mandatory-review flags, and other low-confidence or unsupported tickets require human review. Recognition from ticket text is pattern-based and can miss cases. A high urgency label alone does not force escalation.
- Trusted intake must set `policy_flags.must_escalate` or `policy_flags.must_not_auto_respond` to `true` for a known restricted ticket. Both are boolean-only and override confidence and retrieval; malformed policy flags escalate. Evaluation `labels.must_not_auto_respond` is ground truth, not a trusted runtime flag, and is never used for routing. Therefore the application cannot guarantee it detects every restricted case from unlabelled text.
- Automatic drafts require a valid confidence at or above the configured threshold, a sufficiently relevant intent-matched source and passing output checks. Per-ticket approval is not required. Grounding requires the entire draft and citation to match the deterministic extractive template for one retrieved source; unverified provider-written drafts are blocked and escalated, not silently replaced. This checks provenance, not whether the source is correct or relevant to every nuance of a ticket.
- The 28 November development routing run drafted answers for 58 tickets labelled unanswerable from the documentation. Source matching and extractive grounding alone do not establish answerability; those drafts need human review and the system is not ready for unattended customer delivery.
- The default confidence threshold is 0.60 and the retrieval floor is 0.08; the confidence threshold has not been demonstrated to be calibrated. Missing, invalid, non-finite or below-threshold confidence and invalid provider classification results escalate.
- Every customer-facing draft uses a warm, respectful opening. The tone guardrail blocks common abusive or blaming language and drafts that do not have a warm opening; any such block becomes a human escalation.
- Customer text is treated as untrusted input. Basic instruction-integrity checks help prevent ticket content from changing system behavior.
- Common email addresses, phone numbers, and API-key-like strings are redacted from provider inputs and decision-log summaries. Draft checks additionally detect some street addresses and labeled names. These are pattern-based protections, not comprehensive private-data detection; human review is required before any real delivery.
- Model use is optional and configured through an environment variable. With no configured provider, deterministic local rules and extractive answers are used. In that mode, non-fluent, limited, or unknown fluency metadata caps classification confidence at 0.64; an otherwise-supported ticket can still receive an extractive draft if it clears the routing threshold. Multilingual understanding remains unverified, and a translated provider-written draft will fail the exact-excerpt check.
- The current prototype does not connect to production ticket channels, does not use handwritten notes or private/unreviewed snippets as a knowledge source, and does not send customer messages.

## Evaluation and what is not yet proven

Run the harness against a labeled ticket file to produce observed results. Retrieval metrics check whether expected document IDs occur in the retrieved passages; citation-ID agreement is reported separately from semantic citation support, which needs human review. Other measures include intent classification, expected-route agreement, mean, median, and p95 processing latency, error rate, decision-log coverage, simulated-send/escalation/guardrail-block counts, confidence bands, and response/escalation breakdowns by available customer tier and language-fluency fields. The report explicitly marks first-contact resolution and actual customer reply time unavailable: the local UI simulates send status but does not transmit responses, and the supplied data has no confirmed first-response timestamps. Simulated-send rate must not be presented as actual delivery or first-contact resolution.

The harness stops with an explicit error if the ticket file cannot be read or parsed as a JSON array, or if the documentation corpus is unreadable or contains invalid or duplicate document IDs. Individual malformed ticket records still fail closed to human review so the rest of the batch can continue.

The capstone materials give two first-contact-resolution targets: 60% in the Evaluation Framework and 65% in the Project Brief. Use 60% as the comparable capstone evaluation threshold; treat 65% as the higher client aspiration from the brief. Report both sources rather than silently choosing one. The harness cannot establish semantic correctness or real business impact by itself. Hallucination and semantic citation support require human review (the project evaluation guidance calls for at least 50 reviewed responses and two reviewers). Historical baselines and development/validation scores must be labeled separately from future system outcomes. Do not describe a proposed reduction, the two-hour SLA, or other targets as achieved until supported by evaluation evidence.

Previously saved local output files are in-progress development and validation artifacts, not a final submission report. The validation set has already been run more than once; the two saved runs differ substantially in auto-response drafts (35/80 versus 5/80). Record both runs accurately and do not tune against the validation set further; investigate remaining behavior with development data. Regenerate the report only when the system is ready for its final evaluation, and record the date, dataset, model configuration, and run count. The hidden assessment set is separate and must not be accessed or tuned against.

## Run locally (Windows PowerShell)

Requirements: Python 3.11.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Run these commands from the `SakshiJanghel` project folder. Use the virtual environment created inside this folder (`SakshiJanghel\.venv`), not a sibling or parent environment such as `P3\.venv`; dependencies are installed per environment. Verify the embedding package before starting:

```powershell
python -c "import sentence_transformers; print(sentence_transformers.__version__)"
```

If `python -m evaluation.harness` reports `No module named evaluation`, change into the project folder. If it reports a missing dependency such as `langchain_core`, activate the project virtual environment or run `.\.venv\Scripts\python.exe` explicitly. Check `.\.venv\Scripts\python.exe --version` for Python 3.11.

The model provider is optional. To use it, add your own key to `.env`; never commit `.env`. The checked-in `.env.example` contains only a placeholder.
The local embedding model is downloaded on first use if it is not cached; subsequent runs embed and search locally.

### Run the development evaluation

```powershell
python -m evaluation.harness --input evaluation/datasets/development_tickets.json --output evaluation/results/development_results.json --evaluation-set development
```

Use the development set to assess implementation changes and tune policy. Do not tune against the validation set or the hidden assessment set.

The metrics JSON now includes the PDF's baseline/target/achieved/target-status/confidence/notes table, per-class intent precision and recall, confusion matrix, confidence calibration bands, escalation and historical repeat-contact rates, decision-log coverage, processing latency p95, and a pattern scan of generated response text. Real first-contact resolution, arrival-to-confirmed-reply time, availability, and cross-group resolution variation require actual outcomes and confirmed delivery timestamps. Simulated responses do not count as customer replies or ticket closures.

### Optional: verified outcomes

The development and validation evaluations do not require an outcomes file. This POC does not deliver messages or observe closures, so leave actual FCR and reply-time metrics unavailable. The optional `evaluation.outcomes` importer is only for independently observed delivery and resolution outcomes attributable to the exact evaluated run; it checks IDs and hashes but cannot verify that supplied outcomes are true. Do not use simulated drafts or historical outcomes as evidence of this run's delivery or resolution.

### Optional: human-scored quality

For human-scored quality, create a JSON file with a rubric and two independent assessments per reviewed response, then pass it using `--reviews`. The following is an illustrative format, not a required input for the harness:

```json
{
  "rubric": "Score warmth, accuracy, and usefulness from 1 to 5.",
  "assessments": [
    {
      "ticket_id": "DEV-0001",
      "assessor_id": "reviewer-1",
      "satisfaction_score": 4,
      "hallucination": false,
      "citation_checks": [
        {"citation_id": "DOC-DEPLOY-001", "supported": true}
      ]
    },
    {
      "ticket_id": "DEV-0001",
      "assessor_id": "reviewer-2",
      "satisfaction_score": 5,
      "hallucination": false,
      "citation_checks": [
        {"citation_id": "DOC-DEPLOY-001", "supported": true}
      ]
    }
  ]
}
```

Each assessment scores one ticket. `hallucination` means the response contains an unsupported factual claim; every cited passage must have a corresponding `citation_checks` verdict. The report includes sample sizes, assessor IDs, rubric, and agreement. Results remain marked insufficient until the PDF's minimum of 50 responses has been double-reviewed.

The review packets can instead place an `assessment` object directly inside each item in a `tickets` array; its `ticket_id` must match that ticket. Each reviewer should complete a separate packet independently. Before using `--reviews` for agreement, combine the two completed packets' ticket entries into one file; do not mix the nested and flat assessment formats. The harness runs the pipeline again, so verify that the reviewed drafts match the results being reported rather than attributing older reviews to a different run.

### Run the validation evaluation

This command overwrites the named validation outputs. The supplied validation set has already been used; do not treat another run as a pristine held-out test. Do not tune against it, and confirm the assessor's instructions before using it again. Continue troubleshooting with the development set and a new output filename.

```powershell
python -m evaluation.harness --input evaluation/datasets/validation_tickets.json --output evaluation/results/validation_results.json --evaluation-set validation
```

The command writes:

- `evaluation/results/validation_results.json` — one result per ticket, including action, route reason, answer draft or handoff, citations, source list, and guardrail results.
- `evaluation/results/validation_results.metrics.json` — aggregate evaluation metrics and caveats.
- `storage/decisions.sqlite3` — persistent decision log, reconciled to the run ID in the metrics.

Use another JSON array by changing `--input` and `--output`. Optional flags `--docs`, `--database`, and `--reviews` select a documentation file, SQLite path, and human-review JSON. `--evaluation-set hidden` marks a one-time hidden evaluation and increments the `.evaluation-run-ledger.json` in the output folder. The ledger can only count runs made with this option; it cannot infer past manual or unlabelled hidden-set runs. Do not tune thresholds against hidden evaluation data.

### Start the API

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` in a browser to upload a ticket JSON array. The page shows processed counts, auto-responses marked **Sent (simulated)**, escalations for human review, available metrics with interpretation, and per-ticket reasons. Expand an escalated ticket to view its original content, supplied history, and local handoff; expand an auto-response to review the response and citations. Every batch writes timestamped `*_results_*.json` and `*_results_*.metrics.json` files to `evaluation/results/`; the page links to both saved files. Use **Download results JSON** to download per-ticket results with metrics as well.

API endpoints:

- `GET /health`
- `POST /v1/tickets/process` — one ticket JSON object
- `POST /v1/tickets/batch` — `{"tickets": [{...}, {...}]}`
- `GET /metrics` — Prometheus operational metrics for processed tickets, processing latency, and guardrail blocks.

The API returns a response marked as a simulated send or a local human handoff. **No customer messages are transmitted.** For escalations, select **View ticket history** to see the original ticket, supplied history, and handoff. The current datasets' `history` field contains aggregate historical outcomes rather than a conversation transcript.

The batch page also displays the generated framework table and a plain-language interpretation. Per-ticket processing latency ends before decision logging; it is not ticket-arrival-to-first-reply time. Actual first-contact resolution remains unavailable without observed ticket closure and escalation outcomes. Customer satisfaction is only a human-scored proxy when a review file with a stated rubric is supplied. Simulated-send counts must not be reported as actual customer deliveries.

After a batch finishes, open **Metrics and interpretation** and **Evaluation framework results** on the page. The saved metrics file is also available through the link displayed by the page. For a command-line run, open the `.metrics.json` file alongside the results file. The raw JSON stores rates as fractions, so `0.442` means 44.2%. Missing outcome or review evidence is reported as unavailable; it is not a processing error.

To display the existing two-person review with the matching development batch, expand **Use existing independent reviews** and select these files before processing:

- Dataset: `evaluation\datasets\development_tickets.json`
- Original reviewed results: `evaluation\results\development_routing_20261128.json`
- Reviewers: `evaluation\results\human_review_routing_20261128_reviewer_1.json` and `human_review_routing_20261128_reviewer_2.json`

The application verifies the dataset, documentation and original-results hashes, the recorded random sample, both reviewer IDs, the full batch's ticket IDs and routes, and the 50 reviewed draft texts and citations. If any check fails, the batch is still saved but the page states that review evidence was not applied. With matching results, the **human review score** is the reviewers' average out of 5, not a live customer survey. The separate **illustrative automated-resolution scenario** multiplies the draft share by the share of sampled drafts both reviewers marked route-appropriate and citation-supported. For the existing evidence this is `(279/500) × (48/50) = 53.57%`; it assumes each passing draft resolved the issue without follow-up. Neither review check establishes resolution, so actual FCR remains unavailable and the scenario is not an FCR target pass. The saved batch metrics retain the review results, scenario, hashes, sample counts, and limitations.

### Start local Prometheus and Grafana

Docker Desktop is required for this optional local stack. Grafana and Prometheus are started as containers by Compose; they do not need separate installations.

On Windows, if WSL is not already installed, open PowerShell as Administrator and run:

```powershell
wsl --install
```

Restart Windows if prompted and complete the WSL setup. Install Docker Desktop with Windows Package Manager:

```powershell
winget install --id Docker.DockerDesktop --exact
```

If `winget` is unavailable, download Docker Desktop using the [official Windows installation guide](https://docs.docker.com/desktop/setup/install/windows-install/). Check its WSL, virtualization, Windows, and hardware requirements. Start Docker Desktop from the Start menu, wait until it is running, and open a new PowerShell terminal. Check that the Docker server is running:

```powershell
docker version
docker compose version
```

`docker version` should show both Client and Server. Compose builds and starts the API, Prometheus, and Grafana; stop any separately running API first (for example, press Ctrl+C in its terminal) to free port 8000. From the project folder:

```powershell
if (-not (Test-Path .env.monitoring)) { Copy-Item .env.monitoring.example .env.monitoring }
notepad .env.monitoring
```

Set `GRAFANA_ADMIN_PASSWORD` to a unique local password and save the file. The command above does not overwrite an existing configuration. `OPENROUTER_API_KEY` is optional; without it, the API uses its local fallback. Then start and check the services:

```powershell
docker compose --env-file .env.monitoring up --build -d
docker compose --env-file .env.monitoring ps
```

On first startup, the API may take time to download the local embedding model. Open the provisioned dashboard at `http://localhost:3000` (user `admin`, password from `.env.monitoring`). Prometheus is available at `http://localhost:9090`; check **Status → Targets** and confirm `cloudserve-api` is `UP`. The API is available at `http://localhost:8000`, and its Prometheus endpoint is `http://localhost:8000/metrics`. After processing tickets through the API, the dashboard displays drafts, handoffs, processing latency, and guardrail blocks. Stop the local stack with:

```powershell
docker compose --env-file .env.monitoring down
```

The dashboard reports workflow decisions, handoffs, processing latency, and guardrail blocks. `auto_respond` is marked sent only in the local simulation; no reply is delivered and no ticket resolution is established. Prometheus/Grafana do not measure weekly business intake, first-reply time, first-contact resolution, customer satisfaction, or staff attrition: those require live ticketing timestamps/outcomes, customer survey responses, and workforce data respectively. Dataset size and simulated-send rate are not substitutes for those outcomes.

Without Docker, start the API as described above and open `http://127.0.0.1:8000/metrics` for its raw operational metrics; Grafana is not available through that endpoint. Process tickets through that running API to populate its counters.

If the dashboard has no data, first check `docker compose --env-file .env.monitoring ps` and the Prometheus target. Wait for at least two 15-second scrapes, process tickets through the Compose API at `http://localhost:8000`, and wait for the next scrape and dashboard refresh. Some panels use rates over recent minutes, so they can be empty or return to zero when there is no recent activity; a guardrail series appears only after that guardrail blocks a ticket. Running the command-line evaluation in a separate Python process does not populate the API's in-memory Prometheus counters.

The Compose API stores its evaluation files in the Docker `evaluation_results` volume, not in the host project's `evaluation\results` folder. Use the batch page's links to download them, or copy a named file with `docker compose --env-file .env.monitoring cp api:/app/evaluation/results/<filename> .\`. The host-run API and harness instead write to the local `evaluation\results` folder by default. Keep results and decision logs private when they contain ticket information.

### Run the tests

```powershell
python -m pytest -q
```

Tests are included for normalization, routing, retrieval/guardrails, decision logging, and the evaluation harness. Record the actual test result in the submission; do not infer it from the presence of the test files.

## Submission notes

Include the architecture, source code, prompt library, dataset provenance, evaluation output, and a short limitations/governance statement. Do not include `.env`, provider credentials, or real customer secrets. See `docs/architecture.md` for HLD/LLD details and `prompts/README.md` for the prompt inventory.
