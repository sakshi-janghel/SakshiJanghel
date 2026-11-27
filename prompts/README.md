# Prompt library

The application loads PR-01 and PR-02 from these files. Keep each change linked to a PRD requirement and record its evidence in the Stage 3 workbook.

| Prompt | Version | Runtime use | Contract |
|---|---:|---|---|
| `build/PR-01-triage.md` | 1.1 | `src/classify.py` | JSON fields `intent`, `urgency`, `confidence`, `must_escalate`, and `reason`. Defines evidence-based urgency levels without using evaluation labels. |
| `build/PR-02-grounded-answer.md` | 1.3 | `src/generate.py` | Draft-only JSON fields `answer` and `citations` (a list of document IDs). It does not choose a route or create a handoff. Includes KB `Notes` caveats when present. |
| `evaluation/PR-03-evaluate.md` | 1.0 | Not called by the harness; evaluation guidance for a future/assisted human review. | Screening JSON; never treated as measured ground truth. |

Routing thresholds, mandatory-review policy, citation membership, PII checks, and output blocking are enforced in deterministic Python code. The PR-02 model input contains only a ticket summary and retrieved passages. The application invokes it only after the route is eligible for a draft. If provider output is unavailable or malformed, the application uses its local extractive fallback and validates that output before returning it.

`src/pipeline.py` records the runtime prompt versions in the SQLite decision log. If a prompt changes, update that constant, this table, the Stage 3 workbook, and relevant tests together.