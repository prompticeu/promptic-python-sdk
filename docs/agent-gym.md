# Agent Gym SDK

`AgentGymClient` and `AsyncAgentGymClient` support the external-runtime-first Agent Gym workflow:

1. Author a benchmark, its scoring/judge contract, and private cases.
2. Explicitly publish an immutable revision once the benchmark draft is ready.
3. Create an idempotent submission session tied to that revision.
4. Page through and safely materialize its manifest and input files.
5. Produce one terminal prediction for every case.
6. Reserve, upload, and verify output artifacts through credential-free signed storage requests.
7. Resolve OpenTelemetry trace IDs and attach execution evidence.
8. Submit the complete prediction set for scoring, poll its status, and inspect aggregate and
   per-case results.

To let Promptic design, run, and iterate on variants for you on managed infrastructure instead,
start a billed Auto Engineer optimization run with `client.optimization_runs`; see
[Auto Engineer optimization runs](auto-engineer.md).

## Benchmark authoring

Authoring is available through the `gym.benchmarks` namespace. The SDK compiles typed schemas and
evaluators into the platform's canonical Agent component contract.
With an AI Application-scoped API key, the application is inferred for benchmark creation and
listing. Login access tokens require `ai_application_id` (or `PROMPTIC_AI_APPLICATION_ID`).

```python
from promptic_sdk import (
    AgentGymClient,
    BenchmarkCase,
    BenchmarkFile,
    EvidenceKind,
    EvidencePolicy,
    ExpectedBehaviorJudge,
    InvestigationBudget,
    VerifierAgent,
    VerifierMetric,
)

with AgentGymClient(ai_application_id="<ai-application-uuid>") as gym:
    benchmark = gym.benchmarks.create(
        name="Document Comparison",
        goal="Compare the supplied documents and produce an auditable report.",
        input_schema={
            "type": "object",
            "properties": {
                "characteristic_id": {"type": "string"},
                "files": {"type": "array", "x-promptic-type": "file"},
            },
        },
        output_schema={
            "type": "object",
            "properties": {"report": {"type": "string"}},
        },
        evaluators=[
            VerifierAgent(
                instructions="Inspect the selected evidence and cite the evidence used.",
                model="<verifier-model>",
                metrics=(
                    VerifierMetric(
                        "correctness",
                        "Correctness",
                        "Check whether facts and values are correct.",
                        weight=2,
                        threshold=0.8,
                    ),
                    VerifierMetric(
                        "completeness", "Completeness", "Check whether required content is present."
                    ),
                ),
                evidence=EvidencePolicy(
                    selected=(
                        EvidenceKind.CASE_INPUT,
                        EvidenceKind.SUBMITTED_OUTPUT,
                        EvidenceKind.EXPECTED_BEHAVIOR,
                        EvidenceKind.EXPECTED_OUTPUT,
                        EvidenceKind.EXECUTION_TRACE,
                    ),
                ),
                budget=InvestigationBudget(max_steps=24),
            ),
            ExpectedBehaviorJudge(name="Expected behavior compliance"),
        ],
    )

    shared = BenchmarkFile("shared-instructions.pdf")
    result = benchmark.cases.add_many([
        BenchmarkCase(
            input={"characteristic_id": "F_26", "files": [shared]},
            output={"report": "Review section A."},
            expected_behavior="Explain all material differences with evidence.",
        ),
        BenchmarkCase(
            input={"characteristic_id": "F_27", "files": [shared]},
            output={"report": "Review section B."},
        ),
    ], batch_size=10)

    print(result["created"], result["draftCaseCount"])
    revision = benchmark.publish()
    print(revision.revision.id, revision.revision.case_count)
```

The verifier has explicit investigation instructions and a fixed contract of one to eight stable
metrics. Metric keys must be unique snake_case identifiers. Set `weight` and an optional passing
`threshold` directly on each `VerifierMetric`. The SDK translates those settings to the platform's
binding map. Verifier evaluators do not accept an evaluator-level weight because every metric is
scored and aggregated independently. The lower-level `metric_bindings` argument remains available
for compatibility, but do not configure the same metric through both interfaces.
`ExpectedBehaviorJudge` is a platform preset with the fixed `behavior_compliance` metric. Beyond
common metadata, callers may select a model and configure that metric through `metric_bindings`;
the server supplies its instructions, evidence, metric definition, and investigation budget.

Local input and reference files are uploaded through the platform's private bulk-import contract.
`add_many()` splits large inputs into confirmed batches, aggregates every per-case response, and
never publishes the draft. Repeated file content is uploaded once and reused across those batches.
Files can also be nested directly in schema-shaped `input` or `output` mappings.

`VerifierAgent` configuration describes the investigation semantically. Its five public evidence
kinds are case inputs, submitted output, expected behavior, expected output, and execution trace.
Submitted output includes submitted artifacts, while expected output includes private reference
files. The default selects every kind except execution trace. The public contract has no required
evidence setting. `InvestigationBudget.max_steps` defaults to 50 and accepts any integer of at least
one; other values round-trip unchanged. Leaving the budget unset omits it from the request so the
platform applies its default of 50 investigation steps.

The SDK sends instructions, the fixed metrics, selected evidence, an optional model, and a custom
step budget. The platform owns the verifier harness and runtime: shell and image-inspection
capabilities, model-provider setup, credentials, network policy, filesystem layout and paths,
process isolation, and concrete tool implementations are not configurable through
`VerifierAgent`. These semantic SDK settings describe what the verifier should assess and which
evidence it may use; they do not expose platform runtime controls.

Use `on_progress=` to receive a status dictionary after every confirmed batch. If a request ends
without confirmation, `BulkCaseUploadError.result` contains only the batches whose responses were
received. The SDK does not retry or resume an ambiguous request automatically.

`BenchmarkCase` is the in-memory authoring model. `cases.add()` returns a persisted case record
with its server-assigned integer dataset-case `id`; `cases.add_many()` returns the creation summary.

### Benchmark revisions and schema migrations

Published revisions remain immutable. `benchmark.revisions()` returns revision history plus the
active revision's case, execution, and evaluation fingerprints. If a schema change would invalidate
existing cases, `configure()` raises `AgentGymAPIError` with code `schema_migration_required` after
the platform safely persists a migration draft; the active revision remains usable.

Authoring changes always remain in a draft. `publish()` explicitly activates Version 1 or a fully
resolved later revision; adding cases or changing configuration never changes the active revision.

```python
from promptic_sdk import AgentGymAPIError

try:
    benchmark.configure(output_schema=next_output_schema)
except AgentGymAPIError as error:
    if error.code != "schema_migration_required":
        raise

draft = benchmark.revision_draft()
for conflict in draft["conflicts"] if draft else []:
    print(conflict["direction"], conflict["fieldPath"], conflict["affectedCaseCount"])

benchmark.resolve_revision_draft(
    "output.name",
    kind="default_value",
    value="unknown",
)
benchmark.publish()
```

Use `kind="make_optional"` to relax a proposed required field, or `kind="edit_cases"` when cases
will be reviewed explicitly. `abandon_revision_draft()` discards only the proposal and leaves the
active benchmark unchanged. After evaluator-only changes, `gym.reevaluate_run(benchmark_id,
run_id)` queues scoring for an execution-current variant; a run whose execution inputs changed must
be submitted again. The response includes an immutable `evaluation_run_id` for that scoring
operation. Retrying delivery of the same operation remains idempotent, while a deliberate later
`reevaluate_run()` call creates a new operation ID.

The CLI exposes benchmark workflows through `promptic agent-gym apply`, `status`, and `run`, and
the revision lifecycle through `revisions`, `draft`, `resolve-draft`, `publish-draft`,
`abandon-draft`, and `reevaluate`.

The Output schema and evaluators are configured explicitly. The schema defines valid output data;
the evaluators define how it is scored.

### Targeted checks

A targeted check scores one output field, or the whole response when `field` is omitted, with one
method, and gets its own name, weight, and score:

| Model                | Kind                  | Scores                                                                 |
| -------------------- | --------------------- | ---------------------------------------------------------------------- |
| `ExactMatch`         | `exact_match`         | 1 when the value equals the expected value; lists by equal items       |
| `ContainsText`       | `contains_text`       | 1 when the expected text appears in a text field                       |
| `SemanticSimilarity` | `semantic_similarity` | Embedding similarity (Embedding Similarity in the dashboard)           |
| `AIJudge`            | `ai_judge`            | A model judges whether the value says the same as the expected value   |

```python
from promptic_sdk import AIJudge, ContainsText, ExactMatch, SemanticSimilarity

benchmark.configure(
    evaluators=[
        ExactMatch("invoice_id", "Invoice ID", weight=2, required=True),
        ExactMatch("total", "Total", weight=2),
        ContainsText("supplier.website", "Supplier website"),
        AIJudge(
            "summary",
            "Summary",
            instructions="Amounts, currencies and dates must match.",
        ),
        SemanticSimilarity("summary", "Summary wording", weight=0.5, enabled=False),
    ],
)
```

`field` is a dotted path such as `answer` or `user.name`. Paths into list items such as
`people[].name` are rejected; target the list (`people`) instead, and its items are matched by
content. The server also checks that the field exists in the Output schema and suits the method.
`AIJudge` applies a built-in equivalence rubric; `instructions` adds domain rules on top and
`model` selects a judge-eligible model. Only `AIJudge` accepts `instructions` and `model`.
`SemanticSimilarity` is fast and cheap but approximate, so use `AIJudge` when correctness matters.

A plan can hold up to 64 targeted checks, including several of the same kind on the same or
different fields. Their names must be unique among the targeted checks; omitted names and IDs are
generated by the server, for example `Exact Match: total`. Every typed evaluator accepts
`enabled=False` to keep its configuration without running it. CLI JSON entries use the same keys,
for example `{"kind": "ai_judge", "field": "summary", "instructions": "..."}`; see
[`examples/agent_gym_targeted_checks.json`](../examples/agent_gym_targeted_checks.json).
Targeted checks require a platform deployment that supports them.

### Code functions

`CodeFunction` scores each case with your own deterministic `score(row)` function, written in
Python or JavaScript and run in the platform sandbox. It returns a finite number or
`{"score": number, "reason": str}`. The row holds native JSON values:

| Key                 | Value                                                 |
| ------------------- | ----------------------------------------------------- |
| `id`                | Test case identifier                                  |
| `inputs`            | The case inputs (JSON object)                         |
| `output`            | The submitted agent output                            |
| `expected_output`   | The case's Expected Output, or `None` when it has none |
| `expected_behavior` | The case's Expected Behavior text, or `None`           |

```python
from pathlib import Path

from promptic_sdk import CodeFunction, ExactMatch

benchmark.configure(
    evaluators=[
        ExactMatch("invoice_id", "Invoice ID"),
        CodeFunction(Path("checks/line_items.py").read_text(), name="Line items sum to total"),
        CodeFunction(
            "function score(row) { return row.output.total > 0 ? 1 : 0 }",
            "javascript",
            name="Positive total",
            scale_min=0,
            scale_max=1,
        ),
    ]
)
```

Scores are normalized to 0-1 with `scale_min`/`scale_max`, and the function's `reason` is shown
with each case result. A runtime error, invalid return value or timeout fails only that case;
invalid source or a missing `score` function fails every case for that evaluator. Generated files
appear in `output` as artifact references, and execution traces are not passed; use
`VerifierAgent` for those. Source is limited to 64 KiB and imports, network, filesystem,
subprocesses and provider credentials are unavailable. A plan holds up to 16 code functions with
unique names. Sandbox compute is billed per batch of up to 100 cases.

CLI JSON entries take inline `source` or a `sourceFile` path relative to the configuration file:
`{"kind": "code_function", "name": "Line items", "sourceFile": "checks/line_items.py"}`. Test a
function on one sample case before saving it:

```bash
promptic evaluators test --language python --source-file checks/line_items.py \
  --row-file sample-case.json --row-contract agent_gym --json
```

### Schema match (field-level judge) is deprecated

`FieldLevelJudge` (shown as Schema match in the dashboard) scored several fields in one evaluator.
The platform no longer accepts it: constructing one emits a `DeprecationWarning`, and
create/configure calls and `promptic agent-gym apply` raise `EvaluatorConfigurationError` with code
`deprecated_evaluator_kind` before sending any request. Agents that already use it keep running and
can still be re-evaluated; it cannot be added or changed.

Replace it with one targeted check per field. A field you do not want scored gets no check:

```python
from promptic_sdk import AIJudge, ExactMatch

benchmark.configure(
    evaluators=[
        AIJudge(
            "answer",
            "Answer quality",
            weight=2,
            id="answer-quality",
            instructions="Check that the answer is accurate and addresses the question.",
        ),
        ExactMatch("pages", "Supporting pages", id="supporting-pages"),
    ],
)
```

| `FieldScoring.method`           | Targeted check                              |
| ------------------------------- | ------------------------------------------- |
| `exact`, `array_exact`          | `ExactMatch(field)`                         |
| `contains`                      | `ContainsText(field)`                       |
| `embedding`, `array_similarity` | `SemanticSimilarity(field)`                 |
| `judge`, `array_judge`          | `AIJudge(field, instructions=...)`          |

`AIJudge` on a list field judges the list as a whole. `ClassificationF1`, `VerifierAgent`, and
`ExpectedBehaviorJudge` remain limited to one instance each, disabled ones included; distinct IDs
do not bypass that restriction.

Every typed evaluator accepts an optional keyword-only `id`. Explicit IDs must be non-empty strings
and unique across the entire evaluator collection, including different kinds. Reuse the same IDs
in `benchmark.configure(evaluators=[...])` to preserve identity when editing or reordering judges.
When omitted, the SDK leaves `id` out of the request and the server generates collision-free IDs.
Local duplicate IDs raise `ValueError` with code `duplicate_evaluator_id` and issue paths such as
`evaluators[1].id`; duplicate singleton kinds retain `duplicate_evaluator_kind`, and repeated
targeted-check names raise `duplicate_evaluator_name` at `evaluators[1].name`.

The same behavior applies to synchronous and asynchronous create/configure calls and
`promptic agent-gym apply`. CLI JSON entries use `"id": "stable-id"`; see
[`examples/agent_gym_multiple_judges.json`](../examples/agent_gym_multiple_judges.json) for a complete
configuration. Raw evaluator graphs must supply distinct IDs for additional evaluators rather
than relying on the authoring API's ID generation.

Cases use only canonical `input`, optional expected `output`, and optional `expected_behavior`.
Place `BenchmarkFile` values directly at file fields declared by the corresponding schema.
Across input and expected output, one case may contain at most 10 files, each no larger than
25,000,000 bytes and no larger than 100,000,000 bytes in total. The SDK validates these limits
before requesting uploads.

The authoring endpoints are currently protected by the platform's alpha admin gate. Both dashboard
sessions and API keys must belong to a platform admin. A non-admin receives `403 Forbidden`, mapped
to `AgentGymAPIError`. This SDK surface should be considered alpha until the platform publishes the
authoring schemas and introduces benchmark-author permissions. It also requires a Promptic
deployment containing the platform `agent-gym` API; those routes are not present on platform
`main` yet.

## Trusted callback API

`run_and_submit()` is the simplest interface for code you trust. The executor runs inside the
calling Python process and therefore has access to its files, network, model credentials, and
Promptic credentials. It is orchestration, not a sandbox.

```python
from pathlib import Path

from promptic_sdk import AgentGymCase, AgentGymCaseResult, AgentGymClient, AgentGymOutputArtifact


def execute_case(case: AgentGymCase) -> AgentGymCaseResult:
    output = Path(f"report-{case.ordinal}.html")
    output.write_text(render_report(case.input))
    return AgentGymCaseResult.artifact(
        AgentGymOutputArtifact(output, field_path="report")
    )


with AgentGymClient() as gym:
    submitted = gym.run_and_submit(
        benchmark_id="<benchmark-uuid>",
        executor=execute_case,
        name="report-agent",
        version="1.0.0",
        architecture_description="Renders and validates a standalone HTML report.",
        repository_url="https://github.com/acme/report-agent",
        commit_hash="6f1ed002ab5595859014ebf0951522d9d5f25a73",
        trace_cases=True,
        trace_policy="best_effort",
    )
```

Executor exceptions are recorded as failed case predictions by default so one broken case does not
discard the rest of the submission. Set `capture_exceptions=False` to fail fast.
After each executor callback returns, the SDK uploads that case's prediction immediately. The
idempotent upload is retried up to three times for transient transport, rate-limit, and server
failures. Session uploads are also split dynamically before either the 1 MiB serialized-body bound
or the API's 500-item bound is reached. A single result larger than that should be stored as an
output artifact rather than embedded in structured output.

An acknowledged upload is durably stored on the canonical run and can be repeated safely while the
session is open. The dashboard can show `submitted / total` progress before scoring begins. If
all upload attempts fail, `run_and_submit()` raises and does not request scoring for partial
coverage. Supply a stable `idempotency_key` when retrying the complete operation. Exactly-once
execution across a hard process or machine failure before acknowledgement requires the low-level
session API plus a durable runner-owned work queue.
`repository_url` and `commit_hash` are optional provenance metadata. When supplied, the platform
shows the source repository and exact revision in the variant's Architecture metadata. They can
also be provided inside `variant_identity`; explicit high-level keyword arguments take precedence.
Repository provenance accepts HTTPS URLs only and rejects embedded credentials.

`wait_for_submission()` returns immediately when the submission reaches `dispatch_failed`. This is
a recoverable delivery outcome rather than a completed score. Inspect `status["dispatch"]`, then
restore scoring on the same run without creating a replacement:

```python
status = gym.wait_for_submission(benchmark_id, submission_id)
if status["status"] == "dispatch_failed" and status["run"] is not None:
    restored = gym.retry_scoring(benchmark_id, status["run"]["id"])
```

The asynchronous client exposes the same operation as `await gym.retry_scoring(...)`. Submission
sessions also provide `submission.retry_scoring()` and reuse their submitted run.

With `trace_cases=True`, the runner creates one independent root span per case, adds benchmark and
case attributes, and links its nonzero trace ID to the prediction. Automatically instrumented work
inside the executor becomes a child of that span. This is opt-in and only operates after
`promptic_sdk.init()` has configured tracing; Agent Gym never initializes tracing implicitly. Raw
trace IDs returned by the executor are merged and deduplicated, so already-running external systems
remain supported.

The platform links benchmark traces to the benchmark's AI Component using the benchmark ID on the
case root or the trace evidence attached to a submitted prediction. Candidates do not need an
`ai_component()` context to establish this association. Keep variant names in variant metadata;
reserve explicit component contexts for work belonging to another actual AI Component.

Trace production and prediction upload are independent. Raw trace IDs are collected while cases
run and resolved once immediately before submission. `trace_policy="best_effort"` is the
default: unresolved IDs emit a warning and are omitted while predictions are still submitted.
`trace_policy="required"` is an explicit caller opt-in: each successful case must supply at
least one raw trace ID or already-resolved trace ID, and all supplied raw IDs must resolve.
An empty list is not evidence. Failed candidate cases retain their execution-failure status.
Output-only benchmarks can keep the default `best_effort` policy. The platform remains
authoritative for the published revision's evidence requirements; this SDK option cannot
waive them. `trace_policy="disabled"` skips resolution and removes trace evidence from
submitted predictions. The platform does not yet support attaching trace IDs after a run
has been submitted.

`trace_max_wait` is a total trace-finalization budget: exporter flush, trace-resolution HTTP
requests, and polling share one monotonic deadline. A zero budget performs no trace work.
Prediction/artifact uploads and the final submit HTTP request have their own transport
timeouts and are not included. Flush failures are no longer silently ignored. Under
`required`, `UnresolvedTraceError.code` distinguishes `required_trace_missing`,
`trace_export_failed`, `trace_flush_timeout`, and `trace_resolution_timeout`; `phase`,
`case_ids` (for missing evidence), `trace_ids`, and `resolved` provide local diagnostics.
Under `best_effort`, failures warn and omit unresolved links.

Synchronous exporters run behind a bounded wait, including when they ignore their timeout.
Python cannot forcibly terminate such an exporter: its call may finish later. The SDK caps
outstanding background calls and does not wait for those daemon calls on return. This does
not replace background batching or guarantee shutdown behavior of arbitrary third-party
exporter hooks.

When `session.submit()` (including the callback runner) aborts with an `UnresolvedTraceError`,
the SDK makes one best-effort failure report before re-raising the original exception. Only its
structured error code is sent, never raw trace IDs or exporter exception text. Reporting uses a
separate one-second HTTP timeout (per transport operation), outside `trace_max_wait`; the async
client also stops waiting for the report after one second and requests cancellation; transport
cleanup may finish in the background without delaying the original error.
`error.submission_failure_reported`
is `True` only when the server confirms that this report changed the submission to failed.

On a supporting server, the dashboard shows **Submission failed** with the reason. This closes
that submission: fix the trace problem and create a new session with a new creation idempotency
key. Automatic resume is not part of this behavior. Duplicate reports are harmless, and a late
report cannot change a run already submitted for scoring. A timeout during the final submit
request is **not** reported as an abort: retry that final request with the same idempotency key,
because the server may have accepted it.

If reporting fails (including offline clients or older servers), the original exception remains
available and `submission_failure_reported` is `False`. The server may still show an unfinished
upload until expiry. `best_effort` and `disabled` trace policies retain their existing behavior.

## Model usage and cost evidence

The platform's **Business Impact** view prices each variant from the model usage behind its
predictions. There are two ways to supply that evidence, and an explicit report always takes
precedence over linked traces:

- **Prediction-linked traces.** When `promptic_sdk.init()` has configured tracing and each
  model span carries a provider, model, and input/output token counts, linking a prediction's
  execution trace lets the platform estimate cost automatically. Use a dedicated trace per
  prediction; a trace shared by multiple predictions in the same run cannot establish their
  individual costs. Set the boolean `promptic.usage.complete` resource/span attribute to `False`
  when tracing is sampled or usage is known to be missing, and set `promptic.usage.purpose` to
  `optimization` or `evaluation` on spans that should be excluded from prediction cost.
- **Explicit `model_usage`.** When you do not send traces, set
  `AgentGymCaseResult.model_usage` (or the `model_usage` field on an `ExternalPrediction`) to a
  per-call report:

  ```python
  result = AgentGymCaseResult.succeeded(output)
  result.model_usage = {
      "version": 1,
      "complete": True,
      "calls": [
          {
              "call_id": "response-1",
              "provider": "openai",
              "model": "gpt-5.6-luna",
              "input_tokens": 1800,
              "output_tokens": 950,
              "cache_read_tokens": 500,
          }
      ],
  }
  return result
  ```

  Include every model call made to produce the prediction, including retries, embeddings, and
  subagents; `call_id` must be unique within the prediction. Input and output counts already
  include their cache and reasoning subsets — do not add those subsets to the totals again. For a
  provider-reported cost, include `cost_usd` together with `cost_basis` (`"measured"` or
  `"estimated"`) and a `pricing_basis` describing the source. Set `complete` to `False` when any
  calls or usage are missing; a complete empty call list reports that no models were used. When
  `complete` is `True` and `token_usage` is also supplied, its `prompt`/`completion`/`total` must
  equal the summed call tokens. These costs are current-price estimates, not provider invoices.

## Isolated untrusted execution

Never pass platform or provider credentials into generated, third-party, or otherwise untrusted
agent code. Run that code in a separately isolated environment with only the inputs and capabilities
it needs. A trusted, authenticated runner should use `start_submission()` or `resume_submission()` to
materialize the manifest, collect outputs, upload artifacts, upload prediction batches, and submit
the complete set for scoring.
The high-level callback API does not create this isolation boundary.

```python
with gym.start_submission(
    benchmark_id,
    idempotency_key="audit-agent:1.0.0:session",
    variant_identity={
        "name": "audit-agent",
        "version": "1.0.0",
        "architecture_description": "Evidence-guided audit with independent validation",
        "repository_url": "https://github.com/acme/audit-agent",
        "commit_hash": "6f1ed002ab5595859014ebf0951522d9d5f25a73",
    },
) as submission:
    manifest = submission.materialize_manifest("agent-gym-inputs")

    # Execute these cases elsewhere without exposing the Promptic credential.
    for case_id, result in externally_produced_results(manifest):
        submission.add_prediction(case_id, result)

    submitted = submission.submit(
        idempotency_key="audit-agent:1.0.0:submit",
        trace_policy="best_effort",
    )
```

`add_prediction()` accepts the same `AgentGymCaseResult` representation as the trusted executor. It
validates manifest membership and duplicates, uploads only that prediction's artifacts, and
immediately persists the terminal prediction on the canonical run without waiting for trace
ingestion. `submit()` resolves all pending raw trace IDs once according to `trace_policy`, reuploads
changed trace-linked predictions in dynamically bounded batches, requires exactly one prediction
for every immutable manifest case, and requests scoring. The context manager does not cancel an
unfinished remote session; it remains resumable until its server-side expiry.

Long-running external runtimes can persist progress directly with
`upload_predictions(benchmark_id, submission_id, predictions)`. Each call accepts at most 500
predictions and at most 1 MiB of serialized JSON, and replaces earlier values for the same cases
while the submission remains open. Once coverage is complete, call
`submit_submission(..., idempotency_key=...)`; an incomplete submission returns
`incomplete_submission`, and a dispatch failure can be retried with the same idempotency key.

## Result inspection

```python
with AgentGymClient() as gym:
    summary = gym.get_run_results(benchmark_id, run_id)
    for aggregate in summary["aggregates"]:
        print(aggregate["architecture"], aggregate["overall_score"])
        coverage = aggregate["evaluation_coverage"]
        if coverage is not None:
            evaluations = coverage["evaluations"]
            cases = coverage["cases"]
            print(f"{evaluations['succeeded']}/{evaluations['expected']} evaluations succeeded")
            print(f"{cases['fully_evaluated']}/{cases['total']} cases fully evaluated")
    print(summary["score_status_counts"])
    weakest = gym.list_case_results(benchmark_id, run_id, sort="score", limit=5)

    for result in weakest["data"]:
        print(result["case_id"], result["overall_score"])
        print(result["judgements"], result["traces"])

    all_cases = list(gym.iter_case_results(benchmark_id, run_id, page_size=100))
    one_case = gym.get_case_result(benchmark_id, run_id, all_cases[0]["case_id"])
```

Supported sorts are `score` (failures, then weakest first), `score_desc`, `latency` (descending), and
`case`. `compare_runs()` performs a paired comparison only when both single-architecture runs use the
same immutable revision, scorer contract, evaluator snapshot, and case set.

### Overall score and coverage

Each architecture has one authoritative `aggregates[].overall_score`, on a 0–1 scale. The server
calculates the weighted mean of available evaluator and verifier-metric aggregate scores using their
configured weights. Verifier metrics participate independently with their own weights. Do not
recalculate this score by averaging case scores or per-field means. A score of `0` is valid;
`None` means no overall score is available.

Inspect `evaluation_coverage` alongside the score. For example, it can report **5/6 evaluations
succeeded; 2/3 cases fully evaluated** while still returning the available overall and individual
scores. Evaluation counts cover expected prediction/evaluator pairs and distinguish `succeeded`,
`failed`, `skipped`, `insufficient_evidence`, and `missing` outcomes. A verifier evaluation succeeds
only when all its configured metrics succeed with scores. Case totals cover predictions present in
the run. Coverage is `None` when the frozen evaluator plan needed to establish expected counts is
unavailable; it must not be interpreted as complete coverage.

`score_status_counts` separately summarizes recorded score outcomes. It separates succeeded scores from
failed, skipped, and insufficient-evidence outcomes. Verifier metrics appear as independent
evaluator results with `source_evaluator_id` and `metric_key`; use those fields rather than parsing
the opaque evaluator-result `id`. Per-field means declare a `succeeded_only` basis and therefore do
not include the zero-filled failures used by official aggregate scores. A `failed` evaluation that
could not be scored is excluded from the affected evaluator/metric's denominator and counted as
`failed` in `evaluation_coverage`. A failed prediction or an `insufficient_evidence` result counts
as zero.

For comparisons, read `summary.overall_score_delta` from `compare_runs()`:

```python
with AgentGymClient() as gym:
    comparison = gym.compare_runs(
        benchmark_id, parent_run_id=parent_run_id, candidate_run_id=candidate_run_id
    )
    delta = comparison["summary"]["overall_score_delta"]
    if delta is not None:
        print(f"Overall score change: {delta * 100:+.2f} percentage points")
```

This is the candidate's overall score minus the parent's, or `None` if either is unavailable.
Individual case comparisons retain `score_delta`.

### Score field migration

The canonical score API removes the following fields without aliases. Update callers together with
the API rollout and the matching SDK release; older servers still return the previous contract.
The SDK passes response JSON through and does not translate between API versions.

| Removed field | Use instead |
| --- | --- |
| `aggregates[].mean_score` | `aggregates[].overall_score` |
| `evaluation.composite_score` | `aggregates[].overall_score` for the desired architecture |
| `summary.mean_score_delta` | `summary.overall_score_delta` in comparison responses |

This changes aggregation semantics for callers that previously used the case mean, so it can change
the returned value as well as the field name. The evaluator, field, and case breakdowns remain
available. Case-level `overall_score` retains its existing meaning.

When a run fails or cannot be scored, `get_run_results()` returns a `failure` object with a
stable `code` and a readable `message`; otherwise `failure` is `None`. For example,
`verifier_tool_call_budget` means the verifier reached its tool-call limit before it finished
scoring. The same summary is exposed as `run_failure` on the `list_case_results()` page and the
`get_case_result()` detail, and as `run["failure"]` on `get_submission_status()`.
`iter_case_results()` yields individual case results only, so read `run_failure` from a
`list_case_results()` page or `get_case_result()`. These fields never contain raw provider or
verifier exception text; per-case `error` messages are sanitized the same way.

## Artifact download safety

`download_prediction_artifact()` reconstructs the authenticated content route from the storage
object UUID instead of trusting a response URL. Authentication is never forwarded to the signed
storage redirect. Downloads are bounded, checked against the advertised exact size, written to a
same-directory temporary file, flushed, and atomically installed. Existing files and symbolic-link
destinations are refused unless explicitly handled by the caller.

The current result API does not expose the SHA-256 stored when external artifacts are submitted. The
SDK verifies a response `sha256` automatically when the platform supplies one in the future; today,
pass a trusted out-of-band digest with `expected_sha256=` when hash verification is required.

See [`examples/agent_gym_external_submission.py`](../examples/agent_gym_external_submission.py) for
an executable HTML-artifact submission with trace linkage, scoring wait, weakest-case inspection,
and artifact download. See
[`examples/agent_gym_author_benchmark.py`](../examples/agent_gym_author_benchmark.py) for an
executable benchmark-authoring and publishing workflow.
