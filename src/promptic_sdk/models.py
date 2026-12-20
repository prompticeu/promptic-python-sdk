"""Typed response models for the Promptic API."""

from __future__ import annotations

from typing import Any, Literal, NotRequired, TypeAlias

from typing_extensions import TypedDict

# ── Enums as Literals ────────────────────────────────────────────────

ExperimentStatus = Literal[
    "pending", "scheduled", "running", "canceling", "canceled", "completed", "failed"
]
ModelProvider = Literal["openai", "openrouter", "custom", "google", "platform"]
OptimizerType = Literal["promptic", "prompticV2", "miproV2", "bootstrapFewShot", "gepa"]
TaskType = Literal["classification", "textGeneration", "structuredOutput", "toolSelection"]
PromptExperimentTaskType = Literal["classification", "textGeneration", "structuredOutput"]
ToolSource = Literal["mcp", "manual"]
EvaluatorType = Literal[
    "f1",
    "referenceJudge",
    "comparisonJudge",
    "generalJudge",
    "similarity",
    "structuredOutput",
    "toolSelection",
    "exactMatch",
    "containsText",
    "semanticSimilarity",
    "aiJudge",
    "codeFunction",
]
TargetedEvaluatorType = Literal["exactMatch", "containsText", "semanticSimilarity", "aiJudge"]
SplitType = Literal["train", "eval"]
TraceStatus = Literal["ok", "error"]
PromptFormat = Literal["single", "multi_message"]
PromptMessageRole = Literal["system", "user", "assistant"]


# ── AI Application ────────────────────────────────────────────────────


class AIApplication(TypedDict):
    """AI Application info returned by the API."""

    id: str
    name: str
    description: str | None
    createdAt: str
    updatedAt: str


# Deprecated alias — kept for backward compatibility. ``AIApplication`` is the
# customer-facing name for the same object.
Workspace = AIApplication


# ── Available models ─────────────────────────────────────────────────


class _AvailableModelRequired(TypedDict):
    """Fields present on every available-model record."""

    id: str
    name: str
    provider: str
    group: Literal["openai", "platform", "google", "custom", "openrouter"]
    judgeEligible: bool


class AvailableModelPricing(TypedDict, total=False):
    """List price of a model in USD per token; the platform's price, not your bill."""

    currency: str
    inputToken: float | None
    outputToken: float | None
    cacheReadCost: float | None
    cacheWriteCost: float | None
    source: str
    tiered: bool
    variesByProvider: bool


class AvailableModelCapabilities(TypedDict, total=False):
    """What is known about a model; ``None`` means unknown, not unsupported."""

    source: str
    contextTokens: int | None
    maxOutputTokens: int | None
    features: list[str] | None
    inputModalities: list[str] | None
    outputModalities: list[str] | None
    tools: bool | None
    vision: bool | None
    reasoning: bool | None


class AvailableModel(_AvailableModelRequired, total=False):
    """Model available to the authenticated AI Application."""

    region: Literal["eu", "us", "global"]
    credentialMode: Literal["platform", "byok"]
    pricing: AvailableModelPricing | None
    capabilities: AvailableModelCapabilities


class AvailableModelList(TypedDict):
    """Effective model catalog for the authenticated AI Application."""

    data: list[AvailableModel]


class OptimizationBrief(TypedDict, total=False):
    """Optimizer-only instructions; keys use the API's camelCase spelling."""

    rules: list[str]
    instructions: str
    context: str
    constraints: str


class ComponentOptimizationRules(TypedDict):
    """Versioned rules shared across an AI Component's experiments."""

    version: int
    brief: OptimizationBrief


class OptimizationGuidance(OptimizationBrief):
    """Server-captured experiment guidance and inherited component rules."""

    contractVersion: Literal[1]
    componentRules: ComponentOptimizationRules


# ── Components ───────────────────────────────────────────────────────


class _ComponentRequired(TypedDict):
    """AI component record."""

    id: str
    name: str
    description: str | None
    costAnalysisConfig: dict[str, Any] | None
    aiApplicationId: str
    createdAt: str
    updatedAt: str


class Component(_ComponentRequired, total=False):
    """AI Component, including shared rules when supported by the server."""

    optimizationRules: ComponentOptimizationRules | None


class ComponentList(TypedDict):
    """Paginated list of AI components."""

    data: list[Component]


class ComponentCreated(TypedDict):
    """Response after creating an AI component."""

    id: str


# ── Experiments ──────────────────────────────────────────────────────


class Hyperparameters(TypedDict, total=False):
    """Experiment hyperparameters; epochs=0 evaluates without optimizing."""

    epochs: int
    trainSplitRatio: float
    numFewShots: int
    enableCot: bool
    # Classification with several labels (or none) per case.
    multiLabel: bool
    # Separator in plain-text label lists such as "billing; refund" (default ";").
    labelDelimiter: str


class _ExperimentRequired(TypedDict):
    """Fields present on every experiment record."""

    id: str
    datasetId: str
    name: str | None
    description: str | None
    targetModel: str
    provider: ModelProvider
    aiComponentId: str
    customProviderId: str | None
    createdByUser: str | None
    experimentStatus: ExperimentStatus
    taskType: TaskType
    optimizer: OptimizerType
    tokensUsed: float
    promptFormat: PromptFormat
    initialPromptMessages: list[PromptMessage]
    initialPromptTokens: int | None
    initialPredictionModelSchema: Any
    runNumber: int | None
    hyperparameters: Hyperparameters
    startedAt: str | None
    endedAt: str | None
    retries: int
    errorCode: str | None
    errorMessage: str | None
    createdAt: str
    updatedAt: str


class Experiment(_ExperimentRequired, total=False):
    """Experiment record.

    Tool-selection system-prompt fields and cancellation audit fields may be
    omitted by older API responses, so they are optional.
    They live on this ``total=False`` subclass — rather than
    as ``NotRequired`` markers on a single TypedDict — because this module uses
    ``from __future__ import annotations``: under postponed evaluation the
    ``NotRequired`` wrapper is stored as a string and the runtime metadata
    (``__required_keys__`` / ``__optional_keys__``) would wrongly treat the
    fields as required. The base/extension split keeps the optionality correct
    at runtime for anyone introspecting the model.
    """

    # Optional for compatibility with servers predating run cancellation.
    cancelRequestedAt: str | None
    cancelRequestedBy: str | None
    canceledAt: str | None

    # Tool-selection experiments only. ``systemPrompt`` is the fixed system
    # prompt used as context during evaluation. ``optimizeSystemPrompt`` is
    # the toggle that asks the optimizer to also rewrite the system prompt;
    # when on, the best variant is persisted as ``optimizedSystemPrompt``.
    optimizationGuidance: OptimizationGuidance | None
    systemPrompt: str | None
    optimizeSystemPrompt: bool
    optimizedSystemPrompt: str | None


class ExperimentList(TypedDict):
    """Paginated list of experiments."""

    data: list[Experiment]


class ExperimentCancellation(TypedDict):
    """Cancellation outcome; ``canceling`` is not yet a terminal state."""

    status: Literal["canceling", "canceled"]


class ExperimentStarted(TypedDict):
    """Response after starting an experiment."""

    messageId: str
    status: str


class _ToolSelectionToolRequired(TypedDict):
    """Tool definition used by tool-selection optimization."""

    name: str
    description: str


class ToolSelectionTool(_ToolSelectionToolRequired, total=False):
    """Tool definition with optional snake- or camel-case input schema."""

    input_schema: dict[str, Any]
    inputSchema: dict[str, Any]


class _SnakeCaseToolSelectionTestCase(TypedDict):
    query: str
    expected_tool: str


class _CamelCaseToolSelectionTestCase(TypedDict):
    query: str
    expectedTool: str


ToolSelectionTestCase: TypeAlias = _SnakeCaseToolSelectionTestCase | _CamelCaseToolSelectionTestCase


# ── Evaluators ───────────────────────────────────────────────────────


class _CodeFunctionConfigOptional(TypedDict, total=False):
    """Optional code evaluator configuration keys."""

    function_name: Literal["score"]


class CodeFunctionConfig(_CodeFunctionConfigOptional):
    """Prompt-experiment function source executed in the platform sandbox.

    Define ``score(row)`` and return a finite number or ``{score, reason?}``.
    Source is limited to 64 KiB of UTF-8. No imports, network, filesystem,
    subprocesses, or provider credentials are available. For Agent Gym, use the
    typed ``CodeFunction`` evaluator instead. Version-3 rows contain only ``id``,
    ``input_variables`` (original named values), ``expected``, and ``predicted``.
    Python uses dictionary keys, not attribute access.
    Execution errors fail evaluation instead of becoming low quality scores.
    """

    language: Literal["python", "javascript"]
    source: str


class _CodeFunctionTestRowOptional(TypedDict, total=False):
    """Optional fields in an explicit function-test sample."""

    id: str | int


class CodeFunctionTestRow(_CodeFunctionTestRowOptional):
    """Explicit named inputs, reference output, and sample model output."""

    input_variables: dict[str, Any]
    expected: str
    predicted: str


class _AgentGymCodeFunctionTestRowOptional(TypedDict, total=False):
    """Optional fields in an Agent Gym function-test sample."""

    id: str | int
    expected_output: Any
    expected_behavior: str | None


class AgentGymCodeFunctionTestRow(_AgentGymCodeFunctionTestRowOptional):
    """Agent Gym sample row: case inputs and a submitted output as native JSON values.

    ``expected_output`` and ``expected_behavior`` default to ``None``, as in a case
    without them.
    """

    inputs: dict[str, Any]
    output: Any


CodeFunctionRowContract = Literal["experiment", "agent_gym"]


class TargetedEvaluatorConfig(TypedDict, total=False):
    """``config`` of an ``exactMatch``, ``containsText``, ``semanticSimilarity`` or ``aiJudge``.

    ``field`` is a dotted output path such as ``answer`` or ``user.name``; omit it to
    score the whole response. ``instructions`` is optional AI Judge guidance added to
    the built-in equivalence rubric and is rejected for the other types. When
    ``schema_definition`` holds the output schema, the server also checks that the
    field exists and suits the method; without it only the path syntax is checked.
    """

    field: str | None
    instructions: str | None
    schema_definition: dict[str, Any] | None


class _EvaluatorOptional(TypedDict, total=False):
    """Evaluator keys that older API deployments omit."""

    # Disabled evaluators keep their configuration but are not run or scored.
    enabled: bool


class Evaluator(_EvaluatorOptional):
    """Evaluator configuration record."""

    id: str
    experimentId: str
    name: str
    description: str | None
    type: EvaluatorType
    scaleMin: float
    scaleMax: float
    weight: float
    config: dict[str, Any] | None
    createdAt: str
    updatedAt: str


class EvaluatorList(TypedDict):
    """Paginated list of evaluators."""

    data: list[Evaluator]


# ── Iterations ───────────────────────────────────────────────────────


class _IterationOptional(TypedDict, total=False):
    """Optional iteration keys.

    Carved into a ``total=False`` base so the optionality is recorded in
    ``__required_keys__`` / ``__optional_keys__`` at runtime — using
    ``NotRequired`` directly on the merged class is invisible to TypedDict
    metaclass introspection under ``from __future__ import annotations``
    (the annotation is stored as a forward-reference string).
    """

    # Mean target-model prediction latency for this iteration (ms),
    # averaged across train + eval predictions. Excludes retries,
    # rate-limit backoff, and failed attempts. The API omits this key
    # on iterations completed before per-prediction latency tracking
    # shipped.
    avgPredictionLatencyMs: int | None

    # Tool-selection only: the optimized description for each tool in this
    # iteration, keyed by tool name. The API returns null or omits the field
    # for other task types and historical iterations.
    toolDescriptions: dict[str, str] | None

    # Tool-selection only: the system prompt used for selection in this
    # iteration after evaluation-only guardrails have been removed. It is null
    # or omitted unless system-prompt optimization is enabled.
    selectionSystemPrompt: str | None


class Iteration(_IterationOptional):
    """Experiment iteration record.

    All keys below are populated by every iteration response. The
    Task-specific and historically unavailable keys are inherited from
    ``_IterationOptional`` so callers can safely handle payloads that omit
    them.
    """

    id: int
    experimentId: str
    iterationNumber: int
    prompt: str
    promptTokens: int | None
    overallNormalizedScore: float
    evalNormalizedScore: float | None
    schemaSnapshot: Any
    createdAt: str
    updatedAt: str


class IterationScore(TypedDict):
    """Per-evaluator score for an iteration."""

    iterationId: int
    score: float
    rawScore: float
    evaluatorId: str
    evaluatorName: str
    evaluatorDescription: str | None
    evaluatorType: EvaluatorType


class IterationWithScores(Iteration, total=False):
    """Iteration with optional evaluator score breakdown."""

    scores: list[IterationScore]


class IterationList(TypedDict):
    """Paginated list of iterations."""

    data: list[Iteration]


class ExperimentCaseResult(TypedDict, total=False):
    """One case's input, expected output, prediction, usage diagnostics and scores."""

    id: str
    idx: int | None
    variables: dict[str, str]
    expected: str
    prediction: str | None
    predictionAdditional: dict[str, Any] | None
    latencyMs: int | None
    score: float | None
    evaluatorScores: list[dict[str, Any]]
    split: Literal["train", "eval"]


class ExperimentEvaluatorScore(TypedDict):
    """Aggregate evaluator score returned with a case-result page."""

    score: float | None
    rawScore: float | None
    evaluatorId: str
    evaluatorName: str
    evaluatorDescription: str | None
    evaluatorType: EvaluatorType


class ExperimentCasePage(TypedDict):
    """A bounded page of experiment case results and full-dataset counts."""

    data: list[ExperimentCaseResult]
    iterationScores: list[ExperimentEvaluatorScore]
    nextCursor: str | None
    total: int
    totalDatasetCaseCount: int
    trainDatasetCaseCount: int


# ── Deployments ──────────────────────────────────────────────────────


class Deployment(TypedDict):
    """Active deployment linking a component to an experiment."""

    aiComponentId: str
    experimentId: str
    experiment: Experiment


class PromptMessage(TypedDict):
    """A single message in a prompt template."""

    role: PromptMessageRole
    content: str


class DeployedPrompt(TypedDict):
    """Deployed prompt with metadata from the best iteration."""

    prompt: str
    promptMessages: list[PromptMessage]
    promptFormat: PromptFormat
    model: str
    provider: ModelProvider
    componentId: str
    componentName: str | None
    experimentId: str
    iterationId: int
    score: float
    schemaSnapshot: Any


class DeploymentCreated(TypedDict):
    """Response after deploying an experiment."""

    aiComponentId: str
    experimentId: str


# ── Traces ───────────────────────────────────────────────────────────


class TraceListItem(TypedDict):
    """Summary trace item in list responses."""

    id: str
    traceId: str
    name: str | None
    status: str
    durationMs: int | None
    totalTokens: int | None
    totalCostUsd: float | None
    startTime: str
    componentName: str | None


class TraceList(TypedDict):
    """Paginated list of traces."""

    traces: list[TraceListItem]
    total: int


class SpanEvent(TypedDict):
    """OTel span event (message, tool call, etc.)."""

    id: int
    spanDbId: str
    name: str
    timestamp: str
    body: Any


class Span(TypedDict):
    """Trace span representing a single operation."""

    id: str
    spanId: str
    traceId: str
    traceDbId: str
    parentSpanId: str | None
    name: str
    kind: str
    startTime: str
    endTime: str | None
    durationMs: int | None
    status: str
    statusMessage: str | None
    input: str | None
    output: str | None
    metadata: Any
    model: str | None
    provider: str | None
    inputTokens: int | None
    outputTokens: int | None
    totalTokens: int | None
    costUsd: float | None
    modelParameters: Any
    createdAt: str
    events: list[SpanEvent]


class Trace(TypedDict):
    """Full trace with all spans and events."""

    id: str
    traceId: str
    workspaceId: str
    aiComponentId: str | None
    name: str | None
    sessionId: str | None
    userId: str | None
    metadata: Any
    startTime: str
    endTime: str | None
    durationMs: int | None
    totalTokens: int | None
    totalCostUsd: float | None
    status: str
    tags: list[str]
    createdAt: str
    spans: list[Span]


class TracingStats(TypedDict):
    """Aggregated tracing statistics."""

    totalTraces: int
    totalTokens: int
    totalCostUsd: float
    errorRate: float


class TraceArtifact(TypedDict):
    """Artifact referenced from a trace or uploaded explicitly."""

    id: str
    aiApplicationId: str
    traceDbId: str | None
    spanDbId: str | None
    traceId: str | None
    spanId: str | None
    sourcePath: str
    sourceField: str
    source: str
    name: NotRequired[str | None]
    mimeType: str
    sizeBytes: int
    sha256: str
    storageProvider: str
    storageKey: str | None
    preview: str | None
    createdAt: str
    uri: str


class TraceArtifactList(TypedDict):
    """List response for trace artifacts."""

    data: list[TraceArtifact]


# ── Datasets ────────────────────────────────────────────────────────

JSONValue: TypeAlias = str | int | float | bool | None | list["JSONValue"] | dict[str, "JSONValue"]


class DatasetCase(TypedDict):
    """Canonical JSON case whose payloads may contain Promptic resource URIs."""

    id: int
    datasetId: str
    idx: int | None
    inputPayload: dict[str, JSONValue]
    expectedPayload: JSONValue
    split: SplitType | None
    metadata: dict[str, JSONValue]
    createdAt: str
    updatedAt: str


class DatasetCaseCreateRequired(TypedDict):
    """Required fields for a canonical dataset case."""

    inputPayload: dict[str, JSONValue]


class DatasetCaseCreate(DatasetCaseCreateRequired, total=False):
    """Fields accepted when creating a canonical dataset case."""

    idx: int | None
    expectedPayload: JSONValue
    split: SplitType | None
    metadata: dict[str, JSONValue]


class DatasetCaseUpdate(TypedDict, total=False):
    """Fields accepted when updating a canonical dataset case."""

    idx: int | None
    inputPayload: dict[str, JSONValue]
    expectedPayload: JSONValue
    split: SplitType | None
    metadata: dict[str, JSONValue]


class DatasetCaseList(TypedDict):
    """List of canonical dataset cases."""

    data: list[DatasetCase]


class Dataset(TypedDict):
    """AI component-owned dataset record."""

    id: str
    name: str
    description: str | None
    aiComponentId: str
    aiApplicationId: str
    caseCount: int
    createdAt: str
    updatedAt: str


class DatasetWithCases(Dataset):
    """Dataset with its canonical cases."""

    cases: list[DatasetCase]


class DatasetList(TypedDict):
    """List of datasets."""

    data: list[Dataset]
