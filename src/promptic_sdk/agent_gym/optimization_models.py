"""Typed models for Auto Engineer optimization runs and execution environments.

Responses are plain JSON dictionaries typed with ``TypedDict``: fields added by newer servers
are kept, and ``Literal`` value sets describe the values known when this SDK was released.
Treat unknown statuses, stop reasons, or failure codes as opaque strings.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from promptic_sdk.agent_gym.submissions import require_uuid

OptimizationRunStatus = Literal["queued", "running", "succeeded", "failed", "stopped"]
TERMINAL_OPTIMIZATION_RUN_STATUSES = frozenset({"succeeded", "failed", "stopped"})
# ``iterations_completed``: the run finished every planned iteration. Runs that finished before
# the server reported it carry ``budget_exhausted`` for the same outcome.
OptimizationRunStopReason = Literal[
    "iterations_completed",
    "budget_exhausted",
    "target_score_reached",
    "no_improvement",
    "no_scoreable_winners",
    "user_requested",
    "cleanup_failed",
    "spend_budget_exhausted",
]
ActivityCaptureStatus = Literal["collecting", "complete", "incomplete"]
ExecutionEnvironmentScope = Literal["ai_application", "organization"]
ModelCredentialMode = Literal["platform", "byok"]

_CONFIG_FIELDS = (
    "max_generations",
    "variants_per_generation",
    "winners_per_generation",
    "target_score",
    "min_improvement",
    "seed_bundle_refs",
    "execution_environment_version_id",
    "execution_model",
    "directive",
    "objective",
    "max_spend_cents",
)


def _optional_int(value: Any, name: str, minimum: int, maximum: int | None = None) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or (maximum is not None and value > maximum):
        bounds = f"between {minimum} and {maximum}" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be {bounds}")


def _optional_fraction(value: Any, name: str) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number")
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be between 0 and 1")


def _optional_text(value: Any, name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{name} must be a string")
    return value.strip() or None


@dataclass(frozen=True)
class VariantReference:
    """An existing variant identified by its leaderboard name and version."""

    name: str
    version: str

    def __post_init__(self) -> None:
        """Require non-empty identity strings."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("variant name must be a non-empty string")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("variant version must be a non-empty string")
        object.__setattr__(self, "name", self.name.strip())
        object.__setattr__(self, "version", self.version.strip())

    @classmethod
    def parse(cls, value: str) -> VariantReference:
        """Parse ``name@version``, the notation the CLI uses."""
        name, separator, version = value.rpartition("@")
        if not separator:
            raise ValueError("variant reference must use name@version syntax")
        return cls(name, version)

    def as_request(self) -> dict[str, str]:
        """Serialize to the API's ``{name, version}`` shape."""
        return {"name": self.name, "version": self.version}


@dataclass(frozen=True)
class OptimizationRunConfig:
    """Settings of an Auto Engineer optimization run.

    Every field is optional. Unset fields are not sent, so the platform applies its defaults
    (3 iterations, 3 variants per iteration, ``min(2, variants_per_generation)`` winners, the
    AI Application's default execution environment, and no spending budget).

    Attributes:
        max_generations: Iterations (API: generations) to run, 1-10.
        variants_per_generation: Variants the Auto Engineer designs per iteration, 1-8.
        winners_per_generation: Winners carried into the next iteration; at most
            ``variants_per_generation``.
        target_score: Stop once the best combined score reaches this value (0-1).
        min_improvement: How much an iteration must beat the previous best by (0-1).
        seed_bundle_refs: Existing variants to start from instead of from scratch.
        execution_environment_version_id: Published execution environment version to pin.
        execution_model: Preferred variant model ID, allowed by the execution environment.
        directive: Instructions every variant in the run follows.
        objective: What the output should optimize for.
        max_spend_cents: Hard spending budget in cents of the billing currency. It must be at
            least the estimate's ``minimumBudgetCents``.
    """

    max_generations: int | None = None
    variants_per_generation: int | None = None
    winners_per_generation: int | None = None
    target_score: float | None = None
    min_improvement: float | None = None
    seed_bundle_refs: Sequence[VariantReference | Mapping[str, str]] = field(default=())
    execution_environment_version_id: str | None = None
    execution_model: str | None = None
    directive: str | None = None
    objective: str | None = None
    max_spend_cents: int | None = None

    def __post_init__(self) -> None:
        """Normalize references and reject values of the wrong type or range."""
        _optional_int(self.max_generations, "max_generations", 1, 10)
        _optional_int(self.variants_per_generation, "variants_per_generation", 1, 8)
        _optional_int(self.winners_per_generation, "winners_per_generation", 1, 8)
        if (
            self.winners_per_generation is not None
            and self.variants_per_generation is not None
            and self.winners_per_generation > self.variants_per_generation
        ):
            raise ValueError("winners_per_generation cannot exceed variants_per_generation")
        _optional_fraction(self.target_score, "target_score")
        _optional_fraction(self.min_improvement, "min_improvement")
        _optional_int(self.max_spend_cents, "max_spend_cents", 1)
        if self.execution_environment_version_id is not None:
            require_uuid(self.execution_environment_version_id, "execution_environment_version_id")
        if isinstance(self.seed_bundle_refs, str | Mapping):
            raise ValueError("seed_bundle_refs must be a sequence of variant references")
        refs = tuple(
            ref
            if isinstance(ref, VariantReference)
            else VariantReference(ref["name"], ref["version"])
            for ref in self.seed_bundle_refs
        )
        object.__setattr__(self, "seed_bundle_refs", refs)
        for name in ("execution_model", "directive", "objective"):
            object.__setattr__(self, name, _optional_text(getattr(self, name), name))

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> OptimizationRunConfig:
        """Build settings from a run's ``config``, ignoring keys this SDK does not know."""
        values = {key: config[key] for key in _CONFIG_FIELDS if config.get(key) is not None}
        return cls(**values)

    def as_request(self) -> dict[str, Any]:
        """Serialize only the settings that were set."""
        body: dict[str, Any] = {}
        for name in _CONFIG_FIELDS:
            value = getattr(self, name)
            if name == "seed_bundle_refs":
                if value:
                    body[name] = [ref.as_request() for ref in value]
            elif value is not None:
                body[name] = value
        return body


class OptimizationRunError(TypedDict):
    """Mapped failure of a run: a stable code and a user-facing message."""

    code: str
    message: str


class OptimizationRunVariantScore(TypedDict, total=False):
    """Score snapshot of one variant on the run's benchmark version."""

    bundle_name: str
    bundle_version: str
    combined_score: float | None
    mean_eval_score: float | None
    success_rate: float | None
    mean_latency_ms: float | None
    n_observations: int


class OptimizationRunGeneration(TypedDict, total=False):
    """One finished iteration (API: generation) of a run."""

    index: int
    run_id: str
    bundle_refs: list[dict[str, Any]]
    leaderboard: list[OptimizationRunVariantScore]
    winners: list[OptimizationRunVariantScore]
    improved: bool


class OptimizationRunEnvironmentPin(TypedDict, total=False):
    """Execution environment version a run is pinned to."""

    id: str
    name: str
    version: int


class OptimizationRunState(TypedDict, total=False):
    """Progress snapshot of a run.

    ``best`` is the best scored variant so far, ``None`` before the first score.
    ``stop_requested`` stays ``True`` on a ``running`` run until active work has stopped.
    """

    generations: list[OptimizationRunGeneration]
    best: OptimizationRunVariantScore | None
    stop_reason: OptimizationRunStopReason | None
    stop_requested: bool
    judge_models: list[str]
    execution_environment: OptimizationRunEnvironmentPin | None


class OptimizationRun(TypedDict, total=False):
    """An Auto Engineer optimization run (API object: gym loop).

    ``datasetId`` is the benchmark ID and ``revisionId`` the published benchmark version the
    run is pinned to. ``datasetName`` is included by list responses only.
    """

    id: str
    aiApplicationId: str
    datasetId: str
    datasetName: str
    revisionId: str
    name: str | None
    status: OptimizationRunStatus
    config: dict[str, Any]
    state: OptimizationRunState
    error: OptimizationRunError | None
    createdAt: str
    startedAt: str | None
    finishedAt: str | None
    updatedAt: str


class OptimizationRunEvent(TypedDict, total=False):
    """One activity-trail event. ``payload`` depends on ``eventType``.

    The activity trail is informational; scores, winners, and billing never derive from it.
    """

    seq: int
    eventId: str
    sourceId: str | None
    loopId: str
    eventType: str
    payload: dict[str, Any]
    createdAt: str


class OptimizationRunLeaderboardEntry(TypedDict, total=False):
    """A benchmark leaderboard row returned with run details."""

    bundleId: str
    externalOrigin: Any
    bundleName: str
    bundleVersion: str
    overallScore: float | None
    successRate: float | None
    nObservations: int


class OptimizationRunBenchmarkProgress(TypedDict, total=False):
    """Progress of the run's latest benchmark evaluation."""

    runId: str
    status: str
    scoringStatus: str
    bundleCount: int
    totalPredictionCount: int
    completedPredictionCount: int
    successfulPredictionCount: int
    failedPredictionCount: int
    runningPredictionCount: int
    totalScoreResultCount: int
    completedScoreResultCount: int


class OptimizationRunCost(TypedDict, total=False):
    """Cost of a run so far, in USD, split into engineering and scoring."""

    totalUsd: float
    engineerUsd: float
    scoringUsd: float


class OptimizationRunBudget(TypedDict, total=False):
    """Spending budget of a run. ``chargedCents`` is ``None`` without a billing record."""

    maximumCents: int
    chargedCents: int | None
    currency: str


class OptimizationRunDetails(TypedDict, total=False):
    """A run with events and, unless only events were requested, its summary fields.

    ``hasMoreEvents`` is ``True`` when the returned event page was full; request the next page
    with ``events_after`` set to the last event's ``seq``.
    """

    loop: OptimizationRun
    events: list[OptimizationRunEvent]
    hasMoreEvents: bool
    taskLeaderboard: list[OptimizationRunLeaderboardEntry] | None
    benchmarkProgress: OptimizationRunBenchmarkProgress | None
    cost: OptimizationRunCost
    budget: OptimizationRunBudget | None


class OptimizationRunActivityPage(TypedDict, total=False):
    """One page of a run's activity trail.

    ``cursor`` is the newest returned event's position (pass it as ``after``); ``before`` the
    oldest (pass it as ``before``). ``hasMore`` reports more events in the paging direction.
    """

    loop: OptimizationRun
    events: list[OptimizationRunEvent]
    cursor: int
    before: int | None
    hasMore: bool
    captureStatus: ActivityCaptureStatus


class OptimizationRunEstimate(TypedDict, total=False):
    """Non-binding cost preview of a run, in cents of the billing currency.

    ``maximumCents`` is the worst case, reserved at start when the run has no spending budget.
    ``minimumBudgetCents`` is the smallest accepted ``max_spend_cents``. Variant model calls are
    not included; they are approved and billed per call.
    """

    currency: str
    minimumCents: int
    probableCents: int
    engineeringCents: int
    sandboxComputeCents: int
    maximumCents: int
    prompticCredits: float
    minimumBudgetCents: int


class ExecutionEnvironmentRuntime(TypedDict, total=False):
    """Resource limits of an execution environment."""

    maxDurationSeconds: int
    memoryMiB: int


class ExecutionEnvironmentModels(TypedDict, total=False):
    """Model policy. Empty ``allowedProviders`` or ``allowedIds`` allow all.

    ``credentialModes`` lists the allowed model credentials: ``platform`` (Promptic-managed)
    and ``byok`` (the organization's own provider keys).
    """

    allowedProviders: list[str]
    allowedIds: list[str]
    allowedRegions: list[str]
    credentialModes: list[ModelCredentialMode]
    maxCallsPerCase: int | None
    maxOutputTokensPerCall: int | None


class ExecutionEnvironmentVariable(TypedDict, total=False):
    """A variable name and who may read it. Values are never returned."""

    name: str
    availableTo: list[str]


class ExecutionEnvironmentRoute(TypedDict, total=False):
    """An allowed outbound network route."""

    name: str
    host: str
    pathPrefix: str
    methods: list[str]
    hasCredential: bool


class ExecutionEnvironmentNetwork(TypedDict, total=False):
    """Network policy of an execution environment."""

    maxRequestsPerCase: int | None
    routes: list[ExecutionEnvironmentRoute]


class ExecutionEnvironment(TypedDict, total=False):
    """A published execution environment version.

    Pass ``versionId`` as ``OptimizationRunConfig.execution_environment_version_id``.
    ``isLatest`` is ``False`` only for an older version the AI Application's default is still
    pinned to; that environment is then listed twice, latest version first.
    """

    id: str
    name: str
    scope: ExecutionEnvironmentScope
    versionId: str
    version: int
    isLatest: bool
    isDefault: bool
    runtime: ExecutionEnvironmentRuntime
    models: ExecutionEnvironmentModels
    variables: list[ExecutionEnvironmentVariable]
    network: ExecutionEnvironmentNetwork


class ExecutionEnvironmentList(TypedDict, total=False):
    """Execution environments available to the AI Application, most recently created first.

    ``defaultVersionId`` is the version a run started without an explicit version is pinned to.
    It is ``None`` when no default is configured (such runs use no environment) or, with
    ``defaultUnavailable`` set, when the configured default was revoked or is gone: runs that
    rely on the default are then refused until another default is selected in the dashboard.
    """

    environments: list[ExecutionEnvironment]
    defaultVersionId: str | None
    defaultUnavailable: bool
