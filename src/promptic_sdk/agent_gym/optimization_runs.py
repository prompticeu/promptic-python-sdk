"""Sync and async Auto Engineer optimization-run APIs."""

from __future__ import annotations

import asyncio
import builtins
import inspect
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

from promptic_sdk.agent_gym._http import AgentGymAPIError, RequestSpec
from promptic_sdk.agent_gym.optimization_models import (
    TERMINAL_OPTIMIZATION_RUN_STATUSES,
    ExecutionEnvironmentList,
    OptimizationRun,
    OptimizationRunActivityPage,
    OptimizationRunConfig,
    OptimizationRunDetails,
    OptimizationRunEstimate,
    OptimizationRunEvent,
    VariantReference,
)
from promptic_sdk.agent_gym.submissions import require_uuid

if TYPE_CHECKING:
    from promptic_sdk.agent_gym.client import AgentGymClient, AsyncAgentGymClient

# Platform defaults applied when a run is started without these settings.
DEFAULT_MAX_GENERATIONS = 3
DEFAULT_VARIANTS_PER_GENERATION = 3
# Larger than any event position (event positions are 64-bit): returns a run without events.
_NO_EVENTS_AFTER = 2**53 - 1

OptimizationRunUpdateCallback = Callable[[OptimizationRun, list[OptimizationRunEvent]], Any]


def _validate_wait(max_wait: float, poll_interval: float) -> None:
    from promptic_sdk.agent_gym.client import _validate_wait as validate

    validate(max_wait, poll_interval)


def _cursor(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return value


def estimate_request(benchmark_id: str, config: OptimizationRunConfig | None) -> RequestSpec:
    """Build a cost-estimate request for the given iterations and variants."""
    require_uuid(benchmark_id, "benchmark_id")
    settings = config or OptimizationRunConfig()
    return RequestSpec(
        "GET",
        "/gym-loops/estimate",
        params={
            "datasetId": benchmark_id,
            "max_generations": settings.max_generations or DEFAULT_MAX_GENERATIONS,
            "variants_per_generation": (
                settings.variants_per_generation or DEFAULT_VARIANTS_PER_GENERATION
            ),
        },
    )


def start_request(benchmark_id: str, config: OptimizationRunConfig | None) -> RequestSpec:
    """Build a start request that sends only the settings that were set."""
    require_uuid(benchmark_id, "benchmark_id")
    body: dict[str, Any] = {"datasetId": benchmark_id}
    if config is not None and (settings := config.as_request()):
        body["config"] = settings
    return RequestSpec("POST", "/gym-loops", json=body)


def details_request(run_id: str, *, events_after: int | None, events_only: bool) -> RequestSpec:
    """Build a run-details request."""
    require_uuid(run_id, "run_id")
    params: dict[str, Any] = {}
    after = _cursor(events_after, "events_after")
    if after is not None:
        params["after"] = after
    if events_only:
        params["eventsOnly"] = "1"
    return RequestSpec("GET", f"/gym-loops/{run_id}", params=params or None)


def activity_request(run_id: str, *, after: int | None, before: int | None) -> RequestSpec:
    """Build one activity-page request."""
    require_uuid(run_id, "run_id")
    after = _cursor(after, "after")
    before = _cursor(before, "before")
    if after is not None and before is not None:
        raise ValueError("pass either after or before, not both")
    params: dict[str, Any] = {}
    if after is not None:
        params["after"] = after
    if before is not None:
        params["before"] = before
    return RequestSpec("GET", f"/gym-loops/{run_id}/activity", params=params or None)


def export_request(run_id: str, variant: str | None) -> RequestSpec:
    """Build a variant-code export request."""
    require_uuid(run_id, "run_id")
    if variant is not None and (not isinstance(variant, str) or not variant.strip()):
        raise ValueError("variant must be a non-empty variant name")
    return RequestSpec(
        "GET",
        f"/gym-loops/{run_id}/export",
        params={"variant": variant.strip()} if variant is not None else None,
    )


def stop_request(run_id: str) -> RequestSpec:
    """Build a stop request."""
    require_uuid(run_id, "run_id")
    return RequestSpec("POST", f"/gym-loops/{run_id}/stop", json={})


def environments_request() -> RequestSpec:
    """Build an execution-environment listing request."""
    return RequestSpec("GET", "/execution-environments")


# What "Continue from this run" in the dashboard carries over. Instructions, winners, stop
# thresholds and earlier starting variants are not; the starting variant becomes the best one.
_CONTINUED_FIELDS = (
    "max_generations",
    "variants_per_generation",
    "execution_model",
    "max_spend_cents",
)


def _best_variant(run: OptimizationRun) -> VariantReference:
    best = (run.get("state") or {}).get("best") or {}
    name, version = best.get("bundle_name"), best.get("bundle_version")
    if not name or not version:
        raise ValueError(
            f"Optimization run {run.get('id')} has no best variant to continue from yet"
        )
    return VariantReference(name, version)


def _pinned_version(run: OptimizationRun) -> str | None:
    pinned = (run.get("config") or {}).get("execution_environment_version_id")
    return pinned if isinstance(pinned, str) and pinned else None


def _current_version(pinned: str | None, environments: ExecutionEnvironmentList | None) -> bool:
    """Whether a pinned version is still its environment's latest usable published version."""
    return bool(pinned) and any(
        environment.get("versionId") == pinned and environment.get("isLatest") is True
        for environment in (environments or {}).get("environments") or []
    )


def continuation_config(
    run: OptimizationRun,
    config: OptimizationRunConfig | None = None,
    environments: ExecutionEnvironmentList | None = None,
) -> OptimizationRunConfig:
    """Settings for a new run that starts from ``run``'s best variant.

    With ``config``, those settings are used and only ``seed_bundle_refs`` is replaced. Without
    it, the defaults match the dashboard's "Continue from this run": ``max_generations``,
    ``variants_per_generation``, ``execution_model`` and ``max_spend_cents`` are carried over.
    The pinned execution environment version is kept only while it is still its environment's
    latest version in ``environments``; otherwise the AI Application's default applies.
    """
    seed = _best_variant(run)
    if config is None:
        previous = run.get("config") or {}
        values = {key: previous[key] for key in _CONTINUED_FIELDS if previous.get(key) is not None}
        pinned = _pinned_version(run)
        if _current_version(pinned, environments):
            values["execution_environment_version_id"] = pinned
        config = OptimizationRunConfig(**values)
    return replace(config, seed_bundle_refs=(seed,))


def _environments_or_none(error: AgentGymAPIError) -> None:
    # A platform without the listing endpoint cannot confirm the pin: use the default.
    if error.status_code != 404:
        raise error


def _new_events(
    details: OptimizationRunDetails, cursor: int | None
) -> tuple[list[OptimizationRunEvent], int | None]:
    events = list(details.get("events") or [])
    for event in events:
        seq = event.get("seq")
        if isinstance(seq, int) and (cursor is None or seq > cursor):
            cursor = seq
    return events, cursor


def _timeout(run_id: str, max_wait: float, run: OptimizationRun) -> TimeoutError:
    stopping = " (stop requested)" if (run.get("state") or {}).get("stop_requested") else ""
    return TimeoutError(
        f"Optimization run {run_id} did not finish within {max_wait}s "
        f"(last status: {run.get('status')}{stopping})"
    )


class AgentGymOptimizationRuns:
    """Synchronous Auto Engineer optimization runs. Runs are billed."""

    def __init__(self, client: AgentGymClient) -> None:
        """Bind optimization-run operations to a client."""
        self._client = client

    def _request(self, spec: RequestSpec) -> Any:
        return self._client._transport.request(spec)  # noqa: SLF001

    def estimate(
        self, benchmark_id: str, config: OptimizationRunConfig | None = None
    ) -> OptimizationRunEstimate | None:
        """Preview a run's cost without reserving anything.

        Only ``max_generations`` and ``variants_per_generation`` affect the estimate. Returns
        ``None`` when no usage charges apply.
        """
        return self._request(estimate_request(benchmark_id, config))["estimate"]

    def start(
        self, benchmark_id: str, config: OptimizationRunConfig | None = None
    ) -> OptimizationRun:
        """Start a billed optimization run on the benchmark's active published version."""
        return self._request(start_request(benchmark_id, config))["loop"]

    def continue_from(
        self, run: str | OptimizationRun, config: OptimizationRunConfig | None = None
    ) -> OptimizationRun:
        """Start a new billed run from a previous run's best variant.

        With ``config``, only its ``seed_bundle_refs`` are replaced by the best variant. Without
        it, the settings of :meth:`continuation_config` are used, as in the dashboard.
        """
        previous = self.get_run(run) if isinstance(run, str) else run
        settings = config or self.continuation_config(previous)
        return self.start(previous["datasetId"], continuation_config(previous, settings))

    def continuation_config(self, run: str | OptimizationRun) -> OptimizationRunConfig:
        """Default settings for continuing from ``run``, matching the dashboard.

        Carries over ``max_generations``, ``variants_per_generation``, ``execution_model`` and
        ``max_spend_cents`` (review the budget: the new run is billed separately), and starts
        from the run's best variant. Directive, objective, winners and stop thresholds are not
        carried over. The pinned execution environment version is kept only while it is still
        the environment's latest published version; otherwise the AI Application's default
        environment applies.
        """
        previous = self.get_run(run) if isinstance(run, str) else run
        environments: ExecutionEnvironmentList | None = None
        if _pinned_version(previous):
            try:
                environments = self._client.list_execution_environments()
            except AgentGymAPIError as error:
                _environments_or_none(error)
        return continuation_config(previous, None, environments)

    def list(self) -> builtins.list[OptimizationRun]:
        """List the AI Application's optimization runs, newest first."""
        return self._request(RequestSpec("GET", "/gym-loops"))["loops"]

    def get(
        self,
        run_id: str,
        *,
        events_after: int | None = None,
        events_only: bool = False,
    ) -> OptimizationRunDetails:
        """Read a run with its events, leaderboard, benchmark progress, cost, and budget.

        Pass ``events_after`` (an event ``seq``) for newer events only, and ``events_only`` to
        skip the summary fields.
        """
        return self._request(
            details_request(run_id, events_after=events_after, events_only=events_only)
        )

    def get_run(self, run_id: str) -> OptimizationRun:
        """Read only the run object, without events or summary fields."""
        return self.get(run_id, events_after=_NO_EVENTS_AFTER, events_only=True)["loop"]

    def stop(self, run_id: str) -> OptimizationRun:
        """Stop a run. A running run stays ``running`` with ``stop_requested`` until it ends."""
        return self._request(stop_request(run_id))["loop"]

    def wait(
        self,
        run_id: str,
        *,
        max_wait: float = 6 * 3600,
        poll_interval: float = 10,
        on_update: OptimizationRunUpdateCallback | None = None,
        events_after: int | None = None,
    ) -> OptimizationRun:
        """Poll until the run is ``succeeded``, ``failed``, or ``stopped``.

        ``on_update(run, new_events)`` is called after every poll. Events are delivered from
        the start of the run, or after ``events_after``. Raises ``TimeoutError`` when the run
        is still active after ``max_wait`` seconds; the run keeps going.
        """
        _validate_wait(max_wait, poll_interval)
        deadline = time.monotonic() + max_wait
        cursor = _cursor(events_after, "events_after")
        while True:
            if on_update is None:
                run = self.get_run(run_id)
            else:
                while True:
                    details = self.get(run_id, events_after=cursor, events_only=True)
                    events, cursor = _new_events(details, cursor)
                    run = details["loop"]
                    on_update(run, events)
                    if not details.get("hasMoreEvents") or not events:
                        break
            if run.get("status") in TERMINAL_OPTIMIZATION_RUN_STATUSES:
                return run
            if time.monotonic() >= deadline:
                raise _timeout(run_id, max_wait, run)
            time.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))

    def export_variant_code(self, run_id: str, *, variant: str | None = None) -> str:
        """Return a variant's code as Python source; by default the run's winner.

        Only variants the Auto Engineer created in this run can be exported.
        """
        return self._client._transport.request_text(export_request(run_id, variant))  # noqa: SLF001

    def get_activity(
        self, run_id: str, *, after: int | None = None, before: int | None = None
    ) -> OptimizationRunActivityPage:
        """Get one activity page: the latest without a cursor, else newer or older events."""
        return self._request(activity_request(run_id, after=after, before=before))

    def iter_activity(self, run_id: str, *, after: int = 0) -> Iterator[OptimizationRunEvent]:
        """Iterate the activity recorded so far, oldest first, without waiting for more."""
        cursor: int = after
        while True:
            page = self.get_activity(run_id, after=cursor)
            yield from page.get("events") or []
            next_cursor = page.get("cursor", cursor)
            if not page.get("hasMore") or next_cursor <= cursor:
                return
            cursor = next_cursor


class AsyncAgentGymOptimizationRuns:
    """Asynchronous Auto Engineer optimization runs. Runs are billed."""

    def __init__(self, client: AsyncAgentGymClient) -> None:
        """Bind optimization-run operations to an async client."""
        self._client = client

    async def _request(self, spec: RequestSpec) -> Any:
        return await self._client._transport.request(spec)  # noqa: SLF001

    async def estimate(
        self, benchmark_id: str, config: OptimizationRunConfig | None = None
    ) -> OptimizationRunEstimate | None:
        """Preview a run's cost; ``None`` when no usage charges apply."""
        return (await self._request(estimate_request(benchmark_id, config)))["estimate"]

    async def start(
        self, benchmark_id: str, config: OptimizationRunConfig | None = None
    ) -> OptimizationRun:
        """Start a billed optimization run on the benchmark's active published version."""
        return (await self._request(start_request(benchmark_id, config)))["loop"]

    async def continue_from(
        self, run: str | OptimizationRun, config: OptimizationRunConfig | None = None
    ) -> OptimizationRun:
        """Start a new billed run from a previous run's best variant.

        With ``config``, only its ``seed_bundle_refs`` are replaced by the best variant. Without
        it, the settings of :meth:`continuation_config` are used, as in the dashboard.
        """
        previous = await self.get_run(run) if isinstance(run, str) else run
        settings = config or await self.continuation_config(previous)
        return await self.start(previous["datasetId"], continuation_config(previous, settings))

    async def continuation_config(self, run: str | OptimizationRun) -> OptimizationRunConfig:
        """Default settings for continuing from ``run``, matching the dashboard."""
        previous = await self.get_run(run) if isinstance(run, str) else run
        environments: ExecutionEnvironmentList | None = None
        if _pinned_version(previous):
            try:
                environments = await self._client.list_execution_environments()
            except AgentGymAPIError as error:
                _environments_or_none(error)
        return continuation_config(previous, None, environments)

    async def list(self) -> builtins.list[OptimizationRun]:
        """List the AI Application's optimization runs, newest first."""
        return (await self._request(RequestSpec("GET", "/gym-loops")))["loops"]

    async def get(
        self,
        run_id: str,
        *,
        events_after: int | None = None,
        events_only: bool = False,
    ) -> OptimizationRunDetails:
        """Read a run with its events and summary fields."""
        return await self._request(
            details_request(run_id, events_after=events_after, events_only=events_only)
        )

    async def get_run(self, run_id: str) -> OptimizationRun:
        """Read only the run object, without events or summary fields."""
        details = await self.get(run_id, events_after=_NO_EVENTS_AFTER, events_only=True)
        return details["loop"]

    async def stop(self, run_id: str) -> OptimizationRun:
        """Stop a run. A running run stays ``running`` with ``stop_requested`` until it ends."""
        return (await self._request(stop_request(run_id)))["loop"]

    async def wait(
        self,
        run_id: str,
        *,
        max_wait: float = 6 * 3600,
        poll_interval: float = 10,
        on_update: OptimizationRunUpdateCallback | None = None,
        events_after: int | None = None,
    ) -> OptimizationRun:
        """Poll until the run is terminal; ``on_update`` may be sync or async."""
        _validate_wait(max_wait, poll_interval)
        deadline = time.monotonic() + max_wait
        cursor = _cursor(events_after, "events_after")
        while True:
            if on_update is None:
                run = await self.get_run(run_id)
            else:
                while True:
                    details = await self.get(run_id, events_after=cursor, events_only=True)
                    events, cursor = _new_events(details, cursor)
                    run = details["loop"]
                    result = on_update(run, events)
                    if inspect.isawaitable(result):
                        await cast(Awaitable[Any], result)
                    if not details.get("hasMoreEvents") or not events:
                        break
            if run.get("status") in TERMINAL_OPTIMIZATION_RUN_STATUSES:
                return run
            if time.monotonic() >= deadline:
                raise _timeout(run_id, max_wait, run)
            await asyncio.sleep(min(poll_interval, max(0.0, deadline - time.monotonic())))

    async def export_variant_code(self, run_id: str, *, variant: str | None = None) -> str:
        """Return a variant's code as Python source; by default the run's winner."""
        return await self._client._transport.request_text(  # noqa: SLF001
            export_request(run_id, variant)
        )

    async def get_activity(
        self, run_id: str, *, after: int | None = None, before: int | None = None
    ) -> OptimizationRunActivityPage:
        """Get one activity page: the latest without a cursor, else newer or older events."""
        return await self._request(activity_request(run_id, after=after, before=before))

    async def iter_activity(
        self, run_id: str, *, after: int = 0
    ) -> AsyncIterator[OptimizationRunEvent]:
        """Iterate the activity recorded so far, oldest first, without waiting for more."""
        cursor: int = after
        while True:
            page = await self.get_activity(run_id, after=cursor)
            for event in page.get("events") or []:
                yield event
            next_cursor = page.get("cursor", cursor)
            if not page.get("hasMore") or next_cursor <= cursor:
                return
            cursor = next_cursor
