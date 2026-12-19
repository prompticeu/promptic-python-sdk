"""Tests for Auto Engineer optimization runs and execution environments."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any, cast
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from promptic_sdk import (
    AgentGymAPIError,
    AgentGymClient,
    AsyncAgentGymClient,
    OptimizationRun,
    OptimizationRunConfig,
    VariantIdentity,
    VariantReference,
)
from promptic_sdk.cli.commands import auto_engineer
from promptic_sdk.cli.main import app

BENCHMARK_ID = "00000000-0000-4000-8000-000000000001"
RUN_ID = "00000000-0000-4000-8000-000000000002"
ENV_VERSION_ID = "00000000-0000-4000-8000-000000000003"
NEXT_RUN_ID = "00000000-0000-4000-8000-000000000004"

runner = CliRunner()
Handler = Callable[[httpx.Request], httpx.Response]


def _sync_client(handler: Handler) -> AgentGymClient:
    client = AgentGymClient(api_key="ptc_test", endpoint="https://promptic.test")
    client._transport.api.close()
    client._transport.api = httpx.Client(
        transport=httpx.MockTransport(handler), base_url="https://promptic.test/api/v1"
    )
    client._client = client._transport.api
    return client


async def _async_client(handler: Any) -> AsyncAgentGymClient:
    client = AsyncAgentGymClient(api_key="ptc_test", endpoint="https://promptic.test")
    await client._transport.api.aclose()
    client._transport.api = httpx.AsyncClient(
        transport=httpx.MockTransport(handler), base_url="https://promptic.test/api/v1"
    )
    client._client = client._transport.api
    return client


def _run(status: str = "running", **overrides: Any) -> dict[str, Any]:
    run: dict[str, Any] = {
        "id": RUN_ID,
        "aiApplicationId": "00000000-0000-4000-8000-0000000000aa",
        "datasetId": BENCHMARK_ID,
        "revisionId": "00000000-0000-4000-8000-0000000000bb",
        "name": None,
        "status": status,
        "config": {"max_generations": 2, "variants_per_generation": 2},
        "state": {"generations": [], "best": None, "judge_models": []},
        "error": None,
        "createdAt": "2026-11-12T09:30:00.000Z",
        "startedAt": None,
        "finishedAt": None,
        "updatedAt": "2026-11-12T09:30:00.000Z",
    }
    run.update(overrides)
    return run


def _best_state() -> dict[str, Any]:
    return {
        "generations": [{"index": 1, "winners": [], "leaderboard": [], "improved": True}],
        "best": {
            "bundle_name": "extractor-g1-v2",
            "bundle_version": "1",
            "combined_score": 0.82,
            "n_observations": 12,
        },
        "stop_reason": "iterations_completed",
    }


def _event(seq: int, event_type: str = "generation_started", **payload: Any) -> dict[str, Any]:
    return {
        "seq": seq,
        "eventId": f"event-{seq}",
        "sourceId": None,
        "loopId": RUN_ID,
        "eventType": event_type,
        "payload": payload,
        "createdAt": "2026-11-12T09:31:00.000Z",
    }


def _estimate() -> dict[str, Any]:
    return {
        "currency": "eur",
        "minimumCents": 120,
        "probableCents": 300,
        "engineeringCents": 500,
        "sandboxComputeCents": 100,
        "maximumCents": 600,
        "prompticCredits": 42,
        "minimumBudgetCents": 250,
    }


class TestConfig:
    def test_only_set_fields_are_serialized(self):
        config = OptimizationRunConfig(
            max_generations=2,
            seed_bundle_refs=[{"name": "base", "version": "1"}, VariantReference("alt", "2")],
            directive="  Validate every field.  ",
            target_score=0,
        )

        assert config.as_request() == {
            "max_generations": 2,
            "target_score": 0,
            "seed_bundle_refs": [
                {"name": "base", "version": "1"},
                {"name": "alt", "version": "2"},
            ],
            "directive": "Validate every field.",
        }
        assert OptimizationRunConfig().as_request() == {}

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({"max_generations": 0}, "max_generations"),
            ({"max_generations": 11}, "max_generations"),
            ({"variants_per_generation": 9}, "variants_per_generation"),
            ({"max_generations": True}, "integer"),
            ({"variants_per_generation": 2, "winners_per_generation": 3}, "cannot exceed"),
            ({"target_score": 1.5}, "target_score"),
            ({"min_improvement": -0.1}, "min_improvement"),
            ({"max_spend_cents": 12.5}, "max_spend_cents"),
            ({"execution_environment_version_id": "prod"}, "UUID"),
            ({"seed_bundle_refs": [{"name": "", "version": "1"}]}, "variant name"),
            ({"seed_bundle_refs": "base@1"}, "sequence"),
            ({"directive": 3}, "directive"),
        ],
    )
    def test_rejects_wrong_types_and_ranges(self, kwargs, message):
        with pytest.raises(ValueError, match=message):
            OptimizationRunConfig(**kwargs)

    def test_from_mapping_ignores_unknown_and_null_keys(self):
        config = OptimizationRunConfig.from_mapping(
            {
                "max_generations": 4,
                "target_score": None,
                "execution_environment_version_id": ENV_VERSION_ID,
                "future_setting": True,
                "seed_bundle_refs": [{"name": "base", "version": "1", "extra": "x"}],
            }
        )

        assert config.as_request() == {
            "max_generations": 4,
            "execution_environment_version_id": ENV_VERSION_ID,
            "seed_bundle_refs": [{"name": "base", "version": "1"}],
        }

    def test_variant_reference_parses_cli_notation(self):
        assert VariantReference.parse("team/agent@v1@3") == VariantReference("team/agent@v1", "3")
        with pytest.raises(ValueError, match="name@version"):
            VariantReference.parse("agent")


class TestClient:
    def test_start_sends_benchmark_and_set_config_only(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(201, json={"loop": _run("queued")})

        with _sync_client(handler) as client:
            run = client.optimization_runs.start(
                BENCHMARK_ID,
                OptimizationRunConfig(max_generations=2, max_spend_cents=2_500),
            )
            client.optimization_runs.start(BENCHMARK_ID)

        assert run["status"] == "queued"
        assert requests[0].method == "POST"
        assert requests[0].url.path == "/api/v1/gym-loops"
        assert json.loads(requests[0].content) == {
            "datasetId": BENCHMARK_ID,
            "config": {"max_generations": 2, "max_spend_cents": 2_500},
        }
        assert json.loads(requests[1].content) == {"datasetId": BENCHMARK_ID}

    def test_start_rejects_non_uuid_benchmark_before_sending(self):
        with (
            _sync_client(lambda _request: httpx.Response(500)) as client,
            pytest.raises(ValueError, match="benchmark_id"),
        ):
            client.optimization_runs.start("not-a-uuid")

    def test_estimate_uses_platform_defaults_and_allows_null(self):
        requests: list[httpx.Request] = []
        responses = iter([{"estimate": _estimate()}, {"estimate": None}])

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=next(responses))

        with _sync_client(handler) as client:
            estimate = client.optimization_runs.estimate(
                BENCHMARK_ID, OptimizationRunConfig(max_generations=5, directive="ignored")
            )
            free = client.optimization_runs.estimate(BENCHMARK_ID)

        assert estimate is not None
        assert estimate["minimumBudgetCents"] == 250
        assert free is None
        assert requests[0].url.path == "/api/v1/gym-loops/estimate"
        assert dict(requests[0].url.params) == {
            "datasetId": BENCHMARK_ID,
            "max_generations": "5",
            "variants_per_generation": "3",
        }
        assert dict(requests[1].url.params)["max_generations"] == "3"

    def test_list_get_and_stop(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/api/v1/gym-loops":
                return httpx.Response(200, json={"loops": [{**_run(), "datasetName": "Invoices"}]})
            if request.url.path.endswith("/stop"):
                stopping = _run(state={"stop_requested": True, "stop_reason": "user_requested"})
                return httpx.Response(200, json={"loop": stopping})
            return httpx.Response(
                200,
                json={
                    "loop": _run(),
                    "events": [_event(7)],
                    "taskLeaderboard": [],
                    "benchmarkProgress": None,
                    "cost": {"totalUsd": 1.5, "engineerUsd": 1.0, "scoringUsd": 0.5},
                    "budget": None,
                    "hasMoreEvents": False,
                },
            )

        with _sync_client(handler) as client:
            runs = client.optimization_runs.list()
            details = client.optimization_runs.get(RUN_ID, events_after=6, events_only=True)
            client.optimization_runs.get(RUN_ID)
            run = client.optimization_runs.get_run(RUN_ID)
            stopped = client.optimization_runs.stop(RUN_ID)

        assert runs[0]["datasetName"] == "Invoices"
        assert details["events"][0]["seq"] == 7
        assert dict(requests[1].url.params) == {"after": "6", "eventsOnly": "1"}
        assert dict(requests[2].url.params) == {}
        assert dict(requests[3].url.params) == {"after": str(2**53 - 1), "eventsOnly": "1"}
        assert run["id"] == RUN_ID
        assert requests[4].method == "POST"
        assert requests[4].url.path == f"/api/v1/gym-loops/{RUN_ID}/stop"
        assert stopped["status"] == "running"
        assert stopped["state"]["stop_requested"] is True

    def test_unknown_fields_and_values_are_preserved(self):
        future = _run(
            "paused_for_review",
            futureField={"nested": True},
            state={"generations": [], "best": None, "stop_reason": "new_reason", "extra": 1},
            error={"code": "new_failure", "message": "Something new."},
        )

        with _sync_client(lambda _request: httpx.Response(200, json={"loop": future})) as client:
            run = client.optimization_runs.get_run(RUN_ID)

        assert run["status"] == "paused_for_review"
        assert run["futureField"] == {"nested": True}  # type: ignore[typeddict-item]
        assert run["state"]["stop_reason"] == "new_reason"
        assert run["error"] == {"code": "new_failure", "message": "Something new."}

    def test_export_returns_python_source_for_winner_or_named_variant(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                text="def run_case(case):\n    return {}\n",
                headers={"Content-Type": "text/x-python; charset=utf-8"},
            )

        with _sync_client(handler) as client:
            winner = client.optimization_runs.export_variant_code(RUN_ID)
            named = client.optimization_runs.export_variant_code(RUN_ID, variant="agent-g2-v1")

        assert winner.startswith("def run_case")
        assert named == winner
        assert requests[0].url.path == f"/api/v1/gym-loops/{RUN_ID}/export"
        assert "variant" not in requests[0].url.params
        assert requests[1].url.params["variant"] == "agent-g2-v1"

    def test_export_without_winner_raises_readable_error(self):
        body = {"error": "This optimization run has no winning variant to download yet"}
        with (
            _sync_client(lambda _request: httpx.Response(404, json=body)) as client,
            pytest.raises(AgentGymAPIError) as raised,
        ):
            client.optimization_runs.export_variant_code(RUN_ID)

        assert raised.value.status_code == 404
        assert "no winning variant" in str(raised.value)

    def test_activity_page_and_iteration(self):
        requests: list[httpx.Request] = []
        pages = {
            "0": {"events": [_event(1), _event(2)], "cursor": 2, "hasMore": True},
            "2": {"events": [_event(3)], "cursor": 3, "hasMore": False},
        }

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            params = dict(request.url.params)
            if "after" in params:
                page = pages[params["after"]]
            else:
                page = {"events": [_event(9)], "cursor": 9, "before": 9, "hasMore": True}
            return httpx.Response(
                200,
                json={"loop": _run(), "before": 1, "captureStatus": "collecting", **page},
            )

        with _sync_client(handler) as client:
            latest = client.optimization_runs.get_activity(RUN_ID)
            older = client.optimization_runs.get_activity(RUN_ID, before=9)
            events = list(client.optimization_runs.iter_activity(RUN_ID))
            with pytest.raises(ValueError, match="either after or before"):
                client.optimization_runs.get_activity(RUN_ID, after=1, before=2)

        assert latest["captureStatus"] == "collecting"
        assert older["events"]
        assert dict(requests[1].url.params) == {"before": "9"}
        assert [event["seq"] for event in events] == [1, 2, 3]
        assert [dict(request.url.params) for request in requests[2:]] == [
            {"after": "0"},
            {"after": "2"},
        ]

    def test_list_execution_environments_is_tolerant(self):
        payload = {
            "environments": [
                {
                    "id": "env-1",
                    "name": "Production",
                    "scope": "ai_application",
                    "versionId": ENV_VERSION_ID,
                    "version": 3,
                    "isLatest": True,
                    "isDefault": True,
                    "runtime": {"maxDurationSeconds": 300, "memoryMiB": 2048},
                    "models": {
                        "allowedProviders": [],
                        "allowedIds": [],
                        "allowedRegions": ["eu"],
                        "credentialModes": ["platform", "byok"],
                        "maxCallsPerCase": 32,
                        "maxOutputTokensPerCall": None,
                    },
                    "variables": [{"name": "MY_SETTING", "availableTo": ["candidate"]}],
                    "network": {"maxRequestsPerCase": 16, "routes": []},
                    "futureField": "kept",
                }
            ],
            "defaultVersionId": ENV_VERSION_ID,
            "defaultUnavailable": False,
        }
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=payload)

        with _sync_client(handler) as client:
            result = client.list_execution_environments()

        assert requests[0].url.path == "/api/v1/execution-environments"
        assert result["defaultVersionId"] == ENV_VERSION_ID
        assert result["environments"][0]["versionId"] == ENV_VERSION_ID
        assert result["environments"][0]["futureField"] == "kept"  # type: ignore[typeddict-item]
        assert result["environments"][0]["isLatest"] is True
        assert result["environments"][0]["models"]["credentialModes"] == ["platform", "byok"]
        assert result["defaultUnavailable"] is False


def _environment(version_id: str, *, latest: bool = True, default: bool = False) -> dict[str, Any]:
    return {
        "id": "env-1",
        "name": "Production",
        "scope": "ai_application",
        "versionId": version_id,
        "version": 5 if latest else 3,
        "isLatest": latest,
        "isDefault": default,
        "models": {"allowedProviders": [], "allowedIds": [], "credentialModes": ["platform"]},
        "network": {"routes": []},
    }


def _previous_run() -> dict[str, Any]:
    return _run(
        "succeeded",
        config={
            "max_generations": 2,
            "variants_per_generation": 4,
            "winners_per_generation": 2,
            "target_score": 0.9,
            "min_improvement": 0.01,
            "seed_bundle_refs": [{"name": "old", "version": "1"}],
            "execution_environment_version_id": ENV_VERSION_ID,
            "execution_model": "openai/gpt-5.6-luna",
            "directive": "Use tools.",
            "objective": "Accuracy.",
            "max_spend_cents": 2_000,
        },
        state=_best_state(),
    )


class TestContinue:
    @pytest.mark.parametrize(
        ("environments", "keeps_pin"),
        [
            ([_environment(ENV_VERSION_ID)], True),
            # Republished: the pinned version is only listed as an older pinned default.
            (
                [
                    _environment("00000000-0000-4000-8000-0000000000e5"),
                    _environment(ENV_VERSION_ID, latest=False, default=True),
                ],
                False,
            ),
            # Revoked or gone: not listed at all.
            ([], False),
        ],
    )
    def test_defaults_match_dashboard_continue(self, environments, keeps_pin):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/api/v1/execution-environments":
                return httpx.Response(
                    200,
                    json={
                        "environments": environments,
                        "defaultVersionId": None,
                        "defaultUnavailable": False,
                    },
                )
            if request.method == "GET":
                return httpx.Response(200, json={"loop": _previous_run(), "events": []})
            return httpx.Response(201, json={"loop": _run("queued", id=NEXT_RUN_ID)})

        with _sync_client(handler) as client:
            started = client.optimization_runs.continue_from(RUN_ID)

        assert started["id"] == NEXT_RUN_ID
        expected: dict[str, Any] = {
            "max_generations": 2,
            "variants_per_generation": 4,
            "seed_bundle_refs": [{"name": "extractor-g1-v2", "version": "1"}],
            "execution_model": "openai/gpt-5.6-luna",
            "max_spend_cents": 2_000,
        }
        if keeps_pin:
            expected["execution_environment_version_id"] = ENV_VERSION_ID
        assert json.loads(requests[-1].content) == {"datasetId": BENCHMARK_ID, "config": expected}

    def test_explicit_config_only_replaces_starting_variant(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(201, json={"loop": _run("queued", id=NEXT_RUN_ID)})

        with _sync_client(handler) as client:
            client.optimization_runs.continue_from(
                cast(OptimizationRun, _previous_run()),
                OptimizationRunConfig(
                    max_generations=1, seed_bundle_refs=[{"name": "x", "version": "9"}]
                ),
            )

        assert [request.method for request in requests] == ["POST"]
        assert json.loads(requests[0].content)["config"] == {
            "max_generations": 1,
            "seed_bundle_refs": [{"name": "extractor-g1-v2", "version": "1"}],
        }

    def test_missing_environment_listing_falls_back_to_default(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/execution-environments":
                return httpx.Response(404, json={"error": "Not found"})
            return httpx.Response(200, json={"loop": _previous_run(), "events": []})

        with _sync_client(handler) as client:
            config = client.optimization_runs.continuation_config(RUN_ID)

        assert config.execution_environment_version_id is None
        assert config.max_spend_cents == 2_000

    def test_environment_listing_errors_other_than_404_propagate(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/execution-environments":
                return httpx.Response(500, json={"error": "boom"})
            return httpx.Response(200, json={"loop": _previous_run(), "events": []})

        with _sync_client(handler) as client, pytest.raises(AgentGymAPIError):
            client.optimization_runs.continuation_config(RUN_ID)

    def test_continue_without_best_variant_raises_before_starting(self):
        with (
            _sync_client(lambda _request: httpx.Response(500)) as client,
            pytest.raises(ValueError, match="no best variant"),
        ):
            client.optimization_runs.continue_from(cast(OptimizationRun, _run("failed")))


class TestWait:
    @pytest.mark.parametrize("terminal", ["succeeded", "failed", "stopped"])
    def test_returns_on_terminal_status(self, terminal):
        statuses = iter(["queued", "running", terminal])
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json={"loop": _run(next(statuses)), "events": []})

        with _sync_client(handler) as client:
            run = client.optimization_runs.wait(RUN_ID, max_wait=5, poll_interval=0.001)

        assert run["status"] == terminal
        assert len(requests) == 3
        assert all(request.url.params["eventsOnly"] == "1" for request in requests)

    def test_stop_requested_running_run_keeps_polling_until_stopped(self):
        stopping = _run(state={"stop_requested": True, "stop_reason": "user_requested"})
        responses = iter([stopping, stopping, _run("stopped", state=stopping["state"])])

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"loop": next(responses), "events": []})

        with _sync_client(handler) as client:
            run = client.optimization_runs.wait(RUN_ID, max_wait=5, poll_interval=0.001)

        assert run["status"] == "stopped"

    def test_timeout_reports_last_status_and_stop_request(self):
        stopping = _run(state={"stop_requested": True})

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"loop": stopping, "events": []})

        with (
            _sync_client(handler) as client,
            pytest.raises(TimeoutError, match=r"last status: running \(stop requested\)"),
        ):
            client.optimization_runs.wait(RUN_ID, max_wait=0, poll_interval=0.001)

    def test_invalid_wait_arguments(self):
        with (
            _sync_client(lambda _request: httpx.Response(500)) as client,
            pytest.raises(ValueError, match="poll_interval"),
        ):
            client.optimization_runs.wait(RUN_ID, poll_interval=0)

    def test_callback_receives_new_events_and_pages_full_responses(self):
        requests: list[httpx.Request] = []
        responses = iter(
            [
                {"loop": _run(), "events": [_event(1), _event(2)], "hasMoreEvents": True},
                {"loop": _run(), "events": [_event(3)], "hasMoreEvents": False},
                {"loop": _run(), "events": [], "hasMoreEvents": False},
                {"loop": _run("succeeded"), "events": [_event(4, "loop_finished")]},
            ]
        )
        updates: list[tuple[str, list[int]]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(200, json=next(responses))

        with _sync_client(handler) as client:
            run = client.optimization_runs.wait(
                RUN_ID,
                max_wait=5,
                poll_interval=0.001,
                on_update=lambda run, events: updates.append(
                    (run["status"], [event["seq"] for event in events])
                ),
            )

        assert run["status"] == "succeeded"
        assert updates == [
            ("running", [1, 2]),
            ("running", [3]),
            ("running", []),
            ("succeeded", [4]),
        ]
        assert [request.url.params.get("after") for request in requests] == [None, "2", "3", "3"]

    @pytest.mark.asyncio
    async def test_async_wait_supports_async_callbacks(self):
        responses = iter(
            [
                {"loop": _run(), "events": [_event(5)]},
                {"loop": _run("failed", error={"code": "engineer_failed", "message": "x"})},
            ]
        )
        seen: list[int] = []

        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=next(responses))

        async def on_update(_run: Any, events: list[Any]) -> None:
            seen.extend(event["seq"] for event in events)

        client = await _async_client(handler)
        async with client:
            run = await client.optimization_runs.wait(
                RUN_ID, max_wait=5, poll_interval=0.001, on_update=on_update, events_after=4
            )

        assert run["status"] == "failed"
        assert run["error"] == {"code": "engineer_failed", "message": "x"}
        assert seen == [5]

    @pytest.mark.asyncio
    async def test_async_client_covers_run_lifecycle(self):
        async def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path.endswith("/estimate"):
                return httpx.Response(200, json={"estimate": None})
            if request.url.path.endswith("/export"):
                return httpx.Response(200, text="print('ok')\n")
            if request.url.path.endswith("/activity"):
                return httpx.Response(
                    200, json={"loop": _run(), "events": [_event(1)], "cursor": 1, "hasMore": False}
                )
            if request.url.path == "/api/v1/execution-environments":
                return httpx.Response(200, json={"environments": [], "defaultVersionId": None})
            if request.method == "POST":
                return httpx.Response(201, json={"loop": _run("queued")})
            if request.url.path == "/api/v1/gym-loops":
                return httpx.Response(200, json={"loops": []})
            return httpx.Response(200, json={"loop": _run("succeeded", state=_best_state())})

        client = await _async_client(handler)
        async with client:
            assert await client.optimization_runs.estimate(BENCHMARK_ID) is None
            assert (await client.optimization_runs.start(BENCHMARK_ID))["status"] == "queued"
            assert await client.optimization_runs.list() == []
            assert (await client.optimization_runs.get_run(RUN_ID))["status"] == "succeeded"
            assert (await client.optimization_runs.continue_from(RUN_ID))["status"] == "queued"
            assert await client.optimization_runs.export_variant_code(RUN_ID) == "print('ok')\n"
            events = [event async for event in client.optimization_runs.iter_activity(RUN_ID)]
            environments = await client.list_execution_environments()

        assert [event["seq"] for event in events] == [1]
        assert environments["defaultVersionId"] is None


class TestRefusals:
    @pytest.mark.parametrize(
        ("status", "body", "code", "message", "details"),
        [
            (
                400,
                {
                    "error": {
                        "formErrors": [],
                        "fieldErrors": {"config": ["Unrecognized key: 'max_iterations'"]},
                    }
                },
                "http_400",
                "config: Unrecognized key: 'max_iterations'",
                {"fieldErrors": {"config": ["Unrecognized key: 'max_iterations'"]}},
            ),
            (
                402,
                {
                    "error": "Not enough credit to reserve this optimization run",
                    "code": "insufficient_credits",
                },
                "insufficient_credits",
                "Not enough credit to reserve this optimization run",
                None,
            ),
            (
                403,
                {
                    "error": "managed_agent_gym_execution_disabled",
                    "message": "Managed optimization runs are not enabled for this AI Application.",
                },
                "managed_agent_gym_execution_disabled",
                "Managed optimization runs are not enabled for this AI Application.",
                None,
            ),
            (
                404,
                {"error": "Dataset not found"},
                "Dataset not found",
                "Dataset not found",
                None,
            ),
            (
                409,
                {"error": "Publish the benchmark before starting a loop"},
                "Publish the benchmark before starting a loop",
                "Publish the benchmark before starting a loop",
                None,
            ),
            (
                409,
                {
                    "error": "The selected candidate model is unavailable or disallowed.",
                    "code": "candidate_model_unavailable",
                },
                "candidate_model_unavailable",
                "The selected candidate model is unavailable or disallowed.",
                None,
            ),
            (
                409,
                {
                    "error": "The spending budget is below the minimum.",
                    "code": "spend_budget_below_minimum",
                    "minimumCents": 250,
                    "currency": "eur",
                },
                "spend_budget_below_minimum",
                "The spending budget is below the minimum.",
                {"minimumCents": 250, "currency": "eur"},
            ),
            (
                503,
                {
                    "error": "Failed to enqueue Agent Optimization loop",
                    "code": "gym_loop_dispatch_failed",
                },
                "gym_loop_dispatch_failed",
                "Failed to enqueue Agent Optimization loop",
                None,
            ),
        ],
    )
    def test_start_refusals_keep_code_message_and_extra_fields(
        self, status, body, code, message, details
    ):
        with (
            _sync_client(lambda _request: httpx.Response(status, json=body)) as client,
            pytest.raises(AgentGymAPIError) as raised,
        ):
            client.optimization_runs.start(BENCHMARK_ID)

        error = raised.value
        assert error.status_code == status
        assert error.code == code
        assert error.message == message
        assert message in str(error)
        if details is None:
            assert error.details is None
        else:
            assert error.details is not None
            assert details.items() <= error.details.items()

    def test_submission_environment_refusal_is_readable(self):
        body = {
            "error": "execution_environment_unavailable",
            "message": "Execution environment is unavailable. Review its published version.",
        }
        identity: VariantIdentity = {"name": "agent", "version": "1"}
        with (
            _sync_client(lambda _request: httpx.Response(409, json=body)) as client,
            pytest.raises(AgentGymAPIError) as raised,
        ):
            client.create_submission(
                BENCHMARK_ID, idempotency_key="key-1", variant_identity=identity
            )

        assert raised.value.status_code == 409
        assert raised.value.code == "execution_environment_unavailable"
        assert str(raised.value) == (
            "[409] execution_environment_unavailable: "
            "Execution environment is unavailable. Review its published version."
        )


def _cli(handler: Handler, args: list[str], **kwargs: Any) -> Any:
    client = _sync_client(handler)
    with (
        patch("promptic_sdk.cli.commands.auto_engineer.AgentGymClient", return_value=client),
        patch.object(auto_engineer.console, "_width", 240),
    ):
        return runner.invoke(app, ["agent-gym", *args], **kwargs)


class TestCli:
    def test_start_shows_estimate_and_requires_confirmation(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.method == "GET":
                return httpx.Response(200, json={"estimate": _estimate()})
            return httpx.Response(201, json={"loop": _run("queued")})

        declined = _cli(
            handler,
            ["auto-engineer", "start", BENCHMARK_ID, "--max-spend-cents", "100"],
            input="n\n",
        )
        assert declined.exit_code == 1
        assert "Max:      6.00 EUR" in declined.output
        assert "below the minimum" in declined.output
        assert [request.method for request in requests] == ["GET"]

        accepted = _cli(
            handler,
            [
                "auto-engineer",
                "start",
                BENCHMARK_ID,
                "--max-generations",
                "2",
                "--seed",
                "base@1",
                "--directive",
                "Check totals.",
            ],
            input="y\n",
        )
        assert accepted.exit_code == 0, accepted.output
        assert f"Optimization run started: {RUN_ID}" in accepted.output
        assert json.loads(requests[-1].content) == {
            "datasetId": BENCHMARK_ID,
            "config": {
                "max_generations": 2,
                "seed_bundle_refs": [{"name": "base", "version": "1"}],
                "directive": "Check totals.",
            },
        }

    def test_start_with_yes_skips_estimate_and_prints_json(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(201, json={"loop": _run("queued")})

        result = _cli(handler, ["auto-engineer", "start", BENCHMARK_ID, "--yes", "--json"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["id"] == RUN_ID
        assert [request.method for request in requests] == ["POST"]

    def test_invalid_config_fails_before_any_request(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(500)

        result = _cli(
            handler, ["auto-engineer", "start", BENCHMARK_ID, "--max-generations", "12", "--yes"]
        )

        assert result.exit_code != 0
        assert requests == []

    def test_estimate_json_and_text(self):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"estimate": _estimate()})

        as_json = _cli(handler, ["auto-engineer", "estimate", BENCHMARK_ID, "--json"])
        as_text = _cli(handler, ["auto-engineer", "estimate", BENCHMARK_ID])

        assert json.loads(as_json.stdout)["estimate"]["maximumCents"] == 600
        assert "Minimum spending budget: 2.50 EUR" in as_text.output

    def test_continue_starts_from_best_variant_with_dashboard_defaults(self):
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            if request.url.path == "/api/v1/execution-environments":
                return httpx.Response(200, json={"environments": [_environment(ENV_VERSION_ID)]})
            if request.method == "GET":
                return httpx.Response(200, json={"loop": _previous_run(), "events": []})
            return httpx.Response(201, json={"loop": _run("queued", id=NEXT_RUN_ID)})

        result = _cli(
            handler, ["auto-engineer", "continue", RUN_ID, "--max-generations", "1", "--yes"]
        )

        assert result.exit_code == 0, result.output
        assert json.loads(requests[-1].content)["config"] == {
            "max_generations": 1,
            "variants_per_generation": 4,
            "seed_bundle_refs": [{"name": "extractor-g1-v2", "version": "1"}],
            "execution_environment_version_id": ENV_VERSION_ID,
            "execution_model": "openai/gpt-5.6-luna",
            "max_spend_cents": 2_000,
        }

    def test_list_get_and_stop(self):
        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/gym-loops":
                return httpx.Response(
                    200,
                    json={
                        "loops": [{**_run("succeeded", state=_best_state()), "datasetName": "QA"}]
                    },
                )
            if request.url.path.endswith("/stop"):
                return httpx.Response(200, json={"loop": _run(state={"stop_requested": True})})
            return httpx.Response(
                200,
                json={
                    "loop": _run("failed", error={"code": "engineer_failed", "message": "Oops."}),
                    "events": [_event(1, "loop_failed", error={"code": "engineer_failed"})],
                    "cost": {"totalUsd": 1.25, "engineerUsd": 1.0, "scoringUsd": 0.25},
                    "budget": {"maximumCents": 500, "chargedCents": 125, "currency": "eur"},
                    "benchmarkProgress": None,
                },
            )

        listed = _cli(handler, ["auto-engineer", "list"])
        details = _cli(handler, ["auto-engineer", "get", RUN_ID])
        stopped = _cli(handler, ["auto-engineer", "stop", RUN_ID])

        assert "extractor-g1-v2@1 (0.820)" in listed.output
        assert "engineer_failed: Oops." in details.output
        assert "1.25 EUR charged of 5.00 EUR" in details.output
        assert "running (stopping)" in stopped.output

    def test_wait_prints_events_and_fails_for_failed_runs(self):
        responses = iter(
            [
                {"loop": _run(), "events": [_event(1, "generation_started", generation=1)]},
                {"loop": _run("failed", error={"code": "worker_lost", "message": "Lost."})},
            ]
        )

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=next(responses))

        result = _cli(handler, ["auto-engineer", "wait", RUN_ID, "--interval", "0.001"])

        assert result.exit_code == 1
        assert "generation_started  iteration 1" in result.output
        assert "worker_lost: Lost." in result.output

    def test_export_writes_file_and_refuses_overwrite(self, tmp_path):
        target = tmp_path / "variant.py"

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text="def run_case(case):\n    return {}\n")

        written = _cli(handler, ["auto-engineer", "export", RUN_ID, "-o", str(target)])
        refused = _cli(handler, ["auto-engineer", "export", RUN_ID, "-o", str(target)])
        printed = _cli(handler, ["auto-engineer", "export", RUN_ID, "--variant", "a"])

        assert written.exit_code == 0, written.output
        assert target.read_text().startswith("def run_case")
        assert refused.exit_code != 0
        assert printed.stdout.startswith("def run_case")

    def test_activity_page_and_all(self):
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "loop": _run(),
                    "events": [
                        _event(4, "variant_created", bundle_ref={"name": "a", "version": "1"})
                    ],
                    "cursor": 4,
                    "before": 4,
                    "hasMore": False,
                    "captureStatus": "complete",
                },
            )

        page = _cli(handler, ["auto-engineer", "activity", RUN_ID])
        every = _cli(handler, ["auto-engineer", "activity", RUN_ID, "--all", "--json"])

        assert "variant_created  a@1" in page.output
        assert "capture=complete" in page.output
        assert json.loads(every.stdout)[0]["seq"] == 4

    def test_environments_marks_pinned_default_and_routes(self):
        latest = _environment("00000000-0000-4000-8000-0000000000e5")
        latest["network"] = {"routes": [{"host": "api.example.org"}]}
        pinned = _environment(ENV_VERSION_ID, latest=False, default=True)

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "environments": [latest, pinned],
                    "defaultVersionId": ENV_VERSION_ID,
                    "defaultUnavailable": False,
                },
            )

        result = _cli(handler, ["environments"])
        as_json = _cli(handler, ["environments", "--json"])

        assert result.exit_code == 0, result.output
        assert "api.example.org" in result.output
        assert "v5" in result.output
        assert "v3 (not latest)" in result.output
        assert "yes (pinned)" in result.output
        assert "platform" in result.output
        assert json.loads(as_json.stdout)["defaultVersionId"] == ENV_VERSION_ID

    @pytest.mark.parametrize(
        ("unavailable", "expected"),
        [(True, "was revoked or is no"), (False, "No default execution environment")],
    )
    def test_environments_without_default(self, unavailable, expected):
        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "environments": [],
                    "defaultVersionId": None,
                    "defaultUnavailable": unavailable,
                },
            )

        result = _cli(handler, ["environments"])

        assert result.exit_code == 0
        assert expected in result.output

    def test_refusal_is_reported_as_json_error(self, monkeypatch, capsys):
        from promptic_sdk.cli import main as cli

        body = {
            "error": "The spending budget is below the minimum.",
            "code": "spend_budget_below_minimum",
            "minimumCents": 250,
            "currency": "eur",
        }
        client = _sync_client(lambda _request: httpx.Response(409, json=body))
        monkeypatch.setattr(
            "promptic_sdk.cli.commands.auto_engineer.AgentGymClient", lambda: client
        )
        monkeypatch.setattr(
            "sys.argv",
            [
                "promptic",
                "--error-format",
                "json",
                "agent-gym",
                "auto-engineer",
                "start",
                BENCHMARK_ID,
                "--yes",
            ],
        )
        with pytest.raises(SystemExit) as exited:
            cli.main()

        assert exited.value.code == 1
        error = json.loads(capsys.readouterr().err)
        assert error["error"] == "spend_budget_below_minimum"
        assert error["status_code"] == 409
        assert error["details"] == {"minimumCents": 250, "currency": "eur"}


def test_stop_reasons_cover_a_run_that_finished_every_iteration() -> None:
    from typing import get_args

    from promptic_sdk.agent_gym.optimization_models import OptimizationRunStopReason

    reasons = get_args(OptimizationRunStopReason)
    # The server reports ``iterations_completed``; older runs still carry ``budget_exhausted``.
    assert "iterations_completed" in reasons
    assert "budget_exhausted" in reasons
