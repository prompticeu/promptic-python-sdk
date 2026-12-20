"""Multilabel classification options for both SDK clients and the CLI."""

import json
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from typer.testing import CliRunner

from promptic_sdk import AsyncPrompticClient, PrompticClient
from promptic_sdk.cli.main import app

runner = CliRunner()


async def _create(asynchronous: bool, **kwargs: Any) -> dict[str, Any]:
    """Create an experiment against a mock transport and return the request body."""
    requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(201, json={"id": "experiment"})

    base_url = "https://promptic.eu/api/v1"
    if asynchronous:
        async with AsyncPrompticClient() as client:
            client._client = httpx.AsyncClient(
                transport=httpx.MockTransport(handler), base_url=base_url
            )
            await client.create_experiment("component", "gpt-5.6-luna", **kwargs)
    else:
        with PrompticClient() as client:
            client._client = httpx.Client(transport=httpx.MockTransport(handler), base_url=base_url)
            client.create_experiment("component", "gpt-5.6-luna", **kwargs)
    return json.loads(requests[0].content)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_multi_label_merges_into_hyperparameters(monkeypatch, asynchronous):
    monkeypatch.setenv("PROMPTIC_API_KEY", "test-key")
    hyperparameters = {"epochs": 3, "numFewShots": 8}

    body = await _create(
        asynchronous, multi_label=True, label_delimiter="|", hyperparameters=hyperparameters
    )

    assert body["hyperparameters"] == {
        "epochs": 3,
        "numFewShots": 8,
        "multiLabel": True,
        "labelDelimiter": "|",
    }
    assert hyperparameters == {"epochs": 3, "numFewShots": 8}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_multi_label_alone_sends_the_required_server_defaults(monkeypatch, asynchronous):
    """The server requires epochs and numFewShots whenever hyperparameters are sent."""
    monkeypatch.setenv("PROMPTIC_API_KEY", "test-key")

    body = await _create(asynchronous, multi_label=True)

    assert body["hyperparameters"] == {"epochs": 3, "numFewShots": 8, "multiLabel": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_multi_label_keeps_given_hyperparameters_and_evaluation_only(
    monkeypatch, asynchronous
):
    monkeypatch.setenv("PROMPTIC_API_KEY", "test-key")

    body = await _create(
        asynchronous,
        multi_label=True,
        evaluation_only=True,
        hyperparameters={"numFewShots": 4},
    )

    assert body["hyperparameters"] == {"epochs": 0, "numFewShots": 4, "multiLabel": True}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_multi_label_in_hyperparameters_gets_defaults(monkeypatch, asynchronous):
    monkeypatch.setenv("PROMPTIC_API_KEY", "test-key")

    body = await _create(asynchronous, hyperparameters={"multiLabel": True, "labelDelimiter": "|"})

    assert body["hyperparameters"] == {
        "epochs": 3,
        "numFewShots": 8,
        "multiLabel": True,
        "labelDelimiter": "|",
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_single_label_request_is_unchanged(monkeypatch, asynchronous):
    monkeypatch.setenv("PROMPTIC_API_KEY", "test-key")

    body = await _create(asynchronous, hyperparameters={"epochs": 2})

    assert body["hyperparameters"] == {"epochs": 2}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"label_delimiter": ";"}, "requires multi_label"),
        ({"multi_label": True, "task_type": "textGeneration"}, "classification"),
        ({"multi_label": True, "optimizer": "miproV2"}, "prompticV2"),
        ({"multi_label": True, "label_delimiter": "  "}, "whitespace"),
        ({"multi_label": True, "label_delimiter": "------"}, "1-5 characters"),
        (
            {"task_type": "textGeneration", "hyperparameters": {"multiLabel": True}},
            "classification",
        ),
        ({"hyperparameters": {"labelDelimiter": "|"}}, "requires multi_label"),
        (
            {"multi_label": True, "hyperparameters": {"labelDelimiter": "------"}},
            "1-5 characters",
        ),
    ],
)
async def test_invalid_multi_label_settings_fail_before_sending(
    monkeypatch, asynchronous, kwargs, message
):
    monkeypatch.setenv("PROMPTIC_API_KEY", "test-key")
    with pytest.raises(ValueError, match=message):
        await _create(asynchronous, **kwargs)


def _invoke_create(*extra: str):
    with patch("promptic_sdk.cli.commands.experiments.get_client") as get_client:
        client = get_client.return_value.__enter__.return_value
        client.create_experiment.return_value = {"id": "experiment"}
        result = runner.invoke(
            app,
            [
                "experiments",
                "create",
                "-c",
                "component",
                "-m",
                "gpt-5.6-luna",
                "-p",
                "{ticket}",
                "--json",
                *extra,
            ],
        )
    return result, get_client, client


def test_cli_create_passes_multi_label_options():
    result, _, client = _invoke_create(
        "-t", "classification", "--multi-label", "--label-delimiter", "|"
    )

    assert result.exit_code == 0, result.output
    args = client.create_experiment.call_args.kwargs
    assert args["multi_label"] is True
    assert args["label_delimiter"] == "|"


def test_cli_create_without_multi_label_sends_no_multi_label_options():
    result, _, client = _invoke_create("-t", "classification")

    assert result.exit_code == 0, result.output
    args = client.create_experiment.call_args.kwargs
    assert "multi_label" not in args
    assert "label_delimiter" not in args


@pytest.mark.parametrize(
    "extra",
    [
        ("-t", "classification", "--label-delimiter", ";"),
        ("-t", "textGeneration", "--multi-label"),
        ("-t", "classification", "--optimizer", "gepa", "--multi-label"),
    ],
)
def test_cli_create_rejects_invalid_multi_label_options(extra):
    result, get_client, _ = _invoke_create(*extra)

    assert result.exit_code == 2
    get_client.assert_not_called()
