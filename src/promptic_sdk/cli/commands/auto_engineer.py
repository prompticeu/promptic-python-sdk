"""Auto Engineer optimization-run commands. Runs are billed."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from promptic_sdk.agent_gym import AgentGymClient
from promptic_sdk.agent_gym.artifacts import atomic_write_bytes
from promptic_sdk.agent_gym.optimization_models import (
    OptimizationRun,
    OptimizationRunConfig,
    OptimizationRunEstimate,
    OptimizationRunEvent,
    VariantReference,
)

auto_engineer_app = typer.Typer(
    help="Start and follow billed Auto Engineer optimization runs.", no_args_is_help=True
)
console = Console()
_err_console = Console(stderr=True)
_SUMMARY_KEYS = ("message", "summary", "text", "reason", "stop_reason")


def _dump(data: Any) -> None:
    json.dump(data, sys.stdout, indent=2, default=str)
    sys.stdout.write("\n")


def _text_or_file(value: str | None) -> str | None:
    if value is None:
        return None
    path = Path(value)
    return path.read_text() if path.is_file() else value


def _overrides(
    *,
    max_generations: int | None,
    variants_per_generation: int | None,
    winners_per_generation: int | None,
    target_score: float | None,
    min_improvement: float | None,
    seeds: list[str] | None,
    environment_version: str | None,
    model: str | None,
    directive: str | None,
    objective: str | None,
    max_spend_cents: int | None,
) -> dict[str, Any]:
    values: dict[str, Any] = {
        "max_generations": max_generations,
        "variants_per_generation": variants_per_generation,
        "winners_per_generation": winners_per_generation,
        "target_score": target_score,
        "min_improvement": min_improvement,
        "execution_environment_version_id": environment_version,
        "execution_model": model,
        "directive": _text_or_file(directive),
        "objective": _text_or_file(objective),
        "max_spend_cents": max_spend_cents,
    }
    if seeds:
        values["seed_bundle_refs"] = tuple(VariantReference.parse(seed) for seed in seeds)
    return {key: value for key, value in values.items() if value is not None}


def format_cents(cents: int | float | None, currency: str | None) -> str:
    """Render cents of a billing currency, for example ``12.34 EUR``."""
    if cents is None:
        return "-"
    return f"{cents / 100:,.2f} {(currency or '').upper()}".rstrip()


def _print_estimate(
    out: Console, estimate: OptimizationRunEstimate | None, config: OptimizationRunConfig
) -> None:
    if estimate is None:
        out.print("Estimated cost: no usage charges apply.")
        return
    currency = estimate.get("currency")
    out.print("[bold]Estimated cost[/bold] (engineering and sandbox compute)")
    out.print(f"  Min:      {format_cents(estimate.get('minimumCents'), currency)}")
    out.print(f"  Probable: {format_cents(estimate.get('probableCents'), currency)}")
    out.print(f"  Max:      {format_cents(estimate.get('maximumCents'), currency)}")
    out.print(f"  Promptic Credits for evaluation: {estimate.get('prompticCredits', 0)}")
    minimum_budget = estimate.get("minimumBudgetCents")
    out.print(f"  Minimum spending budget: {format_cents(minimum_budget, currency)}")
    out.print("  Variant model calls are not included; they are approved and billed per call.")
    budget = config.max_spend_cents
    if budget is not None:
        out.print(f"  Spending budget: {format_cents(budget, currency)}")
        if minimum_budget is not None and budget < minimum_budget:
            out.print(
                "[yellow]  The spending budget is below the minimum; the run will be refused."
                "[/yellow]"
            )


def _best(run: OptimizationRun) -> str:
    best = (run.get("state") or {}).get("best")
    if not best:
        return "-"
    score = best.get("combined_score")
    rendered = f"{score:.3f}" if isinstance(score, int | float) else "unscored"
    return f"{best.get('bundle_name')}@{best.get('bundle_version')} ({rendered})"


def _status(run: OptimizationRun) -> str:
    status = str(run.get("status"))
    if status == "running" and (run.get("state") or {}).get("stop_requested"):
        return "running (stopping)"
    return status


def _print_run(run: OptimizationRun) -> None:
    state = run.get("state") or {}
    config = run.get("config") or {}
    console.print(f"[bold]Optimization run[/bold] {run.get('id')}")
    console.print(f"  Benchmark:  {run.get('datasetId')}")
    console.print(f"  Status:     {_status(run)}")
    planned = config.get("max_generations", "default")
    console.print(f"  Iterations: {len(state.get('generations') or [])} of {planned}")
    console.print(f"  Best:       {_best(run)}")
    if state.get("stop_reason"):
        console.print(f"  Stop reason: {state['stop_reason']}")
    environment = state.get("execution_environment")
    if environment:
        console.print(f"  Environment: {environment.get('name')} v{environment.get('version')}")
    error = run.get("error")
    if error:
        console.print(f"  [red]Error:[/red] {error.get('code')}: {error.get('message')}")


def event_line(event: OptimizationRunEvent) -> str:
    """One readable line for an activity event."""
    payload = event.get("payload") or {}
    parts: list[str] = []
    generation = payload.get("generation")
    if isinstance(generation, int):
        parts.append(f"iteration {generation}")
    ref = payload.get("bundle_ref")
    if isinstance(ref, dict) and ref.get("name"):
        parts.append(f"{ref.get('name')}@{ref.get('version')}")
    error = payload.get("error")
    if isinstance(error, dict) and error.get("message"):
        parts.append(f"{error.get('code')}: {error.get('message')}")
    for key in _SUMMARY_KEYS:
        value = payload.get(key)
        if isinstance(value, str) and value.strip():
            text = " ".join(value.split())
            parts.append(text if len(text) <= 120 else f"{text[:117]}...")
            break
    detail = f"  {' | '.join(parts)}" if parts else ""
    return f"{event.get('seq', ''):>10}  {event.get('createdAt', '')}  {event.get('eventType')}{detail}"


def _print_event(event: OptimizationRunEvent) -> None:
    console.print(event_line(event), markup=False, highlight=False, soft_wrap=True)


def _confirm_and_start(
    client: AgentGymClient,
    benchmark_id: str,
    config: OptimizationRunConfig,
    *,
    yes: bool,
    output_json: bool,
) -> OptimizationRun:
    if not yes:
        out = _err_console if output_json else console
        estimate = client.optimization_runs.estimate(benchmark_id, config)
        _print_estimate(out, estimate, config)
        typer.confirm("Start this billed optimization run?", abort=True, err=output_json)
    return client.optimization_runs.start(benchmark_id, config)


def _finish_start(
    client: AgentGymClient,
    run: OptimizationRun,
    *,
    wait: bool,
    output_json: bool,
    timeout: float,
    interval: float,
) -> None:
    if not wait:
        if output_json:
            _dump(run)
        else:
            console.print(f"[green]Optimization run started:[/green] {run['id']}")
            console.print(f"Status: {_status(run)}")
        return
    if not output_json:
        console.print(f"[green]Optimization run started:[/green] {run['id']}")
    _wait_and_report(
        client, run["id"], timeout, interval, quiet=output_json, output_json=output_json
    )


def _wait_and_report(
    client: AgentGymClient,
    run_id: str,
    timeout: float,
    interval: float,
    *,
    quiet: bool,
    output_json: bool,
    events_after: int | None = None,
) -> None:
    def show(_run: OptimizationRun, events: list[OptimizationRunEvent]) -> None:
        for event in events:
            _print_event(event)

    final = client.optimization_runs.wait(
        run_id,
        max_wait=timeout,
        poll_interval=interval,
        on_update=None if quiet else show,
        events_after=events_after,
    )
    if output_json:
        _dump(final)
    else:
        _print_run(final)
    if final.get("status") == "failed":
        raise typer.Exit(1)


_MAX_GENERATIONS = typer.Option(None, "--max-generations", help="Iterations, 1-10.")
_VARIANTS = typer.Option(None, "--variants-per-generation", help="Variants per iteration, 1-8.")
_WINNERS = typer.Option(None, "--winners-per-generation", help="Winners per iteration.")
_TARGET = typer.Option(None, "--target-score", help="Stop at this best score, 0-1.")
_MIN_IMPROVEMENT = typer.Option(None, "--min-improvement", help="Required improvement, 0-1.")
_SEED = typer.Option(None, "--seed", help="Starting variant as name@version. Repeat for several.")
_ENVIRONMENT = typer.Option(
    None, "--environment-version", help="Execution environment version ID to pin."
)
_MODEL = typer.Option(None, "--model", help="Preferred variant model ID.")
_DIRECTIVE = typer.Option(
    None, "--directive", help="Instructions for the Auto Engineer, or a path to a text file."
)
_OBJECTIVE = typer.Option(
    None, "--objective", help="What the output should optimize for, or a path to a text file."
)
_BUDGET = typer.Option(
    None, "--max-spend-cents", help="Spending budget in cents of the billing currency."
)
_YES = typer.Option(False, "--yes", help="Start without showing the estimate and confirming.")
_WAIT = typer.Option(False, "--wait", help="Follow the run until it finishes.")
_TIMEOUT = typer.Option(6 * 3600.0, "--timeout", help="Seconds to wait with --wait.")
_INTERVAL = typer.Option(10.0, "--interval", help="Seconds between polls.")
_JSON = typer.Option(False, "--json", help="Output as JSON.")


@auto_engineer_app.command("estimate")
def estimate_run(
    benchmark_id: str = typer.Argument(..., help="Agent benchmark ID."),
    max_generations: int | None = _MAX_GENERATIONS,
    variants_per_generation: int | None = _VARIANTS,
    output_json: bool = _JSON,
) -> None:
    """Preview what a run would cost. Nothing is reserved."""
    config = OptimizationRunConfig(
        max_generations=max_generations, variants_per_generation=variants_per_generation
    )
    with AgentGymClient() as client:
        estimate = client.optimization_runs.estimate(benchmark_id, config)
    if output_json:
        _dump({"estimate": estimate})
        return
    _print_estimate(console, estimate, config)


@auto_engineer_app.command("start")
def start_run(
    benchmark_id: str = typer.Argument(..., help="Agent benchmark ID."),
    max_generations: int | None = _MAX_GENERATIONS,
    variants_per_generation: int | None = _VARIANTS,
    winners_per_generation: int | None = _WINNERS,
    target_score: float | None = _TARGET,
    min_improvement: float | None = _MIN_IMPROVEMENT,
    seed: list[str] | None = _SEED,
    environment_version: str | None = _ENVIRONMENT,
    model: str | None = _MODEL,
    directive: str | None = _DIRECTIVE,
    objective: str | None = _OBJECTIVE,
    max_spend_cents: int | None = _BUDGET,
    yes: bool = _YES,
    wait: bool = _WAIT,
    timeout: float = _TIMEOUT,
    interval: float = _INTERVAL,
    output_json: bool = _JSON,
) -> None:
    """Start a billed optimization run after showing its estimated cost."""
    config = OptimizationRunConfig(
        **_overrides(
            max_generations=max_generations,
            variants_per_generation=variants_per_generation,
            winners_per_generation=winners_per_generation,
            target_score=target_score,
            min_improvement=min_improvement,
            seeds=seed,
            environment_version=environment_version,
            model=model,
            directive=directive,
            objective=objective,
            max_spend_cents=max_spend_cents,
        )
    )
    with AgentGymClient() as client:
        run = _confirm_and_start(client, benchmark_id, config, yes=yes, output_json=output_json)
        _finish_start(
            client, run, wait=wait, output_json=output_json, timeout=timeout, interval=interval
        )


@auto_engineer_app.command("continue")
def continue_run(
    run_id: str = typer.Argument(..., help="Finished optimization run to continue from."),
    max_generations: int | None = _MAX_GENERATIONS,
    variants_per_generation: int | None = _VARIANTS,
    winners_per_generation: int | None = _WINNERS,
    target_score: float | None = _TARGET,
    min_improvement: float | None = _MIN_IMPROVEMENT,
    environment_version: str | None = _ENVIRONMENT,
    model: str | None = _MODEL,
    directive: str | None = _DIRECTIVE,
    objective: str | None = _OBJECTIVE,
    max_spend_cents: int | None = _BUDGET,
    yes: bool = _YES,
    wait: bool = _WAIT,
    timeout: float = _TIMEOUT,
    interval: float = _INTERVAL,
    output_json: bool = _JSON,
) -> None:
    """Start a new billed run from a run's best variant.

    Like the dashboard, carries over iterations, variants, preferred model and spending budget,
    and the environment version while it is still current.
    """
    with AgentGymClient() as client:
        previous = client.optimization_runs.get_run(run_id)
        base = client.optimization_runs.continuation_config(previous)
        config = replace(
            base,
            **_overrides(
                max_generations=max_generations,
                variants_per_generation=variants_per_generation,
                winners_per_generation=winners_per_generation,
                target_score=target_score,
                min_improvement=min_improvement,
                seeds=None,
                environment_version=environment_version,
                model=model,
                directive=directive,
                objective=objective,
                max_spend_cents=max_spend_cents,
            ),
        )
        run = _confirm_and_start(
            client, previous["datasetId"], config, yes=yes, output_json=output_json
        )
        _finish_start(
            client, run, wait=wait, output_json=output_json, timeout=timeout, interval=interval
        )


@auto_engineer_app.command("list")
def list_runs(output_json: bool = _JSON) -> None:
    """List the AI Application's optimization runs."""
    with AgentGymClient() as client:
        runs = client.optimization_runs.list()
    if output_json:
        _dump(runs)
        return
    if not runs:
        console.print("No optimization runs.", style="dim")
        return
    table = Table(title=f"Optimization runs ({len(runs)})")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Benchmark")
    table.add_column("Status")
    table.add_column("Iterations")
    table.add_column("Best")
    table.add_column("Created")
    for run in runs:
        state = run.get("state") or {}
        planned = (run.get("config") or {}).get("max_generations", "-")
        table.add_row(
            run.get("id", ""),
            run.get("datasetName") or run.get("datasetId", ""),
            _status(run),
            f"{len(state.get('generations') or [])}/{planned}",
            _best(run),
            run.get("createdAt", ""),
        )
    console.print(table)


@auto_engineer_app.command("get")
def get_run(
    run_id: str = typer.Argument(..., help="Optimization run ID."),
    output_json: bool = _JSON,
) -> None:
    """Show a run's status, best variant, progress, cost, and budget."""
    with AgentGymClient() as client:
        details = client.optimization_runs.get(run_id)
    if output_json:
        _dump(details)
        return
    _print_run(details["loop"])
    cost = details.get("cost")
    if cost:
        console.print(
            f"  Cost so far: {cost.get('totalUsd', 0):.2f} USD "
            f"(engineering {cost.get('engineerUsd', 0):.2f}, scoring {cost.get('scoringUsd', 0):.2f})"
        )
    budget = details.get("budget")
    if budget:
        currency = budget.get("currency")
        console.print(
            f"  Budget: {format_cents(budget.get('chargedCents'), currency)} charged of "
            f"{format_cents(budget.get('maximumCents'), currency)}"
        )
    progress = details.get("benchmarkProgress")
    if progress:
        console.print(
            f"  Benchmark progress: {progress.get('completedPredictionCount', 0)}/"
            f"{progress.get('totalPredictionCount', 0)} test case runs, "
            f"{progress.get('completedScoreResultCount', 0)}/"
            f"{progress.get('totalScoreResultCount', 0)} scores"
        )
    events = details.get("events") or []
    if events:
        console.print(f"[bold]Latest activity[/bold] ({len(events)} events)")
        for event in events[-10:]:
            _print_event(event)


@auto_engineer_app.command("stop")
def stop_run(
    run_id: str = typer.Argument(..., help="Optimization run ID."),
    output_json: bool = _JSON,
) -> None:
    """Stop a run. Usage already incurred is still billed."""
    with AgentGymClient() as client:
        run = client.optimization_runs.stop(run_id)
    if output_json:
        _dump(run)
        return
    console.print(f"Optimization run {run['id']}: {_status(run)}")


@auto_engineer_app.command("wait")
def wait_run(
    run_id: str = typer.Argument(..., help="Optimization run ID."),
    timeout: float = typer.Option(6 * 3600.0, "--timeout", help="Seconds to wait."),
    interval: float = _INTERVAL,
    after: int | None = typer.Option(
        None, "--after", help="Only show events after this sequence number."
    ),
    quiet: bool = typer.Option(False, "--quiet", help="Do not print activity events."),
    output_json: bool = _JSON,
) -> None:
    """Follow a run's activity until it finishes. Exits with 1 if the run failed."""
    with AgentGymClient() as client:
        _wait_and_report(
            client,
            run_id,
            timeout,
            interval,
            quiet=quiet or output_json,
            output_json=output_json,
            events_after=after,
        )


@auto_engineer_app.command("export")
def export_variant(
    run_id: str = typer.Argument(..., help="Optimization run ID."),
    variant: str | None = typer.Option(
        None, "--variant", help="Variant name; defaults to the run's winner."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Python file to write; prints to stdout without it."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing file."),
) -> None:
    """Download a variant's code as a single Python file."""
    if output is not None and output.exists() and not overwrite:
        raise typer.BadParameter(f"{output} exists; pass --overwrite to replace it")
    with AgentGymClient() as client:
        code = client.optimization_runs.export_variant_code(run_id, variant=variant)
    if output is None:
        sys.stdout.write(code)
        return
    atomic_write_bytes(output, code.encode("utf-8"))
    console.print(f"[green]Variant code written:[/green] {output}")


@auto_engineer_app.command("activity")
def run_activity(
    run_id: str = typer.Argument(..., help="Optimization run ID."),
    after: int | None = typer.Option(None, "--after", help="Newer events after this cursor."),
    before: int | None = typer.Option(None, "--before", help="Older events before this cursor."),
    all_events: bool = typer.Option(
        False, "--all", help="All activity recorded so far, oldest first."
    ),
    output_json: bool = _JSON,
) -> None:
    """Show one page of a run's activity trail (the latest by default)."""
    with AgentGymClient() as client:
        if all_events:
            if before is not None:
                raise typer.BadParameter("--all cannot be combined with --before")
            events = list(client.optimization_runs.iter_activity(run_id, after=after or 0))
            if output_json:
                _dump(events)
                return
            for event in events:
                _print_event(event)
            return
        page = client.optimization_runs.get_activity(run_id, after=after, before=before)
    if output_json:
        _dump(page)
        return
    for event in page.get("events") or []:
        _print_event(event)
    console.print(
        f"cursor={page.get('cursor')} before={page.get('before')} "
        f"has_more={page.get('hasMore')} capture={page.get('captureStatus')}",
        style="dim",
    )


def list_environments(output_json: bool = _JSON) -> None:
    """List published execution environments available to the AI Application."""
    with AgentGymClient() as client:
        result = client.list_execution_environments()
    if output_json:
        _dump(result)
        return
    environments = result.get("environments") or []
    if result.get("defaultUnavailable"):
        _err_console.print(
            "Warning: the AI Application's default execution environment was revoked or is no "
            "longer available. Runs without an explicit environment version are refused until "
            "another default is selected in the dashboard.",
            style="yellow",
        )
    elif not result.get("defaultVersionId"):
        console.print(
            "No default execution environment: runs without an explicit environment version "
            "run without one.",
            style="dim",
        )
    if not environments:
        console.print("No execution environments.", style="dim")
        return
    table = Table(title=f"Execution environments ({len(environments)})")
    table.add_column("Name")
    table.add_column("Version ID", style="cyan", no_wrap=True)
    table.add_column("Version")
    table.add_column("Scope")
    table.add_column("Default")
    table.add_column("Models")
    table.add_column("Credentials")
    table.add_column("Network routes")
    for environment in environments:
        models = environment.get("models") or {}
        allowed = models.get("allowedIds") or models.get("allowedProviders") or []
        routes = (environment.get("network") or {}).get("routes") or []
        version = f"v{environment.get('version', '')}"
        if environment.get("isLatest") is False:
            version += " (not latest)"
        default = ""
        if environment.get("isDefault"):
            default = "yes (pinned)" if environment.get("isLatest") is False else "yes"
        table.add_row(
            environment.get("name", ""),
            environment.get("versionId", ""),
            version,
            environment.get("scope", ""),
            default,
            ", ".join(allowed) if allowed else "all",
            ", ".join(models.get("credentialModes") or []) or "-",
            ", ".join(route.get("host", "") for route in routes) or "-",
        )
    console.print(table)
