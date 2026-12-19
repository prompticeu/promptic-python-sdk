# Auto Engineer optimization runs

The **Auto Engineer** improves an Agent automatically. It writes complete Agent variants as code,
runs them on every case of the Agent's published benchmark on managed Promptic infrastructure,
scores them with the benchmark's evaluation plan, and builds the next iteration on the winners.
Every scored variant appears on the Agent's leaderboard next to the variants you submit yourself.
One invocation is an **optimization run**.

`AgentGymClient.optimization_runs` and `AsyncAgentGymClient.optimization_runs` start, follow, stop,
and export optimization runs with the same authentication as the rest of the SDK (an AI
Application API key, or a login access token with an AI Application selected).

## When to use it

| Use                                       | When                                                                                     |
| ----------------------------------------- | ---------------------------------------------------------------------------------------- |
| Auto Engineer optimization runs           | You want Promptic to design, run, and iterate on variants for you.                        |
| [External submissions](agent-gym.md)      | You build the variant yourself and run it in your own environment with `run_and_submit()`. |

Both use the same benchmark and leaderboard, so you can mix them: start an optimization run from
a variant you submitted, or download a variant the Auto Engineer wrote and keep developing it
yourself.

Optimization runs are **billed**: engineering, sandbox compute, variant model calls, and
evaluation are charged to the AI Application. They are available only when managed optimization
runs are enabled for your AI Application; otherwise starting a run is refused with
`managed_agent_gym_execution_disabled` and you can submit variants from your own environment
instead.

## Before you start

- Publish the Agent's benchmark. A run always uses the active published version and stays on it.
- Configure at least one evaluator, and add test cases.
- Make sure the AI Application has credits and an active billing setup.

## Estimate, start, wait, inspect, export

```python
from pathlib import Path

from promptic_sdk import AgentGymClient, OptimizationRunConfig

benchmark_id = "<benchmark-uuid>"
config = OptimizationRunConfig(
    max_generations=3,           # iterations, 1-10
    variants_per_generation=2,   # variants per iteration, 1-8
    directive="Validate every extracted field before answering.",
    max_spend_cents=5_000,       # optional hard budget
)

with AgentGymClient() as gym:
    estimate = gym.optimization_runs.estimate(benchmark_id, config)
    if estimate is not None:
        print("max", estimate["maximumCents"], estimate["currency"])
        print("smallest budget", estimate["minimumBudgetCents"])

    run = gym.optimization_runs.start(benchmark_id, config)

    def show(run, events):
        for event in events:
            print(event["seq"], event["eventType"])

    run = gym.optimization_runs.wait(run["id"], poll_interval=15, on_update=show)
    print(run["status"], run["state"].get("best"), run["error"])

    details = gym.optimization_runs.get(run["id"])
    print(details["cost"], details["budget"])

    if run["state"].get("best"):
        code = gym.optimization_runs.export_variant_code(run["id"])
        Path("variant.py").write_text(code)
```

### Settings

`OptimizationRunConfig` fields map one to one to the API's run settings. Unset fields are not
sent, so the platform applies its defaults.

| Field                              | Description                                                                                       |
| ---------------------------------- | ------------------------------------------------------------------------------------------------- |
| `max_generations`                  | Iterations, 1-10. Default 3.                                                                      |
| `variants_per_generation`          | Variants the Auto Engineer designs per iteration, 1-8. Default 3.                                 |
| `winners_per_generation`           | Winners carried into the next iteration; at most `variants_per_generation`.                       |
| `target_score`                     | Stop once the best combined score reaches this value (0-1).                                       |
| `min_improvement`                  | How much an iteration must beat the previous best by to count as an improvement (0-1).            |
| `seed_bundle_refs`                 | Existing variants to start from, as `VariantReference(name, version)` or `{"name", "version"}`.   |
| `execution_environment_version_id` | Execution environment version to pin; defaults to the AI Application's default environment.      |
| `execution_model`                  | Preferred variant model ID. It must be allowed by the execution environment.                     |
| `directive`                        | Instructions every variant in the run follows.                                                     |
| `objective`                        | What the output should optimize for.                                                               |
| `max_spend_cents`                  | Hard spending budget in cents of your billing currency. See [Budgets](#budgets).                  |

The SDK checks types and documented ranges locally; the platform validates everything else and
rejects unknown settings.

### Runs and their progress

`start()`, `get_run()`, `stop()`, `wait()`, and `list()` return the run object:

- `status`: `queued`, `running`, `succeeded`, `failed`, or `stopped`.
- `config`: the settings the run started with, including the pinned
  `execution_environment_version_id`.
- `state`: `generations` (each iteration's variants, leaderboard, and winners), `best` (the best
  variant with `bundle_name`, `bundle_version`, and `combined_score`), `stop_reason`,
  `stop_requested`, `judge_models`, and the pinned `execution_environment`.
- `error`: `None`, or `{"code", "message"}` with a stable failure code.

`state["stop_reason"]` is `None` while the run is active. Afterwards it is one of:

| `stop_reason`            | Meaning                                                              |
| ------------------------ | -------------------------------------------------------------------- |
| `iterations_completed`   | The run finished every planned iteration.                            |
| `target_score_reached`   | Stopped early: the target score was reached.                         |
| `no_improvement`         | Stopped early: the latest iteration did not beat the previous best.  |
| `no_scoreable_winners`   | No variant of the latest iteration could be scored.                  |
| `user_requested`         | Stopped on request.                                                  |
| `spend_budget_exhausted` | The run reached `max_spend_cents`. See [Budgets](#budgets).          |
| `cleanup_failed`         | A sandbox could not be cleaned up.                                   |

Runs that finished before `iterations_completed` existed report `budget_exhausted` for a run
that finished every planned iteration.
- `datasetId` (the benchmark ID), `revisionId` (the pinned benchmark version), and timestamps.

`get(run_id)` also returns `events`, `taskLeaderboard`, `benchmarkProgress`, `cost` (USD, split
into engineering and scoring), and `budget` (`maximumCents`, `chargedCents`, `currency`, or `None`
without a budget). Pass `events_after=<seq>` for newer events only and `events_only=True` to skip
the summary fields; `hasMoreEvents` is `True` when the event page was full.

Models are typed dictionaries of the server's JSON. Fields added by newer servers are kept, and
statuses, stop reasons, and failure codes the SDK does not know yet are passed through unchanged:
treat unknown values as opaque strings.

### Waiting

`wait()` polls until the status is `succeeded`, `failed`, or `stopped` and returns the run. It
raises `TimeoutError` after `max_wait` seconds (default six hours); the run keeps going. With
`on_update(run, new_events)` it also delivers the run's activity from the start (or after
`events_after`) on every poll; the async client accepts sync or async callbacks. A run you stopped
stays `running` with `state["stop_requested"] = True` until its active work has stopped, so
`wait()` keeps polling until it is `stopped`.

### Activity trail

`get_activity(run_id)` returns the latest page of the activity trail; pass `after=page["cursor"]`
for newer events or `before=page["before"]` for older ones. `captureStatus` is `collecting` while
activity is still captured, then `complete` (or `incomplete`). `iter_activity(run_id)` iterates
everything recorded so far, oldest first. The activity trail is informational: use the run's
`state`, the leaderboard, and benchmark results for decisions. The SDK does not wrap the
Server-Sent Events stream; `wait()` polls the same data.

### Export a variant

`export_variant_code(run_id)` returns the run's winning variant as Python source; pass
`variant="<name>"` for another variant the Auto Engineer created in the run. Its entry point is
`run_case(case) -> dict`. Starting variants are not exported from the run, and a run without a
winner yet returns `404`. Variants that call models through Promptic's managed model client only
work inside Promptic; replace those calls with your own provider client before running the code
elsewhere.

### Stop a run

`stop(run_id)` stops a queued run immediately. A running run keeps `status: "running"` with
`state["stop_requested"]` until active work has stopped and its sandbox is cleaned up, then becomes
`stopped`. Stopping prevents further spend; usage already incurred is billed, and scored variants
stay on the leaderboard.

### Continue from a run

`continue_from(run)` starts a new run whose starting variant is the previous run's best variant
(`state["best"]`). It raises `ValueError` when the run has no best variant yet.

Without a config, it uses the same defaults as **Continue from this run** in the dashboard
(`continuation_config(run)` returns them, so you can inspect or adjust them first):

- carried over: `max_generations`, `variants_per_generation`, `execution_model`, and
  `max_spend_cents`. The budget applies again to the new run, which is billed separately; pass a
  config to change it.
- the execution environment: the previous run's pinned version is kept only while it is still
  its environment's latest published version. If the environment was republished, revoked, or is
  no longer available, the new run uses the AI Application's default environment instead.
- not carried over: `directive`, `objective`, `winners_per_generation`, `target_score`,
  `min_improvement`, and the previous starting variants.

With a config, exactly those settings are used and only `seed_bundle_refs` is replaced by the
best variant.

```python
next_run = gym.optimization_runs.continue_from(
    run["id"], OptimizationRunConfig(max_generations=2, max_spend_cents=3_000)
)
```

## Budgets

- `estimate()` returns `minimumCents`, `probableCents`, and `maximumCents` for the Auto Engineer's
  sessions and sandbox compute, the Promptic Credits evaluation may use, and
  `minimumBudgetCents`. It returns `None` when no usage charges apply. Only `max_generations` and
  `variants_per_generation` affect it, and nothing is reserved.
- Without `max_spend_cents`, the run's `maximumCents` is reserved when it starts.
- With `max_spend_cents`, the budget caps the whole run, including variant model calls. It must be
  at least `minimumBudgetCents`; a smaller budget is refused with `spend_budget_below_minimum`
  before a run is created. A run that reaches its budget ends as `stopped` with
  `error.code == "spend_budget_exhausted"`; usage up to that point is billed and its results are
  kept.
- `minimumBudgetCents` covers one iteration. Before each further iteration the run needs at
  least that amount left, so a run with exactly the minimum budget ends after its first
  iteration with `spend_budget_exhausted`, whatever `max_generations` says. For `n` iterations,
  set a budget of about `n` times the minimum, or leave `max_spend_cents` out.
- Variant model calls are not part of the estimate; they are approved and billed per call.
  Variant traces use Promptic Credits as they are stored.

## Execution environments

An execution environment defines what the Auto Engineer and its variants may do: allowed model
providers, models, and regions, network routes, variables, and resource limits. Environments and
their secrets are managed in the dashboard; the SDK lists them read-only:

```python
environments = gym.list_execution_environments()
if environments["defaultUnavailable"]:
    print("The default environment was revoked; pass an explicit version.")
for environment in environments["environments"]:
    print(environment["name"], environment["version"], environment["versionId"],
          "default" if environment["isDefault"] else "")

config = OptimizationRunConfig(
    execution_environment_version_id=environments["defaultVersionId"],
    execution_model="<model-id>",
)
```

Pass an environment's `versionId` as `execution_environment_version_id`. The listing contains
each usable environment's latest published version (`isLatest: true`), most recently created
first. Revoked environments and environments without a published version are not listed.

- `defaultVersionId` is the version a run without an explicit version is pinned to. If the AI
  Application's default is pinned to an older version of an environment, that environment appears
  twice: its latest version, then the pinned default (`isLatest: false`, `isDefault: true`).
- `defaultVersionId` is `None` with `defaultUnavailable: false` when no default is configured;
  runs without an explicit version then run without an environment.
- `defaultVersionId` is `None` with `defaultUnavailable: true` when the configured default was
  revoked or its version is gone. Runs that rely on the default are refused until another default
  is selected in the dashboard; pass an explicit `versionId` in the meantime.

`models.credentialModes` lists the allowed model credentials (`platform` for Promptic-managed,
`byok` for your organization's own provider keys). Empty `allowedProviders` or `allowedIds` allow
all providers or models. A run is pinned to the environment version it started with. Disallowed
preferred models, revoked environments, and a default environment that changed since you reviewed
it are refused before the run starts.

## Errors worth handling

Refusals raise `AgentGymAPIError` with `status_code`, a machine-readable `code`, a readable
`message`, and extra response fields in `details`:

| Status | `code`                                    | Meaning                                                                                 |
| ------ | ----------------------------------------- | --------------------------------------------------------------------------------------- |
| 400    | `http_400`                                | Invalid settings; `details["fieldErrors"]` names the setting.                            |
| 402    | `insufficient_credits`                    | Credit for the run could not be reserved. Add credits or start a smaller run.           |
| 403    | `managed_agent_gym_execution_disabled`    | Managed optimization runs are not enabled for the AI Application.                       |
| 404    | -                                         | The benchmark or run does not exist in this AI Application.                             |
| 409    | `spend_budget_below_minimum`              | `max_spend_cents` is too small; `details["minimumCents"]` and `details["currency"]`.     |
| 409    | `candidate_model_unavailable`             | The preferred model is not allowed, or the environment allows no candidate models.      |
| 409    | `model_unavailable`                       | A model of the run is not available; the message names the model and its role.          |
| 409    | `execution_environment_unavailable`       | The pinned environment version is revoked or unavailable.                               |
| 409    | `default_execution_environment_revoked`   | The AI Application's default environment was revoked; choose another environment.       |
| 409    | `execution_environment_changed`           | The default environment changed after you reviewed it; review it again and restart.     |
| 409    | -                                         | The benchmark is not published.                                                          |
| 503    | `model_catalog_unavailable`               | The run's models cannot be checked right now; retry after a few minutes.                |
| 503    | `gym_loop_dispatch_failed`                | The run could not be queued; nothing is charged and you can start again.                |

When the server sends no machine-readable code (for example 404 or an unpublished benchmark),
`code` repeats the message; branch on `status_code` instead. Billing checks can also refuse a start
with other billing codes.

Runs that fail after starting report `run["error"]["code"]`, for example `engineer_failed`,
`benchmark_failed`, `worker_lost`, `max_duration_exceeded`, `candidate_models_unavailable`,
`candidate_model_spend_denied`, `candidate_model_key_rejected`, `control_plane_unavailable`, or
`internal_error`. Unrecognized errors are reported as `unknown_error`. Most can be retried by
starting a new run, optionally with `continue_from()`.

External submissions are subject to the AI Application's execution environment too: creating a
submission can be refused with `409` and codes such as `execution_environment_unavailable`, raised
as `AgentGymAPIError` with the platform's message.

## CLI

All commands live under `promptic agent-gym auto-engineer` and support `--json`:

```bash
promptic agent-gym environments
promptic agent-gym auto-engineer estimate BENCHMARK_ID --max-generations 2 --variants-per-generation 3
promptic agent-gym auto-engineer start BENCHMARK_ID --max-generations 2 \
  --variants-per-generation 3 --max-spend-cents 5000 --directive directive.md --wait
promptic agent-gym auto-engineer list
promptic agent-gym auto-engineer get RUN_ID
promptic agent-gym auto-engineer wait RUN_ID
promptic agent-gym auto-engineer activity RUN_ID --all
promptic agent-gym auto-engineer export RUN_ID -o variant.py
promptic agent-gym auto-engineer stop RUN_ID
promptic agent-gym auto-engineer continue RUN_ID --max-generations 2
```

`environments` marks the default (and an older pinned default as "not latest") and warns when the
default is unavailable. `continue` uses the dashboard's defaults described above.
`start` and `continue` print the estimated cost and ask for confirmation, because runs are billed;
pass `--yes` to skip both in scripts. Starting variants use `--seed name@version` (repeatable);
`--directive` and `--objective` accept text or a path to a text file. `wait` (and `start --wait`)
prints activity as it arrives and exits with status 1 when the run fails.
