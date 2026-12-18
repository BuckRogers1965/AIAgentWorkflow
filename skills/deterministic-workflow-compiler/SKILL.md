---
name: deterministic-workflow-compiler
description: Author AIAgentWorkflow agents (proc/template/workflow) in config.json; package vibe-coded prototypes into tested, schedulable workflows; gate scheduling on test_runner.py passing.
---

# Deterministic Workflow Compiler

The LLM is a compiler front-end, not a runtime CPU. Conversational AI happens at build time only; runtime is pure deterministic Python. Never let an LLM improvise a cron job or multi-step pipeline at runtime.

## The fractal axiom

An agent IS a workflow, and a workflow IS an agent. Three primitives share one interface:
- **proc**: atomic unit of action (Python function). Owns its failure modes.
- **template**: atomic unit of deterministic data formatting. Owns hydration only.
- **workflow**: composite graph orchestrating other agents. Owns composition only.

All three expose the same `inputs` / `optional_inputs` / `outputs` contract. Any sequence of steps can be promoted to a reusable workflow agent — that promotion is the core refactor move.

## Authoring procedure (every entry, no exceptions)

1. **Sample before reading.** config.json is large (290KB+, 142 agents). Load with python3 json, print top-level keys, count agents by type, list namespaces. Never read the file whole.
2. **Contract first.** Write `inputs`, `optional_inputs`, `outputs` before any code. The contract is the unit's identity; the version number is derived from it (change to inputs/outputs or deleting an optional input = major increment; anything else = minor).
3. **Namespace discipline.** Keep entries in the URL-style scheme (`/api/...`, `/protocol/...`, `/data/...`, `/template/...`). The namespace is the departmental org chart.
4. **Ownership rule.** A proc owns retries, timeouts, security policy, and returns the consistent `(content, {"status": {"value": 0|1, "reason": ...}})` shape — it never throws. A template owns `{placeholder}` formatting. A workflow owns step order and `$param` substitution. Never leak retry/timeout logic into workflows or templates.
5. **Optional inputs are the concession surface.** Each tunable (e.g. `max_retries`, `retry_delays`, `timeout_seconds`) is a documented decision about what callers may override; defaults live in the proc, ranges documented in `help`, boundaries tested.
6. **Procs carry source inline** (`function` + `function_def`) so the unit is self-contained in the chart. Function signature maps inputs positionally, optional inputs as keyword args with defaults, plus the engine-injected `output: list` argument.
7. **Use aliases, not hardcoded endpoints.** `aliases.hosts` / `aliases.models` decouple the chart from concrete infrastructure.
8. **Test gate.** Every workflow must have `run_config.test_cases` with populated `assertions` before it is scheduled or marked complete. Empty assertions = not yet real. Run: `python3 unit_testing/test_runner.py --config ../config.json`. Green tests are the only path to `openclaw cron`.

## Test-runner schema (learned the hard way)

The test runner expects a specific assertion schema. Getting it wrong produces KeyError crashes, not clean failures:

```json
{
  "run_config": {
    "test_cases": [
      {
        "name": "my test",
        "inputs": { "to": "ENV_SMTP_TO", "message": "test" },
        "assertions": [
          { "output_variable": "status.value", "assertion_type": "Equals", "expected_value": 0 }
        ]
      }
    ]
  }
}
```

- `output_variable`: dotted path into the result tape; use `status.value` to assert on the status code.
- `assertion_type`: `Equals` or `Regex Match` only.
- `expected_value`: compared as strings after whitespace normalization.

## Workflow agent structure (learned the hard way)

A workflow agent stores `steps` at the **top level** of the agent object, NOT nested under a `workflow` key. Nesting raises `KeyError: 'steps'` at validation time:

```json
{
  "type": "workflow",
  "help": "...",
  "inputs": [],
  "optional_inputs": [],
  "outputs": ["result", "status"],
  "steps": [ { "agent": "...", "params": {...}, "output": [...] } ],
  "run_config": { "test_cases": [...] }
}
```

## ENV_ resolution

The engine resolves any string param starting with `ENV_` by looking up the remainder as an environment variable (`os.environ.get(name, value)` — falls back to the literal if unset). Use this for every secret, hostname, and account identifier. The chart declares the env var *name*; the value lives in the environment (e.g. `~/.bashrc` above the non-interactive guard so schedulers see it).

## Messaging-channel procs (learned the hard way)

When a channel daemon holds an **exclusive lock** on its config file (e.g. signal-cli), a second process invoking the channel's own CLI hangs forever ("Config file is in use by another instance"). Route messaging procs through the **gateway CLI** instead (`openclaw message send --channel <channel> --target <recipient> --message <text>`). The gateway owns the channel connection, account identity, and delivery; the proc owns only retry/backoff and recipient validation around the CLI call.

## Completion criteria

- Entry has help, contract, implementation, and ≥1 test case with assertions.
- test_runner.py passes for the entry.
- Version bumped per the emergent rule if the contract changed.
- No secrets in config.json (see zero-trust-proc-sandbox).
