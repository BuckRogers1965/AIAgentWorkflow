---
name: workflow-mcp-http-bridge
description: Expose verified AIAgentWorkflow workflows as REST endpoints and MCP tools using the config.json contract; auto-generate ~100-line Flask/FastMCP bridge so a multi-step unit-tested DAG appears as one reliable tool call.
---

# Workflow MCP/HTTP Bridge

A verified workflow shouldn't require hand-written API glue to expose to the rest of the ecosystem. The bridge is generated from the chart, never hand-maintained.

## Why this works

config.json already defines every agent's name, description, and inputs/optional_inputs/outputs contract. That contract *is* the API schema. A thin bridge projects each tested workflow as:
- **REST**: `GET /manifest` (machine-readable chart of agents + contracts) and `POST /run/<agent-path>` (execute one agent by name with JSON params).
- **MCP**: each workflow appears as one MCP tool whose inputSchema is derived from the agent's `inputs`/`optional_inputs` and whose description comes from `help`.

To an MCP client (OpenClaw or otherwise), an entire multi-step, unit-tested DAG is a single reliable tool call.

## Build procedure

1. **Generate, don't hand-write.** The bridge reads config.json at startup; adding an agent to the chart exposes it immediately with no bridge edits. Never maintain a parallel list of exposed endpoints.
2. **Expose only tested agents.** The manifest filters to agents whose `run_config.test_cases` have populated assertions. Unverified agents are invisible to the bridge — the test gate is enforced at the exposure layer, not by convention.
3. **Version-stable paths.** Agent names already carry versions (`/api/ai/foo/v1.0`); the bridge preserves them so callers pin contracts. Major-increment changes fork the reference surface; old versions stay addressable until retired.
4. **Failures flow through the contract.** The bridge returns the proc's `(content, status)` shape as JSON — `{"status": {"value": 0|1, "reason": ...}}` — so HTTP/MCP callers see the same success/failure channel as workflow steps. No exception leakage, no 500-shaped surprises.
5. **Auth at the edge, not in the chart.** The bridge binds to loopback by default; remote exposure goes through a reverse proxy with auth. Secrets still resolve inside procs (see zero-trust-proc-sandbox), never in bridge config.
6. **Async for long workflows.** Long-running workflows are dispatched via the queue service (service_demos/queue) rather than blocking the HTTP request; the bridge returns a job id and the caller polls or receives a callback.

## Completion criteria

- `/manifest` lists exactly the tested agents, with contracts matching config.json.
- A round-trip call (REST POST and MCP tool call) to a tested workflow returns the contract-shaped result.
- Adding a new tested agent to config.json requires zero bridge changes.
- test_runner.py still passes after bridge deployment.
