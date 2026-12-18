# AIAgentWorkflow — Project Tracker

> Living document tracking analysis, tasks, and results for the AIAgentWorkflow framework.
> Created: 2026-12-16 · Maintained by: OpenClaw (main session) · Owner: J. Rogers

## Current State (as of 2026-12-16)

- **142 agents** in config.json: 71 proc, 39 template, 32 workflow
- **Test coverage: 13/142 agents have real assertions** (8 proc, 4 template, 1 workflow); 10 agents have test_cases with empty assertion arrays
- **Secrets discipline: correct** — credentials use `ENV_` prefix resolved at engine runtime; one XOR placeholder; zero plaintext secrets in chart
- **Composition depth proven**: story_generator is a 30-step workflow; essay_generation is 8 steps
- **Skills published** (personal library, 2026-12-16): deterministic-workflow-compiler, zero-trust-proc-sandbox, workflow-mcp-http-bridge, dataobj-live-fabric

## Department Map

| Department | Agents | Status |
|---|---|---|
| Story pipeline | 23 | Most developed; 30-step workflows; untested contracts |
| Network transport | 19 | Strong (http/ftp/scp/smb/ssh); retry policy owned by smart_http_get |
| Data transform | 18 | Solid primitives |
| AI completion | 12 | ollama/groq/hugging/chatgpt + handlers |
| Loop control | 11 | Structural debt: 4 beta variants of start/end — consolidation candidate |
| Utility (unnamed bucket) | 39 | Namespace discipline inconsistent (`two_plus_two`, `pasted_agent_1`, `sqlite test` w/ space) |
| Database | 6 | sqlite/mysql/postgres/oracle/mssql — single-call only |
| Storage (s3) | 3 | get/list/put |
| File IO | 6 | read/write/copy |
| Search/research | 5 | google search, research agent, rag_annotate |

## Capability Gaps (from 2026-12-16 sweep)

Missing capability classes, ranked by unlock value:

1. **Notification/output routing** (smtp, webhook, signal/telegram/matrix) — results currently terminate inside the chart; no delivery layer exists
2. **Idempotency/dedup/cache** — nothing prevents re-running a side effect twice; unsafe for scheduling
3. **Sanitize/redact/PII** — external text ingested (search/fetch) with no contract-level scrubbing
4. **Health/monitor** — no way to ask the chart how it's doing
5. **Batch/pagination/throttle** — DB and network procs are single-call only; queue service unused for this
6. **Compression/archive, backup/restore, schema validation, hash/checksum** — lower priority, fill as needed

## Tasks

### Open

- [ ] **T1: Test coverage pass — story pipeline** (priority: high)
  Populate assertions on story pipeline test_cases; prove the gate end-to-end with test_runner.py. This is the demo department.
- [ ] **T2: Add notify department** (priority: high)
  One proc owning delivery failure modes (retry, backoff, channel failover); channels as optional inputs; fixture-tested.
- [ ] **T3: Add dedup + sanitize procs** (priority: high)
  Content-hash dedup for idempotent scheduling; sanitize proc with policy input for ingested text.
- [ ] **T4: Loop control consolidation** (priority: medium)
  Collapse 11 loop agents (start/end × 4 betas) into one primitive with policy as optional inputs; retire versions per emergent rule.
- [ ] **T5: Namespace discipline pass on utility bucket** (priority: medium)
  Apply URL-style naming to the 39 unnamed agents; makes the org chart legible.
- [ ] **T6: Batch/pagination/throttle primitives** (priority: medium)
  Required before any large-fetch workflow; connects to service_demos/queue.
- [ ] **T7: Health/monitor proc** (priority: low)
  Canary workflow runner + status report; the department head's morning dashboard.
- [ ] **T8: DataObj proof point for published blog post** (priority: low)
  Blog post's only unverifiable claim (~2,000-line C core, Pico W, <20MB); add demo artifact/benchmark.

### Done

- [x] **D1: Four OpenClaw skills authored and published** (2026-12-16)
  deterministic-workflow-compiler, zero-trust-proc-sandbox, workflow-mcp-http-bridge, dataobj-live-fabric → personal skill library, activated for session.
- [x] **D2: Chart analysis complete** (2026-12-16)
  Structural sample of config.json: 142 agents, type counts, namespace map, test coverage, secrets audit, capability gap sweep. Results recorded above.
- [x] **D3: Vibe-to-Verified blog post published** (by 2026-12-16)
  https://mystry-geek.blogspot.com/2026/12/vibe-to-verified-enterprise-grade.html

## Analysis Log

### 2026-12-16 — Initial chart analysis
- Sampled config.json structurally (never read whole): top-level keys = workflow_settings, gui_settings, aliases, hosts, services, GUI, agents.
- Agent counts: 71 proc / 39 template / 32 workflow = 142. Fractal contract holds: all types expose inputs/optional_inputs/outputs.
- Naming = routing layer: URL-style namespaces; workflows reference agents by path with $param substitution.
- smart_http_get examined: owns retry (3 attempts, delays [5,10,15]), timeout policy (30s secure / 600s insecure), SSRF checks; returns (content, status) and never throws. → codified as the ownership rule in the compiler skill.
- Secrets audit: ENV_ prefix pattern resolved by engine (dynamic_workflows_agents.py:38); no plaintext credentials found. Zero-trust rule honored in practice.
- Test coverage: 13/142 with real assertions; 10 with empty assertion arrays (harness wired, discipline not yet universal).
- Capability sweep found missing: notify, dedup/idempotency, sanitize/PII, health/monitor, batch/throttle, compress, backup, schema validation.
- Story pipeline is the deepest composition (30-step workflow) and the natural first department to verify.

## Principles (codified in skills)

1. Contract first — inputs/optional_inputs/outputs are the unit's identity; version is emergent from contract diffs (major iff contract change).
2. A proc owns its failure modes; a template owns formatting; a workflow owns composition.
3. Optional inputs are the declared concession surface — documented, ranged, tested.
4. Test gate: no entry schedules until test_runner.py passes with populated assertions.
5. Secrets never live in the chart; ENV_ resolution inside proc boundaries.
6. Vibe coding is discovery only; the scheduled version is always the packaged, tested version.
