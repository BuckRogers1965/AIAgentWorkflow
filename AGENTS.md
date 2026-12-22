# AIAgentWorkflow Skills

Standard AgentSkills directory tree for authoring, testing, and securing agents in this project. Each skill is a directory containing a `SKILL.md` (the skill contract) and any supporting files.

## Skills

| Skill | Purpose |
|-------|---------|
| [deterministic-workflow-compiler](skills/deterministic-workflow-compiler/SKILL.md) | The authoring discipline: contract-first design, namespace scheme, ownership rules, emergent versioning, and the test gate. |
| [zero-trust-proc-sandbox](skills/zero-trust-proc-sandbox/SKILL.md) | Secret handling and OS isolation: no secrets in the chart, credentials in adapters, sandboxed execution, native package managers. |
| [workflow-mcp-http-bridge](skills/workflow-mcp-http-bridge/SKILL.md) | Exposing workflows as MCP/HTTP services and bridging them to external consumers. |
| [deterministic-workflow-authoring](skills/deterministic-workflow-authoring/SKILL.md) | Authoring, extending, or packaging AIAgentWorkflow agents (~/github/AIAgentWorkflow/config.json); turning vibe-coded prototypes into tested schedulable workf... |

## How to use these skills

These are standard AgentSkills. An AI agent (or human) working on this project should:

1. Read the relevant `SKILL.md` before authoring or modifying agents.
2. Follow the skill's authoring procedure and completion criteria.
3. Run `unit_testing/test_runner.py` as the test gate — green tests are the only path to scheduling.

## Adding a new skill

Create `skills/<skill-name>/SKILL.md` with frontmatter (`name`, `description`) and the skill body. Keep one skill per directory. Reference supporting files by relative path.
