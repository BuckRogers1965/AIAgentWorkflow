---
name: zero-trust-proc-sandbox
description: Enforce zero-trust secret handling and OS isolation for AIAgentWorkflow procs; credentials never live in config.json or prompt templates; execution wrapped in bubblewrap/read-only FS/network allowlists; native package managers only.
---

# Zero-Trust Proc Sandbox

Never give an LLM the keys to the kingdom. Secrets are resolved strictly inside proc boundaries, invisible to the LLM at build time.

## Rules

1. **No secrets in the chart.** config.json, prompt templates, workflow step params, and `run_config` never contain API keys, tokens, passwords, or connection strings. If an agent needs a credential, it resolves it at runtime from an env var, a secrets store, or a compiled adapter — the contract declares the credential *name*, never its value.
2. **Credentials live in adapters.** Following the healthcare-interface pattern: secrets are locked inside compiled or pre-verified proc boundaries, not floating in routing configs. A proc that touches a secret declares it in `help` as a required environment variable (e.g. `SMTP_PASS`), and the workflow graph passes no secret-shaped strings.
3. **ENV_ is the only secret channel.** Every secret-shaped value in a test case or workflow param is an `ENV_<NAME>` reference. The values live in the environment (`~/.bashrc` above the non-interactive guard so schedulers see them). The chart stays diffable and shareable; the environment carries the secrets.
4. **OS isolation for authored procs.** When OpenClaw authors a new Python proc that executes untrusted input or external code, wrap execution in lightweight isolation: bubblewrap (bwrap) with read-only filesystem mounts, network allowlists restricted to the endpoints the proc actually needs, and a non-root user. Prefer the platform's native mechanism (systemd sandbox options, firejail) where available.
5. **Native package managers only.** Install dependencies with the platform's native tooling — pacman on Arch/Omarchy, apt on Debian/Ubuntu, pipx for Python CLI tools in isolated venvs. Never assume macOS Homebrew or x86_64-only binaries; the target may be ARM64 Linux or a home lab.
6. **Prompt injection cannot hijack control flow.** Because tools run before the template and the LLM call is stateless text-in/text-out, untrusted external text injected into a template variable can alter content but never control flow. Preserve this by never adding tool-calling loops inside the inference step.
7. **Least privilege by default.** New procs get the minimum filesystem, network, and credential scope that passes their test cases. Widening scope is a major-increment event (contract change) and requires re-testing.

## Verification

Before considering any entry check-in-ready:

```bash
# 1. No key-shaped strings in the chart
grep -iE "password|secret|token|api[_-]?key|app[_-]?password" config.json | grep -v "ENV_" | grep -v '"help"'

# 2. No hardcoded infrastructure values
grep -oE "192\.168\.[0-9]+\.[0-9]+|[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}|\+[0-9]{10,}" config.json | sort -u

# 3. Test gate passes
python3 unit_testing/test_runner.py --config config.json --lib-path .
```

## Completion criteria

- `grep` of config.json for key-shaped strings returns nothing sensitive.
- Every credentialed proc documents its env var in `help`.
- Authored procs that execute external/untrusted code run under isolation.
- test_runner.py passes after any sandbox change.
