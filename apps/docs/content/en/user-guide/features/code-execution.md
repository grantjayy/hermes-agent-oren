---
sidebar_position: 8
title: "Code Execution"
description: "Programmatic Python execution with RPC tool access — collapse multi-step workflows into a single turn"
---

# Code Execution (Programmatic Tool Calling)

The `execute_code` tool lets the agent write Python scripts that call Hermes tools programmatically, collapsing multi-step workflows into a single LLM turn. The script runs in a child process on the agent host, communicating with Hermes over a Unix domain socket RPC.

## How It Works

1. The agent writes a Python script using `from hermes_tools import ...`
2. Hermes generates a `hermes_tools.py` stub module with RPC functions
3. Hermes opens a Unix domain socket and starts an RPC listener thread
4. The script runs in a child process — tool calls travel over the socket back to Hermes
5. Only the script's `print()` output is returned to the LLM; intermediate tool results never enter the context window

```python
# The agent can write scripts like:
from hermes_tools import web_search, web_extract

results = web_search("Python 3.13 features", limit=5)
for r in results["data"]["web"]:
    content = web_extract([r["url"]])
    # ... filter and process ...
print(summary)
```

**Available tools inside scripts:** `web_search`, `web_extract`, `read_file`, `write_file`, `search_files`, `patch`, `terminal` (foreground only).
<!-- FORK-BEGIN code-mode-bridge-docs -->

### Tool Search helpers (opt-in)

When [Tool Search](./tool-search.md) defers tools, a script can also find and call them, so it can fetch and filter in Python without a model turn between steps. This is off by default. Turn on each helper by name with `code_execution.extra_allowed_tools`:

```yaml
code_execution:
  extra_allowed_tools: [tool_search, tool_describe, tool_call]   # default: []
```

- `tool_search(queries, limit=None)` returns `{"results": [{"query", "matches": [name, ...]}], "tools": {name: {"description", "required", ...}}}`.
- `tool_describe(names)` returns `{"tools": {name: {"description", "parameters"}}}`, with unknown names in `not_found`.
- `tool_call(name, arguments=None)` runs one tool from the session, direct or deferred, through the session's own handler, and returns that tool's own result. Call it once per tool; there is no batch form. Two exceptions to "the tool's own result":
  - A connector tool (`connectors__<connector>__<tool>`) returns the connector envelope `{"results": [{"index", "name", "response"}], "success_count", "error_count", "total_count"}`. A failed connector call carries `"error": {"code", "message", ...}` in place of `"response"`.
  - A refused call returns `{"error": "..."}`. Reasons include a tool outside the session, arguments that fail the tool's schema, a plugin or approval block, the cell's `max_tool_calls` budget, and a tool that returns an image, which a script cannot receive. That error says how to call the tool outside Python: by its own name when the session lists it directly, otherwise with the top-level `tool_call`.

```python
from hermes_tools import tool_search, tool_call

name = tool_search(["github list issues"])["results"][0]["matches"][0]
issues = tool_call(name, {"repo": "owner/repo"})
print([i["title"] for i in issues.get("issues", []) if "bug" in i.get("labels", [])])
```

With `tool_call`, a script also gets `parallel(calls)`, which runs independent calls at the same time. It takes a list of `(tool name, arguments)` pairs for any tool the script or the session has, and returns their results in the same order. A loop or a thread pool runs the same calls one by one.

```python
from hermes_tools import parallel

pages = parallel([("web_extract", {"urls": [u]}) for u in urls] + [("x_search", {"query": "release feedback"})])
```

Searches, file reads and other calls that Hermes runs side by side in one reply overlap, up to 8 at once. File writes, `terminal`, connector tools and every other tool run alone, in the order given. A failed call returns `{"error": ...}` in its place, and each call counts against the tool call limit.

Limits:

- Only these three names are eligible. Any other name, or a value that is not a list, is ignored with a warning in the log.
- A helper is importable only when the session itself has that Tool Search tool. When Tool Search is off, or it defers nothing and the session has no Connections, the helpers are absent and the `execute_code` description does not list them. With Connections granted, the bridge, and so the helpers, can be active with no deferred local tool.
- Helpers search and call inside the session's own grant, like the session's own `tool_search` and `tool_call`. Search and describe also see the memory-provider and context-engine tools the agent defers. `tool_call` runs each tool through the agent's own handler: a context-engine tool gets the current turn's messages, a memory-provider tool the session's identity, and an agent-level tool (for example `todo_list`, `session_search`, `memory`, `clarify` or `browser_vault`) the session's stores and callbacks. A direct tool is checked against the session's own definition of it before it runs. A tool the session no longer has is refused.
- Two calls are refused by name. `execute_code` cannot run inside a cell, because it would wait on the kernel the cell holds; call it at the top level. A Tool Search helper cannot be the target of `tool_call`.
- `terminal` keeps the limits of the `terminal` helper above on every route: `background`, `pty`, `notify`, `notify_on_complete`, `watch_patterns`, `heartbeat` and `persist_on_release` are dropped before the call runs.
- A user wait (`clarify`, an approval prompt) and a synchronous `delegate_task` are bounded by the cell's timeout. A server that `manage_connections` connects inside a cell is visible from the next cell. A `set_theme` picker or `setup_beat` card shown from a cell gets its own row in the desktop app, under the call id `<execute_code call id>#<n>`, where the user answers it. A call that asks the user nothing, such as a `setup_beat` call that records or skips a beat, adds no row. A `setup_beat` card that the user writes past ends the turn, as it does at the top level.
- A nested helper call is reported like the same call made directly. It runs the real tool's hooks, middleware and approvals, and fires its own `post_tool_call` with the call id `<execute_code call id>#<n>` and the outer API request id. Each helper call counts as one call against `max_tool_calls` (default 50).
- The turn's tool-loop guard sees the whole cell as one `execute_code` call, as it does for the seven tools above. It does not see the calls inside the cell. Inside a cell, the limit on repeats is `max_tool_calls`, not the loop guard. A script can spend the entire budget on one repeated call. Use Python helpers for reads and the top-level `tool_call` for writes. The direct loop guard can stop repeated calls with unchanged results, but it does not prevent duplicate writes. For example, a tool that returns a new receipt each time can send or post more than once.
- When `tool_call` runs a direct or agent-level tool that returns content from an external source (web, browser or MCP tools), the model reads the cell's result inside the same external-data block as that tool's own result, also when the conversation is resumed. Python still receives the tool's result unchanged, and the desktop app shows the cell's own result, also in a reopened chat.
- Only the local session kernel imports the helpers. Remote terminal backends keep the seven tools above.
- When a different import fails in a cell with the helpers on, the failure hint can still list only the seven tools above.
<!-- FORK-END code-mode-bridge-docs -->

## When the Agent Uses This

The agent uses `execute_code` when there are:

- **3+ tool calls** with processing logic between them
- Bulk data filtering or conditional branching
- Loops over results

The key benefit: intermediate tool results never enter the context window — only the final `print()` output comes back, dramatically reducing token usage.

## Practical Examples

### Data Processing Pipeline

```python
from hermes_tools import search_files, read_file
import json

# Find all config files and extract database settings
matches = search_files("database", path=".", file_glob="*.yaml", limit=20)
configs = []
for match in matches.get("matches", []):
    content = read_file(match["path"])
    configs.append({"file": match["path"], "preview": content["content"][:200]})

print(json.dumps(configs, indent=2))
```

### Multi-Step Web Research

```python
from hermes_tools import web_search, web_extract
import json

# Search, extract, and summarize in one turn
results = web_search("Rust async runtime comparison 2025", limit=5)
summaries = []
for r in results["data"]["web"]:
    page = web_extract([r["url"]])
    for p in page.get("results", []):
        if p.get("content"):
            summaries.append({
                "title": r["title"],
                "url": r["url"],
                "excerpt": p["content"][:500]
            })

print(json.dumps(summaries, indent=2))
```

### Bulk File Refactoring

```python
from hermes_tools import search_files, read_file, patch

# Find all Python files using deprecated API and fix them
matches = search_files("old_api_call", path="src/", file_glob="*.py")
fixed = 0
for match in matches.get("matches", []):
    result = patch(
        path=match["path"],
        old_string="old_api_call(",
        new_string="new_api_call(",
        replace_all=True
    )
    if "error" not in str(result):
        fixed += 1

print(f"Fixed {fixed} files out of {len(matches.get('matches', []))} matches")
```

### Build and Test Pipeline

```python
from hermes_tools import terminal, read_file
import json

# Run tests, parse results, and report
result = terminal("cd /project && python -m pytest --tb=short -q 2>&1", timeout=120)
output = result.get("output", "")

# Parse test output
passed = output.count(" passed")
failed = output.count(" failed")
errors = output.count(" error")

report = {
    "passed": passed,
    "failed": failed,
    "errors": errors,
    "exit_code": result.get("exit_code", -1),
    "summary": output[-500:] if len(output) > 500 else output
}

print(json.dumps(report, indent=2))
```

## Execution Mode

`execute_code` has two execution modes controlled by `code_execution.mode` in `~/.hermes/config.yaml`:

| Mode | Working directory | Python interpreter |
|------|-------------------|--------------------|
| **`project`** (default) | The session's working directory (same as `terminal()`) | Active `VIRTUAL_ENV` / `CONDA_PREFIX` python, falling back to Hermes's own python |
| `strict` | A temp staging directory isolated from the user's project | `sys.executable` (Hermes's own python) |

**When to leave it on `project`:** you want `import pandas`, `from my_project import foo`, or relative paths like `open(".env")` to work the same way they do in `terminal()`. This is almost always what you want.

**When to flip to `strict`:** you need maximum reproducibility — you want the same interpreter every session regardless of which venv the user activated, and you want scripts quarantined from the project tree (no risk of accidentally reading project files through a relative path).

```yaml
# ~/.hermes/config.yaml
code_execution:
  mode: project   # or "strict"
```

Fallback behavior in `project` mode: if `VIRTUAL_ENV` / `CONDA_PREFIX` is unset, broken, or points at a Python older than 3.8, the resolver falls back cleanly to `sys.executable` — it never leaves the agent without a working interpreter.

Security-critical invariants are identical across both modes:

- environment scrubbing (API keys, tokens, credentials stripped)
- tool whitelist (scripts cannot call `execute_code` recursively, `delegate_task`, or MCP tools)
- resource limits (timeout, stdout cap, tool-call cap)

Switching mode changes where scripts run and which interpreter runs them, not what credentials they can see or which tools they can call.

## Persistent session kernel

Calls reuse a Python child for the same session, execution mode, interpreter,
and tool set. Imports, variables, and loaded data can persist between cells.
The child environment is fixed when the kernel starts.

Changing directory with `terminal` (`cd some/dir`) keeps the same kernel: the
next cell runs in the new directory with its variables intact. A cell's own
`os.chdir()` also carries over to later cells until the terminal directory
changes again.

Pass `reset: true` to discard that kernel state. A timeout or interrupted kernel
can also lose it. Do not assume that a later terminal environment change is
already visible inside an existing kernel. The old `code_execution.kernel_mode`
setting is no longer a separate switch.

## Resource Limits

| Resource | Limit | Notes |
|----------|-------|-------|
| **Timeout** | 5 minutes (300s) | Script is killed with SIGTERM, then SIGKILL after 5s grace |
| **Stdout** | 50 KB | Shown head-and-tail inline; the full output is saved to `~/.hermes/cache/exec/` and the path is included in the result |
| **Stderr** | 10 KB from subprocesses | Included in the output. Past the limit, the start is kept with a notice of how much is missing |
| **Tool calls** | 50 per execution | Error returned when limit reached |
| **Tool call size** | About 64 MiB per call | Fixed, not configurable. On the local kernel, one `hermes_tools` call whose JSON-encoded request (tool name and arguments) grows past this before it ends is not read further: the call fails, usually with a connection error, and later calls work. The size is checked between socket reads, so a request up to one read (64 KiB) larger can still be served |

The table shows defaults. The tool description shows the limits in effect when Hermes builds it. After editing the limits, start a new session to refresh that description. Execution uses the current configuration. Use a positive integer for the timeout because local and remote kernels handle zero differently. Set both limits in `config.yaml`:

```yaml
# In ~/.hermes/config.yaml
code_execution:
  mode: project      # project (default) | strict
  timeout: 300       # Max seconds per script (default: 300)
  max_tool_calls: 50 # Max tool calls per execution (default: 50)
```

## State Between Calls (the session kernel)

On the local terminal backend, `execute_code` does not start a fresh interpreter for every call. Each session owns a persistent Python kernel, so variables, imports, and loaded data from one call are available in the next. The agent can load a dataset once and query it across several turns instead of re-reading it every time. Subagents get their own kernel; kernels are never shared across sessions. A subagent's kernel lives exactly as long as the subagent: it is exempt from the live-kernel cap while the subagent runs (a wide fan-out no longer evicts a sibling's kernel mid-task) and is disposed when the subagent finishes.

What ends a kernel:

- **Timeout or interrupt.** A cell that hits the timeout (or is interrupted) kills the kernel process and its state is lost on purpose; the result says so, includes what the cell had printed up to that point (the first million characters), and the next call starts a fresh kernel.
- **`reset=true`.** The agent can pass `reset: true` to discard the kernel's state and start clean. This is also the way to pick up environment changes: a kernel's environment is frozen when it spawns, so a newly allowlisted passthrough variable is invisible until the kernel is reset.
- **Idle timeout and eviction.** Kernels die with the session, after `code_execution.kernel_idle_timeout` idle seconds (default 1800), or when more than `code_execution.max_session_kernels` (default 4) top-level sessions' kernels are alive and the oldest is evicted (running subagents' kernels do not count against the cap). A kernel can also exit on its own. In each of these cases the session's next call that starts a replacement reports `state_lost: true` and a `note` naming the cause, so the agent knows why its earlier variables are gone instead of guessing from a `NameError`. A report that cannot be delivered (the replacement fails to start and the call falls back to a one-shot run) waits for the following call. `reset=true`, `/new` and session close are deliberate and report nothing.

Every desktop chat, and every chat a gateway serves, shares one backend process and therefore one cap (local and remote-backend kernels are counted separately). If more chats use `execute_code` at the same time than the cap allows, raise `max_session_kernels`: an idle kernel costs tens of MB.

**Edited modules.** A kernel keeps every module it has imported, so after a project file is edited the next cell still runs the code that was loaded earlier. When that happens the result carries a warning naming the edited modules (`warning` on the local kernel, `kernel.warning` on remote backends), and the agent can either `importlib.reload()` them or pass `reset: true`. Kernel state is never discarded for this; standard-library and installed packages are not watched.

The security envelope is the same as a one-shot script: environment scrubbing, the tool whitelist, and the per-call tool budget all apply to every cell, and tool-call authority (approvals, session, allow-list) is rebound on each cell.

```yaml
# ~/.hermes/config.yaml
code_execution:
  kernel_idle_timeout: 1800   # seconds a kernel may sit idle before it is reaped
  max_session_kernels: 4      # kernels kept alive at once; oldest is evicted past this
```

**Remote backends** (Docker, SSH, Modal) run a remote session kernel with the same contract. If the kernel cannot be spawned on the backend, Hermes falls back to running each call as a standalone script and says so in the result.

**Large command output.** Inside a script, `terminal()` returns the command's output whole up to 5,000,000 characters, so `json.loads(terminal("gh api ...")["output"])` parses. If you changed [`tool_output.max_bytes`](../configuration.mdx) from its default of 50,000, your limit applies inside scripts too. What a script prints is still limited as below.

**Large output.** Stdout over 50 KB, including what subprocesses print, is shown head-and-tail inline, and the full text is saved under `~/.hermes/cache/exec/` with the path included in the result, so the agent can page through it with `read_file` instead of re-running the script.

## How Tool Calls Work Inside Scripts

When your script calls a function like `web_search("query")`:

1. The call is serialized to JSON and sent over a Unix domain socket to the parent process
2. The parent dispatches through the standard `handle_function_call` handler
3. The result is sent back over the socket
4. The function returns the parsed result

This means tool calls inside scripts behave identically to normal tool calls — same rate limits, same error handling, same capabilities. Two things differ: `terminal()` is foreground-only (no `background` or `pty` parameters), and the `device` parameter is refused. `terminal` and the file tools called from a script always use the agent's own terminal backend; they cannot be sent to [your computer](execution-on-this-computer.md) or a saved machine. The agent uses `device` in a tool call of its own.

## Error Handling

When a script fails, the agent receives structured error information:

- **Non-zero exit code**: stderr is included in the output so the agent sees the full traceback
- **Timeout**: Script is killed and the agent sees `"Script timed out after 300s and was killed."`
- **Interruption**: If the user sends a new message during execution, the script is terminated and the agent sees `[execution interrupted — user sent a new message]`
- **Tool call limit**: Calls beyond the limit (default 50) return an error without running. The first such refusal also appears in `tool_errors`, even if the script finishes normally. `tool_calls_made` counts only dispatched calls. Check for incomplete results and continue with the remaining work in a new cell.

The response always includes `status` (success/error/timeout/interrupted), `output`, `tool_calls_made`, and `duration_seconds`.

## Security

:::danger[Security Model]
The child process runs with a **minimal environment**. API keys, tokens, and credentials are stripped by default. The script accesses tools exclusively via the RPC channel — it cannot read secrets from environment variables unless explicitly allowed.
:::

Environment variables containing `KEY`, `TOKEN`, `SECRET`, `PASSWORD`, `CREDENTIAL`, `PASSWD`, or `AUTH` in their names are excluded, and so are names ending in `_PASS`, database URLs with a password in them (such as `postgres://user:password@host`; PostgreSQL, CockroachDB, MySQL, MariaDB, SQL Server, Oracle, ClickHouse, MongoDB, Redis and AMQP URLs are checked), and the names an installed plugin declares secret (a `type: secret` setting; for plugins other than platform plugins also a `requires_env` entry marked `secret` or `password`). Only safe system variables (`PATH`, `HOME`, `LANG`, `SHELL`, `PYTHONPATH`, `VIRTUAL_ENV`, etc.) are passed through. When one Hermes process serves several profiles, a script run for another profile starts without the values of the profile Hermes was started with (its `.env`), as terminal commands do; process-wide names such as `PATH`, `LANG`, `PYTHONPATH` and `VIRTUAL_ENV` keep the value Hermes was started with, also when that profile's `.env` sets its own.

Approvals: gateway sessions approve a script as a whole before it runs. In a local CLI, TUI, Desktop or ACP session, a turn you typed gets no whole-script prompt: Python-level file and process operations in the script run unprompted and only its `terminal()` calls ask. Injected and automation turns keep the whole-script prompt. Set `approvals.ask_in_local_turns.execute_code: true` to get the whole-script prompt in the turns you type too. See [`execute_code` scripts](../security.md#execute-code-scripts).

### Skill Environment Variable Passthrough

When a skill declares `required_environment_variables` in its frontmatter, those variables are **automatically passed through** to both `execute_code` and `terminal` child processes after the skill is loaded. This lets skills use their declared API keys without weakening the security posture for arbitrary code.

For non-skill use cases, you can explicitly allowlist variables in `config.yaml`:

```yaml
terminal:
  env_passthrough:
    - MY_CUSTOM_KEY
    - ANOTHER_TOKEN
```

See the [Security guide](../security.md#environment-variable-passthrough) for full details.

### `HERMES_*` variables in the child

The child process receives only a small, fixed set of operational `HERMES_*`
variables by exact name:

- `HERMES_HOME`
- `HERMES_PROFILE`
- `HERMES_CONFIG`
- `HERMES_ENV`

(plus `HERMES_RPC_DIR` / `HERMES_RPC_SOCKET` / `TZ` / `HOME`, which Hermes
injects explicitly so the RPC channel works).

:::note[Behavior change]
Earlier versions passed **any** variable whose name began with `HERMES_`
through to the child. That broad prefix was removed for security hardening: it
could leak `HERMES_*`-named configuration that doesn't match a secret substring
(for example `HERMES_BASE_URL`, `HERMES_KANBAN_DB`, or a `HERMES_*_WEBHOOK`
endpoint) into arbitrary sandboxed code.

If an `execute_code` script — or a repo/plugin module it imports at import time
— relied on a `HERMES_*` variable outside the four operational names above, it
will now find that variable **unset** in the child. The drop is intentional,
not a bug.
:::

**Workaround — opt the variable back in explicitly.** Both routes pass the
variable through `execute_code` *and* `terminal` children, and neither weakens
the secret-stripping guarantee (Hermes-managed provider credentials can never
be re-allowed this way):

1. **Per-machine, in `config.yaml`** — add the exact variable name to the
   passthrough allowlist:

   ```yaml
   terminal:
     env_passthrough:
       - HERMES_KANBAN_DB
       - HERMES_BASE_URL
   ```

2. **Per-skill, in the skill's frontmatter** — declare it so it is registered
   automatically whenever that skill is loaded:

   ```yaml
   required_environment_variables:
     - HERMES_KANBAN_DB
   ```

**Diagnosing it.** When the child drops one or more non-allowlisted `HERMES_*`
variables, Hermes emits a one-line `debug` log naming them and pointing at the
`env_passthrough` escape hatch. Run with debug logging (`hermes logs --level
DEBUG`, or check `~/.hermes/logs/agent.log`) and look for
`execute_code: dropped N non-allowlisted HERMES_* var(s)` if a script behaves
as though a `HERMES_*` variable is missing.

Hermes always writes the script and the auto-generated `hermes_tools.py` RPC stub into a temp staging directory that is cleaned up after execution. In `strict` mode the script also *runs* there; in `project` mode it runs in the session's working directory (the staging directory stays on `PYTHONPATH` so imports still resolve). The child process runs in its own process group so it can be cleanly killed on timeout or interruption.

## execute_code vs terminal

| Use Case | execute_code | terminal |
|----------|-------------|----------|
| Multi-step workflows with tool calls between | ✅ | ❌ |
| Simple shell command | ❌ | ✅ |
| Filtering/processing large tool outputs | ✅ | ❌ |
| Running a build or test suite | ❌ | ✅ |
| Looping over search results | ✅ | ❌ |
| Interactive/background processes | ❌ | ✅ |
| Needs API keys in environment | ⚠️ Only via [passthrough](../security.md#environment-variable-passthrough) | ✅ (most pass through) |

**Rule of thumb:** Use `execute_code` when you need to call Hermes tools programmatically with logic between calls. Use `terminal` for running shell commands, builds, and processes.

## Platform Support

Code execution is available on **Linux, macOS, and Windows**. On Linux and macOS the RPC channel uses a Unix domain socket; on Windows, where `AF_UNIX` is unreliable, Hermes automatically falls back to a loopback TCP socket for the sandbox RPC transport. Remote terminal backends (Docker/SSH/Modal/etc.) use a file-based RPC transport instead and additionally require Python 3 inside the backend.
