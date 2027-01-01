# Hermes Agent - Development Guide
<!-- FORK-BEGIN foundation -->
## Fork rules (read first)

This repository is Hermes Agent Oren, a fork of upstream Hermes (`NousResearch/hermes-agent`).
The maintainer merges upstream `main` into it often. Every fork line in core makes those merges harder.
A fork that carries too much custom core code becomes impossible to merge, so keep the owned delta small.

### Ask these questions before you build

1. Do we need this at all? If the answer is unclear, ask the maintainer before you build.
2. Does upstream Hermes already do this, or nearly this? If yes, use upstream.
3. Can it be simpler? Choose the smallest change that solves the real problem.
4. Can we delete something instead? Removing a part beats adding one.
5. Before a build, list what we keep, what we retire, and why.

### Where a change goes, in order of preference

1. Configuration or an existing Hermes feature.
2. A skill.
3. A plugin in its own repository, using upstream hooks and plugin interfaces.
4. Hermes core, only when the feature is needed and no extension point exists.

If a plugin needs a hook that core does not have, prefer an upstream pull request that adds a general hook.
Do not add a fork-only core patch for it.

If upstream later builds the same thing as a fork feature, take upstream and retire ours.
Never stitch upstream and fork code into a hybrid that is worse than either side.

### Plugin repositories

Fork plugins are standalone repositories, not packages in this repository's `plugins/`.
Each has its own history, tests and pinned ref.
`docs/private-fork/ledger.json` (`external`) lists each plugin repository, its base commit and its owned files.
Extend an existing plugin before you create a new one.

### Upstream changes that can replace fork code

Each upstream merge can bring changes that matter to the fork: new plugin hooks, new `PluginContext` methods, and upstream edits to files that the fork also changes.
These items are information, not work orders.
Most merges contain nothing that replaces fork code, and "no change" is the expected result.
A replacement is worth proposing only when the upstream change covers the same outcome that the ledger requirement names, with less fork code.
Propose a replacement to the maintainer before you make it. Do not make one to reduce the fork size alone.

When a fork test breaks in a merge, repair it if it protects a ledger requirement.
If it tests only upstream behavior, report it to the maintainer as a candidate for deletion.

### When a core change is unavoidable

- Get the maintainer's approval for the proposed Hermes core change before starting implementation.
- Wrap each fork region in `FORK-BEGIN <id>` / `FORK-END <id>` markers.
- Register the owner in `docs/private-fork/ledger.json`, and add or extend a protected test in `tests/forked/meta/`.
- Update `docs/private-fork/requirements.json` as needed and regenerate `docs/private-fork/feature-inventory.md`.
- Read `docs/private-fork/FORK-CONTRACT.md` for the verifier rules.

### Run the fork checks

`scripts/fork_verify.py` checks that every difference from upstream has a named owner and a protected test.
`--reviewed-ref` is the full SHA of the reviewed commit that holds the current `requirements.json`.

- Regenerate the inventory: `python scripts/fork_verify.py inventory --reviewed-ref <sha>`.
- Before you merge, run the gate with a disposable `HOME` and `HERMES_HOME`:
  `python scripts/fork_verify.py foundation --reviewed-ref <sha> --fork-plugins <manifest.json> --fork-receipt-directory <dir> --fork-resource-root <dir> --test-file-timeout 900`.
  The manifest names a checkout, a full ref and a test interpreter for every ledger plugin.
  The resource directory holds the Parakeet test inputs `speech-0.wav`, `speech-1.wav`, `multi.wav` and `model/`.
  The command passes when it exits 0 with `structural_ok: true` and `test_exit: 0`.
- A release runs `release` with the same options plus `--fork-plugin-config <file>`, a disposable JSON file that enables every ledger plugin.
- The gate runs `tests/forked/meta/` and the protected tests, never the full suite.
- Two ledger plugins are private, so the gate needs the maintainer's checkouts of all ledger plugins.
  A contributor runs the structure check and the test files under `tests/forked/meta/` that stage no plugin, named one by one.
  `docs/private-fork/FORK-CONTRACT.md` gives both commands.
<!-- FORK-END foundation -->

Read each area's auto-loaded `AGENTS.md` before editing. `scripts/check`: 12k chars here,
30k per chain. Long form: `apps/docs/content/en/developer-guide/`.

**Never give up on the right solution.**

## Design and review rules

One core serves CLI, TUI, Desktop, the Webapp (Desktop in a browser), ACP and messaging. One
gateway per host serves every profile and client; never add a per-profile gateway. The
`web/` dashboard is deprecated: new UI goes in Desktop.

- **Make every effort to keep existing workflows working across updates.** Ask what users might
  reasonably rely on today, even if it’s undocumented: a new prompt can break an unattended job
  while the feature still works interactively. This includes security fixes. Look for a way to
  preserve the workflow and the protection, and weigh any unavoidable disruption against the benefit.
- **Per-conversation prompt caching is sacred.** Mutating past context, swapping toolsets, code
  changing reasoning effort, reloading memories or rebuilding the system prompt mid-conversation
  breaks the cached prefix and multiplies the user's cost; the ONE exception is context compression.
  Slash commands that change system-prompt state defer to the next session, with an opt-in `--now`.
- **The core is a narrow waist; capability lives at the edges.** Every model tool is sent on
  every API call, so the bar for a new *core* tool is high (footprint ladder below).
- **Never lose the user's work or words.** Unless forced, updates and restarts wait for turns,
  subagents and watched processes; split oversized output or send a file, never cut it.
- **Avoid needless setup.** Infer defaults; config overrides them. Credentials may be required.

A change to the stock system prompt or `tools[]` fails `tests/ci/test_prompt_surface.py` until
`scripts/ci/prompt_surface.py render` is committed with it, and that snapshot
(`tests/fixtures/prompt_surface/`) needs a hermes-agent-core approval to merge.

## Contribution rubric

Triage sweeper: close only on `implemented_on_main`, `cannot_reproduce` or `incoherent`.
Maintainers decide taste; if unsure, leave open. Examples:
`apps/docs/content/en/developer-guide/contributing.md` § Contribution rubric.

**Wanted:** real bug fixes (repro on `main`, the exact line, the whole class incl. sibling paths);
reach at the edges (adapters, providers, models, UI features) wired into the existing setup UX;
god-file → module refactors; extending before duplicating (3+ PRs in one category → an ABC +
orchestrator); salvage by cherry-pick so authorship survives.

**Rejected even when well-built:** hooks with no concrete consumer; new `HERMES_*` env vars for
non-secret config (`.env` is secrets only, behaviour goes in `config.yaml`); a new core tool when
terminal + file or a skill already does the job; `offset`/`limit` pagination on instructional tools;
"fixes" that destroy the feature they secure; outbound telemetry without an opt-in gate; new repair
passes or argument aliases for malformed model tool calls; dropping enabled tools; per-task subagent
model routing in core (an installed plugin's job); user-facing `max_tokens` settings; plugins that
edit core or patch it at runtime; third-party products in core (list a repo in `plugin-catalog/`).

**Before you call it a bug,** verify the claim AND the intent (`git log -p -S "<symbol>"`): the
isolation is often the design (profiles are islands on purpose), an absence can be load-bearing,
and a fix that cannot point to the line where the bug manifests has an unverified premise.

**Prove it live:** run the real surface (CLI, TUI, Desktop, gateway) on `main` and on the fix, with
a temp `HERMES_HOME`; mocks are not proof. Desktop UI changes show before/after shots.

**Reviewing:** block on what an ordinary user will plausibly hit AND be hurt by (broken feature, lost
work, leaked secret, unapproved spend, regression). Contrived races and style are not blockers.

**Security:** `SECURITY.md` is the scope authority. A §3.1 finding goes private (GitHub Security
Advisories or security@nousresearch.com), never into a public issue, PR, commit or comment; §3.2
hardening is ordinary public work. Name the §2 boundary crossed, with a repro on `main`.

**Footprint ladder** (take the highest rung that solves it): extend existing code → CLI command +
skill → service-gated tool (`check_fn` answers reachability/opt-in, never per-session surface) →
plugin (it can bundle an MCP server) → new core tool (fundamental, broadly useful, unreachable
otherwise).

## Development Environment

`source ./activate` (`activate.fish`, `activate.ps1`) provisions and activates the PM environment;
pick an isolated `HERMES_HOME`/`HERMES_RUNTIME_DIR` first
(`apps/docs/content/en/reference/package-management.md#developer-workflow`). Tests need the separate
test environment in `CONTRIBUTING.md`. **`python scripts/check`** (`just check`) runs every blocking
lint check CI runs; `--install-hook pre-push` runs it on every push. `just` lists every developer
command; a new one is a `scripts/` file plus a recipe. The `HX0xx`/`PS-P0x` rules and their fixes
are in `scripts/code_health/config.py`; `# noqa` does not waive a finding,
`# health: allow <RULE> -- <why>` does.

## Project Structure

The filesystem is canonical. Load-bearing entry points:

- `run_agent.py`: `AIAgent` facade; the turn loop lives in `agent/turn_*.py`
- `cli.py`: `HermesCLI` (REPL, slash dispatch) + `hermes_cli/cli_*_mixin.py`
- `hermes_constants.py`: `get_hermes_home()`, `display_hermes_home()`, the profile-aware paths

**User state:** `~/.hermes/config.yaml` (settings), `.env` (secrets only), `logs/` (`hermes logs`);
all profile-aware via `get_hermes_home()`.

### Packages and Python shape

A topic that outgrows its file becomes a folder: `<stem>/__init__.py` is the **facade** (its
docstring names each module's job, `__all__` is the surface, PEP 562 `__getattr__` only for a
measured startup cost or import hazard it names; no behaviour; `tools/connectors/` is the model),
`<stem>/<topic>.py` holds the code. Flat `<stem>_<topic>.py` siblings (`gateway/run.py`,
`cron/scheduler.py`) stay until touched; add none unless an area AGENTS.md still prescribes one
(`tui_gateway` RPC methods, `tools/` backends). A family folder keeps its ABC/Protocol, one module
per variant and a name → variant table (`terminal_backends/`, its table still in
`backends.py`). Tool folders register from `tool.py`; tests mirror folders.

- **Find code by topic:** `search_files` for `def name` in `<stem>/` and `<stem>_*.py`, not the facade.
- **Imports go at module top:** topic modules import one another, never the facade; a cycle means
  a shared name belongs in a lower module. Patch where the name is looked up.
- **Size and complexity are ratcheted per unit:** new functions CC ≤ 20, ≤ 300 lines, nesting ≤ 6;
  files ≤ 2,000 lines; units already over may only go down (move code into `<stem>/`).
- **Shape:** code imports on 3.11 (no PEP 695 syntax); import has no side effect but tool registration
  and `hermes_constants`' retired-profile-home audit hook (no I/O, threads, config or env reads);
  input is parsed where it enters into a frozen dataclass, `Enum`, `Literal` or the area's wire model
  (Pydantic in `tui_gateway`); one return shape per function; dispatch by table, not `if name ==`
  ladders; collaborators are objects, not mixins; no module constant kept only for tests to patch.
- **No re-export shims for internal moves;** internal paths are not API. Moving a symbol means
  fixing its docs in the same PR (search `apps/docs`, `skills/`, every `AGENTS.md`).

## Rules that apply everywhere

- **No defensive clutter:** no wrappers or `try/except: pass` around code that cannot fail, no flags
  nobody sets, no dead code wired in without E2E proof. Comments keep the WHY, cut the WHAT.
- **Never infer process identity from argv substrings;** use
  `gateway.status.looks_like_gateway_command_line` / `hermes_cli.update_cmd._hermes_holder_subcommand`
  (HX003).
- **Never hardcode `~/.hermes`:** `get_hermes_home()` for paths, `display_hermes_home()` for text
  (HX001). `_get_profiles_root()` is HOME-anchored on purpose.
- **One process serves many profiles.** Code that runs outside a turn (boot probes, eviction,
  tickers, deferred callbacks, RPC methods, thread hops, child spawns) binds the owning profile scope
  explicitly; `os.environ`, module globals and import-time values hold the launch profile's, so an
  unbound read is a silent default-profile leak. Seams: `gateway/AGENTS.md`
  § Profile scope (HX002/HX004/HX005/HX012, PS-P05/P06).
- **state.db only via `persistence_assembly`** (`persistence/AGENTS.md`).
- **Machine facts and executable lookup go through `hermes_platform`.**
- **Pin direct dependencies exactly** (`==X.Y.Z`; git URLs and Actions to a SHA; a range needs a reason);
  after editing `pyproject.toml` run `hermes pm lock` and commit `uv.lock`; never mutate a Hermes
  environment with raw pip/uv.
- **Desktop/TUI TS:** feature nanostores, thin roots, narrow hooks, colocated actions, `interface`
  for props/shared shapes, dispatch tables over ladders.
- **Don't add core/plugin crossings:** core never imports a specific bundled plugin, and plugins
  use only the published plugin API (`hermes_cli/data/plugin_api.json`, `ctx`).
  `scripts/boundary_lint.py` fails the test suite (not `scripts/check`) on new ones.
- **A new config key or slash command ships with its docs** (`tests/ci/test_docs_drift.py`).
- **Commits and PRs:** search open and merged PRs first; rebase onto `main` before merging (a stale
  squash reverts newer fixes); per fix, extend a covering test, else add 1–2 invariant
  tests, red on the base.
- **Tests:** always `scripts/run_tests.sh`, never bare `pytest`; behaviour contracts, never
  change-detectors or source-reading tests; OS-specific code runs on that OS via
  `@pytest.mark.platforms(...)`, never by faking `sys.platform`; never write to `~/.hermes/`.

## Routing Table

| Area | Read | Covers |
|---|---|---|
| `run_agent.py`, `agent/` | `agent/AGENTS.md` | turn phases, message flow, compression, model/aux resolution, i18n |
| `cli.py`, `hermes_cli/` | `hermes_cli/AGENTS.md` | CLI, slash registry, config, `hermes update`, profiles / multiplex |
| `gateway/` | `gateway/AGENTS.md` | adapters, guards, streaming, token locks, § Profile scope |
| `plugins/platforms/` new adapter | `gateway/platforms/ADDING_A_PLATFORM.md` | step-by-step guide |
| `tools/`, `agent/subagents/`, `browser/`, `speech/`, `terminal_backends/` | `tools/AGENTS.md` | tools, toolsets, backends, delegation |
| `plugins/`, `hermes_cli/plugins*.py` | `plugins/AGENTS.md` | plugin kinds, compat contract, in-tree policy |
| `plugin-catalog/`, `agent-catalog/` | their `README.md` | admission rules (mirrored in the developer guide; keep identical) |
| `tui_gateway/`, `ui-tui/` | `tui_gateway/AGENTS.md` | process model, JSON-RPC, slash flow |
| `web/`, `hermes_cli/web_routers/` | `web/AGENTS.md` | deprecated dashboard; routers Desktop still uses |
| `apps/desktop/` | `apps/desktop/AGENTS.md`, `apps/desktop/src/AGENTS.md` | state authority, backend contract, Bot Mode |
| `skills/`, `optional-skills/`, `agent/curator*.py` | `skills/AGENTS.md` | authoring standards, curator |
| `cron/`, kanban | `cron/AGENTS.md` | scheduler invariants, kanban dispatcher |
| `persistence/`, `utils/` | their `AGENTS.md` | storage interface; what may live in `utils/` |
| `tests/` | `tests/AGENTS.md` | runner, placement, OS markers, `wine2e`, banned shapes |
| `pm/`, `pyproject.toml` | `pm/AGENTS.md` | pinning, PM environments, release-age rule |
| `hermes_platform/` | `hermes_platform/AGENTS.md` | host facts, resolvers |
| `acp_adapter/` | `apps/docs/content/en/developer-guide/acp-internals.md` | ACP server for editors |
| `providers/` | `providers/README.md` | `ProviderProfile` registry and ABC |

PR workflow: `CONTRIBUTING.md` (maintainers: the `hermes-agent-dev` skill, not shipped here).
