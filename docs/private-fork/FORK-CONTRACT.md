<!-- FORK-FILE foundation -->
# Fork contract

This fork is pinned upstream Hermes plus an owned delta. `scripts/fork_verify.py` checks
that every difference from the pinned upstream commit has a named owner and a protected
test. This file states the rules that the verifier enforces and that maintainers follow.

## Files in this directory

- `requirements.json` is the reviewed snapshot. It holds the schema `version`, the pinned
  `upstream` commit, and each requirement's `id`, `outcome`, `mode` (`core`, `plugin` or
  `native-config`) and protected `tests`.
- `ledger.json` holds the editable implementation status and exact ownership:
  `requirements` (status `pending` or `implemented`, owned `paths` and `brackets`), `files`,
  `replacements`, `bracket_owners`, `deletions` and `external`.
- `test-chunks.json` names the few long suites that run as several exact chunks (see
  Test chunks). It changes how suites are scheduled, never which tests run.
- `feature-inventory.md` is generated from both files with
  `python scripts/fork_verify.py inventory --reviewed-ref SHA`. Any drift fails the
  structure check.
- `native-config.yaml` and `model-routing.md` are examples for native-configuration
  requirements. Nothing installs them.

## Review boundary

The maintainer approves the proposed Hermes core change before implementation, not individual commits.

Automate snapshot review. Compare changes to `requirements.json` with the accepted base
and the intended change. Supply the full commit SHA of that independently checked snapshot
as `--reviewed-ref`. The working file must match it byte for byte. When the upstream pin
or test paths change, refresh the reference and rerun verification without another prompt.
Keep outcome rewrites and retirements in requirements-only commits.

A test that existed at the reviewed commit cannot disappear by reverting its status to
pending. Pending future tests are named but absent on purpose; no feature stubs are supplied.

A retired requirement leaves the snapshot in its own requirements-only commit. The same
change removes exactly its private files, its protected test, its fences, their
`bracket_owners` entries and `replacements`, and its ledger ownership, so each touched file
reproduces pinned upstream bytes. A retirement creates no verifier, schema, runner or
deletion exemption. Native upstream code and native tests stay intact.

## Ownership

Every private file has an exact `files` owner; there are no broad directory exemptions,
including runtime `.gjc` state. Such unowned state fails the gate and must be absent from
the release candidate, not silently deleted by this verifier. Private files use FORK-FILE
comments where their format allows. Upstream deltas use stable FORK-BEGIN/FORK-END ids,
declared as `relative/path#requirement-id`, or as `relative/path#unique-segment-id` when an
explicit owner entry names them. Removing those bracket blocks must reproduce upstream
bytes exactly. For replacement blocks, `replacements` records the exact upstream text
substituted during comparison, keyed by that same full identity; unrelated bytes still
must match. No nested/repeated fences.

The optional ledger object `bracket_owners` maps a full `relative/path#unique-segment-id`
to an existing requirement ID, so one requirement may own several narrow fences in one
file instead of one fence enclosing unchanged upstream code. Ownership is never inferred
from a prefix, directory or neighbouring fence: an identity with no entry still binds only
when its suffix equals the requirement ID, and an entry can never hand a legacy
`path#requirement` identity to a different owner. Segment IDs use the marker grammar and
stay unique within their path; requirement bracket lists enumerate every exact segment.
Unknown owners, unused mappings, duplicate identities, nesting, a missing or mismatched
fence, an unbound replacement and any unexplained upstream byte all fail. A pure deletion
is an empty fence payload plus the exact old text in `replacements`. This mapping creates
no new requirement ID, schema version or directory exemption.

Deletions, renames involving deletion, symlinks (including parent components), binary
changes and mode changes are rejected. New private files must be non-executable text.
No unchanged upstream-file census is maintained. Git's tracked delta and all untracked
files, including ignored source, are checked. Only genuinely untracked artifacts are
exempt: root `.venv/` and `venv/` dependencies, root `test_durations.json`, the exact
root `.bytecode-fingerprint` stamp produced by native startup, and
`__pycache__/*.pyc`; pytest's root cache metadata and `v/cache/{nodeids,lastfailed,stepwise}`;
Ruff's root cache metadata and numeric entries under a numeric three-part version.
Arbitrary source inside `.pytest_cache/` or `.ruff_cache/` is not exempt.
The fingerprint exemption applies only to a regular, non-executable root file; its
temporary writer, descendants, lookalikes, symlinks, tracked/index-tracked copies, and
owned paths remain subject to the ordinary checks.
Index-tracked (including staged additions) and HEAD-tracked files never receive artifact
exemptions, even when absent from pinned upstream. These are not source delivery locations.
Explicitly owned paths and tracked changes are always checked even in those locations;
symlinks are never exempt. No source directory or `.gjc` exemption exists.

The optional ledger object `deletions` names approved absences of pinned upstream files.
Each entry names one file under `.github/` by normalized path and upstream blob, and its
owner is `foundation`. A reintroduced, staged or symlinked path fails. The object is
empty, and `tests/ci/` matches upstream byte for byte. `.github/` matches upstream except
for two foundation-owned files that upstream does not have: the public repository's
leak guard, `.github/workflows/leak-guard.yml`, and its allow list,
`.github/leak-guard-allow`. The allow list holds one fixed string per line, for each
line that the guard must accept. It holds six upstream lines about mixture of agents,
whose abbreviation matches a private name. Never add a blank line to it: an empty pattern
accepts every line.

## One gate

Run with a disposable HOME and HERMES_HOME, using the candidate interpreter:

```
python scripts/fork_verify.py foundation --reviewed-ref REVIEWED_FULL_COMMIT_SHA \
  --fork-plugins FILE --fork-receipt-directory DIR --fork-resource-root DIR \
  --test-file-timeout 900
python scripts/fork_verify.py release --reviewed-ref REVIEWED_FULL_COMMIT_SHA \
  --fork-plugins FILE --fork-receipt-directory DIR --fork-resource-root DIR \
  --fork-plugin-config FILE --test-file-timeout 900
```

Both commands need `--fork-resource-root DIR`. Without it, every call of the
Parakeet suite fails, and so does `test_exit`. DIR holds:

- The Parakeet test inputs: `speech-0.wav`, `speech-1.wav`, `multi.wav`, and `model/`
  with the local Parakeet model files.

Release also needs `--fork-plugin-config FILE`: a disposable JSON file that enables
every ledger plugin (see Selected discovery). Without it, the configured-plugin and
dependency checks stay `not_checked`. With a subset, they are `incomplete` at best.
Either way release fails. Foundation does not need it.

The documented gate passes a 900-second file budget, above the runner's native 300-second
default. This changes no assertion, test selector, requirement or release predicate.

The release command always checks ownership, protected tests, preflight and the
canonical `scripts/run_tests.sh` runner over `tests/forked/meta/` plus all protected
tests that are implemented or existed at the reviewed ref. Selectors are deduplicated;
tests already covered by meta are not passed twice. A file in the chunk plan runs only
as its chunk calls (see Test chunks); the host runner call skips it with `--ignore`. Absent pending future tests are
not selected. The JSON `test_paths` and `test_exit` report downstream execution.
No skip-tests option and never the full suite.
Foundation can pass structurally with pending requirements but says NOT release ready.
Release must fail until every requirement is implemented and tested and machine checks pass.
Both commands also accept optional `--test-workers N`, `--test-file-retries M`,
and `--test-file-timeout SECONDS`. The timeout must be finite and positive. It
forwards the native runner's `--file-timeout` without changing its omitted default.
It is rejected on `inventory` and recorded as `requested_test_controls.file_timeout`.
This controls the test-file process budget, not any SDK startup or product timeout.
`--test-workers` requires an integer of at least one, the lower bound the runner's own
thread pool enforces; the runner declares no upper bound and none is invented here.
`--test-file-retries` requires a non-negative integer, where zero disables the retry.
Malformed, negative or zero values are rejected before any check runs, as is either
flag on `inventory`. Omitting a flag changes nothing: the runner keeps its own default
worker count and file retries. Selected values are passed as explicit runner arguments
before the literal `--` that begins pytest input options, and are echoed in the JSON
`requested_test_controls`. Those are requested values, not proof of the workers actually
used; read the runner's own output for that. Test selectors, the release predicate and the
strict child environment are unchanged. File timeouts retain the native default unless the
explicit option is supplied, and ambient `HERMES_TEST_*` settings never reach the runner.

The verifier also exports one scratch temp root it creates inside its own
disposable home, under `TMPDIR`, `TEMP` and `TMP`, so every child, including the
canonical runner's per-file pytest roots, keeps temporary fixtures outside the
candidate checkout. Ambient temp settings are never forwarded; a symlink at the
scratch position is refused. No other child environment name is added.

The fork adds one optional `--scratch-directory` argument to `run_tests_parallel.py`.
Omitted, the runner and `run_tests.sh` keep their upstream defaults. The verifier supplies
its owned canonical scratch root explicitly, after resolving only its own generated HOME
before constructing selected paths. The runner rejects caller symlinks at every path
component before resolution and reports invalid, missing or non-directory paths as argument
errors. Explicit roots receive unique per-attempt directories and worker
`PYTEST_DEBUG_TEMPROOT`, `TMPDIR`, `TEMP`, and `TMP`; only created per-attempt directories
are cleaned, with no shared-root sweep. Exact foundation fences and replacement bytes
reproduce pinned upstream.
Upstream `scripts/run_tests.sh` is unchanged. It supports HERMES_PYTHON when no local
pytest venv is available. No real home, credentials, services or paid executables are used.

The live-system guard in `tests/_fixtures/live_system_guard.py` records the test
process's existing descendants before each test. Two foundation fences
(`foundation-guard-no-children`, `foundation-guard-children-snapshot`) skip psutil's
scan of every host process only when the macOS process table reports that the test
process has no child at all, so the recorded set is empty either way. A child,
another platform or any failed lookup keeps the full scan. Every check of the guard
is unchanged.

Preflight reports `validation.empty_config_discovery` separately from
`validation.configured_plugins` and `validation.optional_dependencies`. The latter
two are `not_checked` without explicit selected input. Selected discovery is described
below; it never reads installed profile configuration.
Strict release requires all three validation states to pass; unsupported or missing
validation cannot become ready even with no pending requirements and passing tests.
No live gateway is certified. Missing dependencies and executables are reported;
deployment remains unverified.

## Plugin repositories

Each fork plugin is its own Git repository. `--fork-plugins FILE` names them.
FILE is JSON keyed by neutral plugin id; duplicate keys fail during parsing. Each entry
is exactly `{"checkout": ABSOLUTE_REAL_PATH, "ref": FULL_SHA, "test_python":
ABSOLUTE_INTERPRETER}`. Missing, unknown, relative, short-ref and aliased (equal or
nested real path) entries fail. There is no fallback interpreter.

Ledger `external` is an object keyed by the same ids. Each record is exactly
`{base, requirement, files, tools, registrations?}`. `base` is the immutable extraction
commit, not a release pin. `files` lists every tracked file of that repository,
including tests, docs and gate inputs; no directory exemption. The package entry
`__init__.py`, `plugin.yaml` and `requirements.txt` need exact ownership. A ref must
equal HEAD and descend from its own base. No repository borrows another's receipt.

`registrations` maps native kinds (`transcription_provider`, `memory_provider`, `command`,
`tool`, `hook`) to exact required registration keys. At least one tool or native
registration is required; an empty register function cannot pass. For Parakeet use
`"tools":[],"registrations":{"transcription_provider":["parakeet"]}`. Kind `hook` is
accepted only when discovery proves the declared plugin actively registers it and the
owning protected test consumes it through a runtime oracle.

Every repository is verified on its own, before staging and after all children. One
failure never hides another. Checks: separate Git root outside the candidate and
`~/.hermes`, no symlink at any component, canonical path, full ref, ancestry, no
working or staged divergence, tracked set equal to the owned set, no untracked or
ignored file, mode 100644, UTF-8 without NUL, and Git blob equal to working bytes.
Inputs are never cleaned or repaired. Owned bytes are copied into private read-only
`staged/<id>` trees; tests never run in a verified checkout. Git object bytes and SHA256
hashes are retained.

`test_python` names that repository's separately qualified test environment. A bounded
probe imports pytest and encodings natively (not under Rosetta) in an isolated child
and records the real executable and version. A path that merely exists is not
accepted. The gate interpreter still runs host tests, empty and selected discovery,
and dependency checks with its own PEP 508 markers.

The runner stays the canonical per-file runner; every test file is still its own
pytest process. Host protected selectors run once with `-p tests.forked.pytest_inputs
--fork-plugins FILE --fork-receipt-directory DIR [--fork-resource-root DIR]`. During fixture lifetime only,
`HERMES_FORK_PLUGINS_ROOT` names one read-only staged snapshot with one `<id>/` per
repository; `PARAKEET_TEST_RESOURCES` and `PARAKEET_TEST_RECEIPT` keep their roles, and
previous values return on teardown. That pytest plugin verifies plugin provenance before
and after the session and writes a unique evidence subdirectory per pytest process. No
external pytest module or global startup hook is installed.
Then each verified repository runs every owned `tests/test_*.py` and nested owned test
file from its staged copy under that repository's `test_python`. Owned
`--scratch-directory` comes before `--`; worker, retry and timeout controls are kept.
After `--` come `-p no:cacheprovider`, a per-call `--junitxml`, `--confcutdir` for a
nested suite, and only that repository's inputs. Parakeet suites get
`--parakeet-resources RESOURCES`, a unique `--parakeet-receipt` and
`--parakeet-runtime-python` equal to its `test_python`. A missing input fails that
call; nothing is skipped. Any failed call, missing suite or changed staged byte fails
`test_exit`. The report records every argv, interpreter, JUnit path, runner log and exit
by repository. Without `--fork-plugins`, implemented plugin requirements fail structure.

Plugin suite calls run side by side, and the plugin half starts beside the host runner
call instead of after it. At most `--test-workers N` plugin calls run at once; without
the option the bound is the runner's own default worker count (`os.cpu_count()`, or 4).
Host chunk calls share that pool and its bound. Planned chunks start first, files
with more chunks before files with fewer. The real audio and vault setup suites
come next because their few tests take longer than the count suggests. Other
calls follow by the runner's own `def test_` count, most first.
All calls of one repository read the same staged tree, which is sealed read-only
before the first call starts. Calls share no writable state: each has its own HOME,
scratch root, evidence directory, JUnit file and `runner.log`; the log is also copied
to stderr when the call ends. Each call is judged on its own, and staged bytes are checked after all
calls of that repository end. The runner's only shared write, the duration cache
`test_durations.json` in the candidate root, is replaced whole (fence
`foundation-durations-replace`), so a reader never sees a partial file; two calls that
save at once can drop each other's new entries, which only resets timeout scaling for
those files. Provenance checks list each commit once and read every blob through one
`git cat-file --batch`, with the same path, mode, byte, UTF-8 and NUL checks per file,
and the repositories are checked on parallel threads.

The verifier and its tests run the git that `PATH` selects. On macOS, Apple's
`/usr/bin/git` is only a shim that looks up the selected developer tools' git on every
call, so when `PATH` selects it the verifier asks `/usr/bin/xcrun --find git` once per
process and runs the git it names. If that lookup fails, the verifier fails with its
error. Any other git, and every other platform, is used exactly as found. A `GIT_*`
variable of the shell never reaches Git, so none can point the verifier at another
repository.

Exit 0 alone is never a pass. The probe receipt must hold exactly the nine fields the
probe prints, with a real executable path, existing prefixes and encodings file, and a
Python 3 version; a partial or malformed receipt fails that repository. Each plugin call
passes only when its fresh per-call JUnit exists, parses, names the selected file and
holds at least one test, all passed: any failure, error, skip or expected failure fails
the call, and the counts are recorded per call. The host half is one runner call with
`--fork-junit-directory DIR`; the candidate-owned pytest plugin gives each per-file
pytest its own result there. `host_tests` records that argv, the gate interpreter and
its probe receipt, the selectors, the resolved files and each file's counts, apart from
`plugin_tests`. Every resolved host file needs a valid, nonempty result with no failure,
error or expected failure; the only accepted host skip is the tests/conftest.py OS gate
for another host, counted as `platform_skipped`.

Two ledger plugins are private repositories. Both gate commands need the maintainer's
checkouts of all ledger plugins, because `--fork-plugins` must name each one. A contributor without them runs the structure check and the tests under
`tests/forked/meta/` that need no private plugin. One manifest names every ledger plugin,
so these are the tests that stage no plugin. Name the test files for your change, for
example:

```
python -c "import json, pathlib, sys; from scripts.fork_verify import verify_structure; print(json.dumps(verify_structure(pathlib.Path.cwd(), sys.argv[1])))" REVIEWED_FULL_COMMIT_SHA
scripts/run_tests.sh tests/forked/meta/test_redact_phones_toggle.py
```

The structure check passes when it prints `"structural_ok": true`. These 10 files stage
plugins, so only the maintainer's gate runs them: `test_browser_credentials.py`,
`test_mark.py`, `test_model_router.py`, `test_model_shortcut.py`,
`test_parakeet.py`, `test_project_routing.py`, `test_reports.py`,
`test_research_sources.py`, `test_retrieval.py` and `test_skills.py`.

Single-plugin tests live in their own repositories. Native, discovery and multi-plugin
oracles stay at their protected paths here. A test moved between this repository and a
plugin repository is proven by a before/after node-ID map, not a regenerated snapshot.

## Test chunks

A few suites take most of a release on their own: one file is one pytest process, so
the longest file bounds the whole run however many workers wait. `test-chunks.json`
names them with a chunk count of at least 2: candidate files under `host`, and owned
suite files per repository under `plugins`. It is foundation-owned and needs no
reviewed-snapshot change. Without the file every suite runs whole.

A planned file runs as that many canonical runner calls instead of one. Each chunk
process collects the whole file, keeps the tests at positions I-1, I-1+N, ... of the
collected order and deselects the rest (`-p tests.forked.pytest_chunks --fork-chunk I/N`).
Before any test runs it writes the full node list and its share to its own `nodes.json`,
and it tags each kept test with its node ID in the JUnit result. A chunk call is judged
like any other call, with its own HOME, scratch root, evidence directory, JUnit result
and log; a host chunk also verifies and stages plugins for itself through
`tests.forked.pytest_inputs`. The chunks of one file pass together only when each
share ran in exactly one call, every chunk collected the same node list, kept exactly
its share, and their JUnit results name every collected node exactly once.
The report records each chunk call and adds up the counts per file. In a run with
plugin inputs, a malformed plan, or one that names no selected suite, fails
structure; the suites it does name still run.

The host files are selected once, before the host runner call or any chunk starts,
and that selection decides which results the host half owes. A file that moves or
disappears during the run keeps its result in the verdict, and the changed selection
fails the run, as does a chunk call for a file outside the plan. When every selected
host file is planned there is no host runner call: `host_tests.argv` is null and the
chunk calls are the whole host half. An empty selection still makes the runner call
and fails.

The counts come from release runs of this gate on the maintainer's Mac. A file is
planned when it alone ran longer than the rest of the release needed, and it gets
enough chunks that each takes about a minute when run alone. They affect speed only:
a stale count makes the gate slower, never weaker.

## Selected discovery

`--fork-plugin-config FILE` is required for release and optional for foundation.
Config is JSON with only `plugins`, an explicit
nonempty `enabled` list and optional selected `entries`. No other profile settings or
credential-shaped keys are accepted. The caller provisions disposable config, HOME,
HERMES_HOME and evidence directories; these flags never infer real profile inputs.
Each selected package is copied by exact owned filename into a new disposable native
plugin directory, verified against its Git hashes, made non-writable, and discovered
by the typed candidate-owned `scripts.fork_discovery` entrypoint. Tool, command,
and transcription registrations use the actual candidate PluginManager. Memory
registrations use the category-owned native `load_memory_provider` path, not the
general manager's inert memory registration method. The declared memory key must
match the returned MemoryProvider name; its defining module must come from the staged
package. Required registrations and native import provenance are checked. Discovery
files and external source are verified afterward.
Dependencies in requirements.txt and manifest python_dependencies use installed
distribution metadata and PEP 508 constraints/markers. Missing or mismatched packages
fail; URL/extras and unsupported manifest dependency forms fail rather than install.
This checks dependency availability, not provider service health or feature behavior.

Empty-config discovery stays independent. A selected subset receipt says selected
subset only; aggregate configured/dependency validation is `incomplete` until every
plugin requirement is covered. No input remains `not_checked`. Implemented plugin
claims without verified external evidence fail foundation as well as release. Each
implemented external requirement needs its own verified package and exact file owners;
one requirement cannot borrow another requirement's receipt.
Pending requirements stay pending; a passed selected smoke cannot certify release.

## Adding or changing a requirement

Implement one selected requirement, add real acceptance tests at its protected path, register
all exact private paths and upstream brackets, set implemented only after tests pass, regenerate
`feature-inventory.md` with `python scripts/fork_verify.py inventory --reviewed-ref SHA`,
and commit code/tests/ledger/projection together. Native configuration also needs runtime tests.
Test real producer -> registry/discovery -> consumer behavior; mock true external services only.
Removing a real producer with surviving brackets must make the runtime oracle fail.
Ownership tests may use source bytes as data, never as runtime evidence.

Plugin source lives in its own plugin repository, not in upstream `plugins/`. Its boundary
is a caller-supplied checkout outside both the candidate and the real HERMES_HOME. Each
plugin file and test is named by a normalized relative path within that checkout; no
absolute machine paths in committed data, no `..`, symlink escape or directory-wide
ownership. Candidate acceptance tests remain at the protected paths and copy only
explicitly declared plugin files into a disposable home before normal discovery. A plugin
requirement is marked implemented only with that repository's own verified Git delta.

These commands install nothing live. They migrate no configuration, operate no service,
use no credentials and publish nothing.
