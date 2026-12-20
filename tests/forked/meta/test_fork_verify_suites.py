# FORK-FILE foundation
"""Staged plugin suites and host results: exit 0 alone is never a pass."""

import json
import os
from pathlib import Path
import sys

import pytest

from tests.forked.meta.fork_verify import fixtures as harness
from tests.forked.meta.fork_verify.fixtures import (
    ACCEPTANCE, META, PASSING_SUITE, RECORDING_SUITE, current_manifest, git,
    interpreter, load, plugin_checkout, plugin_command, plugin_gate, plugin_manifest,
    plugin_record, suite_options,
)

# Bound by assignment, which registers the fixture for this module's tests: an imported
# name that a test parameter shadows would count as a redefinition (F811).
repo = harness.repo


def staged_suite_fixture(repo, tmp_path):
    """Parakeet, query (with its nested eval) and a plain repository."""
    root, _ = repo
    pythons = tmp_path / "pythons"
    repositories = {
        "hermes-parakeet-transcription": {
            "tests/conftest.py": suite_options(
                "--parakeet-resources", "--parakeet-receipt", "--parakeet-runtime-python"
            ),
            "tests/test_parakeet_suite.py": RECORDING_SUITE,
        },
        "hermes-query-expansion": {
            "tests/test_query_suite.py": RECORDING_SUITE,
            "evals/query-expansion/tests/test_harness.py": RECORDING_SUITE,
        },
        "hermes-plain": {"tests/test_plain_suite.py": RECORDING_SUITE},
    }
    records, entries = {}, {}
    for name, files in repositories.items():
        checkout, base, owned = plugin_checkout(tmp_path / "sources", name, files)
        records[name] = plugin_record(base, owned)
        entries[name] = [checkout, git(checkout, "rev-parse", "HEAD"), interpreter(pythons, name)]
    plugin_gate(root, records)
    resources = tmp_path / "resources"
    resources.mkdir()
    return records, entries, resources


def suite_records(report, name):
    return [
        (call, json.loads(Path(call["junit"]).with_suffix(".json").read_text()))
        for call in report["plugin_tests"][name]["invocations"]
    ]


def test_every_staged_suite_runs_through_the_canonical_runner(repo, tmp_path):
    _, entries, resources = staged_suite_fixture(repo, tmp_path)
    manifest = plugin_manifest(tmp_path / "plugins.json", entries)
    result, report = plugin_command(repo, tmp_path, manifest, "--fork-resource-root", str(resources))
    assert result.returncode == 0, (report, result.stderr)
    assert report["release_ready"] is True and report["test_exit"] == 0
    seen = {}
    for name, (checkout, ref, python) in entries.items():
        assert report["plugin_tests"][name]["status"] == "passed", report["plugin_tests"]
        for call, record in suite_records(report, name):
            argv = call["argv"]
            assert argv[:2] == ["bash", "scripts/run_tests.sh"] and "--scratch-directory" in argv
            pytest_args = argv[argv.index("--") + 1 :]
            assert pytest_args[:2] == ["-p", "no:cacheprovider"]
            assert record["python"] == name and call["test_python"] == str(python)
            assert record["writable"] == "PermissionError", record
            staged = Path(record["file"])
            assert not staged.is_relative_to(checkout) and staged.name == Path(call["file"]).name
            seen[(name, call["file"])] = [arg for arg in record["args"] if arg.startswith("--")]
        assert git(checkout, "status", "--short", "--ignored", "--untracked-files=all") == ""
        assert git(checkout, "rev-parse", "HEAD") == ref
    flags = {key: {arg.split("=", 1)[0]: arg.split("=", 1)[1] for arg in args if "=" in arg}
             for key, args in seen.items()}
    parakeet = flags[("hermes-parakeet-transcription", "tests/test_parakeet_suite.py")]
    assert parakeet["--parakeet-resources"] == str(resources)
    assert parakeet["--parakeet-runtime-python"] == str(entries["hermes-parakeet-transcription"][2])
    assert not Path(parakeet["--parakeet-receipt"]).is_relative_to(tmp_path / "sources")
    nested = flags[("hermes-query-expansion", "evals/query-expansion/tests/test_harness.py")]
    assert nested["--confcutdir"].endswith("hermes-query-expansion/evals/query-expansion/tests")
    for key in (("hermes-query-expansion", "tests/test_query_suite.py"),
                ("hermes-plain", "tests/test_plain_suite.py")):
        assert not {"--confcutdir", "--parakeet-resources"} & set(flags[key])
    assert len(seen) == 4


# A receipt-forging wrapper: it answers the isolated provenance probe with real Python,
# then every other call (the runner's pytest check and the runner itself) exits 0.
FORGING_INTERPRETER = """#!/bin/sh
if [ "$1" = "-I" ]; then exec "{python}" "$@"; fi
exit 0
"""
REQUIRED_SUITES = {
    "passed": (PASSING_SUITE, None),
    "forged": (PASSING_SUITE, None),
    "all-skipped": (
        "import pytest\n\n\n@pytest.mark.skip(reason='required behavior not exercised')\n"
        "def test_fails() -> None:\n    assert False\n",
        None,
    ),
    "xfail": (
        "import pytest\n\n\n@pytest.mark.xfail(reason='expected to fail')\n"
        "def test_fails() -> None:\n    assert False\n",
        None,
    ),
    "empty": ("def helper() -> None:\n    pass\n", None),
    "invalid": (
        PASSING_SUITE,
        "from pathlib import Path\n\n\ndef pytest_unconfigure(config) -> None:\n"
        "    Path(config.option.xmlpath).write_text('not xml')\n",
    ),
}


@pytest.mark.parametrize(
    "case,diagnostic,results",
    [
        ("passed", None, {"tests": 1, "passed": 1, "failed": 0, "errors": 0, "skipped": 0, "platform_skipped": 0, "xfailed": 0}),
        ("forged", "missing JUnit result", None),
        ("all-skipped", "1 skipped test in a required suite",
         {"tests": 1, "passed": 0, "failed": 0, "errors": 0, "skipped": 1, "platform_skipped": 0, "xfailed": 0}),
        ("xfail", "1 expected failure in a required suite",
         {"tests": 1, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "platform_skipped": 0, "xfailed": 1}),
        ("empty", "empty JUnit result",
         {"tests": 0, "passed": 0, "failed": 0, "errors": 0, "skipped": 0, "platform_skipped": 0, "xfailed": 0}),
        ("invalid", "invalid JUnit result", None),
    ],
)
def test_suite_junit_must_prove_every_required_test_ran(repo, tmp_path, case, diagnostic, results):
    root, _ = repo
    suite, conftest = REQUIRED_SUITES[case]
    files = {"tests/test_alpha.py": suite}
    if conftest is not None:
        files["tests/conftest.py"] = conftest
    checkout, base, owned = plugin_checkout(tmp_path / "sources", "hermes-alpha", files)
    plugin_gate(root, {"hermes-alpha": plugin_record(base, owned)})
    python = Path(sys.executable)
    if case == "forged":
        python = tmp_path / "forging-python"
        python.write_text(FORGING_INTERPRETER.format(python=sys.executable))
        python.chmod(0o755)
    manifest = plugin_manifest(tmp_path / "plugins.json", {
        "hermes-alpha": (checkout, git(checkout, "rev-parse", "HEAD"), python),
    })
    result, report = plugin_command(
        repo, tmp_path, manifest, "--test-workers", "1", "--test-file-retries", "0",
    )
    # The forging wrapper passes the provenance probe: only the result evidence stops it.
    assert report["external"]["status"] == "passed", report["external"]
    (call,) = report["plugin_tests"]["hermes-alpha"]["invocations"]
    assert call.get("results") == results, call
    if diagnostic is None:
        assert call["status"] == "passed" and "reason" not in call, call
        assert result.returncode == 0 and report["release_ready"] is True, (report, result.stderr)
        return
    assert call["status"] == "failed" and diagnostic in call["reason"], call
    assert report["plugin_tests"]["hermes-alpha"]["status"] == "failed"
    assert report["test_exit"] == 1 and report["host_test_exit"] == 0
    assert report["release_ready"] is False and result.returncode == 1


HOST_SPEC = {"darwin": "macos", "linux": "linux", "win32": "windows"}[sys.platform]


def other_machine():
    from tests._fixtures.platform_gating import _platform_machine

    return "x86_64" if _platform_machine() == "arm64" else "arm64"


# The fixture candidate's tests/conftest.py applies the real gate, as tests/conftest.py does.
GATE_CONFTEST = (
    "import pytest\n"
    "from tests._fixtures.platform_gating import (\n"
    "    _platforms_gate_reason,\n    _reject_contradictory_platform_marks,\n)\n\n\n"
    "def pytest_configure(config) -> None:\n"
    "    config.addinivalue_line('markers', 'platforms: host gate')\n\n\n"
    "def pytest_collection_modifyitems(config, items) -> None:\n"
    "    _reject_contradictory_platform_marks(items)\n"
    "    for item in items:\n"
    "        reason = _platforms_gate_reason(item)\n"
    "        if reason is not None:\n"
    "            item.add_marker(pytest.mark.skip(reason=reason))\n"
)
HOST_SKIPS = {
    # The real gate skips the other half of a per-OS `platforms` pair: accepted.
    "platform-skip": f"@pytest.mark.platforms('not {HOST_SPEC}')",
    "plain-skip": "@pytest.mark.skip(reason='required behavior not exercised')",
    # The real gate's architecture exclusion (the retired Intel skip) is never accepted:
    # this OS still runs the test on its other machine.
    "arch-skip": "@pytest.mark.platforms('any', arch=OTHER)",
    # Review R1 counterexample 1 (the whole required file): gate-shaped text for this
    # host from no platforms() marker.
    "current-os-skip": (
        f"@pytest.mark.skip(reason='platforms({HOST_SPEC}); host is {sys.platform}')"
    ),
    # Review R1 counterexample 2: the real gate's own skip for a predicate no host runs.
    "never-any-host": "@pytest.mark.platforms('not any')",
}


@pytest.mark.parametrize("case", ["recorded", "missing", "invalid", *HOST_SKIPS])
def test_host_results_are_required_and_attributed_apart_from_plugins(repo, tmp_path, case):
    root, _ = repo
    if case == "current-os-skip":
        (root / ACCEPTANCE).write_text(
            f"import pytest\n{HOST_SKIPS[case]}\ndef test_chain():\n    assert False\n"
        )
    elif case in ("missing", "invalid"):
        # Candidate code damages only its own host result after pytest wrote it.
        damage = "xml.unlink" if case == "missing" else "lambda: xml.write_text('not xml')"
        (root / ACCEPTANCE).write_text(
            "from pathlib import Path\n\n\ndef test_chain(request) -> None:\n"
            "    from producer import produce\n    assert produce() == 7\n"
            "    if request.config.option.xmlpath:\n"
            "        xml = Path(request.config.option.xmlpath)\n"
            f"        request.config.add_cleanup({damage})\n"
        )
    elif case in HOST_SKIPS:
        (root / ACCEPTANCE).write_text(
            f"import pytest\n\nOTHER = {other_machine()!r}\n\n\ndef test_chain() -> None:\n"
            "    from producer import produce\n    assert produce() == 7\n\n\n"
            f"{HOST_SKIPS[case]}\n"
            "def test_other_host() -> None:\n    assert False\n"
        )
    checkout, base, owned = plugin_checkout(
        tmp_path / "sources", "hermes-alpha", {"tests/test_alpha.py": PASSING_SUITE}
    )
    plugin_gate(root, {"hermes-alpha": plugin_record(base, owned)})
    if case in HOST_SKIPS:
        (root / "tests/conftest.py").write_text(GATE_CONFTEST)
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["files"]["tests/conftest.py"] = "foundation"
        ledger["requirements"][1]["paths"].append("tests/conftest.py")
        ledger_path.write_text(json.dumps(ledger))
    manifest = current_manifest(tmp_path / "plugins.json", {"hermes-alpha": checkout})
    result, report = plugin_command(repo, tmp_path, manifest, "--test-file-retries", "0")
    host = report["host_tests"]
    files = sorted([ACCEPTANCE, META])
    assert host["files"] == files and host["selectors"] == report["test_paths"]
    assert host["argv"][:2] == ["bash", "scripts/run_tests.sh"]
    tail = host["argv"][host["argv"].index("--") + 1 :]
    assert tail[:2] == ["-p", "tests.forked.pytest_inputs"] and "--fork-junit-directory" in tail
    assert tail[tail.index("--fork-junit-directory") + 1] == host["junit_directory"]
    assert host["test_python"] == sys.executable
    assert host["interpreter"]["executable"] == os.path.realpath(sys.executable)
    assert host["interpreter"]["translated"] is False and host["exit"] == 0
    junit = Path(host["junit_directory"])
    assert junit.parent == (tmp_path / "receipts").resolve()
    plugin_junit = {Path(call["junit"]) for item in report["plugin_tests"].values()
                    for call in item["invocations"]}
    assert plugin_junit and not any(path.is_relative_to(junit) for path in plugin_junit)
    paths = [Path(host["results"][name]["junit"]) for name in files]
    assert len(set(paths)) == len(files) and all(path.is_relative_to(junit) for path in paths)
    assert report["plugin_tests"]["hermes-alpha"]["status"] == "passed"
    if case in ("recorded", "platform-skip"):
        for name, path in zip(files, paths):
            assert path.is_file(), name
            skipped = int(case == "platform-skip" and name == ACCEPTANCE)
            assert host["results"][name] == {
                "junit": str(path), "tests": 1 + skipped, "passed": 1, "failed": 0, "errors": 0,
                "skipped": skipped, "platform_skipped": skipped, "xfailed": 0,
            }
        assert host["status"] == "passed" and report["test_exit"] == 0
        assert result.returncode == 0 and report["release_ready"] is True, (report, result.stderr)
        return
    expected = {
        "missing": "missing JUnit result",
        "invalid": "invalid JUnit result",
    }.get(case, "1 skipped test in a required suite")
    assert host["status"] == "failed" and expected in host["reason"] and ACCEPTANCE in host["reason"]
    assert host["results"][META]["passed"] == 1
    if case in HOST_SKIPS:
        assert host["results"][ACCEPTANCE]["skipped"] == 1
        assert host["results"][ACCEPTANCE]["platform_skipped"] == 0
    assert report["host_test_exit"] == 0 and report["test_exit"] == 1
    assert report["release_ready"] is False and result.returncode == 1


GATE_OTHER_OS = f"platforms(not {HOST_SPEC}); host is {sys.platform}"


@pytest.mark.parametrize(
    "case,marker,message,records,accepted",
    [
        pytest.param(*row, id=row[0])
        for row in (
            ("other-os", (f"not {HOST_SPEC}",), None, 1, True),
            ("this-os", (HOST_SPEC,), f"platforms({HOST_SPEC}); host is {sys.platform}", 1, False),
            ("no-marker", None, GATE_OTHER_OS, 1, False),
            ("never-any-host", ("not any",), None, 1, False),
            ("architecture", ("any",), None, 1, False),
            ("unknown-spec", ("linx",), GATE_OTHER_OS, 1, False),
            ("no-record", (f"not {HOST_SPEC}",), None, 0, False),
            ("two-records", (f"not {HOST_SPEC}",), None, 2, False),
            ("other-reason", (f"not {HOST_SPEC}",), "required behavior not exercised", 1, False),
        )
    ],
)
def test_host_skip_needs_the_real_gate_to_exclude_only_this_os(
    tmp_path, case, marker, message, records, accepted
):
    """The receipt hook's record of the real gate, read back from one skipped test case."""
    from xml.sax.saxutils import quoteattr

    from tests.forked.pytest_inputs import _gate_record

    mark = None
    if marker is not None:
        kwargs = {"arch": other_machine()} if case == "architecture" else {}
        mark = pytest.mark.platforms(*marker, **kwargs).mark

    class Item:
        nodeid = ACCEPTANCE + "::test_other_host"

        def iter_markers(self, name):
            return iter([mark] if mark is not None and name == "platforms" else [])

    record = _gate_record(Item())
    assert ("error" in record) == (case == "unknown-spec"), record
    message = message or str(record["reason"])
    properties = "".join(
        f"<property name='fork_platform_gate' value={quoteattr(json.dumps(record))}/>"
        for _ in range(records)
    )
    xml = tmp_path / "result.xml"
    xml.write_text(
        "<testsuites><testsuite><testcase classname='tests.forked.acceptance.test_chain' "
        f"name='test_other_host'><properties>{properties}</properties>"
        f"<skipped type='pytest.skip' message={quoteattr(message)}/></testcase></testsuite>"
        "</testsuites>"
    )
    counts = load().junit_results(xml, "test_chain")
    assert counts["skipped"] == 1 and counts["platform_skipped"] == int(accepted), counts


@pytest.mark.parametrize("failure", ["suite", "tamper", "resource"])
def test_any_staged_suite_failure_prevents_release(repo, tmp_path, failure):
    _, entries, resources = staged_suite_fixture(repo, tmp_path)
    checkout = entries["hermes-plain"][0]
    if failure != "resource":
        suite = checkout / "tests/test_plain_suite.py"
        suite.write_text(
            "def test_fails() -> None:\n    assert False\n" if failure == "suite" else
            f"from pathlib import Path\n\n\ndef test_tamper() -> None:\n"
            f"    Path({str(checkout / 'README.md')!r}).write_text('tampered')\n"
        )
        git(checkout, "add", ".")
        git(checkout, "commit", "-qm", failure)
        entries["hermes-plain"][1] = git(checkout, "rev-parse", "HEAD")
    manifest = plugin_manifest(tmp_path / "plugins.json", entries)
    extra = [] if failure == "resource" else ["--fork-resource-root", str(resources)]
    result, report = plugin_command(repo, tmp_path, manifest, *extra)
    assert result.returncode == 1 and report["release_ready"] is False
    statuses = {name: item["status"] for name, item in report["plugin_tests"].items()}
    if failure == "suite":
        assert report["test_exit"] != 0
        assert statuses == {**dict.fromkeys(entries, "passed"), "hermes-plain": "failed"}
    elif failure == "tamper":
        assert (checkout / "README.md").read_text() == "tampered"
        assert "plugin bytes changed during tests: hermes-plain" in report["errors"]
        assert report["structural_ok"] is False
    else:
        assert report["test_exit"] != 0
        assert statuses["hermes-parakeet-transcription"] == "failed"
        (call,) = report["plugin_tests"]["hermes-parakeet-transcription"]["invocations"]
        assert "--fork-resource-root" in call["reason"] and "argv" not in call
        assert statuses["hermes-plain"] == statuses["hermes-query-expansion"] == "passed"


# Each participant blocks in open() until its peer opens the same FIFO from the other
# end, so the run passes only when the paired processes are alive at the same time.
# A run that serialises them hangs until the canonical runner's own file timeout.
RENDEZVOUS = """import os


def {name}() -> None:
    for fifo, flags in {ends!r}:
        os.close(os.open(fifo, flags))
"""


def test_plugin_suites_run_beside_each_other_and_the_host_half(repo, tmp_path):
    root, _ = repo
    meeting = tmp_path / "rendezvous"
    meeting.mkdir()
    plugins, host = str(meeting / "plugins.fifo"), str(meeting / "host.fifo")
    for fifo in (plugins, host):
        os.mkfifo(fifo)
    suites = {
        "hermes-alpha": [(plugins, os.O_WRONLY), (host, os.O_WRONLY)],
        "hermes-beta": [(plugins, os.O_RDONLY)],
    }
    checkouts, records = {}, {}
    for name, ends in suites.items():
        test = name.removeprefix("hermes-")
        checkout, base, owned = plugin_checkout(tmp_path / "sources", name, {
            f"tests/test_{test}.py": RENDEZVOUS.format(name=f"test_{test}", ends=ends),
        })
        checkouts[name], records[name] = checkout, plugin_record(base, owned)
    (root / ACCEPTANCE).write_text(
        RENDEZVOUS.format(name="test_chain", ends=[(host, os.O_RDONLY)])
    )
    plugin_gate(root, records)
    manifest = current_manifest(tmp_path / "plugins.json", checkouts)
    # The pair needs two plugin slots at once. The default bound is the detected CPU
    # count, which is one on a one-CPU host, so the test asks for two explicitly.
    result, report = plugin_command(
        repo, tmp_path, manifest, "--test-workers", "2", "--test-file-retries", "0"
    )
    assert result.returncode == 0 and report["release_ready"] is True, (report, result.stderr)
    assert report["host_tests"]["results"][ACCEPTANCE]["passed"] == 1
    for name in suites:
        (call,) = report["plugin_tests"][name]["invocations"]
        assert call["status"] == "passed" and Path(call["log"]).is_file(), call


# Five collected tests, so three chunks keep two, two and one of them.
CHUNKED_SUITE = """import pytest


@pytest.mark.parametrize("case", range(5))
def test_case(case: int) -> None:
    assert case < 5
"""
# Collection that depends on the process's own arguments: chunk 2/2 sees one more test.
DIVERGENT_SUITE = """import sys

import pytest


@pytest.mark.parametrize("case", range(5 if "2/2" in sys.argv else 4))
def test_case(case: int) -> None:
    assert case < 5
"""
# Drops a kept test after the chunk receipt is written, so that test never runs.
DROPPING_CONFTEST = """import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_collection_modifyitems(items):
    yield
    del items[-1:]
"""
HOST_CHUNKED = """import pytest

from producer import produce


@pytest.mark.parametrize("case", range(3))
def test_chain(case: int) -> None:
    assert produce() == 7
"""


def junit_names(xml):
    """The test names one chunk's result tags, by the verifier's own reader."""
    return {node.rpartition("::")[2] for node in load().junit_nodes(Path(xml))}


def chunked_release(repo, tmp_path, files, plan, *options, owned=()):
    """One plugin repository and the candidate, with a foundation-owned chunk plan and
    any other foundation-owned candidate files."""
    root, _ = repo
    checkout, base, suites = plugin_checkout(tmp_path / "sources", "hermes-chunky", files)
    plugin_gate(root, {"hermes-chunky": plugin_record(base, suites)})
    (root / "docs/private-fork/test-chunks.json").write_text(json.dumps(plan))
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    for name in ("docs/private-fork/test-chunks.json", *owned):
        ledger["files"][name] = "foundation"
        ledger["requirements"][1]["paths"].append(name)
    ledger_path.write_text(json.dumps(ledger))
    manifest = current_manifest(tmp_path / "plugins.json", {"hermes-chunky": checkout})
    return plugin_command(repo, tmp_path, manifest, "--test-file-retries", "0", *options)


def test_planned_suites_run_as_exact_shares_of_their_collected_tests(repo, tmp_path):
    root, _ = repo
    (root / ACCEPTANCE).write_text(HOST_CHUNKED)
    result, report = chunked_release(
        repo, tmp_path, {"tests/test_chunky.py": CHUNKED_SUITE},
        {"host": {ACCEPTANCE: 2}, "plugins": {"hermes-chunky": {"tests/test_chunky.py": 3}}},
    )
    assert result.returncode == 0 and report["release_ready"] is True, (report, result.stderr)
    plugin = report["plugin_tests"]["hermes-chunky"]
    assert {tuple(call["chunk"]): junit_names(call["junit"]) for call in plugin["invocations"]} == {
        (1, 3): {"test_case[0]", "test_case[3]"},
        (2, 3): {"test_case[1]", "test_case[4]"},
        (3, 3): {"test_case[2]"},
    }
    assert plugin["chunks"]["tests/test_chunky.py"]["results"]["passed"] == 5
    host = report["host_tests"]
    assert {tuple(call["chunk"]): junit_names(call["junit"]) for call in host["chunks"][ACCEPTANCE]} == {
        (1, 2): {"test_chain[0]", "test_chain[2]"},
        (2, 2): {"test_chain[1]"},
    }
    assert host["results"][ACCEPTANCE]["passed"] == 3
    # The host runner call leaves a planned file to its chunks.
    assert [p.name for p in Path(host["junit_directory"]).iterdir()] == [
        "tests%2Fforked%2Fmeta%2Ftest_guard.py.xml"
    ]


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("divergent", "chunks collected different tests"),
        ("dropped", "results do not name exactly its share"),
        ("stale", "test chunk plan names no selected suite"),
    ],
)
def test_chunks_that_do_not_cover_the_file_exactly_once_prevent_release(
    repo, tmp_path, mutation, diagnostic
):
    files = {"tests/test_chunky.py": DIVERGENT_SUITE if mutation == "divergent" else CHUNKED_SUITE}
    if mutation == "dropped":
        files["tests/conftest.py"] = DROPPING_CONFTEST
    plan = {"host": {}, "plugins": {"hermes-chunky": {"tests/test_chunky.py": 2}}}
    if mutation == "stale":
        plan = {"host": {"tests/forked/acceptance/test_gone.py": 2},
                "plugins": {"hermes-chunky": {"tests/test_gone.py": 2}}}
    result, report = chunked_release(repo, tmp_path, files, plan)
    assert result.returncode == 1 and report["release_ready"] is False
    if mutation == "stale":
        assert report["structural_ok"] is False
        assert any(diagnostic in error and "test_gone.py" in error for error in report["errors"])
    else:
        assert diagnostic in report["plugin_tests"]["hermes-chunky"]["reason"], report


# The second test moves its own file out of the selection, then fails.
MOVING_FAILURE = """from pathlib import Path


def test_first() -> None:
    assert True


def test_second() -> None:
    Path(__file__).rename(Path(__file__).with_suffix(".pending"))
    assert False
"""
TWO_PASSING = "def test_first() -> None:\n    pass\n\n\ndef test_second() -> None:\n    pass\n"


@pytest.mark.parametrize("workers", [(), ("--test-workers", "1")], ids=["default", "one-worker"])
def test_a_planned_file_that_moves_away_keeps_its_failure(repo, tmp_path, workers):
    """The host selection is taken before any test runs, so a planned file that leaves
    it during the run still owes its result, and the changed selection fails too."""
    root, _ = repo
    (root / META).write_text(MOVING_FAILURE)
    result, report = chunked_release(
        repo, tmp_path, {"tests/test_chunky.py": PASSING_SUITE},
        {"host": {META: 2}, "plugins": {}}, *workers,
    )
    assert result.returncode == 1 and report["release_ready"] is False
    assert report["test_exit"] == 1
    host = report["host_tests"]
    assert host["status"] == "failed" and host["files"] == [ACCEPTANCE, META]
    # Side by side, the other chunk may also see the file gone; the failure is never lost.
    assert host["results"][META]["failed"] >= 1
    assert f"{META}: chunk 2/2" in host["reason"], host["reason"]
    assert f"host test files changed during tests: {[META]!r}" in host["reason"]


def test_a_fully_planned_host_half_runs_only_its_chunks(repo, tmp_path):
    """Two planned files with one name stay apart, and with every host file planned no
    runner call is left to fail on an empty selection."""
    root, _ = repo
    second = "tests/forked/meta/second/test_guard.py"
    (root / second).parent.mkdir()
    for name in (META, second, ACCEPTANCE):
        (root / name).write_text(TWO_PASSING)
    result, report = chunked_release(
        repo, tmp_path, {"tests/test_chunky.py": PASSING_SUITE},
        {"host": {META: 2, second: 2, ACCEPTANCE: 2}, "plugins": {}}, owned=[second],
    )
    assert result.returncode == 0 and report["release_ready"] is True, (report, result.stderr)
    host = report["host_tests"]
    assert host["argv"] is None and host["exit"] == 0
    assert not list(Path(host["junit_directory"]).iterdir())
    assert {name: host["results"][name]["passed"] for name in host["files"]} == {
        ACCEPTANCE: 2, META: 2, second: 2,
    }
    junit = [call["junit"] for calls in host["chunks"].values() for call in calls]
    assert len(set(junit)) == len(junit) == 6


def test_an_empty_host_selection_still_fails(repo, tmp_path):
    root, _ = repo
    for name in (META, ACCEPTANCE):
        (root / name).unlink()
    result, report = chunked_release(
        repo, tmp_path, {"tests/test_chunky.py": PASSING_SUITE}, {"host": {}, "plugins": {}},
    )
    assert result.returncode == 1 and report["release_ready"] is False
    host = report["host_tests"]
    assert host["argv"] is not None and host["files"] == []
    assert "no host test files selected" in host["reason"], host["reason"]


@pytest.mark.parametrize(
    "text",
    [
        '{"host": {"tests/forked/meta/test_x.py": 1}, "plugins": {}}',
        '{"host": {"tests/forked/meta/test_x.py": true}, "plugins": {}}',
        '{"host": {}, "plugins": {"hermes-a": {"tests/test_a.py": "2"}}}',
        '{"host": {"tests/forked/meta/test_x.py": 2, "tests/forked/meta/test_x.py": 3}, "plugins": {}}',
        '{"host": {"../test_x.py": 2}, "plugins": {}}',
        '{"host": {}}',
    ],
)
def test_a_malformed_chunk_plan_is_rejected(tmp_path, text):
    (tmp_path / "docs/private-fork").mkdir(parents=True)
    (tmp_path / "docs/private-fork/test-chunks.json").write_text(text)
    with pytest.raises(ValueError):
        load().chunk_plan(tmp_path)
