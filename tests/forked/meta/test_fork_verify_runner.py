# FORK-FILE foundation
"""Requested test controls, scratch roots and the child environment of the canonical runner."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys

import psutil
import pytest

from tests.forked.meta.fork_verify import fixtures as harness
from tests.forked.meta.fork_verify.fixtures import (
    ACCEPTANCE, PASSING_SUITE, command, current_manifest, invoke, load, plugin_checkout,
    plugin_record,
)

# Bound by assignment, which registers the fixture for this module's tests: an imported
# name that a test parameter shadows would count as a redefinition (F811).
repo = harness.repo


def capturing_runner(root, capture, exit_code, external=None):
    """Own the canonical runner with a real child that records its argv and env names."""
    capture.mkdir(parents=True, exist_ok=True)
    runner = root / "scripts/run_tests.sh"
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["brackets"].append("scripts/run_tests.sh#chain")
    ledger["replacements"]["scripts/run_tests.sh#chain"] = runner.read_text()
    if external is not None:
        ledger["external"] = external
    ledger_path.write_text(json.dumps(ledger))
    # Only bash builtins: each call records names, never environment values. Calls
    # can run at once (the plugin half runs beside the host half), so each one
    # names its records by its own process id instead of counting earlier records.
    runner.write_text(
        "# FORK-BEGIN chain\n"
        "n=$$\n"
        f"printf '%s\\n' \"$@\" > '{capture}/argv-'$n'.txt'\n"
        f": > '{capture}/env-names-'$n'.txt'\n"
        "for name in $(compgen -e); do "
        f"printf '%s\\n' \"$name\" >> '{capture}/env-names-'$n'.txt'; done\n"
        f"printf '%s\\n%s\\n' \"${{HOME:-}}\" \"${{HERMES_HOME:-}}\" > '{capture}/home-'$n'.txt'\n"
        f"exit {exit_code}\n"
        "# FORK-END chain\n"
    )


def reviewed_external(parent):
    """A reviewed plugin repository, so the runner also receives pytest input options."""
    checkout, base, files = plugin_checkout(
        parent, "hermes-controls", {"tests/test_controls.py": PASSING_SUITE}
    )
    return checkout, {"hermes-controls": plugin_record(base, files)}


@pytest.mark.parametrize("external", [False, True], ids=["native", "external-inputs"])
@pytest.mark.parametrize(
    "name,workers,retries,timeout,expected,runner_exit",
    [
        ("foundation", None, None, None, [], 0),
        ("release", 4, 0, None, ["-j", "4", "--file-retries", "0"], 0),
        (
            "foundation",
            2,
            1,
            489.82,
            ["-j", "2", "--file-retries", "1", "--file-timeout", "489.82"],
            23,
        ),
    ],
    ids=["omitted", "explicit", "explicit-failing-child"],
)
def test_requested_test_controls_reach_the_canonical_runner(
    repo, tmp_path, external, name, workers, retries, timeout, expected, runner_exit
):
    root, _ = repo
    capture = tmp_path / "capture"
    options = []
    record = None
    if workers is not None:
        options += ["--test-workers", str(workers)]
    if retries is not None:
        options += ["--test-file-retries", str(retries)]
    if timeout is not None:
        options += ["--test-file-timeout", str(timeout)]
    if external:
        checkout, record = reviewed_external(tmp_path / "sources")
        receipts = tmp_path / "receipts"
        receipts.mkdir()
        manifest = current_manifest(tmp_path / "plugins.json", {"hermes-controls": checkout})
        options += ["--fork-plugins", str(manifest), "--fork-receipt-directory", str(receipts)]
    capturing_runner(root, capture, runner_exit, record)
    # Ambient worker, retry and credential-shaped settings must not reach the child.
    # The name avoids the task guard's own refused suffixes, which would stop the
    # process before the verifier's allowlist could be observed at all.
    ambient = {
        "HERMES_TEST_WORKERS": "32",
        "HERMES_TEST_FILE_RETRIES": "5",
        "FORK_CONTROL_FIXTURE_CREDENTIAL": "fixture-value",
    }
    result, report = command(
        repo, tmp_path / "home", name, options=options, ambient=ambient
    )
    assert report["requested_test_controls"] == {
        "workers": workers,
        "file_retries": retries,
        "file_timeout": timeout,
    }
    # One host invocation and one per staged plugin suite file, possibly at once.
    calls = {
        record.name.removeprefix("argv-"): record.read_text().splitlines()
        for record in capture.glob("argv-*.txt")
    }
    assert len(calls) == (2 if external else 1)
    paths = list(report["test_paths"])
    (host_call,) = [key for key, argv in calls.items() if argv[2 : 2 + len(paths)] == paths]
    argv = calls.pop(host_call)
    assert argv[0] == "--scratch-directory"
    scratch = Path(argv[1])
    argv = argv[2:]
    assert argv[: len(paths)] == paths
    tail = argv[len(paths) :]
    assert ("--" in tail) is external
    assert tail[: tail.index("--") if external else len(tail)] == expected
    assert ("-j" in argv) is (workers is not None)
    assert ("--file-retries" in argv) is (retries is not None)
    if external:
        (suite,) = calls.values()
        assert suite[0] == "--scratch-directory"
        assert suite[2].endswith("hermes-controls/tests/test_controls.py")
        assert not Path(suite[2]).is_relative_to(tmp_path / "sources")
        assert suite[3 : suite.index("--")] == expected
        assert suite[suite.index("--") + 1 :][:2] == ["-p", "no:cacheprovider"]
    for call in sorted(capture.glob("env-names-*.txt")):
        names = set(call.read_text().split())
        assert set(load().isolated_env(tmp_path / "allowlist-home")) <= names
        assert not names & set(ambient)
        assert not [
            name
            for name in names
            if name.endswith(("API_KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL"))
        ]
    # The runner still receives the verifier's own disposable home, never the caller's.
    child_home, child_profile = (capture / f"home-{host_call}").read_text().splitlines()
    assert scratch == Path(child_home) / "tmp"
    assert Path(child_profile).parent == Path(child_home)
    assert Path(child_home).is_absolute()
    assert Path(child_home) != tmp_path / "home"
    assert not Path(child_home).is_relative_to(root)
    # This stub runner writes no JUnit: with external inputs, exit 0 alone is never a pass.
    expected_exit = runner_exit if runner_exit or not external else 1
    if external and not runner_exit:
        assert "missing JUnit result" in report["host_tests"]["reason"], report["host_tests"]
        (call,) = report["plugin_tests"]["hermes-controls"]["invocations"]
        assert call["exit"] == 0 and call["status"] == "failed", call
        assert "missing JUnit result" in call["reason"], call
    assert report["test_exit"] == expected_exit
    assert (result.returncode == 0) is (expected_exit == 0)
    assert report["release_ready"] is (expected_exit == 0)


def test_child_temp_root_stays_inside_disposable_home(repo, tmp_path):
    root, _ = repo
    # The acceptance test is the real consumer: it runs under the unchanged
    # canonical runner, so tmp_path reports where the runner's per-file temp
    # root actually landed. Only Git-ignored, checkout-local temp roots hide
    # relative fixtures from Git-aware search, so the invariant is "outside the
    # candidate, inside the verifier's own disposable home".
    (root / ACCEPTANCE).write_text(
        "import os\n"
        "from pathlib import Path\n"
        "\n"
        "\n"
        "def test_chain(tmp_path):\n"
        "    scratch = tmp_path.resolve()\n"
        "    home = Path(os.environ['HOME']).resolve()\n"
        "    assert scratch.is_relative_to(home), (scratch, home)\n"
        "    assert not scratch.is_relative_to(Path.cwd().resolve()), scratch\n"
    )
    # An ambient temp setting on the verifier process must not reach children;
    # the directory exists so a leak would actually be honoured, not skipped.
    ambient_tmp = tmp_path / "ambient-tmp"
    ambient_tmp.mkdir()
    ambient = {name: str(ambient_tmp) for name in ("TMPDIR", "TEMP", "TMP")}
    result, report = command(repo, tmp_path / "home", ambient=ambient)
    assert result.returncode == 0, (report, result.stderr)
    assert report["test_exit"] == 0
    assert not list(ambient_tmp.iterdir())
    assert not list(root.glob("hermes-pytest-tmproot-*"))


@pytest.mark.parametrize("explicit", [False, True])
def test_runner_scratch_propagation_and_cleanup(repo, tmp_path, explicit):
    import os
    from scripts import run_tests_parallel as runner

    root, _ = repo
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    sentinel = scratch / "unrelated"
    sentinel.write_text("preserve")
    receipt = tmp_path / "worker.json"
    (root / ACCEPTANCE).write_text(
        "import json, os, tempfile\nfrom pathlib import Path\n"
        "def test_chain(tmp_path):\n"
        "    names = ['TMPDIR', 'TEMP', 'TMP', 'PYTEST_DEBUG_TEMPROOT']\n"
        "    data = {key: os.environ.get(key) for key in names}\n"
        "    data['fixture'] = str(tmp_path)\n"
        "    data['tempfile'] = tempfile.gettempdir()\n"
        f"    Path({str(receipt)!r}).write_text(json.dumps(data))\n"
    )
    result = runner._run_one_file(
        root / ACCEPTANCE, [], root, 60, 0,
        str(scratch) if explicit else None,
    )
    assert result[1] == 0, result[2]
    data = json.loads(receipt.read_text())
    worker = Path(data["TMPDIR"])
    expected = scratch if explicit else Path(runner._runner_scratch_root())
    assert worker.parent.resolve() == expected.resolve()
    assert Path(data["fixture"]).resolve().is_relative_to(worker.resolve())
    assert Path(data["tempfile"]).resolve() == worker.resolve()
    assert data["PYTEST_DEBUG_TEMPROOT"] == str(worker)
    for name in ("TEMP", "TMP"):
        assert data[name] == (str(worker) if explicit else os.environ.get(name))
    assert not worker.exists()
    assert sentinel.read_text() == "preserve"


def test_explicit_scratch_keeps_workers_isolated_with_pooling_enabled(repo, tmp_path):
    root, _ = repo
    home = tmp_path.resolve() / "runner-home"
    env = load().isolated_env(home)
    # The nested runner borrows the outer pytest worker's slot.
    from scripts.run_tests.slots import WORKER_SLOT_ENV

    if slot := os.environ.get(WORKER_SLOT_ENV):
        env[WORKER_SLOT_ENV] = slot
    scratch = Path(env["TMPDIR"])
    sentinel = scratch / "sentinel"
    sentinel.write_text("preserve")
    # Use two files so the upstream pool can batch them without the scratch contract.
    other = Path(ACCEPTANCE).with_name("test_other.py")
    for name, receipt in ((ACCEPTANCE, home / "first"), (str(other), home / "second")):
        (root / name).write_text(
            "import os\n"
            "from pathlib import Path\n"
            "def test_scratch(tmp_path):\n"
            "    worker = Path(os.environ['PYTEST_DEBUG_TEMPROOT'])\n"
            "    assert tmp_path.resolve().is_relative_to(worker.resolve())\n"
            "    assert all(os.environ[k] == str(worker) for k in ('TMPDIR', 'TEMP', 'TMP'))\n"
            f"    Path({str(receipt)!r}).write_text(str(worker.resolve()))\n"
        )
    result = subprocess.run(
        ["bash", str(root / "scripts/run_tests.sh"), ACCEPTANCE, str(other),
         "-j", "1", "--file-retries", "0", "--pooled", "--scratch-directory", str(scratch)],
        cwd=root, text=True, capture_output=True, timeout=60, env=env, check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    first, second = (Path((home / name).read_text()) for name in ("first", "second"))
    assert first != second
    assert first.parent == second.parent == scratch
    assert list(scratch.iterdir()) == [sentinel]
    assert sentinel.read_text() == "preserve"


@pytest.mark.parametrize("kind", ["leaf", "ancestor", "ancestor-dotdot", "missing", "file"])
def test_runner_rejects_invalid_caller_scratch(repo, tmp_path, kind):
    root, _ = repo
    target = tmp_path.resolve() / "target"
    target.mkdir()
    sentinel = target / "sentinel"
    sentinel.write_text("preserve")
    child = target / "child"
    child.mkdir()
    link = tmp_path.resolve() / "link"
    link.symlink_to(target, target_is_directory=True)
    scratch = {
        "leaf": link,
        "ancestor": link / "child",
        "ancestor-dotdot": link / "child" / "..",
        "missing": target / "missing",
        "file": sentinel,
    }[kind]
    receipt = target / "worker-ran"
    (root / ACCEPTANCE).write_text(
        "from pathlib import Path\n"
        "def test_chain():\n"
        f"    Path({str(receipt)!r}).write_text('unexpected worker')\n"
    )
    result = subprocess.run(
        ["bash", str(root / "scripts/run_tests.sh"), ACCEPTANCE,
         "-j", "1", "--file-retries", "0", "--scratch-directory", str(scratch)],
        cwd=root, text=True, capture_output=True, timeout=60, check=False,
        env=load().isolated_env(tmp_path / "runner-home"),
    )
    assert result.returncode == 2, (result.stdout, result.stderr)
    assert "--scratch-directory" in result.stderr
    diagnostic = "symlink" if kind in {"leaf", "ancestor", "ancestor-dotdot"} else "existing directory"
    assert diagnostic in result.stderr
    assert "Traceback" not in result.stderr
    assert not receipt.exists()
    assert sentinel.read_text() == "preserve"
    assert sorted(path.name for path in target.iterdir()) == ["child", "sentinel"]
    assert not list(child.iterdir())


def test_duration_cache_is_replaced_whole(tmp_path, monkeypatch):
    """Runner calls run side by side and each saves the duration cache when it ends."""
    from scripts import run_tests_parallel as runner

    root = tmp_path / "checkout"
    root.mkdir()
    cache = root / "test_durations.json"
    cache.write_text('{"tests/test_kept.py": 1.0}\n')
    runner._save_durations([(root / "tests/test_added.py", 2.0)], root)
    assert json.loads(cache.read_text()) == {
        "tests/test_added.py": 2.0, "tests/test_kept.py": 1.0,
    }

    def refuse(source, target):
        raise OSError("replace refused")

    # A save that cannot complete leaves the previous cache whole and no partial file.
    monkeypatch.setattr(runner.os, "replace", refuse)
    with pytest.raises(OSError, match="replace refused"):
        runner._save_durations([(root / "tests/test_lost.py", 3.0)], root)
    assert json.loads(cache.read_text()) == {
        "tests/test_added.py": 2.0, "tests/test_kept.py": 1.0,
    }
    assert [path.name for path in root.iterdir()] == ["test_durations.json"]

def test_isolated_env_exports_one_owned_scratch_root(tmp_path):
    module = load()
    home = tmp_path / "home"
    env = module.isolated_env(home)
    scratch = Path(env["TMPDIR"])
    assert env["TEMP"] == env["TMP"] == env["TMPDIR"]
    assert scratch.is_absolute() and scratch == scratch.resolve()
    assert scratch.is_dir() and not scratch.is_symlink()
    assert scratch.parent == home.resolve()
    assert module.isolated_env(home)["TMPDIR"] == env["TMPDIR"]
    # A pre-planted link at the scratch position would let a child write
    # elsewhere; the verifier refuses rather than following it.
    linked = tmp_path / "linked-home"
    linked.mkdir()
    (linked / "tmp").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(ValueError, match="scratch temp root"):
        module.isolated_env(linked)


@pytest.mark.parametrize(
    "name,options,diagnostic",
    [
        ("release", ["--test-workers", "0"], "--test-workers: expected an integer >= 1"),
        (
            "release",
            ["--test-workers", "-4"],
            "--test-workers: expected an integer >= 1",
        ),
        (
            "release",
            ["--test-workers", "4.5"],
            "--test-workers: expected an integer, got '4.5'",
        ),
        (
            "foundation",
            ["--test-workers", "all"],
            "--test-workers: expected an integer, got 'all'",
        ),
        (
            "foundation",
            ["--test-file-retries", "-1"],
            "--test-file-retries: expected an integer >= 0",
        ),
        (
            "foundation",
            ["--test-file-retries", "once"],
            "--test-file-retries: expected an integer, got 'once'",
        ),
        (
            "foundation",
            ["--test-file-timeout", "0"],
            "--test-file-timeout: expected a finite number > 0",
        ),
        (
            "foundation",
            ["--test-file-timeout", "nan"],
            "--test-file-timeout: expected a finite number > 0",
        ),
        (
            "foundation",
            ["--test-file-timeout", "inf"],
            "--test-file-timeout: expected a finite number > 0",
        ),
        (
            "inventory",
            ["--test-workers", "4"],
            "test execution controls apply to foundation and release only",
        ),
        (
            "inventory",
            ["--test-file-retries", "0"],
            "test execution controls apply to foundation and release only",
        ),
        (
            "inventory",
            ["--test-file-timeout", "1"],
            "test execution controls apply to foundation and release only",
        ),
    ],
)
def test_rejected_test_controls_run_no_checks(repo, tmp_path, name, options, diagnostic):
    root, _ = repo
    capture = tmp_path / "capture"
    capturing_runner(root, capture, 0)
    projection = root / "docs/private-fork/feature-inventory.md"
    projection.unlink()
    result = invoke(repo, tmp_path / "home", name, options=options)
    assert result.returncode == 2, (result.stdout, result.stderr)
    assert diagnostic in result.stderr
    assert not result.stdout
    assert not list(capture.glob("argv-*.txt"))
    assert not projection.exists()


# Prints its own child's PID, then both wait on the same stdin pipe until it closes.
CHILD_WITH_GRANDCHILD = (
    "import subprocess, sys\n"
    "grandchild = subprocess.Popen([sys.executable, '-c', 'import sys; sys.stdin.read()'])\n"
    "print(grandchild.pid, flush=True)\n"
    "sys.stdin.read()\n"
)


@pytest.fixture(scope="module")
def family():
    """A child and a grandchild that exist before the live-system guard of the test that
    uses them starts: pytest sets up a module fixture before every function fixture."""
    child = subprocess.Popen(
        [sys.executable, "-c", CHILD_WITH_GRANDCHILD],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    with child:
        yield child, int(child.stdout.readline())
        child.stdin.close()


def test_live_system_guard_keeps_children_that_exist_when_it_starts(family):
    """The guard's starting snapshot still holds the grandchild after its parent died
    and it was reparented away from this process, so no live ancestry remains."""
    child, grandchild = family
    os.kill(child.pid, signal.SIGKILL)
    child.wait()
    assert psutil.Process(grandchild).ppid() != os.getpid()
    os.kill(grandchild, signal.SIGTERM)


@pytest.mark.platforms("macos")
def test_live_system_guard_skips_the_process_scan_only_without_a_child():
    from tests._fixtures.live_system_guard import _reports_no_children

    me = psutil.Process()
    assert me.children(recursive=True) == [] and _reports_no_children(me.pid) is True
    with subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"],
                          stdin=subprocess.PIPE) as child:
        assert [p.pid for p in me.children(recursive=True)] == [child.pid]
        assert _reports_no_children(me.pid) is False
        child.stdin.close()
    assert me.children(recursive=True) == [] and _reports_no_children(me.pid) is True


@pytest.mark.platforms("macos")
def test_live_system_guard_requests_full_scan_when_library_load_is_denied(monkeypatch):
    import ctypes

    from tests._fixtures.live_system_guard import _reports_no_children

    def denied(*args, **kwargs):
        raise RuntimeError("audit policy denied loading libproc")

    monkeypatch.setattr(ctypes, "CDLL", denied)
    assert _reports_no_children(os.getpid()) is False


@pytest.mark.platforms("not macos")
def test_live_system_guard_always_scans_processes_off_macos():
    from tests._fixtures.live_system_guard import _reports_no_children

    assert _reports_no_children(os.getpid()) is False
