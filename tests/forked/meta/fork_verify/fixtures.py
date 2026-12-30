# FORK-FILE foundation
"""Fixture candidate, plugin repositories and gate calls shared by the fork verifier tests.

A test module binds `repo` by assignment so pytest registers the fixture for it.
"""

import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
from scripts.fork_verify import git_executable

SCRIPT = Path(__file__).resolve().parents[4] / "scripts/fork_verify.py"
ACCEPTANCE = "tests/forked/acceptance/test_chain.py"
META = "tests/forked/meta/test_guard.py"

PIPELINE_UPSTREAM = (
    "def load(name):\n"
    "    return name\n"
    "\n"
    "\n"
    "def transform(value):\n"
    "    return value\n"
    "\n"
    "\n"
    "def store(value):\n"
    "    return value\n"
)


def git(root, *args):
    command = [git_executable(os.environ.get("PATH")), "-C", str(root), *args]
    return subprocess.check_output(command, text=True).strip()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    git(root, "init", "-q")
    git(root, "config", "user.email", "fixture@example.invalid")
    git(root, "config", "user.name", "Fixture")
    (root / "producer.py").write_text("def produce():\n    return 0\n")
    # Unchanged upstream sibling; the segment tests narrow it into several fences.
    (root / "pipeline.py").write_text(PIPELINE_UPSTREAM)
    (root / ".gitignore").write_text("ignored/\n__pycache__/\n.pytest_cache/\n")
    # Retired CI metadata beside a preserved template, both pinned upstream.
    (root / ".github/workflows").mkdir(parents=True)
    (root / ".github/workflows/ci.yml").write_text("name: ci\n")
    (root / ".github/ISSUE_TEMPLATE").mkdir()
    (root / ".github/ISSUE_TEMPLATE/bug.yml").write_text("name: bug\n")
    (root / "scripts").mkdir()
    for name in (
        "run_tests.sh", "_activation.sh", "run_tests_parallel.py",
        "run_tests_launch.py", "run_tests_fork_child.py", "run_tests_pooled.py",
        "run_tests/__init__.py", "run_tests/node_ids.py", "run_tests/precompile.py",
        "run_tests/quarantine.py", "run_tests/slots.py",
        "run_tests/split.py", "worker_slots.py", "ci/list_os_marked_tests.py",
    ):
        (root / "scripts" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SCRIPT.parent / name, root / "scripts" / name)
    git(root, "add", ".")
    git(root, "commit", "-qm", "upstream")
    upstream = git(root, "rev-parse", "HEAD")
    docs = root / "docs/private-fork"
    docs.mkdir(parents=True)
    for name, code in {
        ACCEPTANCE: "def test_chain():\n    from producer import produce\n    assert produce() == 7\n",
        META: "def test_guard():\n    from producer import produce\n    assert callable(produce)\n",
    }.items():
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(code)
    baseline = {
        "version": 1,
        "upstream": upstream,
        "requirements": [
            {
                "id": "chain",
                "outcome": "Producer reaches consumer",
                "mode": "core",
                "tests": [ACCEPTANCE],
            },
            {
                "id": "foundation",
                "outcome": "Guard remains protected",
                "mode": "core",
                "tests": [META],
            },
        ],
    }
    (docs / "requirements.json").write_text(json.dumps(baseline))
    git(root, "add", ".")
    git(root, "commit", "-qm", "reviewed requirements")
    reviewed = git(root, "rev-parse", "HEAD")
    ledger = {
        "version": 1,
        "requirements": [
            {
                "id": "chain",
                "status": "implemented",
                "paths": [],
                "brackets": ["producer.py#chain"],
            },
            {
                "id": "foundation",
                "status": "implemented",
                "paths": [META],
                "brackets": [],
            },
        ],
        "files": {
            "docs/private-fork/requirements.json": "foundation",
            "docs/private-fork/ledger.json": "foundation",
            "docs/private-fork/feature-inventory.md": "foundation",
            ACCEPTANCE: "chain",
            META: "foundation",
        },
        "replacements": {"producer.py#chain": "def produce():\n    return 0\n"},
    }
    (docs / "ledger.json").write_text(json.dumps(ledger))
    (root / "producer.py").write_text(
        "# FORK-BEGIN chain\ndef produce():\n    return 7\n# FORK-END chain\n"
    )
    load().generate_inventory(root)
    return root, reviewed


def load():
    spec = importlib.util.spec_from_file_location("fork_verify", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check(repo):
    root, ref = repo
    return load().verify_structure(root, ref)


def invoke(repo, home, command="release", machine=None, options=(), ambient=None):
    root, ref = repo
    if machine is None:
        machine = {
            "errors": [],
            "venv": True,
            "executables": {"fixture": True},
            "validation": {
                name: {"status": "passed"}
                for name in (
                    "empty_config_discovery",
                    "configured_plugins",
                    "optional_dependencies",
                )
            },
        }
    # Only machine availability is a fixture boundary. The actual main, structure
    # checker and unchanged canonical runner execute in this subprocess.
    code = (
        "import runpy; from pathlib import Path; "
        f"m=runpy.run_path({str(SCRIPT)!r}); "
        "m['main'].__globals__['preflight']=lambda root,env: "
        f"{machine!r}; "
        "raise SystemExit(m['main']())"
    )
    return subprocess.run(
        [
            sys.executable,
            "-c",
            code,
            command,
            "--root",
            str(root),
            "--reviewed-ref",
            ref,
            *options,
        ],
        env={**load().isolated_env(home), **(ambient or {})},
        capture_output=True,
        text=True,
        check=False,
    )


def command(repo, home, command="release", machine=None, options=(), ambient=None):
    result = invoke(repo, home, command, machine, options, ambient)
    assert result.stdout, result.stderr
    return result, json.loads(result.stdout)


PASSING_SUITE = "def test_passes() -> None:\n    assert True\n"
# Each staged suite records what it received; the JUnit path the verifier chose keeps
# the record outside every source. A writable staged source would be overwritten here.
RECORDING_SUITE = """import json
import os
from pathlib import Path


def test_record(request) -> None:
    source = Path(__file__).resolve()
    try:
        source.write_text("tampered")
    except OSError as exc:
        writable = type(exc).__name__
    else:
        writable = "written"
    Path(request.config.option.xmlpath).with_suffix(".json").write_text(json.dumps({
        "args": [str(arg) for arg in request.config.invocation_params.args],
        "file": str(source),
        "python": os.environ.get("FIXTURE_PYTHON"),
        "writable": writable,
    }))
"""


def suite_options(*names):
    """A plugin conftest that accepts exactly the plugin-specific suite flags."""
    return "def pytest_addoption(parser) -> None:\n" + "".join(
        f"    parser.addoption({name!r})\n" for name in names
    )


def plugin_checkout(parent, name, files):
    """A standalone plugin repository: an extraction base, then one reviewed commit."""
    checkout = parent / name
    checkout.mkdir(parents=True)
    git(checkout, "init", "-q")
    git(checkout, "config", "user.email", "fixture@example.invalid")
    git(checkout, "config", "user.name", "Fixture")
    git(checkout, "commit", "--allow-empty", "-qm", "extraction base " + name)
    base = git(checkout, "rev-parse", "HEAD")
    source = {
        "__init__.py": "def register(ctx: object) -> None:\n    pass\n",
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\n",
        "requirements.txt": "",
        **files,
    }
    if any(relative.startswith("tests/") for relative in files):
        # Every standalone repository scaffold carries this; it makes `tests/` the
        # suite rootdir, so the plugin's own package entry is never collected.
        source.setdefault("tests/pytest.ini", "[pytest]\naddopts = -q\n")
    for relative, text in source.items():
        (checkout / relative).parent.mkdir(parents=True, exist_ok=True)
        (checkout / relative).write_text(text)
    git(checkout, "add", ".")
    git(checkout, "commit", "-qm", "reviewed plugin")
    return checkout, base, sorted(source)


def plugin_record(base, files, requirement="chain", tools=("probe",)):
    return {"base": base, "requirement": requirement, "files": list(files), "tools": list(tools)}


def plugin_gate(root, records):
    """Own the copied verifier support and declare one ledger record per repository."""
    support = {
        "scripts/fork_verify.py": SCRIPT,
        "tests/forked/pytest_inputs.py": SCRIPT.parents[1] / "tests/forked/pytest_inputs.py",
        "tests/forked/pytest_chunks.py": SCRIPT.parents[1] / "tests/forked/pytest_chunks.py",
        # The receipt hook evaluates the real platforms() gate, not a copy of its rules.
        "tests/_fixtures/__init__.py": SCRIPT.parents[1] / "tests/_fixtures/__init__.py",
        "tests/_fixtures/platform_gating.py": SCRIPT.parents[1] / "tests/_fixtures/platform_gating.py",
    }
    for name, source in support.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, root / name)
    (root / "tests/__init__.py").write_text("")
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    paths = ledger["requirements"][1]["paths"]
    for name in (*support, "tests/__init__.py"):
        ledger["files"][name] = "foundation"
        if name not in paths:
            paths.append(name)
    ledger["external"] = records
    ledger_path.write_text(json.dumps(ledger))


def plugin_manifest(target, entries):
    target.write_text(json.dumps({
        name: {"checkout": str(checkout), "ref": ref, "test_python": str(python)}
        for name, (checkout, ref, python) in entries.items()
    }))
    return target


def interpreter(directory, name):
    """A distinct test interpreter path that marks every process it starts."""
    directory.mkdir(parents=True, exist_ok=True)
    wrapper = directory / name
    wrapper.write_text(f'#!/bin/sh\nFIXTURE_PYTHON={name} exec "{sys.executable}" "$@"\n')
    wrapper.chmod(0o755)
    return wrapper


def plugin_command(repo, tmp_path, manifest, *extra):
    receipts = tmp_path / "receipts"
    receipts.mkdir(exist_ok=True)
    return command(repo, tmp_path / "home", options=[
        "--fork-plugins", str(manifest), "--fork-receipt-directory", str(receipts), *extra,
    ])


def commit(checkout, label, files):
    for relative, text in files.items():
        (checkout / relative).write_text(text)
    git(checkout, "add", ".")
    git(checkout, "commit", "--allow-empty", "-qm", label)
    return git(checkout, "rev-parse", "HEAD")


def current_manifest(target, checkouts, python=sys.executable):
    """Each checkout's current HEAD as that repository's reviewed ref."""
    return plugin_manifest(target, {
        name: (checkout, git(checkout, "rev-parse", "HEAD"), python)
        for name, checkout in checkouts.items()
    })
