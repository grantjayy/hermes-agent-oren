# FORK-FILE foundation
"""Plugin repository inputs: each pinned checkout is verified on its own and fails closed."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

import pytest

from tests.forked.meta.fork_verify import fixtures as harness
from tests.forked.meta.fork_verify.fixtures import (
    PASSING_SUITE, git, load, plugin_checkout, plugin_command, plugin_gate, plugin_manifest,
    plugin_record,
)

# Bound by assignment, which registers the fixture for this module's tests: an imported
# name that a test parameter shadows would count as a redefinition (F811).
repo = harness.repo


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("none", None),
        ("dirty", "dirty plugin checkout"),
        ("staged", "staged plugin divergence"),
        ("untracked", "unowned plugin untracked or ignored files"),
        ("ignored", "unowned plugin untracked or ignored files"),
        ("stale-ref", "plugin HEAD differs from reviewed ref"),
        ("foreign-base", "is not a commit"),
        ("unowned", "unowned plugin tracked files"),
        ("missing-owned", "owned file missing from plugin ref"),
        ("executable", "unsupported plugin mode: tool.py"),
        # Git reports no change for a file marked assume-unchanged; only the byte
        # comparison with the reviewed blob sees the edit.
        ("hidden-edit", "plugin bytes differ: __init__.py"),
        ("base-executable", "unsupported plugin base mode/binary: legacy.py"),
        ("base-binary", "unsupported plugin base mode/binary: legacy.py"),
        ("symlink", "plugin checkout symlink rejected"),
        ("interpreter", "test interpreter probe failed"),
        # A no-op executable that prints only the native flag is not a Python receipt.
        ("probe-noop", "test interpreter probe failed: incomplete receipt"),
        ("probe-malformed", "test interpreter probe failed: malformed executable"),
    ],
)
def test_one_repository_failure_is_never_hidden_by_another(repo, tmp_path, mutation, diagnostic):
    root, _ = repo
    sources = tmp_path / "sources"
    alpha, alpha_base, alpha_files = plugin_checkout(
        sources, "hermes-alpha", {"tests/test_alpha.py": PASSING_SUITE}
    )
    beta, beta_base, beta_files = plugin_checkout(
        sources, "hermes-beta", {"tests/test_beta.py": PASSING_SUITE}
    )
    records = {
        "hermes-alpha": plugin_record(alpha_base, alpha_files),
        "hermes-beta": plugin_record(beta_base, beta_files),
    }
    python = Path(sys.executable)
    inputs = {
        "hermes-alpha": [alpha, git(alpha, "rev-parse", "HEAD"), python],
        "hermes-beta": [beta, git(beta, "rev-parse", "HEAD"), python],
    }
    entry = alpha / "__init__.py"
    original = entry.read_text()

    def staged():
        entry.write_text(original + "staged = True\n")
        git(alpha, "add", "__init__.py")
        entry.write_text(original)

    def ignored():
        (alpha / ".git/info/exclude").write_text("*.log\n")
        (alpha / "debug.log").write_text("ignored artifact\n")

    def committed(name, executable):
        added = alpha / name
        added.write_text("value = True\n")
        if executable:
            added.chmod(0o755)
            records["hermes-alpha"]["files"].append(name)
        git(alpha, "add", name)
        git(alpha, "commit", "-qm", mutation)
        inputs["hermes-alpha"][1] = git(alpha, "rev-parse", "HEAD")

    def hidden_edit():
        git(alpha, "update-index", "--assume-unchanged", "__init__.py")
        entry.write_text(original + "hidden = True\n")

    def base_change(data, mode):
        """A new extraction base where `legacy.py` is not plain text, then a reviewed fix."""
        legacy = alpha / "legacy.py"
        legacy.write_bytes(data)
        legacy.chmod(mode)
        git(alpha, "add", "legacy.py")
        git(alpha, "commit", "-qm", "unsupported base " + mutation)
        records["hermes-alpha"]["base"] = git(alpha, "rev-parse", "HEAD")
        legacy.write_text("legacy = True\n")
        legacy.chmod(0o644)
        git(alpha, "add", "legacy.py")
        git(alpha, "commit", "-qm", "reviewed text " + mutation)
        records["hermes-alpha"]["files"].append("legacy.py")
        inputs["hermes-alpha"][1] = git(alpha, "rev-parse", "HEAD")

    def symlink():
        link = tmp_path / "alpha-link"
        link.symlink_to(alpha, target_is_directory=True)
        inputs["hermes-alpha"][0] = link

    def not_python():
        fake = tmp_path / "not-python"
        fake.write_text("#!/bin/sh\nexit 0\n")
        fake.chmod(0o755)
        inputs["hermes-alpha"][2] = fake

    def probe_stub(receipt):
        fake = tmp_path / "probe-stub"
        fake.write_text("#!/bin/sh\nprintf '%s\\n' " + shlex.quote(json.dumps(receipt)) + "\n")
        fake.chmod(0o755)
        inputs["hermes-alpha"][2] = fake

    # Every promised field is present but the executable is not an absolute real path.
    complete = {
        "executable": "python3", "version": "3.11.16", "implementation": "cpython",
        "prefix": "/fixture", "base_prefix": "/fixture", "machine": "x86_64",
        "translated": False, "pytest": "9.1.1", "encodings": "/fixture/encodings/__init__.py",
    }
    mutations = {
        "none": lambda: None,
        "dirty": lambda: entry.write_text(original + "changed = True\n"),
        "staged": staged,
        "untracked": lambda: (alpha / "rogue.py").write_text("rogue = True\n"),
        "ignored": ignored,
        "stale-ref": lambda: inputs["hermes-alpha"].__setitem__(1, alpha_base),
        "foreign-base": lambda: records["hermes-alpha"].__setitem__("base", beta_base),
        "unowned": lambda: committed("extra.py", False),
        "missing-owned": lambda: records["hermes-alpha"]["files"].append("absent.py"),
        "executable": lambda: committed("tool.py", True),
        "hidden-edit": hidden_edit,
        "base-executable": lambda: base_change(b"legacy = True\n", 0o755),
        "base-binary": lambda: base_change(b"legacy\0", 0o644),
        "symlink": symlink,
        "interpreter": not_python,
        "probe-noop": lambda: probe_stub({"translated": False}),
        "probe-malformed": lambda: probe_stub(complete),
    }
    mutations[mutation]()
    plugin_gate(root, records)
    manifest = plugin_manifest(tmp_path / "plugins.json", inputs)
    result, report = plugin_command(repo, tmp_path, manifest)
    plugins = report["external"]["plugins"]
    assert plugins["hermes-beta"]["status"] == "passed", report["external"]
    if diagnostic is None:
        assert plugins["hermes-alpha"]["status"] == "passed", report["external"]
        assert result.returncode == 0, (report, result.stderr)
        assert report["release_ready"] is True
        assert {name: item["status"] for name, item in report["plugin_tests"].items()} == {
            "hermes-alpha": "passed", "hermes-beta": "passed",
        }
        return
    assert plugins["hermes-alpha"]["status"] == "failed", report["external"]
    assert diagnostic in plugins["hermes-alpha"]["reason"], report["external"]
    assert report["external"]["status"] == "failed"
    assert report["structural_ok"] is False
    assert report["test_exit"] != 0
    assert not report.get("plugin_tests")
    assert report["release_ready"] is False
    assert result.returncode == 1


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("missing-entry", "missing plugin input"),
        ("unknown-entry", "unknown plugin input"),
        ("duplicate-key", "duplicate JSON key"),
        ("aliased", "aliased plugin checkouts"),
        ("no-interpreter", "plugin input needs exactly checkout, ref and test_python"),
        ("relative", "plugin checkout must be a normalized absolute path"),
        ("short-ref", "plugin ref must be a full commit SHA"),
    ],
)
def test_plugin_manifest_rejects_wrong_missing_duplicate_and_aliased_entries(
    repo, tmp_path, mutation, diagnostic
):
    root, _ = repo
    checkouts, records = {}, {}
    for name in ("hermes-alpha", "hermes-beta"):
        checkout, base, files = plugin_checkout(tmp_path / "sources", name, {})
        checkouts[name] = (checkout, git(checkout, "rev-parse", "HEAD"))
        records[name] = plugin_record(base, files)
    plugin_gate(root, records)
    entries = {
        name: {"checkout": str(checkout), "ref": ref, "test_python": sys.executable}
        for name, (checkout, ref) in checkouts.items()
    }
    alpha, beta = entries["hermes-alpha"], entries["hermes-beta"]
    duplicate = json.dumps(entries)[:-1] + f', "hermes-beta": {json.dumps(beta)}' + "}"
    mutations = {
        "missing-entry": lambda: entries.pop("hermes-beta"),
        "unknown-entry": lambda: entries.__setitem__("hermes-gamma", dict(beta)),
        "duplicate-key": lambda: None,
        "aliased": lambda: beta.__setitem__("checkout", alpha["checkout"]),
        "no-interpreter": lambda: beta.pop("test_python"),
        "relative": lambda: alpha.__setitem__("checkout", "sources/hermes-alpha"),
        "short-ref": lambda: alpha.__setitem__("ref", alpha["ref"][:12]),
    }
    mutations[mutation]()
    manifest = tmp_path / "plugins.json"
    manifest.write_text(duplicate if mutation == "duplicate-key" else json.dumps(entries))
    result, report = plugin_command(repo, tmp_path, manifest)
    assert report["external"]["status"] == "failed", report["external"]
    assert diagnostic in report["external"]["reason"], report["external"]
    assert report["structural_ok"] is False
    assert report["test_exit"] != 0 and not report.get("plugin_tests")
    assert report["release_ready"] is False
    assert result.returncode == 1


def test_verifier_runs_the_git_that_path_selects(tmp_path, monkeypatch):
    """A custom git on PATH runs as found. Without a git the verifier stops."""
    module = load()
    custom = tmp_path / "custom"
    custom.mkdir()
    (custom / "git").write_text("#!/bin/sh\nprintf 'custom %s\\n' \"$*\"\n")
    (custom / "git").chmod(0o755)
    monkeypatch.setenv("PATH", f"{custom}{os.pathsep}{os.environ['PATH']}")
    expected = f"custom -C {tmp_path} rev-parse HEAD\n".encode()
    assert module.git(tmp_path, "rev-parse", "HEAD") == expected
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    with pytest.raises(ValueError, match="git not found on PATH"):
        module.git(tmp_path, "rev-parse", "HEAD")


def test_git_variables_of_the_shell_cannot_redirect_the_verifier(repo, tmp_path, monkeypatch):
    """Hermes sets GIT_PAGER in every agent shell, and the others name another repository. The
    verifier still reads the checkout that it was given, and still reports what nobody owns."""
    root, reviewed = repo
    module = load()
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-q")
    monkeypatch.setenv("GIT_PAGER", "cat")
    monkeypatch.setenv("GIT_DIR", str(other / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(other))
    monkeypatch.setenv("GIT_INDEX_FILE", str(other / "index"))
    assert module.is_commit(root, reviewed)
    report = module.verify_structure(root, reviewed)
    assert report["errors"] == [] and report["structural_ok"] is True
    (root / "rogue.py").write_text("")
    report = module.verify_structure(root, reviewed)
    assert report["errors"] == ["unowned new file: rogue.py"]
    assert report["structural_ok"] is False


@pytest.mark.platforms("macos")
def test_apple_git_shim_is_replaced_by_the_git_it_runs(tmp_path, monkeypatch):
    """/usr/bin/git only looks up the selected developer tools' git and runs it; the
    verifier makes that same lookup once and runs the result."""
    module = load()
    selected = module.git_executable("/usr/bin:/bin")
    assert os.path.isabs(selected) and Path(selected).resolve() != Path("/usr/bin/git")
    shim, direct = (
        subprocess.run([tool, "--version"], capture_output=True, text=True, check=True).stdout
        for tool in ("/usr/bin/git", selected)
    )
    assert direct == shim and shim.startswith("git version ")
    # Without a usable developer directory the shim fails, and so does the verifier,
    # loudly, instead of falling back to another git.
    monkeypatch.setenv("DEVELOPER_DIR", str(tmp_path / "missing"))
    shim_failure = subprocess.run(["/usr/bin/git", "--version"], capture_output=True, check=False)
    assert shim_failure.returncode != 0
    with pytest.raises(ValueError, match="xcrun could not select git .*DEVELOPER_DIR"):
        module.git_executable(f"/usr/bin{os.pathsep}{tmp_path}")
