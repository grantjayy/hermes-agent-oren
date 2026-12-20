# FORK-FILE foundation
"""Ownership uses source bytes as data; command controls run the canonical runner."""

import json
import stat
import subprocess
import sys

import pytest

from tests.forked.meta.fork_verify import fixtures as harness
from tests.forked.meta.fork_verify.fixtures import (
    ACCEPTANCE, META, SCRIPT, check, command, git, load,
)

# Bound by assignment, which registers the fixture for this module's tests: an imported
# name that a test parameter shadows would count as a redefinition (F811).
repo = harness.repo


# One requirement, three disjoint segments in one file: insertion-only, a replacement,
# and a pure deletion carried by an empty payload plus the exact upstream text.
PIPELINE_SEGMENTS = (
    "# FORK-BEGIN chain-source-import\n"
    "from producer import produce\n"
    "# FORK-END chain-source-import\n"
    "def load(name):\n"
    "    return name\n"
    "\n"
    "\n"
    "def transform(value):\n"
    "# FORK-BEGIN chain-transform-result\n"
    "    return produce()\n"
    "# FORK-END chain-transform-result\n"
    "\n"
    "\n"
    "# FORK-BEGIN chain-store-removal\n"
    "# FORK-END chain-store-removal\n"
)
SEGMENT_REPLACEMENTS = {
    "pipeline.py#chain-transform-result": "    return value\n",
    "pipeline.py#chain-store-removal": "def store(value):\n    return value\n",
}
SEGMENT_OWNERS = {
    "pipeline.py#chain-source-import": "chain",
    "pipeline.py#chain-transform-result": "chain",
    "pipeline.py#chain-store-removal": "chain",
}


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("delete-test", f"missing required test: {ACCEPTANCE}"),
        ("remove-requirement-producer", "requirement set differs from approval"),
        ("rewrite-baseline", "approved requirement baseline changed"),
        ("rogue", "unowned new file: rogue.py"),
        ("corrupt", "JSONDecodeError"),
        ("delete-foundation-and-owner", f"missing required test: {META}"),
        ("pending-existing-deleted", f"missing required test: {ACCEPTANCE}"),
    ],
)
def test_positive_and_mutations(repo, mutation, diagnostic):
    # Function-scoped fixture: every mutation starts from independently passing state.
    root, _ = repo
    assert check(repo)["structural_ok"]
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    baseline = root / "docs/private-fork/requirements.json"
    if mutation == "delete-test":
        (root / ACCEPTANCE).unlink()
    elif mutation == "remove-requirement-producer":
        ledger["requirements"] = []
        (root / "producer.py").write_text("def produce():\n    return 0\n")
    elif mutation == "rewrite-baseline":
        baseline.write_text('{"version":1,"requirements":[]}')
    elif mutation == "rogue":
        (root / "rogue.py").write_text("undeclared = True\n")
    elif mutation == "corrupt":
        baseline.write_text("{broken")
    elif mutation == "delete-foundation-and-owner":
        (root / META).unlink()
        del ledger["files"][META]
        ledger["requirements"][1]["paths"] = []
    elif mutation == "pending-existing-deleted":
        ledger["requirements"][0]["status"] = "pending"
        (root / ACCEPTANCE).unlink()
    ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"]
    assert any(diagnostic in error for error in report["errors"]), report


@pytest.mark.parametrize(
    "kind,diagnostic",
    [
        ("rogue", "unowned new file: ignored/new.py"),
        ("binary", "binary change rejected: ignored/new.py"),
        ("executable", "new executable rejected: ignored/new.py"),
        ("symlink", "deletion/symlink/non-file rejected: ignored/new.py"),
        ("parent-symlink", "deletion/symlink/non-file rejected: ignored/new.py"),
    ],
)
def test_ignored_source_cannot_bypass_delta(repo, tmp_path, kind, diagnostic):
    root, _ = repo
    assert check(repo)["structural_ok"]
    target = root / "ignored/new.py"
    if kind == "parent-symlink":
        external = tmp_path / "external"
        external.mkdir()
        (external / "new.py").write_text("value = 7\n")
        target.parent.symlink_to(external, target_is_directory=True)
    else:
        target.parent.mkdir()
        if kind == "symlink":
            target.symlink_to(root / "producer.py")
        else:
            target.write_bytes(b"binary\0data" if kind == "binary" else b"value = 7\n")
            if kind == "executable":
                target.chmod(0o755)
    if kind != "rogue":
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["files"]["ignored/new.py"] = "chain"
        ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"]
    assert diagnostic in report["errors"], report


def test_owned_runtime_location_is_not_exempt(repo):
    root, _ = repo
    assert check(repo)["structural_ok"]
    target = root / ".venv/owned.py"
    target.parent.mkdir()
    target.write_bytes(b"not-text\0")
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["files"][".venv/owned.py"] = "chain"
    ledger_path.write_text(json.dumps(ledger))
    assert "binary change rejected: .venv/owned.py" in check(repo)["errors"]


@pytest.mark.parametrize("tracking", ["untracked", "staged", "committed"])
@pytest.mark.parametrize(
    "filename",
    [
        ".pytest_cache/rogue.py",
        ".pytest_cache/v/cache/rogue.py",
        ".ruff_cache/rogue.py",
        ".ruff_cache/0.15.1/rogue.py",
        ".venv/lib/rogue.py",
        "venv/lib/rogue.py",
        "__pycache__/rogue.pyc",
        ".pytest_cache/v/cache/nodeids",
        ".ruff_cache/0.15.1/123456789",
    ],
)
def test_cache_tracking_and_source_boundary(repo, tracking, filename):
    root, _ = repo
    assert check(repo)["structural_ok"]
    target = root / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("unowned_source = True\n")
    if tracking != "untracked":
        git(root, "add", "-f", filename)
        if tracking == "committed":
            git(root, "commit", "-qm", "cache source probe")
    report = check(repo)
    exempt = tracking == "untracked" and filename in {
        ".venv/lib/rogue.py",
        "venv/lib/rogue.py",
        "__pycache__/rogue.pyc",
        ".pytest_cache/v/cache/nodeids",
        ".ruff_cache/0.15.1/123456789",
    }
    assert report["structural_ok"] is exempt, report
    if not exempt:
        assert f"unowned new file: {filename}" in report["errors"]


def test_actual_generated_cache_outputs(repo):
    root, _ = repo
    result, report = command(repo, root.parent / "cache-home")
    assert result.returncode == 0, (report, result.stderr)
    assert (root / ".pytest_cache/v/cache/nodeids").is_file()
    result = subprocess.run(
        [sys.executable, "-m", "ruff", "check", "producer.py"],
        cwd=root,
        env=load().isolated_env(root.parent / "ruff-home"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert list((root / ".ruff_cache").glob("*/*"))
    assert check(repo)["structural_ok"]


def test_native_bytecode_fingerprint_is_an_untracked_generated_artifact(repo, monkeypatch):
    root, _ = repo
    from hermes_cli import main as hermes_main
    from hermes_cli.main_web_build import _record_bytecode_fingerprint

    monkeypatch.setattr(hermes_main, "PROJECT_ROOT", root)
    _record_bytecode_fingerprint()

    assert (root / ".bytecode-fingerprint").is_file()
    report = check(repo)
    assert report["structural_ok"], report


@pytest.mark.parametrize("mutation", ["directory", "symlink", "tmp", "nested"])
def test_bytecode_fingerprint_exemption_is_exact_and_safe(repo, tmp_path, mutation):
    root, _ = repo
    target = root / ".bytecode-fingerprint"
    if mutation == "directory":
        target.mkdir()
        (target / "entry").write_text("stamp")
    elif mutation == "symlink":
        target.symlink_to(root / "producer.py")
    elif mutation == "tmp":
        target.with_name(".bytecode-fingerprint.tmp").write_text("stamp")
    else:
        target.parent.joinpath("nested").mkdir()
        target.parent.joinpath("nested/.bytecode-fingerprint").write_text("stamp")

    report = check(repo)
    assert not report["structural_ok"]
    rejected = ".bytecode-fingerprint" if mutation in {"directory", "symlink"} else (
        ".bytecode-fingerprint.tmp" if mutation == "tmp" else "nested/.bytecode-fingerprint"
    )
    assert any(rejected in error for error in report["errors"]), report


@pytest.mark.parametrize("execute_bit", [stat.S_IXUSR, stat.S_IXGRP, stat.S_IXOTH])
def test_executable_bytecode_fingerprint_is_not_exempt(repo, execute_bit):
    root, _ = repo
    target = root / ".bytecode-fingerprint"
    target.write_text("stamp")
    target.chmod(0o644 | execute_bit)

    report = check(repo)
    assert not report["structural_ok"]
    assert any(".bytecode-fingerprint" in error for error in report["errors"]), report


def test_tracked_bytecode_fingerprint_is_not_exempt(repo):
    root, _ = repo
    target = root / ".bytecode-fingerprint"
    target.write_text("tracked stamp")
    git(root, "add", target.name)
    report = check(repo)
    assert not report["structural_ok"]
    assert any(".bytecode-fingerprint" in error for error in report["errors"]), report


@pytest.mark.parametrize("unchecked", ["configured_plugins", "optional_dependencies"])
def test_real_preflight_limits_block_otherwise_ready_release(repo, tmp_path, unchecked):
    module = load()
    machine = module.preflight(
        SCRIPT.parents[1], module.isolated_env(tmp_path / "probe-home")
    )
    validation = machine["validation"]
    assert validation["empty_config_discovery"]["status"] == "passed", machine
    for name in ("configured_plugins", "optional_dependencies"):
        assert validation[name]["status"] == "not_checked"
        assert validation[name]["reason"]
    assert machine["live_gateway_verified"] is False
    # Only host availability is replaced; real producer's unsupported states survive.
    machine.update(errors=[], venv=True, executables={"fixture": True})
    for name in ("configured_plugins", "optional_dependencies"):
        if name != unchecked:
            validation[name] = {"status": "passed"}
    result, report = command(repo, tmp_path / "gate-home", machine=machine)
    assert report["structural_ok"] and not report["pending"]
    assert report["test_exit"] == 0
    assert not report["release_ready"]
    assert result.returncode == 1


def test_command_executes_acceptance_outside_meta(repo, tmp_path):
    result, report = command(repo, tmp_path / "home")
    assert result.returncode == 0, (report, result.stderr)
    assert report["release_ready"] is True
    root, _ = repo
    (root / "producer.py").write_text(
        "# FORK-BEGIN chain\ndef produce():\n    return -1\n# FORK-END chain\n"
    )
    assert check(repo)["structural_ok"]
    result, report = command(repo, tmp_path / "home")
    assert result.returncode != 0
    assert report["test_exit"] != 0
    assert report["release_ready"] is False
    assert report["test_paths"] == ["tests/forked/meta/", ACCEPTANCE]
    assert "test_chain" in result.stderr


def test_command_propagates_only_runner_failure(repo, tmp_path):
    root, _ = repo
    # The runner failure is an owned replacement, so structural readiness survives.
    runner = root / "scripts/run_tests.sh"
    original = runner.read_text()
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["brackets"].append("scripts/run_tests.sh#chain")
    ledger["replacements"]["scripts/run_tests.sh#chain"] = original
    ledger_path.write_text(json.dumps(ledger))
    runner.write_text("# FORK-BEGIN chain\n" + original + "# FORK-END chain\n")
    result, report = command(repo, tmp_path / "home")
    assert result.returncode == 0, (report, result.stderr)
    assert report["release_ready"] is True
    runner.write_text("# FORK-BEGIN chain\nexit 23\n# FORK-END chain\n")
    result, report = command(repo, tmp_path / "home")
    assert report["structural_ok"] is True, report
    assert not report["preflight"]["errors"]
    assert not report["pending"]
    assert report["test_exit"] == 23
    assert result.returncode != 0
    assert report["release_ready"] is False


def test_pending_selectors_exclude_absent_and_keep_existing(repo, tmp_path):
    root, _ = repo
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["status"] = "pending"
    ledger_path.write_text(json.dumps(ledger))
    baseline_path = root / "docs/private-fork/requirements.json"
    baseline = json.loads(baseline_path.read_text())
    baseline["requirements"][0]["tests"].append(
        "tests/forked/acceptance/test_future.py"
    )
    baseline_path.write_text(json.dumps(baseline))
    git(root, "add", "docs/private-fork/requirements.json")
    git(root, "commit", "-qm", "review pending future mapping")
    repo = root, git(root, "rev-parse", "HEAD")
    load().generate_inventory(root)
    result, report = command(repo, tmp_path / "home", "foundation")
    assert result.returncode == 0, (report, result.stderr)
    assert report["test_paths"] == ["tests/forked/meta/", ACCEPTANCE]
    assert report["release_ready"] is False
    result, report = command(repo, tmp_path / "home")
    assert result.returncode != 0
    assert report["test_exit"] == 0
    assert report["pending"] == ["chain"]


def segment_ledger(root, source=PIPELINE_SEGMENTS):
    """Narrow `pipeline.py` into the declared segments and return the mutable ledger."""
    (root / "pipeline.py").write_text(source)
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    ledger["requirements"][0]["brackets"] = ["producer.py#chain", *SEGMENT_OWNERS]
    ledger["bracket_owners"] = dict(SEGMENT_OWNERS)
    ledger["replacements"].update(SEGMENT_REPLACEMENTS)
    return ledger_path, ledger


def test_segments_share_one_requirement_and_keep_legacy_identity(repo):
    root, _ = repo
    ledger_path, ledger = segment_ledger(root)
    ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert report["structural_ok"], report
    # The unmapped `producer.py#chain` fence still binds by suffix, unchanged.
    assert "producer.py#chain" not in ledger["bracket_owners"]
    assert (root / "producer.py").read_text().startswith("# FORK-BEGIN chain\n")


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("unknown-owner", "unknown bracket segment owner"),
        ("legacy-override", "bracket segment cannot override legacy owner"),
        ("cross-owner", "invalid bracket owner"),
        ("prefix-inference", "invalid bracket owner"),
        ("unused-mapping", "unused bracket segment mapping"),
        ("undeclared-segment", "unowned, nested or duplicate fence"),
        ("unbound-replacement", "declared bracket missing or replacement unbound"),
        ("missing-fence", "declared bracket missing or replacement unbound"),
        ("duplicate-fence", "unowned, nested or duplicate fence"),
        ("nested-fence", "unowned, nested or duplicate fence"),
        ("mismatched-end", "unmatched fence end"),
        ("outside-drift", "unexplained upstream bytes: pipeline.py"),
        ("invalid-segment-id", "invalid fence segment id"),
    ],
)
def test_segment_ownership_failures_stay_closed(repo, mutation, diagnostic):
    root, _ = repo
    ledger_path, ledger = segment_ledger(root)
    source = PIPELINE_SEGMENTS
    if mutation == "unknown-owner":
        ledger["bracket_owners"]["pipeline.py#chain-transform-result"] = "absent"
    elif mutation == "legacy-override":
        ledger["bracket_owners"]["producer.py#chain"] = "foundation"
        ledger["requirements"][0]["brackets"].remove("producer.py#chain")
        ledger["requirements"][1]["brackets"] = ["producer.py#chain"]
    elif mutation == "cross-owner":
        # A mapped fence binds to the owner the entry names, never to whichever
        # requirement happens to declare it.
        ledger["bracket_owners"]["pipeline.py#chain-transform-result"] = "foundation"
    elif mutation == "prefix-inference":
        # Dropping only the entry leaves the bracket declared, so the segment's
        # `chain-` prefix must not stand in for an explicit owner.
        del ledger["bracket_owners"]["pipeline.py#chain-source-import"]
    elif mutation == "unused-mapping":
        ledger["bracket_owners"]["pipeline.py#chain-spare"] = "chain"
    elif mutation == "undeclared-segment":
        ledger["requirements"][0]["brackets"].remove("pipeline.py#chain-source-import")
        del ledger["bracket_owners"]["pipeline.py#chain-source-import"]
    elif mutation == "unbound-replacement":
        ledger["replacements"]["pipeline.py#chain-absent"] = "unbound\n"
    elif mutation == "missing-fence":
        source = PIPELINE_SEGMENTS.replace(
            "# FORK-BEGIN chain-store-removal\n# FORK-END chain-store-removal\n",
            "def store(value):\n    return value\n",
        )
        del ledger["replacements"]["pipeline.py#chain-store-removal"]
    elif mutation == "duplicate-fence":
        source = PIPELINE_SEGMENTS + (
            "# FORK-BEGIN chain-source-import\n# FORK-END chain-source-import\n"
        )
    elif mutation == "nested-fence":
        source = PIPELINE_SEGMENTS.replace(
            "from producer import produce\n",
            "# FORK-BEGIN chain-transform-result\nfrom producer import produce\n",
        )
    elif mutation == "mismatched-end":
        source = PIPELINE_SEGMENTS.replace(
            "# FORK-END chain-source-import\n", "# FORK-END chain-store-removal\n"
        )
    elif mutation == "outside-drift":
        source = PIPELINE_SEGMENTS.replace("    return name\n", "    return None\n")
    elif mutation == "invalid-segment-id":
        ledger["requirements"][0]["brackets"].append("pipeline.py#Chain_Bad")
        ledger["bracket_owners"]["pipeline.py#Chain_Bad"] = "chain"
    (root / "pipeline.py").write_text(source)
    ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"], report
    assert any(diagnostic in error for error in report["errors"]), report


WORKFLOW = ".github/workflows/ci.yml"
TEMPLATE = ".github/ISSUE_TEMPLATE/bug.yml"


def approve_deletion(root, name=WORKFLOW, blob=None, owner="foundation"):
    """Write one exact deletion manifest entry, keyed by pinned upstream blob."""
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    upstream = json.loads(
        (root / "docs/private-fork/requirements.json").read_text()
    )["upstream"]
    if blob is None:
        blob = git(root, "rev-parse", f"{upstream}:{name}")
    ledger["deletions"] = {name: {"owner": owner, "upstream_blob": blob}}
    ledger_path.write_text(json.dumps(ledger))


def test_approved_deletion_manifest_accepts_only_the_named_absent_file(repo):
    root, _ = repo
    assert check(repo)["structural_ok"]
    # Absent without approval is still a violation.
    (root / WORKFLOW).unlink()
    assert f"deletion/symlink/non-file rejected: {WORKFLOW}" in check(repo)["errors"]
    approve_deletion(root)
    git(root, "rm", "-q", "--cached", WORKFLOW)
    report = check(repo)
    assert report["structural_ok"], report
    # The manifest covers that one path only: its sibling template is untouched,
    # and deleting it stays a violation under the same `.github` prefix.
    assert (root / TEMPLATE).is_file()
    (root / TEMPLATE).unlink()
    assert f"deletion/symlink/non-file rejected: {TEMPLATE}" in check(repo)["errors"]


@pytest.mark.parametrize(
    "mutation,diagnostic",
    [
        ("present", f"approved deletion reintroduced: {WORKFLOW}"),
        ("staged", f"approved deletion reintroduced: {WORKFLOW}"),
        ("index-only", f"approved deletion reintroduced: {WORKFLOW}"),
        ("symlink", f"approved deletion reintroduced: {WORKFLOW}"),
        ("changed-blob", f"deletion does not match pinned upstream file: {WORKFLOW}"),
        ("directory", "deletion does not match pinned upstream file: .github/workflows"),
        ("glob", "deletion does not match pinned upstream file: .github/workflows/*"),
        ("runtime", "deletion outside retired CI metadata: producer.py"),
        ("protected-test", f"deletion outside retired CI metadata: {ACCEPTANCE}"),
        ("lookalike", "deletion outside retired CI metadata: .github-extra/ci.yml"),
        ("traversal", "expected normalized relative path"),
        ("owned", f"deleted path cannot also be owned: {WORKFLOW}"),
        ("foreign-owner", f"approved deletions are foundation-owned: {WORKFLOW}"),
        ("extra-field", f"invalid deletion record: {WORKFLOW}"),
    ],
)
def test_deletion_manifest_rejects_everything_it_does_not_name(repo, mutation, diagnostic):
    root, _ = repo
    assert check(repo)["structural_ok"]
    if mutation == "index-only":
        # Staged but absent from the worktree: `exists()` and `is_symlink()` both say
        # gone, so only the index lookup catches the reintroduction.
        approve_deletion(root)
        git(root, "add", WORKFLOW)
        (root / WORKFLOW).unlink()
    elif mutation in ("present", "staged", "symlink"):
        approve_deletion(root)
        if mutation == "symlink":
            (root / WORKFLOW).unlink()
            (root / WORKFLOW).symlink_to(root / "producer.py")
            git(root, "rm", "-q", "--cached", WORKFLOW)
        elif mutation == "present":
            git(root, "rm", "-q", "--cached", WORKFLOW)
    elif mutation == "changed-blob":
        (root / WORKFLOW).unlink()
        approve_deletion(root, blob="0" * 40)
    elif mutation == "directory":
        approve_deletion(root, name=".github/workflows", blob="0" * 40)
    elif mutation == "glob":
        (root / WORKFLOW).unlink()
        approve_deletion(root, name=".github/workflows/*", blob="0" * 40)
    elif mutation in ("runtime", "protected-test", "lookalike"):
        name = {
            "runtime": "producer.py",
            "protected-test": ACCEPTANCE,
            "lookalike": ".github-extra/ci.yml",
        }[mutation]
        approve_deletion(root, name=name, blob="0" * 40)
    elif mutation == "traversal":
        approve_deletion(root, name="../evil.yml", blob="0" * 40)
    elif mutation == "owned":
        (root / WORKFLOW).unlink()
        approve_deletion(root)
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["files"][WORKFLOW] = "chain"
        ledger_path.write_text(json.dumps(ledger))
    elif mutation == "foreign-owner":
        (root / WORKFLOW).unlink()
        approve_deletion(root, owner="chain")
    else:
        (root / WORKFLOW).unlink()
        approve_deletion(root)
        ledger_path = root / "docs/private-fork/ledger.json"
        ledger = json.loads(ledger_path.read_text())
        ledger["deletions"][WORKFLOW]["note"] = "extra"
        ledger_path.write_text(json.dumps(ledger))
    report = check(repo)
    assert not report["structural_ok"]
    assert any(diagnostic in error for error in report["errors"]), report
