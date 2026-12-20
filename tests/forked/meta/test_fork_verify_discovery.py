# FORK-FILE foundation
"""Selected native discovery: registrations, dependencies and provenance of staged plugins."""

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from tests.forked.meta.fork_verify import fixtures as harness
from tests.forked.meta.fork_verify.fixtures import (
    PASSING_SUITE, SCRIPT, commit, current_manifest, git, plugin_checkout, plugin_gate,
    plugin_manifest, plugin_record,
)

# Bound by assignment, which registers the fixture for this module's tests: an imported
# name that a test parameter shadows would count as a redefinition (F811).
repo = harness.repo


def test_external_git_bytes_and_native_registration(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    from scripts import fork_verify as module

    root, reviewed = repo
    source = (
        "from hermes_cli.plugins import PluginContext\n"
        "def handle(args: dict[str, object]) -> dict[str, int]:\n"
        "    return {'value':7}\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_tool(name='fork_probe', toolset='fork_fixture', "
        "schema={'name':'fork_probe','description':'fixture','parameters':"
        "{'type':'object','properties':{}}}, handler=handle)\n"
    )
    name = "hermes-fixture"
    checkout, base, files = plugin_checkout(tmp_path / "sources", name, {
        "__init__.py": source,
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\nprovides_tools: true\n",
        "requirements.txt": "packaging>=20,<100\n",
    })
    plugin_gate(root, {name: plugin_record(base, files, tools=("fork_probe",))})
    manifest = current_manifest(tmp_path / "plugins.json", {name: checkout})
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = json.loads(ledger_path.read_text())
    # A reviewed per-repository record is accepted, not an unknown-schema error.
    assert module.verify_structure(root, reviewed)["structural_ok"]
    verified = module.verify_plugins(root, manifest)
    assert verified["status"] == "passed", verified
    plugin = verified["plugins"][name]
    assert set(plugin["sha256"]) == set(files)
    assert plugin["interpreter"]["executable"] == os.path.realpath(sys.executable)

    def status():
        return module.verify_plugins(root, manifest, probe=False)["plugins"][name]["status"]

    for hostile in ("../escape.py", "/absolute.py", "tests//double.py", "tests/./dot.py"):
        ledger["external"][name]["files"].append(hostile)
        ledger_path.write_text(json.dumps(ledger))
        assert module.verify_plugins(root, manifest, probe=False)["status"] == "failed"
        ledger["external"][name]["files"].remove(hostile)
    ledger_path.write_text(json.dumps(ledger))
    entry = checkout / "__init__.py"
    entry.rename(checkout / "saved.py")
    assert status() == "failed"
    entry.symlink_to(checkout / "saved.py")
    assert status() == "failed"
    entry.unlink()
    (checkout / "saved.py").rename(entry)
    entry.chmod(0o755)
    assert status() == "failed"
    entry.chmod(0o644)
    entry.write_bytes(b"binary\0")
    assert status() == "failed"
    entry.write_text(source)
    (checkout / "rogue.py").write_text("rogue = True\n")
    assert status() == "failed"
    (checkout / "rogue.py").rename(tmp_path / "preserved-rogue.py")
    entry.write_text(source + "staged = True\n")
    git(checkout, "add", "__init__.py")
    entry.write_text(source)
    assert status() == "failed"
    git(checkout, "add", "__init__.py")
    assert status() == "passed"
    probe = root / "tests/forked/meta/test_input_transport.py"
    probe.write_text(
        "import os\n"
        "from pathlib import Path\n"
        "from tests.forked.pytest_inputs import ForkInputs\n"
        "def test_input(fork_inputs: ForkInputs) -> None:\n"
        "    staged = fork_inputs['plugins_root']\n"
        "    assert str(staged) == os.environ['HERMES_FORK_PLUGINS_ROOT']\n"
        "    checkout = Path(fork_inputs['provenance']['plugins']['hermes-fixture']['checkout'])\n"
        "    copy = staged / 'hermes-fixture/__init__.py'\n"
        "    assert copy.read_bytes() == (checkout / '__init__.py').read_bytes()\n"
        "    assert not os.access(copy, os.W_OK) and not os.access(copy.parent, os.W_OK)\n"
        "    assert fork_inputs['provenance']['status'] == 'passed'\n"
        "    assert os.environ['PARAKEET_TEST_RESOURCES'] == str(fork_inputs['resource'])\n"
    )
    receipts = tmp_path / "receipts"
    receipts.mkdir()
    resource = tmp_path / "resources"
    resource.mkdir()
    (root / "conftest.py").write_text(
        "import os\nimport pytest\n"
        "def pytest_configure(config: pytest.Config) -> None:\n"
        "    os.environ['HERMES_FORK_PLUGINS_ROOT'] = 'previous-selector'\n"
        "def pytest_sessionfinish(session: pytest.Session, exitstatus: int) -> None:\n"
        "    assert os.environ['HERMES_FORK_PLUGINS_ROOT'] == 'previous-selector'\n"
        "    assert 'PARAKEET_TEST_RESOURCES' not in os.environ\n"
        "    assert 'PARAKEET_TEST_RECEIPT' not in os.environ\n"
    )

    def transport(home, receipt_directory):
        return subprocess.run(
            [
                "bash", "scripts/run_tests.sh", "tests/forked/meta/test_input_transport.py",
                "--file-retries", "0",
                *module.external_test_options(manifest, resource, receipt_directory),
            ],
            cwd=root,
            env=module.isolated_env(tmp_path / home),
            capture_output=True,
            text=True,
            check=False,
        )

    transported = transport("transport-home", receipts)
    assert transported.returncode == 0, (transported.stdout, transported.stderr)
    assert list(receipts.glob("pytest-inputs-*/external-after.json"))
    probe.write_text(
        "from pathlib import Path\n"
        "from tests.forked.pytest_inputs import ForkInputs\n"
        "def test_tamper(fork_inputs: ForkInputs) -> None:\n"
        "    checkout = Path(fork_inputs['provenance']['plugins']['hermes-fixture']['checkout'])\n"
        "    entry = checkout / '__init__.py'\n"
        "    entry.write_text(entry.read_text() + '\\nchanged = True\\n')\n"
    )
    tampered = transport("tamper-home", receipts)
    assert tampered.returncode != 0, tampered.stdout
    assert "external provenance changed during pytest" in tampered.stdout + tampered.stderr
    assert "changed = True" in entry.read_text()
    entry.write_text(source)
    rejected_receipt = transport("receipt-home", checkout)
    assert rejected_receipt.returncode != 0
    assert (
        "fork receipts must be outside source checkouts"
        in rejected_receipt.stdout + rejected_receipt.stderr
    )
    config = tmp_path / "selected.json"
    config.write_text(json.dumps({"plugins": {"enabled": [name]}}))

    def selected(label):
        return module.selected_preflight(
            SCRIPT.parents[1], root, current_manifest(manifest, {name: checkout}), config,
            module.isolated_env(tmp_path / label),
        )

    machine = selected("selected-home")
    assert module.obj(machine["configured_plugins"])["status"] == "passed", machine
    assert module.obj(machine["optional_dependencies"])["status"] == "passed", machine
    assert module.obj(machine["configured_plugins"])["selected"] == [name]
    stale = plugin_manifest(tmp_path / "stale.json", {name: (checkout, base, sys.executable)})
    assert module.verify_plugins(root, stale, probe=False)["status"] == "failed"
    entry.write_text(source + "changed = True\n")
    assert status() == "failed"
    entry.write_text(source)
    # A newly reviewed no-op registration must fail the real discovery oracle,
    # even though its Git bytes and ownership now pass again.
    commit(checkout, "lost registration probe", {
        "__init__.py": "def register(ctx: object) -> None:\n    pass\n",
    })
    current_manifest(manifest, {name: checkout})
    assert status() == "passed"
    lost = selected("lost-home")
    assert module.obj(lost["configured_plugins"])["status"] == "failed", lost
    commit(checkout, "restore registration", {"__init__.py": source})
    restored = selected("restored-home")
    assert module.obj(restored["configured_plugins"])["status"] == "passed", restored
    commit(checkout, "missing dependency probe", {
        "requirements.txt": "fork-task-missing-dependency-678a98b7>=1,<2\n",
    })
    missing = selected("missing-home")
    assert module.obj(missing["optional_dependencies"])["status"] == "failed", missing
    assert "missing dependency" in " ".join(
        module.strings(module.obj(missing["optional_dependencies"])["errors"])
    )


def test_native_memory_selection(repo: tuple[Path, str], tmp_path: Path) -> None:
    from scripts import fork_verify as verifier

    root, _ = repo
    name = "hermes-memory-fixture"
    source = f"""from agent.memory_provider import MemoryProvider
from plugins.memory import _ProviderCollector

def register(ctx: _ProviderCollector) -> None:
    class Provider(MemoryProvider):
        @property
        def name(self) -> str:
            return "{name}"
        def is_available(self) -> bool:
            return True
        def initialize(self, session_id: str, **kwargs: object) -> None:
            return None
        def get_tool_schemas(self) -> list[dict[str, object]]:
            return []
    ctx.register_memory_provider(Provider())
"""
    checkout, base, files = plugin_checkout(tmp_path / "sources", name, {
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\nprovides_memory: true\n",
    })
    record = plugin_record(base, files, tools=())
    record["registrations"] = {"memory_provider": [name]}
    plugin_gate(root, {name: record})
    config = tmp_path / "memory.json"
    config.write_text(json.dumps({"plugins": {"enabled": [name]}}))
    manifest = tmp_path / "plugins.json"

    def selected(label):
        current_manifest(manifest, {name: checkout})
        assert verifier.verify_plugins(root, manifest, probe=False)["status"] == "passed"
        return verifier.selected_preflight(
            SCRIPT.parents[1], root, manifest, config, verifier.isolated_env(tmp_path / label)
        )

    for label, code, expected in (
        ("registered", source, "passed"),
        ("missing", "def register(ctx: object) -> None:\n    pass\n", "failed"),
        ("restored", source, "passed"),
    ):
        commit(checkout, label, {"__init__.py": code})
        result = selected(label)
        assert verifier.obj(result["configured_plugins"])["status"] == expected, result

    for label, settings in (
        (
            "credential",
            {"enabled": [name], "entries": {name: {"token": "synthetic"}}},
        ),
        ("unselected", {"enabled": [name], "entries": {"other": {}}}),
    ):
        config.write_text(json.dumps({"plugins": settings}))
        rejected = selected(label)
        assert verifier.obj(rejected["configured_plugins"])["status"] == "failed", (
            rejected
        )
        assert label in verifier.string(
            verifier.obj(rejected["configured_plugins"])["reason"]
        )

    command_source = """from hermes_cli.plugins import PluginContext
def handle(args: str) -> str:
    return args
def register(ctx: PluginContext) -> None:
    if ctx.get_config("sentinel") == "selected-entry":
        ctx.register_command("fixture-command", handle)
"""
    config.write_text(
        json.dumps({
            "plugins": {
                "enabled": [name],
                "entries": {name: {"settings": {"sentinel": "selected-entry"}}},
            }
        })
    )
    manifest_text = (
        f"name: {name}\nversion: 1.0.0\ndescription: fixture\n"
        "python_dependencies: ['packaging>=20,<100']\n"
    )
    record["registrations"] = {"command": ["fixture-command"]}
    plugin_gate(root, {name: record})
    for label, code, dependency, expected_registration, expected_dependency in (
        (
            "command",
            command_source,
            'absent-fixture; python_version < "1"\n',
            "passed",
            "passed",
        ),
        (
            "command-lost",
            "def register(ctx: object) -> None:\n    pass\n",
            "",
            "failed",
            "passed",
        ),
        ("version", command_source, "packaging<1\n", "passed", "failed"),
        (
            "marker",
            command_source,
            'absent-fixture; python_version >= "3"\n',
            "passed",
            "failed",
        ),
    ):
        commit(checkout, label, {
            "__init__.py": code, "requirements.txt": dependency, "plugin.yaml": manifest_text,
        })
        result = selected(label)
        assert (
            verifier.obj(result["configured_plugins"])["status"]
            == expected_registration
        ), result
        assert (
            verifier.obj(result["optional_dependencies"])["status"]
            == expected_dependency
        ), result
        packages = verifier.obj(result["optional_dependencies"])["packages"]
        assert isinstance(packages, list) and any(
            verifier.obj(item)["name"] == "packaging" for item in packages
        )

    transcription_source = """from agent.transcription_provider import TranscriptionProvider
from typing import Protocol
class Context(Protocol):
    def register_transcription_provider(self, provider: TranscriptionProvider) -> object: ...
class Provider(TranscriptionProvider):
    @property
    def name(self) -> str:
        return "fixture-transcription"
    def transcribe(self, file_path: str, *, model: str | None = None,
                   language: str | None = None, **extra: object) -> dict[str, object]:
        return {"success": True, "transcript": file_path, "provider": self.name}
def register(ctx: Context) -> None:
    ctx.register_transcription_provider(Provider())
"""
    record["registrations"] = {"transcription_provider": ["fixture-transcription"]}
    plugin_gate(root, {name: record})
    for label, code, expected in (
        ("transcription", transcription_source, "passed"),
        (
            "transcription-lost",
            "def register(ctx: object) -> None:\n    pass\n",
            "failed",
        ),
    ):
        commit(checkout, label, {"__init__.py": code, "requirements.txt": ""})
        result = selected(label)
        assert verifier.obj(result["configured_plugins"])["status"] == expected, result


def test_hook_registration_requires_the_declared_plugin_owner(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    """Hook ownership is proved through the native selected-plugin discovery path."""
    from scripts import fork_verify as verifier

    root, _ = repo
    names = ("hermes-hook-fixture", "hermes-other-fixture")
    checkouts, records = {}, {}
    for name, hook in zip(names, ("expand_retrieval_query", "pre_llm_call")):
        checkout, base, files = plugin_checkout(tmp_path / "sources", name, {})
        checkouts[name] = checkout
        records[name] = plugin_record(base, files, tools=())
        records[name]["registrations"] = {"hook": [hook]}
    plugin_gate(root, records)
    config = tmp_path / "hook-selected.json"
    config.write_text(json.dumps({"plugins": {"enabled": list(names)}}))
    manifest = tmp_path / "plugins.json"

    hook_source = (
        "from hermes_cli.plugins import PluginContext\n"
        "def expand_retrieval_query(**kwargs: object) -> None:\n    return None\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_hook('expand_retrieval_query', expand_retrieval_query)\n"
    )
    other_source = (
        "from hermes_cli.plugins import PluginContext\n"
        "def pre_llm_call(**kwargs: object) -> None:\n    return None\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_hook('pre_llm_call', pre_llm_call)\n"
    )
    foreign_source = other_source + (
        "def expand_retrieval_query(**kwargs: object) -> None:\n    return None\n"
        "def register(ctx: PluginContext) -> None:\n"
        "    ctx.register_hook('pre_llm_call', pre_llm_call)\n"
        "    ctx.register_hook('expand_retrieval_query', expand_retrieval_query)\n"
    )
    noop = "def register(ctx: object) -> None:\n    pass\n"
    cases = (
        ("active", hook_source, other_source, "passed", None),
        ("missing", noop, other_source, "failed", "hermes-hook-fixture/hook"),
        ("foreign", noop, foreign_source, "failed", "hermes-hook-fixture/hook"),
    )
    for label, source, other, expected, error in cases:
        for name, code in zip(names, (source, other)):
            commit(checkouts[name], label, {"__init__.py": code})
        current_manifest(manifest, checkouts)
        provenance = verifier.verify_plugins(root, manifest, probe=False)
        assert provenance["status"] == "passed", provenance
        result = verifier.selected_preflight(
            SCRIPT.parents[1], root, manifest, config,
            verifier.isolated_env(tmp_path / label),
        )
        configured = verifier.obj(result["configured_plugins"])
        assert configured["status"] == expected, result
        if error is not None:
            assert any(error in item for item in verifier.strings(configured["errors"]))


def test_hook_registration_schema_rejects_unknown_and_empty_requirements(
    repo: tuple[Path, str], tmp_path: Path
) -> None:
    """Registration validation retains its fail-closed schema checks around hook support."""
    from scripts import fork_verify as verifier

    root, _ = repo
    name = "hermes-schema-fixture"
    _, base, files = plugin_checkout(tmp_path / "sources", name, {})
    record = plugin_record(base, files, tools=())
    record["registrations"] = {"observer": ["expand_retrieval_query"]}
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = verifier.load(root, "ledger.json")
    ledger["external"] = {name: record}
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="unsupported native registration kind"):
        verifier.external_record(root)
    record["registrations"] = {}
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="selected plugin needs required native registrations"):
        verifier.external_record(root)
    record["registrations"] = {"hook": ["expand_retrieval_query"]}
    record["files"].remove("requirements.txt")
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="plugin entry/manifest/dependencies need exact ownership"):
        verifier.external_record(root)
    record["files"].append("requirements.txt")
    record["path"] = "packages/" + name
    ledger_path.write_text(json.dumps(ledger))
    with pytest.raises(ValueError, match="invalid external plugin fields"):
        verifier.external_record(root)


def test_implemented_external_identity(
    repo: tuple[Path, str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    from scripts import fork_verify as verifier

    root, _ = repo
    baseline = verifier.load(root, "requirements.json")
    requirements = verifier.records(baseline["requirements"])
    requirements["chain"]["mode"] = "plugin"
    (root / "docs/private-fork/requirements.json").write_text(json.dumps(baseline))
    git(root, "add", "docs/private-fork/requirements.json")
    git(root, "commit", "-qm", "review external requirement")
    reviewed = git(root, "rev-parse", "HEAD")
    verifier.generate_inventory(root)
    name = "hermes-identity"
    checkout, base, files = plugin_checkout(tmp_path / "sources", name, {
        "plugin.yaml": f"name: {name}\n",
        "tests/test_identity.py": PASSING_SUITE,
    })
    receipts = tmp_path / "identity-receipts"
    receipts.mkdir()
    manifest = current_manifest(tmp_path / "identity.json", {name: checkout})

    def machine(candidate: Path, env: dict[str, str]) -> dict[str, object]:
        return {"errors": [], "validation": {}}

    monkeypatch.setattr(verifier, "preflight", machine)
    arguments = [
        str(SCRIPT), "foundation", "--root", str(root), "--reviewed-ref", reviewed,
        "--fork-plugins", str(manifest), "--fork-receipt-directory", str(receipts),
    ]
    for owner, expected in (("foundation", 1), ("chain", 0)):
        # The real runner executes; its fixture requires the verifier at this root.
        plugin_gate(root, {name: plugin_record(base, files, requirement=owner)})
        monkeypatch.setattr(sys, "argv", arguments)
        result = verifier.main()
        report = verifier.decode(capfd.readouterr().out.encode())
        assert report["test_exit"] == 0, report
        assert result == expected, report
        assert report["structural_ok"] is (expected == 0), report

    requirements["foundation"]["mode"] = "plugin"
    (root / "docs/private-fork/requirements.json").write_text(json.dumps(baseline))
    git(root, "add", "docs/private-fork/requirements.json")
    git(root, "commit", "-qm", "review second plugin requirement")
    reviewed = git(root, "rev-parse", "HEAD")
    ledger_path = root / "docs/private-fork/ledger.json"
    ledger = verifier.load(root, "ledger.json")
    verifier.records(ledger["requirements"])["foundation"]["status"] = "pending"
    ledger_path.write_text(json.dumps(ledger))
    verifier.generate_inventory(root)
    commit(checkout, "selected command", {
        "__init__.py": (
            "from hermes_cli.plugins import PluginContext\n"
            "def handle(args: str) -> str:\n    return args\n"
            "def register(ctx: PluginContext) -> None:\n"
            "    ctx.register_command('probe', handle)\n"
        ),
        "plugin.yaml": f"name: {name}\nversion: 1.0.0\ndescription: fixture\n",
    })
    current_manifest(manifest, {name: checkout})
    record = plugin_record(base, files, tools=())
    record["registrations"] = {"command": ["probe"]}
    plugin_gate(root, {name: record})
    config = tmp_path / "identity-selected.json"
    config.write_text(json.dumps({"plugins": {"enabled": [name]}}))
    native_selected = verifier.selected_preflight

    def selected(
        candidate: Path, root: Path, manifest: Path, config: Path, env: dict[str, str],
    ) -> dict[str, object]:
        return native_selected(SCRIPT.parents[1], root, manifest, config, env)

    monkeypatch.setattr(verifier, "selected_preflight", selected)
    arguments[5] = reviewed
    monkeypatch.setattr(sys, "argv", [*arguments, "--fork-plugin-config", str(config)])
    assert verifier.main() == 0
    report = verifier.decode(capfd.readouterr().out.encode())
    validation = verifier.obj(verifier.obj(report["preflight"])["validation"])
    for item in ("configured_plugins", "optional_dependencies"):
        assert verifier.obj(validation[item])["status"] == "incomplete", validation
        assert verifier.obj(validation[item])["missing_requirements"] == ["foundation"]
    assert report["release_ready"] is False
