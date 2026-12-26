#!/usr/bin/env python3
# FORK-FILE foundation
"""Preservation gate. Git baseline selection is an explicit reviewer responsibility."""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import functools
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from typing import IO, NamedTuple, cast
import urllib.parse
from xml.etree import ElementTree

DOC = "docs/private-fork/"


# Apple's /usr/bin/git is a shim: every call first asks the developer-tools selection
# which git to run, about doubling the cost of a short Git command. The gate and its
# tests run thousands of them, so on macOS the shim's own lookup, `xcrun --find git`,
# runs once per process and PATH value. Any other git on PATH, and any other platform,
# is used exactly as found.
APPLE_GIT_SHIM = Path("/usr/bin/git")
APPLE_XCRUN = "/usr/bin/xcrun"


@functools.cache
def git_executable(search_path: str | None) -> str:
    """The git that PATH selects, with Apple's shim replaced by the git it would run."""
    found = shutil.which("git", path=search_path)
    if found is None:
        raise ValueError("git not found on PATH")
    if sys.platform != "darwin" or Path(found).resolve() != APPLE_GIT_SHIM:
        return found
    try:
        selected = subprocess.run(
            [APPLE_XCRUN, "--find", "git"], capture_output=True, text=True, check=False, timeout=60
        )
    except subprocess.TimeoutExpired as exc:
        raise ValueError("xcrun timed out selecting git") from exc
    target = selected.stdout.strip()
    if selected.returncode or not os.path.isabs(target) or not os.access(target, os.X_OK):
        raise ValueError(
            f"xcrun could not select git (exit {selected.returncode}): "
            + (selected.stderr.strip() or repr(target))
        )
    return target


def git_command(*args: str) -> list[str]:
    return [git_executable(os.environ.get("PATH")), *args]


def git_env() -> dict[str, str]:
    """The environment without Git's own variables. One like GIT_DIR points Git at another
    repository, and Hermes sets GIT_PAGER in every agent shell, so none of them reaches Git."""
    return {name: value for name, value in os.environ.items() if not name.startswith("GIT_")}


def git(root: Path, *args: str, stdin: bytes | None = None) -> bytes:
    return subprocess.check_output(
        git_command("-C", str(root), *args), stderr=subprocess.PIPE, input=stdin, env=git_env()
    )


def obj(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError("expected string-keyed object")
    return cast(dict[str, object], value)


def string(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError("expected nonempty string")
    return value


def strings(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise ValueError("expected string list")
    result = cast(list[str], value)
    if len(set(result)) != len(result):
        raise ValueError("duplicate values")
    return result


def path(value: object) -> str:
    name = string(value)
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or str(p) != name or "\\" in name:
        raise ValueError("expected normalized relative path")
    return name


def fence_identity(value: object) -> tuple[str, str]:
    """Split `relative/path#unique-segment-id`; the segment uses the marker grammar."""
    name = string(value)
    filename, _, segment = name.rpartition("#")
    path(filename)
    if not re.fullmatch("[a-z][a-z0-9-]*", segment):
        raise ValueError("invalid fence segment id: " + name)
    return filename, segment


def records(value: object) -> dict[str, dict[str, object]]:
    if not isinstance(value, list):
        raise ValueError("expected requirements list")
    result: dict[str, dict[str, object]] = {}
    for raw in value:
        item = obj(raw)
        key = string(item["id"])
        if not re.fullmatch("[a-z][a-z0-9-]*", key) or key in result:
            raise ValueError("invalid or duplicate id")
        result[key] = item
    return result


def decode(data: bytes) -> dict[str, object]:
    def unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
        result: dict[str, object] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    return obj(json.loads(data, object_pairs_hook=unique))


def load(root: Path, name: str) -> dict[str, object]:
    return decode((root / DOC / name).read_bytes())


def inventory(root: Path) -> str:
    requirements = records(load(root, "requirements.json")["requirements"])
    statuses = records(load(root, "ledger.json")["requirements"])
    lines = [
        "<!-- FORK-FILE foundation; generated -->",
        "# Capability inventory",
        "",
        "Foundation is NOT release ready while requirements are pending.",
        "",
        "Foundation gates accept optional `--test-workers`, `--test-file-retries` and"
        " `--test-file-timeout`; omitting any keeps the canonical runner's own default.",
        "",
    ]
    for key, requirement in requirements.items():
        status = statuses.get(key, {}).get("status", "MISSING")
        lines.append(
            f"- **{key}** ({requirement['mode']}; {status}): {requirement['outcome']}"
        )
    return "\n".join(lines) + "\n"


def generate_inventory(root: Path) -> None:
    (root / DOC / "feature-inventory.md").write_text(inventory(root), encoding="utf-8")


def verify_structure(root: Path, reviewed_ref: str) -> dict[str, object]:
    errors: list[str] = []
    pending: list[str] = []
    test_paths: set[str] = set()
    try:
        if not re.fullmatch("[0-9a-f]{40}", reviewed_ref):
            raise ValueError("reviewed-ref must be an explicit full commit SHA")
        baseline = load(root, "requirements.json")
        if (
            git(root, "show", f"{reviewed_ref}:{DOC}requirements.json")
            != (root / DOC / "requirements.json").read_bytes()
        ):
            raise ValueError("approved requirement baseline changed")
        if baseline.get("version") != 1:
            raise ValueError("unsupported baseline version")
        upstream = string(baseline["upstream"])
        if not re.fullmatch("[0-9a-f]{40}", upstream):
            raise ValueError("upstream must be pinned SHA")
        requirements = records(baseline["requirements"])
        ledger = load(root, "ledger.json")
        if (
            set(ledger)
            - {
                "version",
                "requirements",
                "files",
                "replacements",
                "bracket_owners",
                "deletions",
                "external",
            }
            or ledger.get("version") != 1
        ):
            raise ValueError("invalid ledger schema")
        statuses = records(ledger["requirements"])
        if "external" in ledger:
            external_record(root)
        if requirements.keys() != statuses.keys():
            raise ValueError("requirement set differs from approval")
        files = obj(ledger["files"])
        replacements = obj(ledger.get("replacements", {}))
        # Optional explicit segment ownership. Several fences of one requirement can
        # live in one file, each named exactly; ownership is never inferred from a
        # prefix, a directory, or a neighbouring fence.
        bracket_owners = obj(ledger.get("bracket_owners", {}))
        for fence, owner in bracket_owners.items():
            segment = fence_identity(fence)[1]
            if string(owner) not in requirements:
                raise ValueError("unknown bracket segment owner: " + fence)
            # A legacy `path#requirement` identity keeps that requirement; an entry
            # may name new segments but never hand an existing fence to another owner.
            if segment in requirements and segment != owner:
                raise ValueError("bracket segment cannot override legacy owner: " + fence)
        brackets: set[str] = set()
        # One listing answers every "existed at the reviewed ref" question below; trees
        # are included so a path that was a directory there still counts, as with
        # `cat-file -e REF:PATH`.
        reviewed_paths = set(
            git(root, "ls-tree", "-rtz", "--name-only", reviewed_ref).decode().split("\0")
        )
        for key, requirement in requirements.items():
            if set(requirement) != {"id", "outcome", "mode", "tests"}:
                raise ValueError("invalid requirement fields")
            string(requirement["outcome"])
            if requirement["mode"] not in ("core", "plugin", "native-config"):
                raise ValueError("invalid capability mode")
            item = statuses[key]
            if set(item) != {"id", "status", "paths", "brackets"} or item[
                "status"
            ] not in ("pending", "implemented"):
                raise ValueError("invalid status record")
            for owned in strings(item["paths"]):
                if files.get(path(owned)) != key:
                    raise ValueError("requirement path lacks matching owner")
            for fence in strings(item["brackets"]):
                segment = fence_identity(fence)[1]
                if bracket_owners.get(fence, segment) != key or fence in brackets:
                    raise ValueError("invalid bracket owner: " + fence)
                brackets.add(fence)
            tests = strings(requirement["tests"])
            if not tests:
                raise ValueError("requirement needs protected test mapping")
            for test in tests:
                name = path(test)
                if not name.startswith("tests/forked/"):
                    raise ValueError(
                        "acceptance tests must use canonical fork test root"
                    )
                # Once a test exists at the reviewed ref it cannot disappear, even if status regresses.
                existed = name in reviewed_paths
                if (item["status"] == "implemented" or existed) and not (
                    root / name
                ).is_file():
                    errors.append(f"missing required test: {name}")
                if (item["status"] == "implemented" or existed) and not name.startswith(
                    "tests/forked/meta/"
                ):
                    test_paths.add(name)
            if item["status"] == "pending":
                pending.append(key)
        if set(bracket_owners) - brackets:
            raise ValueError(
                "unused bracket segment mapping: "
                + repr(sorted(set(bracket_owners) - brackets))
            )
        for filename, owner in files.items():
            path(filename)
            if owner != "foundation" and owner not in requirements:
                raise ValueError("unknown file owner")
            if not (root / filename).is_file():
                errors.append(f"missing owned file: {filename}")
        upstream_entries = tree_entries(root, upstream)
        upstream_files = {name: (mode, sha) for name, (mode, _, sha) in upstream_entries.items()}
        # Exact approved absences. Each entry names ONE pinned upstream file by both
        # normalized path and blob, so no directory, prefix or glob can widen it and a
        # file whose upstream bytes moved is no longer covered. Deletion is confined to
        # retired CI metadata under `.github/`; that directory receives no blanket
        # exemption, since an unlisted `.github` file still fails the ordinary checks.
        deletions: set[str] = set()
        for name, raw in obj(ledger.get("deletions", {})).items():
            record = obj(raw)
            if set(record) != {"owner", "upstream_blob"}:
                raise ValueError("invalid deletion record: " + name)
            if string(record["owner"]) != "foundation":
                raise ValueError("approved deletions are foundation-owned: " + name)
            filename = path(name)
            if PurePosixPath(filename).parts[:1] != (".github",):
                raise ValueError("deletion outside retired CI metadata: " + filename)
            if filename in files:
                raise ValueError("deleted path cannot also be owned: " + filename)
            if upstream_files.get(filename) != (
                "100644",
                string(record["upstream_blob"]),
            ):
                raise ValueError(
                    "deletion does not match pinned upstream file: " + filename
                )
            deletions.add(filename)
        current = set(
            filter(
                None,
                (
                    git(root, "diff", "--name-only", "-z", upstream, "--")
                    + git(root, "ls-files", "-z", "--others")
                )
                .decode()
                .split("\0"),
            )
        )
        # Explicit owners must be inspected even beneath an untracked symlink.
        current.update(files)
        indexed = set(git(root, "ls-files", "-z").decode().split("\0"))
        tracked = set(indexed)
        tracked.update(
            git(root, "ls-tree", "-rz", "--name-only", "HEAD").decode().split("\0")
        )
        # An approved deletion stays approved only while the file is really gone. A
        # reintroduced, re-staged or symlinked path fails instead of passing. HEAD is
        # deliberately not consulted: the deletion commit itself is what removes it.
        for filename in sorted(deletions):
            target = root / filename
            if target.exists() or target.is_symlink() or filename in indexed:
                errors.append(f"approved deletion reintroduced: {filename}")
        # Every pinned original a changed file may be compared with, read in one batch.
        originals = blob_bytes(
            root,
            {
                upstream_entries[name][2]
                for name in current
                if name in upstream_entries and upstream_entries[name][1] == "blob"
            },
        )
        seen: set[str] = set()
        for filename in sorted(current):
            target = root / filename
            old = upstream_files.get(filename)
            if filename in deletions:
                continue
            symlink = any(
                parent.is_symlink()
                for parent in (target, *target.parents)
                if parent != root and root in parent.parents
            )
            # Only known generated outputs, never Git ignore rules, exempt new files.
            parts = PurePosixPath(filename).parts
            fingerprint_artifact = (
                filename == ".bytecode-fingerprint"
                and not symlink
                and target.is_file()
                and stat.S_ISREG(target.stat().st_mode)
                and not target.stat().st_mode
                & (stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            )
            artifact = (
                filename == "test_durations.json"
                or fingerprint_artifact
                or parts[0] in (".venv", "venv")
                or filename
                in {
                    ".pytest_cache/.gitignore",
                    ".pytest_cache/CACHEDIR.TAG",
                    ".pytest_cache/README.md",
                    ".pytest_cache/v/cache/nodeids",
                    ".pytest_cache/v/cache/lastfailed",
                    ".pytest_cache/v/cache/stepwise",
                    ".ruff_cache/.gitignore",
                    ".ruff_cache/CACHEDIR.TAG",
                }
                or re.fullmatch(r"\.ruff_cache/[0-9]+\.[0-9]+\.[0-9]+/[0-9]+", filename)
                is not None
                or ("__pycache__" in parts and target.suffix == ".pyc")
            )
            if (
                old is None
                and filename not in tracked
                and filename not in files
                and artifact
                and not symlink
            ):
                continue
            if not target.exists() or symlink or not target.is_file():
                errors.append(f"deletion/symlink/non-file rejected: {filename}")
                continue
            mode = (
                "100755"
                if target.stat().st_mode & stat.S_IXUSR
                else "100644"
            )
            data = target.read_bytes()
            if old is None:
                if filename not in files:
                    errors.append(f"unowned new file: {filename}")
                if b"\0" in data:
                    errors.append(f"binary change rejected: {filename}")
                if mode != "100644":
                    errors.append(f"new executable rejected: {filename}")
                continue
            if upstream_entries[filename][1] != "blob":
                raise ValueError("expected Git blob: " + filename)
            original = originals[old[1]]
            if mode != old[0]:
                errors.append(f"mode change rejected: {filename}")
            if data == original:
                continue
            if filename in files:
                errors.append(f"whole upstream file ownership rejected: {filename}")
            if b"\0" in data or b"\0" in original:
                errors.append(f"binary change rejected: {filename}")
                continue
            output: list[bytes] = []
            active: str | None = None
            for line in data.splitlines(keepends=True):
                marker = re.fullmatch(
                    rb"(?:#|<!--) FORK-(BEGIN|END) ([a-z][a-z0-9-]*)(?: -->)?\r?\n?",
                    line,
                )
                if marker:
                    identity = filename + "#" + marker[2].decode()
                    if marker[1] == b"BEGIN":
                        if (
                            active is not None
                            or identity in seen
                            or identity not in brackets
                        ):
                            raise ValueError("unowned, nested or duplicate fence")
                        active = identity
                        seen.add(identity)
                        output.append(
                            string(replacements[identity]).encode()
                            if identity in replacements
                            else b""
                        )
                    else:
                        if active != identity:
                            raise ValueError("unmatched fence end")
                        active = None
                elif active is None:
                    output.append(line)
            if active is not None or b"".join(output) != original:
                errors.append(f"unexplained upstream bytes: {filename}")
        if brackets != seen or set(replacements) - brackets:
            errors.append("declared bracket missing or replacement unbound")
        if (root / DOC / "feature-inventory.md").read_text(
            encoding="utf-8"
        ) != inventory(root):
            errors.append("generated inventory drift")
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
    return {
        "structural_ok": not errors,
        "errors": errors,
        "pending": pending,
        "test_paths": ["tests/forked/meta/", *sorted(test_paths)],
        "release_ready": False,
        "status": "NOT release ready",
    }


def external_record(root: Path) -> dict[str, dict[str, object]]:
    """Ledger `external`: one record per neutral plugin id, each its own repository."""
    requirements = records(load(root, "requirements.json")["requirements"])
    plugins = obj(load(root, "ledger.json")["external"])
    if not plugins:
        raise ValueError("external plugins must not be empty")
    result: dict[str, dict[str, object]] = {}
    for name, raw in plugins.items():
        if not re.fullmatch("[a-z][a-z0-9-]*", name):
            raise ValueError("invalid selected plugin name")
        plugin = obj(raw)
        if set(plugin) - {"base", "requirement", "files", "tools", "registrations"} or not {
            "base",
            "requirement",
            "files",
            "tools",
        } <= set(plugin):
            raise ValueError("invalid external plugin fields: " + name)
        if not re.fullmatch("[0-9a-f]{40}", string(plugin["base"])):
            raise ValueError("external base must be a full commit SHA")
        if string(plugin["requirement"]) not in requirements:
            raise ValueError("unknown plugin requirement")
        files = strings(plugin["files"])
        for filename in files:
            if path(filename) == "." or PurePosixPath(filename).parts[0] == ".git":
                raise ValueError("invalid external file path")
        if not {"__init__.py", "plugin.yaml", "requirements.txt"} <= set(files):
            raise ValueError("plugin entry/manifest/dependencies need exact ownership")
        tools = strings(plugin["tools"])
        registrations = obj(plugin.get("registrations", {}))
        for kind, names in registrations.items():
            if kind not in {
                "transcription_provider",
                "memory_provider",
                "command",
                "tool",
                # FORK-BEGIN retrieval-hook-kind
                "hook",
                # FORK-END retrieval-hook-kind
            }:
                raise ValueError("unsupported native registration kind")
            strings(names)
        if not tools and not any(strings(names) for names in registrations.values()):
            raise ValueError("selected plugin needs required native registrations")
        result[name] = plugin
    return result


def regular_path(root: Path, name: str) -> Path:
    target = root / path(name)
    if any(parent.is_symlink() for parent in (target, *target.parents)):
        raise ValueError("symlink rejected: " + name)
    if not target.is_file() or not stat.S_ISREG(target.stat().st_mode):
        raise ValueError("missing/nonregular external file: " + name)
    return target


def plugin_inputs(root: Path, manifest: Path) -> dict[str, dict[str, object]]:
    """Decode `--fork-plugins`: exactly one unaliased input per ledger plugin."""
    expected = external_record(root)
    entries = decode(regular_path(manifest.parent, manifest.name).read_bytes())
    if missing := sorted(expected.keys() - entries.keys()):
        raise ValueError("missing plugin input: " + repr(missing))
    if unknown := sorted(entries.keys() - expected.keys()):
        raise ValueError("unknown plugin input: " + repr(unknown))
    real: dict[str, Path] = {}
    for name, raw in entries.items():
        entry = obj(raw)
        if set(entry) != {"checkout", "ref", "test_python"}:
            raise ValueError("plugin input needs exactly checkout, ref and test_python: " + name)
        for field in ("checkout", "test_python"):
            value = string(entry[field])
            if not os.path.isabs(value) or os.path.normpath(value) != value:
                raise ValueError(f"plugin {field} must be a normalized absolute path: {name}")
        if not re.fullmatch("[0-9a-f]{40}", string(entry["ref"])):
            raise ValueError("plugin ref must be a full commit SHA: " + name)
        real[name] = Path(os.path.realpath(string(entry["checkout"])))
    for name, location in real.items():
        for other, elsewhere in real.items():
            if name != other and location.is_relative_to(elsewhere):
                raise ValueError("aliased plugin checkouts: " + repr(sorted((name, other))))
    return {name: obj(raw) for name, raw in entries.items()}


# Bounded probe of the explicitly selected test interpreter. A path is never trusted
# because it exists: pytest and encodings must import natively (not under Rosetta).
INTERPRETER_PROBE = """import ctypes, encodings, json, os, platform, sys
import pytest
translated = ctypes.c_int(0)
if sys.platform == "darwin":
    size = ctypes.c_size_t(ctypes.sizeof(translated))
    ctypes.CDLL(None).sysctlbyname(b"sysctl.proc_translated", ctypes.byref(translated), ctypes.byref(size), None, 0)
print(json.dumps({"executable": os.path.realpath(sys.executable), "version": platform.python_version(),
    "implementation": sys.implementation.name, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
    "machine": platform.machine(), "translated": translated.value == 1, "pytest": pytest.__version__,
    "encodings": encodings.__file__}))
"""


PROBE_FIELDS = frozenset((
    "executable", "version", "implementation", "prefix", "base_prefix", "machine",
    "translated", "pytest", "encodings",
))


def probe_receipt(info: dict[str, object]) -> dict[str, object]:
    """Exactly the provenance INTERPRETER_PROBE prints; a partial or foreign object fails."""
    if set(info) != PROBE_FIELDS:
        raise ValueError("incomplete receipt: " + repr(sorted(PROBE_FIELDS ^ set(info))))
    if info["translated"] is not False:
        raise ValueError("not a native interpreter")
    executable = info["executable"]
    if (
        not isinstance(executable, str) or not os.path.isabs(executable)
        or os.path.realpath(executable) != executable
        or not os.path.isfile(executable) or not os.access(executable, os.X_OK)
    ):
        raise ValueError("malformed executable")
    for field, exists in (
        ("prefix", os.path.isdir), ("base_prefix", os.path.isdir), ("encodings", os.path.isfile),
    ):
        value = info[field]
        if (
            not isinstance(value, str) or not os.path.isabs(value)
            or os.path.normpath(value) != value or not exists(value)
        ):
            raise ValueError("malformed " + field)
    if not re.fullmatch(r"3\.[0-9]+\.[0-9]+\S*", string(info["version"])):
        raise ValueError("malformed version")
    for field in ("implementation", "machine", "pytest"):
        string(info[field])
    return info


def probe_interpreter(interpreter: str, home: Path) -> dict[str, object]:
    try:
        result = subprocess.run(
            [interpreter, "-I", "-c", INTERPRETER_PROBE],
            cwd=home.parent,
            env=isolated_env(home),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        if result.returncode:
            raise ValueError("exit " + str(result.returncode))
        return probe_receipt(decode(result.stdout.encode()))
    except (ValueError, OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("test interpreter probe failed: " + str(exc)) from None


def is_commit(root: Path, sha: str) -> bool:
    found = subprocess.run(
        git_command("-C", str(root), "cat-file", "-t", sha),
        env=git_env(),
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return found.returncode == 0 and found.stdout.strip() == "commit"


def tree_entries(checkout: Path, ref: str, *, trees: bool = False) -> dict[str, tuple[str, str, str]]:
    """One recursive listing of a commit: path -> (mode, kind, object id).

    With `trees`, directories are listed too, so an owned name that is a directory in
    that commit is seen as one instead of as an absent path.
    """
    entries: dict[str, tuple[str, str, str]] = {}
    for entry in git(checkout, "ls-tree", "-rtz" if trees else "-rz", ref).split(b"\0"):
        if entry:
            metadata, name = entry.split(b"\t", 1)
            mode, kind, sha = metadata.decode().split()
            entries[name.decode()] = (mode, kind, sha)
    return entries


def blob_bytes(checkout: Path, blobs: set[str]) -> dict[str, bytes]:
    """Exact Git blob bytes, read by one `cat-file --batch` instead of one process each."""
    ordered = sorted(blobs)
    output = git(
        checkout, "cat-file", "--batch", stdin="".join(sha + "\n" for sha in ordered).encode()
    )
    result: dict[str, bytes] = {}
    offset = 0
    for sha in ordered:
        end = output.index(b"\n", offset)
        header = output[offset:end].decode().split()
        if len(header) != 3 or header[0] != sha or header[1] != "blob":
            raise ValueError("expected Git blob: " + sha)
        start = end + 1
        offset = start + int(header[2])
        if output[offset:offset + 1] != b"\n":
            raise ValueError("truncated Git blob: " + sha)
        result[sha] = output[start:offset]
        offset += 1
    if offset != len(output):
        raise ValueError("unexpected Git batch output")
    return result


def owned_hashes(checkout: Path, ref: str, base: str, files: list[str]) -> dict[str, str]:
    """Tracked set equals the owned set; every owned file is clean 100644 UTF-8 text.

    Each commit is listed once and every blob is read through one batch, so the cost
    no longer grows by several Git processes per owned file. Every per-file check
    (path, mode, kind, working bytes, UTF-8, NUL, base mode) is unchanged.
    """
    current = tree_entries(checkout, ref)
    tracked = set(current)
    if tracked - set(files):
        raise ValueError("unowned plugin tracked files: " + repr(sorted(tracked - set(files))))
    if set(files) - tracked:
        raise ValueError("owned file missing from plugin ref: " + repr(sorted(set(files) - tracked)))
    changed = git(checkout, "diff", "--no-renames", "--name-only", "-z", base, ref, "--")
    if unowned := sorted(set(filter(None, changed.decode().split("\0"))) - set(files)):
        raise ValueError("unowned plugin delta: " + repr(unowned))
    # No ignored-path exemption: `--others` without exclude rules lists ignored files too.
    if untracked := [p for p in git(checkout, "ls-files", "--others", "-z").decode().split("\0") if p]:
        raise ValueError("unowned plugin untracked or ignored files: " + repr(untracked))
    previous = tree_entries(checkout, base, trees=True)
    contents = blob_bytes(
        checkout,
        {current[name][2] for name in files if current[name][1] == "blob"}
        | {previous[name][2] for name in files if name in previous and previous[name][1] == "blob"},
    )
    hashes: dict[str, str] = {}
    for name in sorted(files):
        target = regular_path(checkout, name)
        mode, kind, blob = current[name]
        if mode != "100644" or kind != "blob":
            raise ValueError("unsupported plugin mode: " + name)
        if target.stat().st_mode & 0o111:
            raise ValueError("plugin executable rejected: " + name)
        data = target.read_bytes()
        if data != contents[blob]:
            raise ValueError("plugin bytes differ: " + name)
        data.decode("utf-8")
        if b"\0" in data:
            raise ValueError("plugin binary rejected: " + name)
        if name in previous:
            old_mode, old_kind, old_blob = previous[name]
            if old_mode != "100644" or old_kind != "blob":
                raise ValueError("unsupported plugin base mode/binary: " + name)
            original = contents[old_blob]
            original.decode("utf-8")
            if b"\0" in original:
                raise ValueError("unsupported plugin base mode/binary: " + name)
        hashes[name] = hashlib.sha256(data).hexdigest()
    return hashes


def verify_plugin(
    root: Path, record: dict[str, object], entry: dict[str, object], probe: Path | None
) -> dict[str, object]:
    """Verify one pinned repository; never cleans or repairs the input."""
    try:
        checkout = Path(string(entry["checkout"]))
        ref, base = string(entry["ref"]), string(record["base"])
        if any(p.is_symlink() for p in (checkout, *checkout.parents)):
            raise ValueError("plugin checkout symlink rejected")
        if checkout != checkout.resolve(strict=True):
            raise ValueError("plugin checkout must be a canonical real path")
        candidate = root.resolve()
        if checkout.is_relative_to(candidate) or candidate.is_relative_to(checkout):
            raise ValueError("plugin checkout must be separate from candidate")
        if checkout.is_relative_to(Path.home() / ".hermes"):
            raise ValueError("plugin checkout must be outside profile home")
        if git(checkout, "rev-parse", "--show-toplevel").decode().strip() != str(checkout):
            raise ValueError("plugin checkout must be Git root")
        for label, sha in (("ref", ref), ("base", base)):
            if not is_commit(checkout, sha):
                raise ValueError(f"plugin {label} is not a commit")
        if git(checkout, "rev-parse", "HEAD").decode().strip() != ref:
            raise ValueError("plugin HEAD differs from reviewed ref")
        if git(checkout, "merge-base", base, ref).decode().strip() != base:
            raise ValueError("plugin base is not an ancestor")
        diff = ("diff", "--no-ext-diff", "--no-textconv", "--name-only")
        if git(checkout, *diff, "HEAD", "--"):
            raise ValueError("dirty plugin checkout")
        if git(checkout, *diff, "--cached", "HEAD", "--"):
            raise ValueError("staged plugin divergence")
        result: dict[str, object] = {
            "status": "passed",
            "ref": ref,
            "base": base,
            "checkout": str(checkout),
            "test_python": string(entry["test_python"]),
            "sha256": owned_hashes(checkout, ref, base, strings(record["files"])),
        }
        if probe is not None:
            result["interpreter"] = probe_interpreter(string(entry["test_python"]), probe)
        return result
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        return {"status": "failed", "reason": str(exc)}


def verify_plugins(root: Path, manifest: Path, *, probe: bool = True) -> dict[str, object]:
    """Every pinned repository is verified on its own; one failure never hides another."""
    try:
        expected = external_record(root)
        inputs = plugin_inputs(root, manifest)
    except (ValueError, KeyError, OSError) as exc:
        return {"status": "failed", "reason": str(exc)}
    names = sorted(expected)
    with tempfile.TemporaryDirectory(prefix="fork-probe-") as temporary:
        homes = Path(temporary).resolve()
        # Repositories are independent and nearly all of their cost is waiting on Git and
        # interpreter children, so each is checked on its own thread. Every result is
        # still collected and reported per repository.
        with ThreadPoolExecutor(max_workers=max(len(names), 1)) as pool:
            checked = pool.map(
                lambda name: verify_plugin(
                    root, expected[name], inputs[name], homes / name if probe else None
                ),
                names,
            )
            plugins = dict(zip(names, checked))
    report: dict[str, object] = {"status": "passed", "plugins": plugins}
    if failed := sorted(name for name, item in plugins.items() if item["status"] != "passed"):
        report.update(status="failed", reason="plugin verification failed: " + repr(failed))
    return report


def external_owners(root: Path) -> set[str]:
    """Requirements owned by declared plugin repositories; schema errors are structural."""
    try:
        return {string(item["requirement"]) for item in external_record(root).values()}
    except (ValueError, KeyError):
        return set()


def source_view(plugin: object) -> dict[str, object]:
    """Provenance fields compared before and after children; interpreter facts excluded."""
    return {key: value for key, value in obj(plugin).items() if key != "interpreter"}


def receipt_directory(value: Path, root: Path, sources: list[Path]) -> Path:
    if (
        not value.is_absolute()
        or any(p.is_symlink() for p in (value, *value.parents))
        or not value.is_dir()
    ):
        raise ValueError("fork receipts must be an existing absolute non-symlink directory")
    target = value.resolve()
    if target.is_relative_to(Path.home() / ".hermes"):
        raise ValueError("fork receipts cannot use a profile directory")
    if any(target.is_relative_to(source.resolve()) for source in (root, *sources)):
        raise ValueError("fork receipts must be outside source checkouts")
    return target


def stage_plugin(plugin: dict[str, object], target: Path) -> None:
    """Copy one verified plugin's owned bytes into a private tree; files are read-only."""
    checkout = Path(string(plugin["checkout"]))
    for filename, digest in obj(plugin["sha256"]).items():
        data = regular_path(checkout, filename).read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError("plugin bytes changed during staging: " + filename)
        destination = target / filename
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
        destination.chmod(0o444)


def stage_changed(plugin: dict[str, object], target: Path) -> bool:
    try:
        return any(
            hashlib.sha256(regular_path(target, filename).read_bytes()).hexdigest() != digest
            for filename, digest in obj(plugin["sha256"]).items()
        )
    except ValueError:
        return True


def seal(target: Path) -> None:
    """Read-only staged directories: children cannot add bytecode or files beside sources."""
    for directory, _, _ in sorted(os.walk(target), reverse=True):
        os.chmod(directory, 0o555)


def release(target: Path) -> None:
    for directory, _, _ in os.walk(target):
        os.chmod(directory, 0o700)
    shutil.rmtree(target)


def isolated_env(home: Path) -> dict[str, str]:
    home.mkdir(parents=True, exist_ok=True)
    # Children resolve tempfile.gettempdir() from TMPDIR, then TEMP, then TMP and,
    # when none names an existing writable directory, fall back to the candidate
    # root. The canonical runner's `env -i` forwards only TEMP/TMP, and a temp
    # root inside the checkout is hidden from Git-aware search by `.gitignore`
    # (`hermes-*/*`), so the verifier owns one scratch root inside its disposable
    # home and exports it under all three names. The ambient value is never used.
    scratch = home / "tmp"
    if scratch.is_symlink():
        raise ValueError("scratch temp root must not be a symlink: " + str(scratch))
    scratch.mkdir(exist_ok=True)
    temp = str(scratch.resolve(strict=True))
    return {
        "HOME": str(home),
        "HERMES_HOME": str(home / "hermes"),
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONDONTWRITEBYTECODE": "1",
        "HERMES_PYTHON": sys.executable,
        "TMPDIR": temp,
        "TEMP": temp,
        "TMP": temp,
    }


def run_tests(
    root: Path, env: dict[str, str], tests: list[str], output: IO[bytes] | None = None
) -> int:
    """One canonical runner call; its output goes to `output`, or else to stderr."""
    target = sys.stderr if output is None else output
    return subprocess.run(
        ["bash", "scripts/run_tests.sh", "--scratch-directory", env["TMPDIR"], *tests],
        cwd=root,
        env=env,
        stdout=target,
        stderr=target,
        check=False,
    ).returncode


def at_least(value: str, minimum: int) -> int:
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected an integer, got {value!r}"
        ) from None
    if number < minimum:
        raise argparse.ArgumentTypeError(
            f"expected an integer >= {minimum}, got {number}"
        )
    return number


def worker_count(value: str) -> int:
    # The canonical runner hands -j to ThreadPoolExecutor(max_workers=...), which
    # refuses anything below one. That runner declares no upper bound, so this
    # verifier invents none.
    return at_least(value, 1)


def retry_count(value: str) -> int:
    # run_tests_parallel re-runs a failing FILE this many times; zero disables it.
    return at_least(value, 0)


def file_timeout(value: str) -> float:
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a finite number > 0, got {value!r}"
        ) from None
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError(
            f"expected a finite number > 0, got {value!r}"
        )
    return number


def suite_workers(requested: int | None) -> int:
    """How many plugin suite calls run at once: the canonical runner's worker budget.

    That is the explicit `--test-workers` value, else the runner's own default
    (`os.cpu_count() or 4` in run_tests_parallel.py); ambient HERMES_TEST_WORKERS never
    reaches the runner, so it is not read here either.
    """
    return requested if requested is not None else os.cpu_count() or 4


def runner_controls(
    workers: int | None, file_retries: int | None, test_file_timeout: float | None
) -> list[str]:
    """Explicit canonical runner arguments; an omitted control keeps the native default."""
    controls: list[str] = []
    if workers is not None:
        controls.extend(["-j", str(workers)])
    if file_retries is not None:
        controls.extend(["--file-retries", str(file_retries)])
    if test_file_timeout is not None:
        controls.extend(["--file-timeout", str(test_file_timeout)])
    return controls


def external_test_options(
    manifest: Path, resource: Path | None, receipts: Path, junit: Path | None = None
) -> list[str]:
    """Host pytest inputs; the candidate-owned plugin stages verified plugin bytes."""
    options = [
        "--",
        "-p",
        "tests.forked.pytest_inputs",
        "--fork-plugins",
        str(manifest),
        "--fork-receipt-directory",
        str(receipts),
    ]
    if resource is not None:
        options.extend(["--fork-resource-root", str(resource)])
    if junit is not None:
        # One runner call, one pytest process per file: the candidate-owned plugin gives
        # each file its own result path here instead of one shared, overwritten XML.
        options.extend(["--fork-junit-directory", str(junit)])
    return options


def host_junit_name(relative: str) -> str:
    """Distinct, reversible per-file host JUnit name for one candidate-relative file."""
    return urllib.parse.quote(relative, safe="") + ".xml"


# The canonical runner's own discovery (run_tests_parallel._discover_files): an explicit
# file as-is; a directory's test_*.py outside integration/e2e/docker unless the selector
# itself names that part. Any divergence fails closed: the written per-file results are
# compared with this set in both directions.
RUNNER_SKIP_PARTS = frozenset(("integration", "e2e", "docker"))


def host_files(root: Path, selectors: list[str]) -> list[str]:
    files: set[str] = set()
    for selector in selectors:
        target = root / selector
        if target.is_file():
            files.add(target.relative_to(root).as_posix())
        elif target.is_dir():
            skips = RUNNER_SKIP_PARTS - set(target.parts)
            for found in target.rglob("test_*.py"):
                if not skips & set(found.parts):
                    files.add(found.relative_to(root).as_posix())
    return sorted(files)


RESULT_COUNTS = ("tests", "passed", "failed", "errors", "skipped", "platform_skipped", "xfailed")
# The hosts and normalized machines of tests/_fixtures/platform_gating.py. The host receipt
# hook (tests/forked/pytest_inputs.py) records that gate's verdict for every test it collects.
PLATFORM_GATE_PROPERTY = "fork_platform_gate"
PLATFORM_HOSTS = ("darwin", "linux", "win32")
PLATFORM_MACHINES = ("arm64", "x86_64")


def other_host_skip(case: ElementTree.Element, message: str) -> bool:
    """A host skip counts only as the real platforms() gate excluding this OS for another.

    The receipt hook writes exactly one gate record per test before any test runs. The skip
    is accepted only when that record's reason is this skip's message, the gate runs the
    test on no machine of this host (an OS exclusion, not an architecture one) and runs it
    on some other supported host. Reason text alone, a predicate that matches this host and
    one that matches no host all stay ordinary, failing skips.
    """
    values = [
        prop.get("value", "")
        for prop in case.findall("properties/property")
        if prop.get("name") == PLATFORM_GATE_PROPERTY
    ]
    if len(values) != 1:
        return False
    try:
        record = obj(json.loads(values[0]))
        runs = {host: obj(row) for host, row in obj(record["runs"]).items()}
    except (ValueError, KeyError):
        return False
    if (
        sys.platform not in PLATFORM_HOSTS
        or record.get("host") != sys.platform
        or record.get("reason") != message
        or set(runs) != set(PLATFORM_HOSTS)
        or any(
            set(row) != set(PLATFORM_MACHINES)
            or not all(isinstance(value, bool) for value in row.values())
            for row in runs.values()
        )
    ):
        return False
    return not any(runs[sys.platform].values()) and any(
        any(row.values()) for host, row in runs.items() if host != sys.platform
    )


def junit_root(xml: Path) -> ElementTree.Element:
    """The root element of one pytest JUnit file, which must be a regular file."""
    try:
        if not stat.S_ISREG(os.lstat(xml).st_mode):
            raise ValueError("invalid JUnit result: not a regular file")
    except FileNotFoundError:
        raise ValueError("missing JUnit result: " + str(xml)) from None
    try:
        return ElementTree.parse(xml).getroot()  # noqa: S314 -- the gate runs on a bare Python and parses what its own pytest wrote
    except (ElementTree.ParseError, OSError) as exc:
        raise ValueError("invalid JUnit result: " + str(exc)) from None


def junit_results(xml: Path, stem: str) -> dict[str, int]:
    """Outcome counts from one pytest JUnit file that names only the selected test file."""
    tree = junit_root(xml)
    suites = [tree] if tree.tag == "testsuite" else list(tree) if tree.tag == "testsuites" else []
    if not suites or any(suite.tag != "testsuite" for suite in suites):
        raise ValueError("invalid JUnit result: no pytest test suite")
    counts = dict.fromkeys(RESULT_COUNTS, 0)
    for case in (case for suite in suites for case in suite.iter("testcase")):
        names = case.get("classname", "").split(".") + case.get("name", "").split(".")
        if stem not in names:
            raise ValueError("JUnit result does not name the selected suite: " + stem)
        outcomes = {child.tag: child for child in case}
        counts["tests"] += 1
        counts["failed"] += "failure" in outcomes
        counts["errors"] += "error" in outcomes
        if "skipped" in outcomes:
            kind = "xfailed" if outcomes["skipped"].get("type") == "pytest.xfail" else "skipped"
            counts[kind] += 1
            # Never the reason text alone: only the gate's own recorded verdict counts, so an
            # Intel or ARM exclusion, or a predicate no host runs, stays a failing skip.
            message = outcomes["skipped"].get("message", "")
            counts["platform_skipped"] += kind == "skipped" and other_host_skip(case, message)
        counts["passed"] += not {"failure", "error", "skipped"} & outcomes.keys()
    return counts


def required_outcome(
    code: int, xml: Path, stem: str, *, platform_skips: bool = False
) -> tuple[dict[str, int] | None, list[str]]:
    """Exit 0 is not a pass on its own: a fresh JUnit must prove every test ran and passed.

    Plugin suites are required acceptance, so any skip or expected failure fails them.
    Protected host files hold per-OS `platforms` pairs, so one half always skips on any
    host; the host half accepts exactly those host-gate skips, counted, and nothing else.
    """
    problems = [f"runner exit {code}"] if code else []
    try:
        results = junit_results(xml, stem)
    except ValueError as exc:
        return None, [*problems, str(exc)]
    if not results["tests"]:
        problems.append("empty JUnit result")
    unexplained = {
        "failed": ("failed test", results["failed"]),
        "errors": ("errored test", results["errors"]),
        "skipped": (
            "skipped test",
            results["skipped"] - (results["platform_skipped"] if platform_skips else 0),
        ),
        "xfailed": ("expected failure", results["xfailed"]),
    }
    for label, count in unexplained.values():
        if count:
            problems.append(f"{count} {label}{'s' if count != 1 else ''} in a required suite")
    return results, problems


# Plugin-specific suite inputs, keyed by neutral repository id. Every other suite
# receives none of these flags. A missing input fails that invocation explicitly.
SUITE_INPUTS = {
    "hermes-parakeet-transcription": "parakeet",
}


def suite_files(plugin: dict[str, object]) -> list[str]:
    return sorted(
        name
        for name in obj(plugin["sha256"])
        if PurePosixPath(name).name.startswith("test_") and name.endswith(".py")
        and "tests" in PurePosixPath(name).parts
    )


def suite_arguments(
    name: str, plugin: dict[str, object], filename: str, staged: Path,
    resource: Path | None, call: Path,
) -> list[str]:
    """Pytest and suite flags for one staged file; they all follow the literal `--`."""
    arguments = ["-p", "no:cacheprovider", "--junitxml=" + str(call / "junit.xml")]
    if PurePosixPath(filename).parts[0] != "tests":
        # A nested suite (query's evaluation tests) keeps its own conftest boundary.
        arguments.append("--confcutdir=" + str((staged / filename).parent))
    kind = SUITE_INPUTS.get(name)
    if kind is None:
        return arguments
    if resource is None:
        raise ValueError(f"{name} suite needs --fork-resource-root")
    return [
        *arguments,
        "--parakeet-resources=" + str(resource),
        "--parakeet-receipt=" + str(call / "parakeet.json"),
        "--parakeet-runtime-python=" + string(plugin["test_python"]),
    ]


# Long suites run as several pytest processes, each with one exact share of the file
# (tests/forked/pytest_chunks.py). The plan names them; see FORK-CONTRACT.md, Test chunks.
CHUNK_PLAN = "test-chunks.json"
CHUNK_PLUGIN = "tests.forked.pytest_chunks"
CHUNK_NODE_PROPERTY = "fork_chunk_node"


class ChunkPlan(NamedTuple):
    """Chunk counts of long candidate files and of long owned suites per repository."""

    host: dict[str, int]
    plugins: dict[str, dict[str, int]]


class SuiteCall(NamedTuple):
    """One call of the suite pool: a plugin suite file, or one chunk of a long file.

    `repository` is None for a candidate file; only its chunks run in the pool, the
    rest of the host half stays in the one host runner call."""

    repository: str | None
    file: str
    chunk: tuple[int, int] | None


def chunk_count(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 2:
        raise ValueError(f"test chunk count must be an integer of at least 2, got {value!r}")
    return value


def chunk_plan(root: Path) -> ChunkPlan:
    """The committed plan. Without the file every suite runs whole, as one process."""
    source = root / DOC / CHUNK_PLAN
    if not source.is_file():
        return ChunkPlan({}, {})
    data = decode(source.read_bytes())
    if set(data) != {"host", "plugins"}:
        raise ValueError("test chunk plan holds exactly host and plugins")
    return ChunkPlan(
        {path(name): chunk_count(count) for name, count in obj(data["host"]).items()},
        {
            string(repository): {
                path(name): chunk_count(count) for name, count in obj(files).items()
            }
            for repository, files in obj(data["plugins"]).items()
        },
    )


def stale_chunks(plan: ChunkPlan, host: list[str], plugins: dict[str, object]) -> list[str]:
    """Plan entries that name no selected suite: a renamed or removed suite fails loudly."""
    stale = [name for name in plan.host if name not in host]
    for repository, files in plan.plugins.items():
        owned = suite_files(obj(plugins[repository])) if repository in plugins else []
        stale.extend(f"{repository}/{name}" for name in files if name not in owned)
    return stale


def selected_chunks(
    root: Path, host: list[str], plugins: dict[str, object], report: dict[str, object]
) -> ChunkPlan:
    """The plan for this run over the selected host files. A malformed plan, or one
    naming no selected suite, fails structure; the suites it does name still run,
    whole or in chunks."""
    try:
        plan = chunk_plan(root)
    except ValueError as exc:
        plan, problems = ChunkPlan({}, {}), ["invalid test chunk plan: " + str(exc)]
    else:
        stale = stale_chunks(plan, host, plugins)
        problems = ["test chunk plan names no selected suite: " + repr(stale)] if stale else []
        plan = ChunkPlan({name: n for name, n in plan.host.items() if name in host}, plan.plugins)
    if problems:
        report["structural_ok"] = False
        strings(report["errors"]).extend(problems)
    return plan


def chunk_arguments(chunk: tuple[int, int], receipt: Path) -> list[str]:
    return ["-p", CHUNK_PLUGIN, "--fork-chunk", f"{chunk[0]}/{chunk[1]}", "--fork-chunk-nodes", str(receipt)]


def junit_nodes(xml: Path) -> list[str]:
    """The node IDs one chunk's JUnit result names: one chunk tag on every test case."""
    nodes: list[str] = []
    for case in junit_root(xml).iter("testcase"):
        values = [
            prop.get("value", "")
            for prop in case.findall("properties/property")
            if prop.get("name") == CHUNK_NODE_PROPERTY
        ]
        if len(values) != 1:
            raise ValueError("chunk result has a test case without exactly one node tag")
        nodes.append(values[0])
    return nodes


def chunk_outcome(calls: list[dict[str, object]]) -> tuple[dict[str, int], list[str]]:
    """Merged counts of one chunked file, and why its chunks do not cover it exactly.

    Every chunk call must pass on its own. Together they pass only when every chunk
    collected the same node list, kept exactly its I/N share of it, and the JUnit
    results name each collected node exactly once."""
    merged = dict.fromkeys(RESULT_COUNTS, 0)
    shares = sorted(tuple(cast(list[int], call["chunk"])) for call in calls)
    problems: list[str] = []
    if not shares or shares != [(index, shares[0][1]) for index in range(1, shares[0][1] + 1)]:
        problems.append("chunk calls do not run every share exactly once")
    inventories: list[list[str]] = []
    ran: list[str] = []
    for call in calls:
        index, count = cast(list[int], call["chunk"])
        for key, value in cast(dict[str, int], call.get("results") or {}).items():
            merged[key] += value
        if call["status"] != "passed":
            problems.append(f"chunk {index}/{count}: {call.get('reason', 'failed')}")
        try:
            receipt = decode(Path(string(call["nodes"])).read_bytes())
            if set(receipt) != {"chunk", "collected", "selected"} or receipt["chunk"] != [index, count]:
                raise ValueError("chunk receipt does not match its call")
            collected, selected = strings(receipt["collected"]), strings(receipt["selected"])
            if selected != collected[index - 1 :: count]:
                raise ValueError("kept tests are not its share")
            nodes = junit_nodes(Path(string(call["junit"])))
            if sorted(nodes) != sorted(selected):
                raise ValueError("results do not name exactly its share")
        except (ValueError, KeyError, OSError) as exc:
            problems.append(f"chunk {index}/{count}: {exc}")
            continue
        inventories.append(collected)
        ran.extend(nodes)
    if any(inventory != inventories[0] for inventory in inventories):
        problems.append("chunks collected different tests")
    elif inventories and len(inventories) == len(calls) and sorted(ran) != sorted(inventories[0]):
        problems.append("chunk results do not name every collected test exactly once")
    return merged, problems


SuiteResults = tuple[dict[str, dict[str, object]], dict[str, list[dict[str, object]]]]


def run_suites(
    root: Path, plugins: dict[str, object], plan: ChunkPlan, manifest: Path,
    resource: Path | None, receipts: Path, home: Path, controls: list[str], workers: int,
) -> SuiteResults:
    """Run every owned suite of every verified repository from staged bytes, and every
    chunk of a planned candidate file.

    Each call is one canonical runner call with its own interpreter, HOME, scratch root,
    evidence directory and JUnit result. Calls share no writable state, so up to
    `workers` of them run at once; the runner output of each call is kept in its
    evidence directory and copied whole to stderr when the call ends. Returns the
    plugin report per repository and the chunk calls per planned candidate file.
    """
    results: dict[str, dict[str, object]] = {}
    evidence = Path(tempfile.mkdtemp(prefix="plugin-suites-", dir=receipts))
    host_evidence = Path(tempfile.mkdtemp(prefix="host-chunks-", dir=receipts))
    staged_suites: dict[str, tuple[dict[str, object], Path, list[str]]] = {}
    for name in sorted(plugins):
        plugin = obj(plugins[name])
        staged = home / "staged" / name
        try:
            stage_plugin(plugin, staged)
        except ValueError as exc:
            results[name] = {"status": "failed", "reason": str(exc), "invocations": []}
            continue
        seal(staged)
        staged_suites[name] = (plugin, staged, suite_files(plugin))
    log_lock = threading.Lock()

    def shares(count: int | None) -> list[tuple[int, int] | None]:
        return [None] if count is None else [(index, count) for index in range(1, count + 1)]

    labels: dict[SuiteCall, str] = {}
    for name, (_, _, files) in staged_suites.items():
        for index, filename in enumerate(files):
            for chunk in shares(plan.plugins.get(name, {}).get(filename)):
                label = f"{index:02d}-{PurePosixPath(filename).stem}"
                labels[SuiteCall(name, filename, chunk)] = (
                    label if chunk is None else f"{label}-{chunk[0]}of{chunk[1]}"
                )
    # The ordinal keeps two planned files with one name in different directories apart.
    for ordinal, (filename, count) in enumerate(plan.host.items()):
        for index in range(1, count + 1):
            labels[SuiteCall(None, filename, (index, count))] = (
                f"{ordinal:02d}-{PurePosixPath(filename).stem}-{index}of{count}"
            )

    def invoke(call: SuiteCall) -> dict[str, object]:
        label = labels[call]
        record: dict[str, object] = {"file": call.file}
        if call.chunk is not None:
            record["chunk"] = list(call.chunk)
        if call.repository is None:
            directory = host_evidence / label
            directory.mkdir(parents=True)
            env = isolated_env(home / "host-chunks" / label)
            result = directory / host_junit_name(call.file)
            target = call.file
            arguments = external_test_options(manifest, resource, receipts, directory)[1:]
        else:
            plugin, staged, _ = staged_suites[call.repository]
            directory = evidence / call.repository / label
            directory.mkdir(parents=True)
            try:
                arguments = suite_arguments(
                    call.repository, plugin, call.file, staged, resource, directory
                )
            except ValueError as exc:
                return {**record, "status": "failed", "reason": str(exc)}
            env = isolated_env(home / "suites" / call.repository / label)
            env["HERMES_PYTHON"] = string(plugin["test_python"])
            result = directory / "junit.xml"
            target = str(staged / call.file)
        record["test_python"] = env["HERMES_PYTHON"]
        if call.chunk is not None:
            record["nodes"] = str(directory / "nodes.json")
            arguments = [*arguments, *chunk_arguments(call.chunk, directory / "nodes.json")]
        tests = [target, *controls, "--", *arguments]
        argv = ["bash", "scripts/run_tests.sh", "--scratch-directory", env["TMPDIR"], *tests]
        log = directory / "runner.log"
        # `directory` is fresh: any result read below was written by this child.
        with log.open("wb") as output:
            code = run_tests(root, env, tests, output)
        with log_lock:
            owner = "plugin suite " + call.repository if call.repository else "host chunk"
            sys.stderr.write(f"=== {owner} {call.file} {label} (exit {code}) ===\n")
            sys.stderr.write(log.read_text(encoding="utf-8-sig", errors="replace"))
            sys.stderr.flush()
        # Host files hold per-OS platforms() pairs; see required_outcome.
        counts, problems = required_outcome(
            code, result, PurePosixPath(call.file).stem, platform_skips=call.repository is None
        )
        outcome: dict[str, object] = {"status": "failed" if problems else "passed"}
        if problems:
            outcome["reason"] = "; ".join(problems)
        return {
            **record, "argv": argv, "junit": str(result), "log": str(log),
            "exit": code, "results": counts, **outcome,
        }

    def order(call: SuiteCall) -> tuple[int, int]:
        # The runner's test count underestimates real audio decoding and vault
        # setup. Run them just after the chunks so neither ends the run alone.
        source = root / call.file if call.repository is None else (
            staged_suites[call.repository][1] / call.file
        )
        tests = source.read_text(encoding="utf-8-sig").count("def test_")
        costly = (call.repository, call.file) in {
            ("hermes-parakeet-transcription", "tests/test_parakeet.py"),
            ("hermes-browser-credentials", "tests/test_browser_credentials.py"),
        }
        return (-(call.chunk[1] if call.chunk else int(costly)), -tests)

    calls = sorted(labels, key=order)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        started = {call: pool.submit(invoke, call) for call in calls}
        finished = {call: started[call].result() for call in calls}
    for name, (plugin, staged, files) in staged_suites.items():
        invocations = [finished[call] for call in calls if call.repository == name]
        report: dict[str, object] = {"status": "passed", "invocations": invocations}
        if not files:
            report.update(status="failed", reason="no owned test suite")
        elif any(item["status"] != "passed" for item in invocations):
            report["status"] = "failed"
        chunked: dict[str, object] = {}
        for filename in (f for f in files if f in plan.plugins.get(name, {})):
            merged, problems = chunk_outcome(
                [finished[call] for call in calls if call[:2] == (name, filename)]
            )
            chunked[filename] = {"results": merged, **({"reason": "; ".join(problems)} if problems else {})}
            if problems:
                report.update(status="failed", reason=f"{filename}: " + "; ".join(problems))
        if chunked:
            report["chunks"] = chunked
        if stage_changed(plugin, staged):
            report.update(status="failed", reason="staged plugin bytes changed during tests")
        release(staged)
        results[name] = report
    host = {
        filename: [finished[call] for call in calls if call[:2] == (None, filename)]
        for filename in plan.host
    }
    return dict(sorted(results.items())), host


def host_outcome(
    root: Path, selectors: list[str], files: list[str], planned: dict[str, int], code: int,
    junit: Path | None, chunks: dict[str, list[dict[str, object]]],
) -> tuple[dict[str, dict[str, object]], list[str]]:
    """Per-file host results. Exactly the runner-selected files must each leave one result,
    from the host runner call or, for a planned file, from all of its chunk calls.

    `files` is the selection taken before any test started, and it alone decides which
    results are required: a file that moves or vanishes during testing keeps its verdict,
    and the changed selection fails the run."""
    problems = [f"runner exit {code}"] if code else []
    if junit is None:
        return {}, problems
    if not files:
        problems.append("no host test files selected")
    if (now := host_files(root, selectors)) != files:
        problems.append(
            "host test files changed during tests: " + repr(sorted(set(files) ^ set(now)))
        )
    if set(chunks) != set(planned):
        problems.append(
            "host chunk calls do not match the plan: " + repr(sorted(set(chunks) ^ set(planned)))
        )
    expected = {host_junit_name(name) for name in files if name not in planned}
    if unexpected := sorted({p.name for p in junit.iterdir()} - expected):
        problems.append("unexpected host JUnit result: " + repr(unexpected))
    results: dict[str, dict[str, object]] = {}
    for name in files:
        if name in planned:
            calls = chunks.get(name, [])
            counts, found = chunk_outcome(calls)
            results[name] = {"chunks": [call["junit"] for call in calls], **counts}
        else:
            xml = junit / host_junit_name(name)
            counts, found = required_outcome(0, xml, PurePosixPath(name).stem, platform_skips=True)
            results[name] = {"junit": str(xml), **(counts or {})}
        problems.extend(f"{name}: {problem}" for problem in found)
    return results, problems


def run_host_tests(
    root: Path, env: dict[str, str], tests: list[str], selectors: list[str],
    files: list[str], planned: dict[str, int], junit: Path | None, home: Path, *, run: bool,
    pool: Future[SuiteResults] | None,
) -> tuple[dict[str, object], int]:
    """The host half: one canonical runner call under the gate interpreter, attributed
    apart from every plugin suite, plus the chunk calls of planned files that the suite
    pool runs. `files` is the selection taken before either started. `run` is false when
    plugin verification failed."""
    host: dict[str, object] = {
        "argv": ["bash", "scripts/run_tests.sh", "--scratch-directory", env["TMPDIR"], *tests],
        "test_python": env["HERMES_PYTHON"],
        "selectors": selectors,
        "files": files,
        "junit_directory": None if junit is None else str(junit),
    }
    try:
        host["interpreter"] = probe_interpreter(env["HERMES_PYTHON"], home / "host-probe")
    except ValueError as exc:
        host["interpreter"] = {"status": "failed", "reason": str(exc)}
    if run:
        # With every selected file planned, the chunk calls are the whole host half, and
        # a runner call left with no file would fail as an empty selection. An empty
        # selection still makes the runner call, and fails.
        if files and set(files) <= set(planned):
            host["argv"], host_exit = None, 0
        else:
            host_exit = run_tests(root, env, tests)
        chunks = {} if pool is None else pool.result()[1]
        if chunks:
            host["chunks"] = chunks
        results, problems = host_outcome(
            root, selectors, files, planned, host_exit, junit, chunks
        )
    else:
        host_exit, results, problems = 1, {}, ["not run: plugin verification failed"]
    host["exit"] = host_exit
    host["results"] = results
    if "status" in obj(host["interpreter"]):
        problems.insert(0, string(obj(host["interpreter"])["reason"]))
    if problems:
        host.update(status="failed", reason="; ".join(problems))
    elif junit is None:
        # Native runs without --fork-plugins have no caller-owned receipt location.
        host.update(status="not_checked", reason="host JUnit needs --fork-plugins")
    else:
        host["status"] = "passed"
    return host, host_exit


def preflight(root: Path, env: dict[str, str]) -> dict[str, object]:
    # Empty explicit configuration: never discover from the operator's home or enable plugins.
    home = Path(env["HERMES_HOME"])
    home.mkdir()
    (home / "config.yaml").write_text("plugins:\n  enabled: []\n", encoding="utf-8")
    code = """import importlib, importlib.metadata, json, pathlib, shutil, sys
errors=[]
discovery={'status':'passed'}
for name in ('pytest','yaml','dotenv','packaging','openai','httpx','pydantic'):
 try: importlib.import_module(name)
 except ImportError: errors.append('missing package: '+name)
for name in ('hermes_constants','hermes_cli.plugins','tools.registry'):
 try:
  module=importlib.import_module(name)
  if not pathlib.Path(module.__file__).resolve().is_relative_to(pathlib.Path.cwd()): errors.append('non-candidate import: '+name)
 except Exception as exc: errors.append('candidate import failed: '+name+' ('+type(exc).__name__+')')
try:
 from hermes_cli.plugins import PluginManager
 manager=PluginManager()
 manager.discover_and_load()
 manager.unload()
except Exception as exc:
 discovery={'status':'failed','reason':type(exc).__name__}
 errors.append('empty-config discovery failed: '+type(exc).__name__)
executables={name:bool(shutil.which(name)) for name in ('git','bash','claude','ffmpeg')}
validation={
 'empty_config_discovery':discovery,
 'configured_plugins':{'status':'not_checked','reason':'Only disposable empty-config discovery is supported; installed configured plugins are not validated.'},
 'optional_dependencies':{'status':'not_checked','reason':'Selected optional feature dependencies are not validated by the foundation preflight.'},
}
print(json.dumps({'errors':errors,'venv':sys.prefix!=sys.base_prefix,'executables':executables,'validation':validation, 'live_gateway_verified':False}))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=root, env=env, capture_output=True, text=True, check=False
    )
    if result.returncode:
        return {"errors": ["preflight subprocess failed"], "exit": result.returncode}
    try:
        return obj(json.loads(result.stdout))
    except ValueError:
        return {"errors": ["preflight output is not valid JSON"]}


def selected_preflight(
    candidate: Path,
    root: Path,
    manifest: Path,
    config: Path,
    env: dict[str, str],
) -> dict[str, object]:
    before = verify_plugins(root, manifest, probe=False)
    failed: dict[str, object] = {
        "configured_plugins": {
            "status": "failed",
            "reason": "external validation failed",
        },
        "optional_dependencies": {
            "status": "not_checked",
            "reason": "external validation failed",
        },
        "provenance": before,
    }
    if before["status"] != "passed":
        return failed
    try:
        settings = decode(regular_path(config.parent, config.name).read_bytes())
        if set(settings) != {"plugins"}:
            raise ValueError("selected config permits only plugins")
        plugin_config = obj(settings["plugins"])
        if set(plugin_config) - {"enabled", "entries"}:
            raise ValueError("unsupported selected plugin config")
        selected = strings(plugin_config["enabled"])
        if not selected:
            raise ValueError("selected config must name plugins")
        declared = external_record(root)
        verified = obj(before["plugins"])
        if set(selected) - declared.keys():
            raise ValueError("selected plugin lacks reviewed receipt")
        entries = obj(plugin_config.get("entries", {}))
        if set(entries) - set(selected):
            raise ValueError("unselected config entries")

        def nonsecret(value: object) -> None:
            if isinstance(value, dict):
                for key, child in obj(value).items():
                    if re.search(
                        r"credential|password|secret|token|api.?key", key, re.IGNORECASE
                    ):
                        raise ValueError(
                            "credential-shaped selected config is forbidden"
                        )
                    nonsecret(child)
            elif isinstance(value, list):
                for child in value:
                    nonsecret(child)

        nonsecret(entries)
        home = Path(env["HERMES_HOME"])
        home.mkdir(parents=True, exist_ok=False)
        (home / "config.yaml").write_text(json.dumps(settings), encoding="utf-8")
        # Only declared bytes enter the disposable discovery directory. Never add
        # a plugin checkout to sys.path or load its pytest/conftest modules.
        for name in selected:
            stage_plugin(obj(verified[name]), home / "plugins" / name)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.fork_discovery",
                json.dumps({name: declared[name] for name in selected}),
                str(home),
            ],
            cwd=candidate,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode:
            raise ValueError(
                "selected native preflight subprocess failed: " + str(result.returncode)
            )
        report = decode(result.stdout.encode())
        after = verify_plugins(root, manifest, probe=False)
        if after != before:
            raise ValueError("external provenance changed during discovery")
        for name in selected:
            if stage_changed(obj(verified[name]), home / "plugins" / name):
                raise ValueError("staged discovery bytes changed")
        report["provenance"] = before
        return report
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        failed["configured_plugins"] = {"status": "failed", "reason": str(exc)}
        return failed


class Options(argparse.Namespace):
    command: str
    root: Path
    reviewed_ref: str
    fork_plugins: Path | None = None
    fork_resource_root: Path | None = None
    fork_receipt_directory: Path | None = None
    fork_plugin_config: Path | None = None
    test_workers: int | None = None
    test_file_retries: int | None = None
    test_file_timeout: float | None = None


def resolve_plugins(args: Options, root: Path) -> tuple[dict[str, object], Path | None]:
    """Verify every pinned repository and the caller's evidence location."""
    if args.fork_plugins is None:
        return {"status": "not_checked", "reason": "No plugin manifest supplied"}, None
    external = verify_plugins(root, args.fork_plugins)
    if external["status"] != "passed" or args.fork_receipt_directory is None:
        return external, None
    checkouts = [Path(string(obj(item)["checkout"])) for item in obj(external["plugins"]).values()]
    try:
        receipts = receipt_directory(args.fork_receipt_directory, root, checkouts)
    except ValueError as exc:
        return {"status": "failed", "reason": str(exc), "plugins": external["plugins"]}, None
    return external, receipts


def check_after_tests(root: Path, args: Options, report: dict[str, object]) -> None:
    """Every verified source is rechecked after all children; tampering fails release."""
    before = obj(report["external"])
    if args.fork_plugins is None or before["status"] != "passed":
        return
    after = verify_plugins(root, args.fork_plugins, probe=False)
    report["external_after"] = after
    for name, plugin in obj(before["plugins"]).items():
        changed = obj(after.get("plugins", {})).get(name)
        if changed is None or source_view(changed) != source_view(plugin):
            report["structural_ok"] = False
            strings(report["errors"]).append("plugin bytes changed during tests: " + name)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["foundation", "release", "inventory"])
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parents[1]
    )
    parser.add_argument("--reviewed-ref", required=True)
    parser.add_argument("--fork-plugins", type=Path)
    parser.add_argument("--fork-resource-root", type=Path)
    parser.add_argument("--fork-receipt-directory", type=Path)
    parser.add_argument("--fork-plugin-config", type=Path)
    parser.add_argument("--test-workers", type=worker_count)
    parser.add_argument("--test-file-retries", type=retry_count)
    parser.add_argument("--test-file-timeout", type=file_timeout)
    args = parser.parse_args(namespace=Options())
    controls = runner_controls(
        args.test_workers, args.test_file_retries, args.test_file_timeout
    )
    if controls and args.command == "inventory":
        parser.error("test execution controls apply to foundation and release only")
    root = args.root.resolve()
    if args.command == "inventory":
        generate_inventory(root)
        return 0
    if args.fork_plugins is not None and args.fork_receipt_directory is None:
        parser.error("plugin manifest requires a disposable receipt directory")
    if args.fork_plugins is None and any((
        args.fork_resource_root,
        args.fork_receipt_directory,
        args.fork_plugin_config,
    )):
        parser.error("plugin options require --fork-plugins")
    report = verify_structure(root, args.reviewed_ref)
    # Requested values only; the runner's own output remains the evidence of what ran.
    report["requested_test_controls"] = {
        "workers": args.test_workers,
        "file_retries": args.test_file_retries,
        "file_timeout": args.test_file_timeout,
    }
    supplied = args.fork_plugins is not None
    external, receipts = resolve_plugins(args, root)
    report["external"] = external
    ledger = load(root, "ledger.json")
    requirements = records(load(root, "requirements.json")["requirements"])
    owned = external_owners(root) if "external" in ledger else set()
    implemented_external = {
        key
        for key, item in records(ledger["requirements"]).items()
        if item["status"] == "implemented"
        and (requirements[key]["mode"] == "plugin" or key in owned)
    }
    covered_external = owned if external["status"] == "passed" else set()
    missing_external = implemented_external - covered_external
    if external["status"] == "failed" or missing_external:
        report["structural_ok"] = False
        strings(report["errors"]).append(
            "external ownership evidence required or invalid: "
            + repr(sorted(missing_external))
        )
    with tempfile.TemporaryDirectory(prefix="fork-verify-") as temporary:
        home = Path(temporary).resolve(strict=True)
        env = isolated_env(home)
        report["preflight"] = preflight(root, env)
        passed = external["status"] == "passed" and receipts is not None
        if passed and args.fork_plugins is not None and args.fork_plugin_config:
            selected = selected_preflight(
                root,
                root,
                args.fork_plugins,
                args.fork_plugin_config,
                isolated_env(home / "selected"),
            )
            covered = {
                string(external_record(root)[name]["requirement"])
                for name in strings(
                    obj(selected["configured_plugins"]).get("selected", [])
                )
            }
            needed = {
                key
                for key, requirement in requirements.items()
                if requirement["mode"] == "plugin"
            }
            if needed - covered:
                for name in ("configured_plugins", "optional_dependencies"):
                    validation = obj(selected[name])
                    if validation["status"] == "passed":
                        validation["status"] = "incomplete"
                        validation["reason"] = (
                            "Selected subset does not cover every plugin requirement"
                        )
                        validation["missing_requirements"] = sorted(needed - covered)
            obj(obj(report["preflight"])["validation"]).update(selected)
        selectors = strings(report["test_paths"])
        junit = (
            Path(tempfile.mkdtemp(prefix="host-junit-", dir=receipts))
            if passed and args.fork_plugins is not None and receipts is not None
            else None
        )
        extra = (
            external_test_options(args.fork_plugins, args.fork_resource_root, receipts, junit)
            if junit is not None and args.fork_plugins is not None and receipts is not None
            else []
        )
        # Frozen before either the host runner or the suite pool starts; see host_outcome.
        files = host_files(root, selectors)
        plan = (
            selected_chunks(root, files, obj(external["plugins"]), report)
            if junit is not None else ChunkPlan({}, {})
        )
        # A planned file runs only as its chunk calls; the runner drops --ignore'd files.
        tests = [*selectors, *controls, *extra, *(f"--ignore={name}" for name in plan.host)]
        with ThreadPoolExecutor(max_workers=1) as background:
            # The suite pool shares no writable state with the host runner call: it has
            # its own staged trees, homes, scratch roots and evidence directories. So it
            # runs beside the host runner instead of after it.
            suite_pool = (
                background.submit(
                    run_suites, root, obj(external["plugins"]), plan, args.fork_plugins,
                    args.fork_resource_root, receipts, home / "plugin-suites", controls,
                    suite_workers(args.test_workers),
                )
                if passed and args.fork_plugins is not None and receipts is not None
                else None
            )
            host, host_exit = run_host_tests(
                root, env, tests, selectors, files, plan.host, junit, home,
                run=external["status"] != "failed", pool=suite_pool,
            )
            suites = None if suite_pool is None else suite_pool.result()[0]
        report["host_tests"] = host
        report["host_test_exit"] = host_exit
        report["test_exit"] = host_exit
        if host_exit == 0 and host["status"] == "failed":
            report["test_exit"] = 1
        if suites is not None:
            report["plugin_tests"] = suites
            if report["test_exit"] == 0 and any(
                item["status"] != "passed" for item in suites.values()
            ):
                report["test_exit"] = 1
        check_after_tests(root, args, report)
    machine = obj(report["preflight"])
    ready = (
        bool(report["structural_ok"])
        and not report["pending"]
        and report["test_exit"] == 0
        and not machine.get("errors")
        and machine.get("venv") is True
        and all(obj(machine.get("executables", {})).values())
        and all(
            obj(obj(machine.get("validation", {})).get(name, {})).get("status")
            == "passed"
            for name in (
                "empty_config_discovery",
                "configured_plugins",
                "optional_dependencies",
            )
        )
        and (not implemented_external or supplied)
    )
    report["release_ready"] = ready
    report["status"] = "release ready" if ready else "NOT release ready"
    print(json.dumps(report, sort_keys=True))
    return (
        0
        if (
            ready
            if args.command == "release"
            else report["structural_ok"] and report["test_exit"] == 0
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
