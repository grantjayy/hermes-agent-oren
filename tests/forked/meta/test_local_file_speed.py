# FORK-FILE local-file-speed
"""Behavioral coverage for the bounded local ripgrep owner.

POSIX-only behaviour (argv ripgrep, native reads, child lifecycle) is exercised through shared
``_exercise_*`` bodies with separate ``macos_only`` and ``linux_only`` entrypoints; the Windows
host keeps the inherited shell path and has its own ``windows_only`` test.
"""

from __future__ import annotations

import importlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from typing import IO, Callable, Sequence

import pytest

from terminal_backends.environment_output import ProcessHandle
from terminal_backends.local import LocalEnvironment
from tools.builtin.files.tool import _get_file_ops, clear_file_ops_cache
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.models import ExecuteResult
from tools.registry import registry
from tools.terminal_tool import (
    _active_environments,
    clear_task_env_overrides,
    register_task_env_overrides,
)


class _RecordingLocalEnvironment(LocalEnvironment):
    """Real local environment that records every shell command it runs."""

    def __init__(self, cwd: str) -> None:
        self.commands: list[str] = []
        super().__init__(cwd=cwd)

    def execute(
        self,
        command: str,
        cwd: str = "",
        *,
        timeout: int | None = None,
        stdin_data: str | None = None,
        rewrite_compound_background: bool = True,
        bounded_capture: bool = False,
        yield_handler: Callable[[ProcessHandle, str], dict] | None = None,
    ) -> dict:
        self.commands.append(command)
        return super().execute(
            command,
            cwd,
            timeout=timeout,
            stdin_data=stdin_data,
            rewrite_compound_background=rewrite_compound_background,
            bounded_capture=bounded_capture,
            yield_handler=yield_handler,
        )


def _dispatch_text(name: str, args: dict[str, object], task_id: str) -> str:
    raw = registry.dispatch(name, args, task_id=task_id)
    assert isinstance(raw, str), raw
    return raw


def _json_payload(text: str) -> dict[str, object]:
    payload = json.loads(text)
    assert isinstance(payload, dict), payload
    return payload


def _dispatch_json(
    name: str, args: dict[str, object], task_id: str
) -> dict[str, object]:
    return _json_payload(_dispatch_text(name, args, task_id))


def _text(value: object) -> str:
    assert isinstance(value, str), value
    return value


def _count(value: object) -> int:
    assert isinstance(value, int), value
    return value


def _string_list(value: object) -> list[str]:
    assert isinstance(value, list), value
    return [_text(item) for item in value]


def _object_dict(value: object) -> dict[str, object]:
    assert isinstance(value, dict), value
    return {_text(key): item for key, item in value.items()}


def _match_contents(payload: dict[str, object]) -> list[str]:
    matches = payload["matches"]
    assert isinstance(matches, list), matches
    return [_text(_object_dict(match)["content"]) for match in matches]


def _match_entries(payload: dict[str, object]) -> list[tuple[str, int, str]]:
    matches = payload["matches"]
    assert isinstance(matches, list), matches
    entries: list[tuple[str, int, str]] = []
    for match in matches:
        entry = _object_dict(match)
        entries.append((
            _text(entry["path"]),
            _count(entry["line"]),
            _text(entry["content"]),
        ))
    return entries


def _page_contents(payload: dict[str, object]) -> list[str]:
    """Match contents in delivery order from either public shape: the verbose
    ``matches`` array or the densified path-grouped ``matches_text`` block."""
    if "matches" in payload:
        return _match_contents(payload)
    if "matches_text" not in payload:
        return []
    return [
        row[2:].split(": ", 1)[1]
        for row in _text(payload["matches_text"]).split("\n")
        if row.startswith("  ")
    ]


_CONTINUATION_RE = re.compile(
    r"Results truncated\. Use offset=(\d+) to see more, "
    r"or narrow with a more specific pattern or file_glob\."
)


def _split_continuation(payload: str) -> tuple[dict[str, object], int | None]:
    """Registry text -> (JSON body, advertised continuation offset or None).

    The continuation rides in the body's ``_hint`` field: nothing is appended
    after the JSON (#90322), and the retired ``[Hint: ...]`` presentation wrapper
    must never reach a structured field.  An absent ``_hint`` is the page saying
    no offset can continue it.
    """
    assert "[Hint:" not in payload, payload
    body = _json_payload(payload)
    if "_hint" not in body:
        return body, None
    trailer = _CONTINUATION_RE.fullmatch(_text(body["_hint"]))
    assert trailer is not None, body["_hint"]
    return body, int(trailer.group(1))


def _walk_pages(
    args: dict[str, object], task_id: str, start: int = 0
) -> list[tuple[dict[str, object], int | None]]:
    """Follow the advertised continuation from ``start`` until a page stops
    advertising one; every page is dispatched through the real registry."""
    pages: list[tuple[dict[str, object], int | None]] = []
    offset: int | None = start
    while offset is not None:
        pages.append(
            _split_continuation(
                _dispatch_text("search_files", {**args, "offset": offset}, task_id)
            )
        )
        assert len(pages) <= 12, pages
        offset = pages[-1][1]
    return pages


@pytest.fixture
def local_owner(tmp_path: Path):
    try:
        module = importlib.import_module("tools.file_operations_local")
    except ModuleNotFoundError:
        pytest.fail("local owner missing")
    env = _RecordingLocalEnvironment(cwd=str(tmp_path))
    task_id = "local-file-speed-test"
    register_task_env_overrides(
        task_id, {"env_type": "local", "cwd": str(tmp_path), "docker_image": "fixture"}
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    try:
        owner = _get_file_ops(task_id)
        assert owner.env is env
        assert owner.env.cwd == str(tmp_path)
        yield owner, env, module
    finally:
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


def _exercise_registered_path_has_no_steady_state_shell(tmp_path: Path) -> None:
    (tmp_path / "needle.py").write_text("local-search-test-needle\n", encoding="utf-8")
    task_id = "local-file-speed-registered"
    env = _RecordingLocalEnvironment(cwd=str(tmp_path))
    register_task_env_overrides(
        task_id,
        {"env_type": "local", "cwd": str(tmp_path), "docker_image": "benchmark"},
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    args: dict[str, object] = {
        "pattern": "local-search-test-needle",
        "path": str(tmp_path),
    }
    try:
        assert _get_file_ops(task_id).env is env
        assert _dispatch_json("search_files", args, task_id)["total_count"] == 1
        before = len(env.commands)
        assert _dispatch_json("search_files", args, task_id)["total_count"] == 1
        assert len(env.commands) == before
    finally:
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


@pytest.mark.platforms("macos")
def test_registered_path_has_no_steady_state_shell_macos(tmp_path: Path) -> None:
    _exercise_registered_path_has_no_steady_state_shell(tmp_path)


@pytest.mark.platforms("linux")
def test_registered_path_has_no_steady_state_shell_linux(tmp_path: Path) -> None:
    _exercise_registered_path_has_no_steady_state_shell(tmp_path)


def _exercise_registered_path_bootstraps_once_then_avoids_shells(
    tmp_path: Path,
) -> None:
    (tmp_path / "needle.py").write_text(
        "alpha\nneedle\nneedle-two\nomega\n", encoding="utf-8"
    )
    (tmp_path / "other file.txt ").write_text("needle\n", encoding="utf-8")
    task_id = "local-file-speed-bootstrap-matrix"
    env = _RecordingLocalEnvironment(cwd=str(tmp_path))
    register_task_env_overrides(
        task_id, {"env_type": "local", "cwd": str(tmp_path), "docker_image": "matrix"}
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    from tools.builtin.files import tool as file_tools

    assert task_id not in file_tools._file_ops_cache
    calls = env.commands
    try:
        owner = _get_file_ops(task_id)
        assert owner.env is env
        assert owner.__class__.__name__ == "LocalFileOperations"
        warm_content = _dispatch_json(
            "search_files",
            {"pattern": "needle", "path": str(tmp_path), "output_mode": "content"},
            task_id,
        )
        warm_modified = _dispatch_json(
            "search_files",
            {
                "pattern": "*.py",
                "path": str(tmp_path),
                "target": "files",
                "order": "modified",
            },
            task_id,
        )
        assert warm_content["total_count"] == 3
        assert warm_modified["files"] == [str(tmp_path / "needle.py")]
        resolver_calls = [
            command for command in calls if command.startswith("command -v rg")
        ]
        version_calls = [command for command in calls if command.endswith(" --version")]
        assert len(resolver_calls) == 1
        assert len(version_calls) == 1
        assert resolver_calls[0] == "command -v rg 2>/dev/null"
        assert version_calls[0].split()[0].strip("'").endswith("/rg")
        bootstrap_count = len(calls)

        read = _dispatch_json(
            "read_file", {"path": str(tmp_path / "needle.py")}, task_id
        )
        content = _dispatch_json(
            "search_files", {"pattern": "needle-two", "path": str(tmp_path)}, task_id
        )
        files_only = _dispatch_json(
            "search_files",
            {"pattern": "needle", "path": str(tmp_path), "output_mode": "files_only"},
            task_id,
        )
        count = _dispatch_json(
            "search_files",
            {"pattern": "needle", "path": str(tmp_path), "output_mode": "count"},
            task_id,
        )
        context = _dispatch_json(
            "search_files",
            {"pattern": "needle-two", "path": str(tmp_path), "context": 1},
            task_id,
        )
        discovery = _dispatch_json(
            "search_files",
            {"pattern": "*.py", "path": str(tmp_path), "target": "files"},
            task_id,
        )
        modified = _dispatch_json(
            "search_files",
            {
                "pattern": "*.py",
                "path": str(tmp_path),
                "target": "files",
                "order": "modified",
            },
            task_id,
        )
        zero = _dispatch_json(
            "search_files", {"pattern": "absent-needle", "path": str(tmp_path)}, task_id
        )

        assert "needle-two" in _text(read["content"])
        assert content["total_count"] == 1
        assert set(_string_list(files_only["files"])) == {
            str(tmp_path / "needle.py"),
            str(tmp_path / "other file.txt "),
        }
        assert count["counts"] == {
            str(tmp_path / "needle.py"): 2,
            str(tmp_path / "other file.txt "): 1,
        }
        assert context["total_count"] == 3
        assert _match_contents(context) == ["needle", "needle-two", "omega"]
        assert discovery["files"] == [str(tmp_path / "needle.py")]
        assert modified["files"] == [str(tmp_path / "needle.py")]
        assert zero["total_count"] == 0
        assert zero.get("matches", []) == []
        assert len(calls) == bootstrap_count
    finally:
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


@pytest.mark.platforms("macos")
def test_registered_path_bootstraps_once_then_avoids_shells_macos(
    tmp_path: Path,
) -> None:
    _exercise_registered_path_bootstraps_once_then_avoids_shells(tmp_path)


@pytest.mark.platforms("linux")
def test_registered_path_bootstraps_once_then_avoids_shells_linux(
    tmp_path: Path,
) -> None:
    _exercise_registered_path_bootstraps_once_then_avoids_shells(tmp_path)


def test_registry_json_matches_shell_owner_for_deterministic_fixture(tmp_path: Path):
    (tmp_path / "one.py").write_text("needle first\nneedle second\n", encoding="utf-8")
    (tmp_path / "two.py").write_text("other\n", encoding="utf-8")
    os.utime(tmp_path / "one.py", (1, 1))
    os.utime(tmp_path / "two.py", (2, 2))
    task_id = "local-file-speed-registry-parity"
    env = LocalEnvironment(cwd=str(tmp_path))
    register_task_env_overrides(
        task_id, {"env_type": "local", "cwd": str(tmp_path), "docker_image": "parity"}
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    from tools.builtin.files import tool as file_tools

    cache_was_present = task_id in file_tools._file_ops_cache
    prior_cache = file_tools._file_ops_cache.get(task_id)
    cases: tuple[dict[str, object], ...] = (
        {"pattern": "needle", "path": ".", "limit": 1, "offset": 0},
        {"pattern": "needle", "path": ".", "limit": 1, "offset": 1},
        {"pattern": "needle", "path": ".", "limit": 2, "offset": 0},
        {"pattern": "needle", "path": ".", "limit": 5, "offset": 0},
        {
            "pattern": "*.py",
            "path": ".",
            "target": "files",
            "order": "modified",
            "limit": 1,
            "offset": 0,
        },
        {"pattern": "needle", "path": ".", "output_mode": "count"},
        {"pattern": "needle", "path": ".", "output_mode": "files_only"},
        {"pattern": "needle second", "path": ".", "context": 1},
        {"pattern": "needle", "path": ".", "output_mode": "count", "offset": 1},
        {"pattern": "needle", "path": ".", "output_mode": "files_only", "offset": 1},
        {
            "pattern": "*.py",
            "path": ".",
            "target": "files",
            "order": "modified",
            "limit": 1,
            "offset": 1,
        },
    )

    def payload_json(payload: str) -> dict[str, object]:
        return _json_payload(payload.partition("\n\n[Hint:")[0])

    try:
        selected = _get_file_ops(task_id)
        assert selected.env is env
        assert selected.__class__.__name__ == "LocalFileOperations"
        native_payloads = [
            _dispatch_text("search_files", args, task_id) for args in cases
        ]
        decoded = [payload_json(payload) for payload in native_payloads]
        assert decoded[0]["total_count"] == 2
        assert decoded[0]["truncated"] is True
        assert decoded[0]["total_count_is_lower_bound"] is True
        assert _match_contents(decoded[0]) == ["needle first"]
        assert _match_contents(decoded[1])[0] == "needle second"
        assert decoded[2].get("truncated") is None
        assert _text(decoded[2]["complete"]).startswith("Complete: 2 result rows in 1 files")
        assert decoded[3]["total_count"] == 2
        assert decoded[4]["truncated"] is True
        assert decoded[4]["total_count_is_lower_bound"] is True
        assert decoded[4]["files"] == ["./two.py"]
        assert decoded[5]["counts"] == {"./one.py": 2}
        assert decoded[6]["files"] == ["./one.py"]
        assert _match_contents(decoded[7]) == ["needle first", "needle second"]
        # Count and files-only results both page past the offset.
        assert decoded[8]["total_count"] == 2
        assert "counts" not in decoded[8]
        assert decoded[9]["total_count"] == 1
        assert "files" not in decoded[9]
        assert decoded[10]["files"] == ["./one.py"]
        assert decoded[10]["total_count"] == 2
        assert decoded[10].get("truncated") is None

        file_tools._file_ops_cache[task_id] = ShellFileOperations(env)
        shell_payloads = [
            _dispatch_text("search_files", args, task_id) for args in cases
        ]
        assert native_payloads == shell_payloads
    finally:
        if cache_was_present:
            file_tools._file_ops_cache[task_id] = prior_cache
        else:
            file_tools._file_ops_cache.pop(task_id, None)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


def _exercise_byte_budget_keeps_only_complete_records(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, _module = local_owner
    # The record bytes include the search root as written, so the budget is derived
    # from each fixture's own encoded records rather than from the host's tmp_path.
    for relative_root in ("r", "long-" + "x" * 195):
        root = tmp_path / relative_root
        root.mkdir()
        records = root / "records.txt"
        records.write_text("needle-one\nneedle-two\n", encoding="utf-8")
        first = f"{relative_root}/records.txt:1:needle-one\n".encode()
        second = f"{relative_root}/records.txt:2:needle-two\n".encode()
        budget = len(first) + len(second) - 1
        monkeypatch.setattr("tools.file_operations_local.get_max_bytes", lambda: budget)
        result = owner.search("needle", path=relative_root)
        assert result.truncated is True
        # The refused second record is raw bytes the budget could not hold, not a
        # classified result: the flagged lower bound counts only what was parsed.
        assert result.total_count == 1
        assert len(result.matches) == 1
        assert result.matches[0].content == "needle-one"
        assert result.matches[0].path == f"{relative_root}/records.txt"
        assert result.to_dict()["total_count_is_lower_bound"] is True


@pytest.mark.platforms("macos")
def test_byte_budget_keeps_only_complete_records_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_byte_budget_keeps_only_complete_records(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_byte_budget_keeps_only_complete_records_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_byte_budget_keeps_only_complete_records(
        local_owner, tmp_path, monkeypatch
    )


def _budget_for(*records: bytes) -> int:
    return sum(len(record) for record in records)


def _exercise_capped_content_pages_continue_exactly_once(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _owner, _env, _module = local_owner
    wide = tmp_path / "wide.txt"
    lines = [f"needle-{index} " + "x" * 120 for index in range(1, 6)]
    wide.write_text("\n".join(lines) + "\n", encoding="utf-8")
    records = [
        f"{wide}:{index}:{line}\n".encode() for index, line in enumerate(lines, start=1)
    ]
    monkeypatch.setattr(
        "tools.file_operations_local.get_max_bytes",
        lambda: _budget_for(records[0], records[1]),
    )
    args: dict[str, object] = {"pattern": "needle", "path": str(tmp_path)}
    pages = _walk_pages(args, "local-file-speed-test")
    contents = [_page_contents(page) for page, _next in pages]
    assert [len(content) for content in contents] == [2, 2, 1]
    assert [next_offset for _page, next_offset in pages] == [2, 4, None]
    # Lower bound = records skipped ahead of the offset + results classified on
    # the page; a record the budget refused is never counted.
    assert [page["total_count"] for page, _next in pages] == [2, 4, 5]
    assert [page.get("truncated") for page, _next in pages] == [True, True, None]
    assert [line for content in contents for line in content] == lines
    # A nonzero start skips records without spending the budget on them.
    resumed, continuation = _split_continuation(
        _dispatch_text("search_files", {**args, "offset": 1}, "local-file-speed-test")
    )
    assert _page_contents(resumed) == lines[1:3]
    assert continuation == 3
    assert resumed["total_count"] == 3


@pytest.mark.platforms("macos")
def test_capped_content_pages_continue_exactly_once_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_capped_content_pages_continue_exactly_once(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_capped_content_pages_continue_exactly_once_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_capped_content_pages_continue_exactly_once(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_default_budget_wide_rows_page_without_skipping(
    local_owner, tmp_path: Path
) -> None:
    # Reviewer A probe P9 replayed: 60 rows near ripgrep's 2000-column preview bound
    # exceed the default output budget, so a page must be short yet continue exactly
    # after the rows it delivered (upstream advertised offset=50 after 24 rows).
    _owner, _env, _module = local_owner
    wide = tmp_path / "bundle.js"
    lines = [f"needle-{index:02d} " + "y" * 1900 for index in range(1, 61)]
    wide.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Upstream reserves the last three columns of a cut preview for its ellipsis.
    expected = [line[:497] + "..." for line in lines]
    pages = _walk_pages(
        {"pattern": "needle", "path": str(tmp_path), "limit": 50},
        "local-file-speed-test",
    )
    contents = [_page_contents(page) for page, _next in pages]
    assert len(pages) >= 2
    assert 0 < len(contents[0]) < 50
    offset = 0
    for content, (page, next_offset) in zip(contents, pages, strict=True):
        assert content
        if next_offset is not None:
            assert page["truncated"] is True
            assert next_offset == offset + len(content)
        offset += len(content)
    assert [line for content in contents for line in content] == expected


@pytest.mark.platforms("macos")
def test_default_budget_wide_rows_page_without_skipping_macos(
    local_owner, tmp_path: Path
) -> None:
    _exercise_default_budget_wide_rows_page_without_skipping(local_owner, tmp_path)


@pytest.mark.platforms("linux")
def test_default_budget_wide_rows_page_without_skipping_linux(
    local_owner, tmp_path: Path
) -> None:
    _exercise_default_budget_wide_rows_page_without_skipping(local_owner, tmp_path)


def _exercise_capped_context_pages_match_shell_entries(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    # Context entries and match entries page together and "--" separators are
    # never counted as rows; the oracle is the shell owner's unpaged result.
    _owner, env, _module = local_owner
    fixture = tmp_path / "ctx.txt"
    lines = ["pad-a", "needle-1", "pad-b", "pad-c", "pad-d", "needle-2", "pad-e"]
    fixture.write_text("\n".join(lines) + "\n", encoding="utf-8")
    full = ShellFileOperations(env).search(
        "needle", path=str(tmp_path), context=1, limit=100
    )
    expected = [(m.path, m.line_number, m.content) for m in full.matches]
    assert len(expected) == 6
    record = f"{fixture}:1:needle-1\n".encode()
    monkeypatch.setattr(
        "tools.file_operations_local.get_max_bytes",
        lambda: _budget_for(record, record, record) + 1,
    )
    pages = _walk_pages(
        {"pattern": "needle", "path": str(tmp_path), "context": 1},
        "local-file-speed-test",
    )
    entries = [_match_entries(page) for page, _next in pages]
    assert [len(page_entries) for page_entries in entries] == [3, 3]
    assert [next_offset for _page, next_offset in pages] == [3, None]
    assert [entry for page_entries in entries for entry in page_entries] == expected


@pytest.mark.platforms("macos")
def test_capped_context_pages_match_shell_entries_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_capped_context_pages_match_shell_entries(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_capped_context_pages_match_shell_entries_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_capped_context_pages_match_shell_entries(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_capped_modified_file_pages_continue_exactly_once(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    # Exact modification order is the one deterministic multi-file listing.
    _owner, _env, _module = local_owner
    names = [f"entry-{index}-" + "n" * 40 + ".py" for index in range(1, 6)]
    for stamp, name in enumerate(names, start=1):
        target = tmp_path / name
        target.write_text("x\n", encoding="utf-8")
        os.utime(target, (stamp, stamp))
    newest_first = [str(tmp_path / name) for name in reversed(names)]
    monkeypatch.setattr(
        "tools.file_operations_local.get_max_bytes",
        lambda: _budget_for(f"{newest_first[0]}\n".encode()) * 2,
    )
    args: dict[str, object] = {
        "pattern": "*.py",
        "path": str(tmp_path),
        "target": "files",
        "order": "modified",
    }
    pages = _walk_pages(args, "local-file-speed-test")
    listed = [_string_list(page["files"]) for page, _next in pages]
    assert [len(files) for files in listed] == [2, 2, 1]
    assert [next_offset for _page, next_offset in pages] == [2, 4, None]
    assert [page["total_count"] for page, _next in pages] == [2, 4, 5]
    assert [name for files in listed for name in files] == newest_first
    resumed, continuation = _split_continuation(
        _dispatch_text("search_files", {**args, "offset": 3}, "local-file-speed-test")
    )
    assert _string_list(resumed["files"]) == newest_first[3:5]
    assert continuation is None
    assert resumed["total_count"] == 5
    assert resumed.get("truncated") is None


@pytest.mark.platforms("macos")
def test_capped_modified_file_pages_continue_exactly_once_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_capped_modified_file_pages_continue_exactly_once(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_capped_modified_file_pages_continue_exactly_once_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_capped_modified_file_pages_continue_exactly_once(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_unrepresentable_record_gives_narrowing_guidance(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _owner, _env, _module = local_owner
    wide = tmp_path / "wide.txt"
    lines = ["needle-1 " + "x" * 80, "needle-2 " + "x" * 80]
    wide.write_text("\n".join(lines) + "\n", encoding="utf-8")
    content_record = f"{wide}:1:{lines[0]}\n".encode()
    listing_record = f"{wide}\n".encode()
    for args, offset, record in (
        ({"pattern": "needle", "path": str(tmp_path)}, 0, content_record),
        ({"pattern": "needle", "path": str(tmp_path)}, 1, content_record),
        (
            {"pattern": "*.txt", "path": str(tmp_path), "target": "files"},
            0,
            listing_record,
        ),
    ):
        monkeypatch.setattr(
            "tools.file_operations_local.get_max_bytes", lambda: len(record) - 1
        )
        page, continuation = _split_continuation(
            _dispatch_text(
                "search_files", {**args, "offset": offset}, "local-file-speed-test"
            )
        )
        assert continuation is None
        assert page.get("matches") is None
        assert page.get("matches_text") is None
        assert page.get("files") is None
        assert page.get("error") is None
        assert page["truncated"] is True
        assert page["total_count_is_lower_bound"] is True
        # The refused record is never held, so it cannot be classified even as a
        # record ahead of the offset: nothing is proven and the flagged lower
        # bound is an honest zero.
        assert page["total_count"] == 0
        guidance = _text(page["warning"])
        assert f"offset {offset}" in guidance
        assert "narrow" in guidance.lower()
        # An incomplete empty page must not trigger the zero-match steering
        # probes, whose "0 exact matches, but ..." text would be misleading here.
        assert "exact matches" not in guidance
        assert "hidden or gitignored" not in guidance
        assert "literal match" not in guidance


@pytest.mark.platforms("macos")
def test_unrepresentable_record_gives_narrowing_guidance_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_unrepresentable_record_gives_narrowing_guidance(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_unrepresentable_record_gives_narrowing_guidance_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_unrepresentable_record_gives_narrowing_guidance(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_read_block_filter_keeps_continuation_exact(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    # Every delivered row here is omitted by the credential filter, so a
    # continuation derived from the visible rows would repeat (offset 0) and the
    # upstream one would skip (offset 50); only the pre-filter count is exact.
    from hermes_constants import get_hermes_home

    _owner, _env, _module = local_owner
    blocked_dir = get_hermes_home() / "mcp-tokens"
    blocked_dir.mkdir(parents=True)
    blocked = blocked_dir / "only.txt"
    lines = [f"needle-token-{index} " + "z" * 60 for index in range(1, 7)]
    blocked.write_text("\n".join(lines) + "\n", encoding="utf-8")
    record = f"{blocked}:1:{lines[0]}\n".encode()
    monkeypatch.setattr(
        "tools.file_operations_local.get_max_bytes", lambda: _budget_for(record) * 4
    )
    pages = _walk_pages(
        {"pattern": "needle-token", "path": str(get_hermes_home())},
        "local-file-speed-test",
    )
    assert [next_offset for _page, next_offset in pages] == [4, None]
    assert [page.get("matches") for page, _next in pages] == [None, None]
    assert [page["total_count"] for page, _next in pages] == [4, 6]
    omitted = [_text(page["_omitted"]) for page, _next in pages]
    assert omitted[0].startswith("4 result(s) omitted")
    assert omitted[1].startswith("2 result(s) omitted")


@pytest.mark.platforms("macos")
def test_read_block_filter_keeps_continuation_exact_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_read_block_filter_keeps_continuation_exact(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_read_block_filter_keeps_continuation_exact_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_read_block_filter_keeps_continuation_exact(
        local_owner, tmp_path, monkeypatch
    )


def _wide_rows(root: Path, name: str, count: int, tag: str) -> list[str]:
    """Rows near ripgrep's 2000-column preview bound; returns the contents the
    parser delivers (500 characters including the truncation marker)."""
    lines = [f"{tag}-{index:02d} " + "w" * 1900 for index in range(count)]
    (root / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [line[:497] + "..." for line in lines]


def _assert_pages_continue_exactly(
    pages: Sequence[tuple[dict[str, object], int | None]], expected: Sequence[str]
) -> None:
    contents = [_page_contents(page) for page, _next in pages]
    offset = 0
    for content, (page, next_offset) in zip(contents, pages, strict=True):
        assert content, page
        if next_offset is not None:
            assert page["truncated"] is True
            assert next_offset == offset + len(content)
        offset += len(content)
    assert [line for content in contents for line in content] == list(expected)


def _exercise_multi_path_recovery_pages_without_skipping(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    # Parent reproduction of A1: the accepted multi-path recovery ("a,b" with an
    # empty second root) merged per-root pages into a plain result and advertised
    # offset=50 after delivering 25 byte-clipped rows, so rows 25-49 vanished
    # from the advertised walk.  The default budget is deliberately kept.
    _owner, _env, _module = local_owner
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    expected = _wide_rows(tmp_path / "a", "wide.txt", 60, "needle")
    task_id = "local-file-speed-test"
    single = _walk_pages({"pattern": "needle", "path": "a", "limit": 50}, task_id)
    assert len(single) >= 2
    assert 0 < len(_page_contents(single[0][0])) < 50
    _assert_pages_continue_exactly(single, expected)
    single_shape = [len(_page_contents(page)) for page, _next in single]
    # Every separator the inherited recovery accepts, including a missing part.
    for path in ("a,b", "a, b", "a b", "a,missing-root"):
        pages = _walk_pages({"pattern": "needle", "path": path, "limit": 50}, task_id)
        _assert_pages_continue_exactly(pages, expected)
        assert [len(_page_contents(page)) for page, _next in pages] == single_shape
        for page, _next in pages:
            assert _text(page["warning"]).startswith("path contained 2 entries")
    # A root that really exists with a comma in its name keeps native precedence:
    # it is searched as one root, never split by the recovery.
    comma_root = tmp_path / "x,y"
    comma_root.mkdir()
    comma_expected = _wide_rows(comma_root, "wide.txt", 60, "comma")
    comma_pages = _walk_pages({"pattern": "comma", "path": "x,y", "limit": 50}, task_id)
    assert len(comma_pages) >= 2
    _assert_pages_continue_exactly(comma_pages, comma_expected)
    assert [page.get("warning") for page, _next in comma_pages] == [None] * len(
        comma_pages
    )
    # Filename target across the recovered roots pages through the one global
    # traversal, so its continuation is exact too.
    names = [f"entry-{index}-" + "n" * 40 + ".py" for index in range(1, 6)]
    for stamp, name in enumerate(names, start=1):
        target = tmp_path / "b" / name
        target.write_text("x\n", encoding="utf-8")
        os.utime(target, (stamp, stamp))
    newest_first = [f"b/{name}" for name in reversed(names)]
    monkeypatch.setattr(
        "tools.file_operations_local.get_max_bytes",
        lambda: _budget_for(f"{newest_first[0]}\n".encode()) * 2,
    )
    file_pages = _walk_pages(
        {"pattern": "*.py", "path": "a,b", "target": "files", "order": "modified"},
        task_id,
    )
    listed = [_string_list(page["files"]) for page, _next in file_pages]
    assert [len(files) for files in listed] == [2, 2, 1]
    assert [next_offset for _page, next_offset in file_pages] == [2, 4, None]
    assert [name for files in listed for name in files] == newest_first


@pytest.mark.platforms("macos")
def test_multi_path_recovery_pages_without_skipping_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_multi_path_recovery_pages_without_skipping(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_multi_path_recovery_pages_without_skipping_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_multi_path_recovery_pages_without_skipping(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_multi_path_recovery_refuses_unsafe_offset(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    # The inherited merge applies one offset to every root and slices the
    # concatenation to ``limit``.  When the roots' delivered rows disagree, no
    # single offset continues every root without skipping or repeating, so the
    # page must say so instead of advertising one.
    _owner, _env, _module = local_owner
    for root in ("a", "c"):
        (tmp_path / root).mkdir()
        (tmp_path / root / "rows.txt").write_text(
            "".join(f"needle-{root}-{index}\n" for index in range(5)),
            encoding="utf-8",
        )
    record = b"a/rows.txt:1:needle-a-0\n"
    monkeypatch.setattr(
        "tools.file_operations_local.get_max_bytes",
        lambda: _budget_for(record, record, record),
    )
    task_id = "local-file-speed-test"
    page, continuation = _split_continuation(
        _dispatch_text(
            "search_files", {"pattern": "needle", "path": "a,c", "limit": 4}, task_id
        )
    )
    assert continuation is None
    assert page["truncated"] is True
    assert page["total_count_is_lower_bound"] is True
    assert _page_contents(page) == [
        "needle-a-0",
        "needle-a-1",
        "needle-a-2",
        "needle-c-0",
    ]
    warning = _text(page["warning"])
    assert warning.startswith("path contained 2 entries; searched 2 that exist")
    assert "one root at a time" in warning
    # Equal per-root progress is representable: the same offset continues both.
    safe, safe_continuation = _split_continuation(
        _dispatch_text(
            "search_files", {"pattern": "needle", "path": "a,c", "limit": 50}, task_id
        )
    )
    assert safe_continuation == 3
    assert "one root at a time" not in _text(safe["warning"])
    assert _page_contents(safe) == [
        "needle-a-0",
        "needle-a-1",
        "needle-a-2",
        "needle-c-0",
        "needle-c-1",
        "needle-c-2",
    ]
    rest, rest_continuation = _split_continuation(
        _dispatch_text(
            "search_files",
            {"pattern": "needle", "path": "a,c", "limit": 50, "offset": 3},
            task_id,
        )
    )
    assert rest_continuation is None
    assert rest.get("truncated") is None
    assert _page_contents(rest) == [
        "needle-a-3",
        "needle-a-4",
        "needle-c-3",
        "needle-c-4",
    ]
    # Count mode: a budget that refuses every count record leaves nothing an
    # offset could widen, so the merged page carries no offset either.
    monkeypatch.setattr("tools.file_operations_local.get_max_bytes", lambda: 4)
    counted, count_continuation = _split_continuation(
        _dispatch_text(
            "search_files",
            {"pattern": "needle", "path": "a,c", "output_mode": "count"},
            task_id,
        )
    )
    assert count_continuation is None
    assert counted["total_count"] == 0
    assert counted["truncated"] is True
    assert counted.get("counts") is None
    assert "one root at a time" in _text(counted["warning"])


@pytest.mark.platforms("macos")
def test_multi_path_recovery_refuses_unsafe_offset_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_multi_path_recovery_refuses_unsafe_offset(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_multi_path_recovery_refuses_unsafe_offset_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_multi_path_recovery_refuses_unsafe_offset(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_refused_fragment_is_never_counted_as_a_result(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    # A BYTE_LIMIT stop proves only that raw bytes exceeded the budget.  A
    # diagnostic fragment (scripted external-process boundary, real runner, real
    # parser, registered handler) is not a match, file or count.
    owner, _env, module = local_owner
    fixture = tmp_path / "fixture.py"
    fixture.write_text("needle\n", encoding="utf-8")
    task_id = "local-file-speed-test"
    # Native ordinary zero hints remain for a complete empty page (real rg).
    ordinary = _dispatch_json(
        "search_files", {"pattern": "NEEDLE", "path": str(tmp_path)}, task_id
    )
    assert ordinary["total_count"] == 0
    assert ordinary.get("truncated") is None
    assert "case-insensitive" in _text(ordinary["warning"])
    fragment = "import sys; sys.stdout.write('rg: ' + 'diagnostic ' * 10000); sys.stdout.flush()"
    counts_then_fragment = "import sys; sys.stdout.write('a.txt:2\\nb.txt:3\\nrg: ' + 'x' * 100); sys.stdout.flush()"
    rg_child = _RecordingPopen([fragment, fragment, fragment, counts_then_fragment])
    monkeypatch.setattr(module.subprocess, "Popen", rg_child)
    monkeypatch.setattr("tools.file_operations_local.get_max_bytes", lambda: 20)
    try:
        # Distinct patterns keep the handler's repeated-search guard (keyed on
        # pattern and path, not output mode) out of the way; the scripted child
        # ignores the pattern.
        for output_mode in ("content", "count", "files_only"):
            spawned_before = len(rg_child.argv)
            page, continuation = _split_continuation(
                _dispatch_text(
                    "search_files",
                    {
                        "pattern": f"needle-{output_mode}",
                        "path": str(tmp_path),
                        "output_mode": output_mode,
                    },
                    task_id,
                )
            )
            # Exactly one child: the zero-match steering probes never ran on an
            # incomplete page.
            assert len(rg_child.argv) == spawned_before + 1
            assert continuation is None
            assert page.get("error") is None
            assert page["total_count"] == 0
            assert page["truncated"] is True
            assert page["total_count_is_lower_bound"] is True
            assert page.get("matches") is None
            assert page.get("files") is None
            assert page.get("counts") is None
            warning = _text(page["warning"])
            assert "output budget was exhausted" in warning
            assert "narrow" in warning.lower()
            assert "exact matches" not in warning
            _assert_reaped(rg_child.spawned[-1], rg_child.counters[-1])
        monkeypatch.setattr(
            "tools.file_operations_local.get_max_bytes",
            lambda: _budget_for(b"a.txt:2\n", b"b.txt:3\n"),
        )
        counted, count_continuation = _split_continuation(
            _dispatch_text(
                "search_files",
                {
                    "pattern": "needle-counts",
                    "path": str(tmp_path),
                    "output_mode": "count",
                },
                task_id,
            )
        )
        # Counts are the sum of the validated per-file counts, not one per
        # refused record; no offset can widen a byte-limited count.
        assert _object_dict(counted["counts"]) == {"a.txt": 2, "b.txt": 3}
        assert counted["total_count"] == 5
        assert counted["truncated"] is True
        assert count_continuation is None
        count_warning = _text(counted["warning"])
        assert "output budget was exhausted" in count_warning
        assert "before any complete result" not in count_warning
        _assert_reaped(rg_child.spawned[-1], rg_child.counters[-1])
    finally:
        monkeypatch.undo()
        _cleanup_spawned(rg_child.spawned)
    assert owner.search("needle", path=str(tmp_path)).total_count == 1


@pytest.mark.platforms("macos")
def test_refused_fragment_is_never_counted_as_a_result_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_refused_fragment_is_never_counted_as_a_result(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_refused_fragment_is_never_counted_as_a_result_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_refused_fragment_is_never_counted_as_a_result(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_local_runner_skips_records_without_retaining_them(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, module = local_owner
    command = _child("import sys; sys.stdout.write('one\\n--\\ntwo\\nthree')")

    def is_row(line: str) -> bool:
        return line != "--"

    skipped_one = owner.searcher._run_local_rg(
        command,
        cwd=str(tmp_path),
        max_lines=3,
        merge_stderr=False,
        skip_records=1,
        is_record=is_row,
    )
    assert skipped_one.reason is module._StopReason.EOF
    assert skipped_one.skipped == 1
    assert skipped_one.result.stdout == "--\ntwo\nthree"
    beyond_end = owner.searcher._run_local_rg(
        command,
        cwd=str(tmp_path),
        max_lines=3,
        merge_stderr=False,
        skip_records=5,
        is_record=is_row,
    )
    assert beyond_end.reason is module._StopReason.EOF
    assert beyond_end.skipped == 3
    assert beyond_end.result.stdout == "--\n"
    monkeypatch.setattr("tools.file_operations_local.get_max_bytes", lambda: 7)
    unspent = owner.searcher._run_local_rg(
        command,
        cwd=str(tmp_path),
        max_lines=3,
        merge_stderr=False,
        skip_records=1,
        is_record=is_row,
    )
    assert unspent.reason is module._StopReason.BYTE_LIMIT
    assert unspent.skipped == 1
    assert unspent.result.stdout == "--\ntwo\n"


@pytest.mark.platforms("macos")
def test_local_runner_skips_records_without_retaining_them_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_skips_records_without_retaining_them(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_local_runner_skips_records_without_retaining_them_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_skips_records_without_retaining_them(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_public_search_interrupts_without_false_success(
    local_owner, tmp_path: Path
) -> None:
    owner, _env, module = local_owner
    (tmp_path / "needle.py").write_text("needle\n", encoding="utf-8")
    thread_id = threading.get_ident()

    cold_local = module.LocalFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    cold_shell = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    module.tool_interrupt.set_interrupt(True, thread_id=thread_id)
    try:
        cold_local_result = cold_local.search(
            "*.py", path=str(tmp_path), target="files"
        )
        cold_shell_result = cold_shell.search(
            "*.py", path=str(tmp_path), target="files"
        )
    finally:
        module.tool_interrupt.set_interrupt(False, thread_id=thread_id)
    # A cold search first probes for its engine with ``command -v``. The shared wait
    # loop checks the interrupt only while that child still runs, so a probe that
    # exits before the first poll returns its real answer and the search stops at
    # root admission instead of reporting the engine missing. Host load decides
    # which happens, separately for each call, so either refusal is correct here.
    cold_refusals = (
        "File search requires 'rg' (ripgrep) or 'find'. ",
        "File search was interrupted while waiting for another filename search "
        "on the same root. Retry when ready.",
    )
    cold_results = [cold_local_result.to_dict(), cold_shell_result.to_dict()]
    for cold in cold_results:
        assert cold.pop("error", "").startswith(cold_refusals)
    assert cold_results[0] == cold_results[1] == {"total_count": 0}

    warmed_content = owner.search("needle", path=str(tmp_path))
    warmed_files = owner.search("*.py", path=str(tmp_path), target="files")
    assert warmed_content.total_count == 1
    assert warmed_files.files == [str(tmp_path / "needle.py")]
    module.tool_interrupt.set_interrupt(True, thread_id=thread_id)
    try:
        interrupted_content = owner.search("needle", path=str(tmp_path))
        interrupted_files = owner.search("*.py", path=str(tmp_path), target="files")
    finally:
        module.tool_interrupt.set_interrupt(False, thread_id=thread_id)
    assert interrupted_content.error == "Search interrupted before completion."
    assert interrupted_content.total_count == 0
    assert interrupted_files.error == (
        "File search was interrupted while waiting for another filename search on the same root. "
        "Retry when ready."
    )
    assert interrupted_files.total_count == 0


@pytest.mark.platforms("macos")
def test_public_search_interrupts_without_false_success_macos(
    local_owner, tmp_path: Path
) -> None:
    _exercise_public_search_interrupts_without_false_success(local_owner, tmp_path)


@pytest.mark.platforms("linux")
def test_public_search_interrupts_without_false_success_linux(
    local_owner, tmp_path: Path
) -> None:
    _exercise_public_search_interrupts_without_false_success(local_owner, tmp_path)


def test_local_owner_preserves_shell_results_and_inherited_methods(
    local_owner, tmp_path: Path
):
    owner, env, _module = local_owner
    content = tmp_path / "sample.py"
    content.write_text("needle\nother needle\n", encoding="utf-8")
    shell = ShellFileOperations(env)
    assert (
        owner.search("needle", path=str(tmp_path)).to_dict()
        == shell.search("needle", path=str(tmp_path)).to_dict()
    )
    for name in (
        "read_file",
        "read_file_raw",
        "read_file_bytes",
        "write_file",
        "patch_replace",
        "patch_v4a",
        "delete_file",
        "move_file",
        "_atomic_write",
        "_probe_write_target",
        "_verify_written_hash",
        "_file_has_bom",
        "_expand_path",
        "_unicode_variant_match",
        "_suggest_similar_files",
        "search",
    ):
        assert getattr(type(owner), name) is getattr(ShellFileOperations, name)
    assert type(owner.linter) is type(shell.linter)
    for name in ("check", "delta", "lsp_diagnostics"):
        assert getattr(type(owner.linter), name) is getattr(type(shell.linter), name)
    for name in ("_search_files", "_path_not_found_result", "_modified_rg_capability_error"):
        assert getattr(type(owner.searcher), name) is getattr(type(shell.searcher), name)
    assert type(owner.shell).resolve_command is type(shell.shell).resolve_command


def _exercise_registry_local_search_contract_modes(local_owner, tmp_path: Path) -> None:
    _owner, env, _module = local_owner
    (tmp_path / "visible.py").write_text("needle\nneedle two\n", encoding="utf-8")
    (tmp_path / ".hidden.py").write_text("needle\n", encoding="utf-8")
    calls = env.commands
    first: dict[str, object] = {
        "pattern": "needle",
        "path": str(tmp_path),
        "output_mode": "content",
    }
    warm = _dispatch_json("search_files", first, "local-file-speed-test")
    assert _count(warm["total_count"]) > 0
    bootstrap_calls = len(calls)
    payloads: list[dict[str, object]] = []
    cases: tuple[dict[str, object], ...] = (
        {"pattern": "needle two", "path": str(tmp_path), "output_mode": "content"},
        {"pattern": "needle", "path": str(tmp_path), "output_mode": "files_only"},
        {"pattern": "two", "path": str(tmp_path), "output_mode": "count"},
        {"pattern": "needle two", "path": str(tmp_path), "context": 1},
        {"pattern": "*.py", "path": str(tmp_path), "target": "files"},
    )
    for args in cases:
        payload = _dispatch_json("search_files", args, "local-file-speed-test")
        assert payload.get("error") is None
        payloads.append(payload)
    assert _count(payloads[0]["total_count"]) > 0
    assert _count(payloads[1]["total_count"]) > 0
    assert payloads[2]["total_count"] == 1
    assert payloads[2]["counts"]
    assert _count(payloads[3]["total_count"]) > 0
    assert _count(payloads[4]["total_count"]) > 0
    assert len(calls) == bootstrap_calls


@pytest.mark.platforms("macos")
def test_registry_local_search_contract_modes_macos(
    local_owner, tmp_path: Path
) -> None:
    _exercise_registry_local_search_contract_modes(local_owner, tmp_path)


@pytest.mark.platforms("linux")
def test_registry_local_search_contract_modes_linux(
    local_owner, tmp_path: Path
) -> None:
    _exercise_registry_local_search_contract_modes(local_owner, tmp_path)


def _exercise_registered_read_file_uses_native_path_and_kill_switch(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "read.txt"
    target.write_bytes(b"first\r\nsecond\r\n")
    task_id = "local-file-speed-native-read"
    env = _RecordingLocalEnvironment(cwd=str(tmp_path))
    register_task_env_overrides(
        task_id,
        {"env_type": "local", "cwd": str(tmp_path), "docker_image": "native-read"},
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    from tools.builtin.files.tracking import _read_tracker

    try:
        owner = _get_file_ops(task_id)
        assert owner.env is env
        assert owner.__class__.__name__ == "LocalFileOperations"
        native = _dispatch_json("read_file", {"path": str(target)}, task_id)
        # ``cat -n`` semantics: the trailing newline terminates line 2, it does not open a
        # phantom line 3 (tools/file_operations.py::_add_line_numbers).  CRLF still survives
        # verbatim -- line 2 keeps its bare ``\r`` -- and the kill-switch parity assertion
        # below still compares the native page against the shell page byte for byte.
        assert native["content"] == "1|first\r\n2|second\r"
        assert native["total_lines"] == 2
        assert env.commands == []
        _read_tracker.pop(task_id, None)
        monkeypatch.setenv("HERMES_NATIVE_FILE_READ", "0")
        shell = _dispatch_json("read_file", {"path": str(target)}, task_id)
        assert shell == native
        assert env.commands
    finally:
        _read_tracker.pop(task_id, None)
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


@pytest.mark.platforms("macos")
def test_registered_read_file_uses_native_path_and_kill_switch_macos(
    tmp_path: Path, monkeypatch
) -> None:
    _exercise_registered_read_file_uses_native_path_and_kill_switch(
        tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_registered_read_file_uses_native_path_and_kill_switch_linux(
    tmp_path: Path, monkeypatch
) -> None:
    _exercise_registered_read_file_uses_native_path_and_kill_switch(
        tmp_path, monkeypatch
    )


def test_local_owner_inherits_bom_and_crlf_mutation_roundtrips(
    local_owner, tmp_path: Path
):
    owner, env, _module = local_owner
    shell = ShellFileOperations(env)
    local_target = tmp_path / "local-bom.txt"
    shell_target = tmp_path / "shell-bom.txt"
    initial = b"\xef\xbb\xbfone\r\ntwo\r\n"
    local_target.write_bytes(initial)
    shell_target.write_bytes(initial)
    assert owner._file_has_bom(str(local_target)) is True
    assert shell._file_has_bom(str(shell_target)) is True
    assert owner.write_file(str(local_target), "one\r\ntwo\r\n").error is None
    assert shell.write_file(str(shell_target), "one\r\ntwo\r\n").error is None
    assert owner.patch_replace(str(local_target), "two", "three").error is None
    assert shell.patch_replace(str(shell_target), "two", "three").error is None
    assert (
        local_target.read_bytes()
        == shell_target.read_bytes()
        == b"\xef\xbb\xbfone\r\nthree\r\n"
    )
    assert (
        owner.read_file_raw(str(local_target)).to_dict()
        == shell.read_file_raw(str(shell_target)).to_dict()
    )
    assert (
        owner.read_file(str(local_target)).to_dict()
        == shell.read_file(str(shell_target)).to_dict()
    )
    assert owner.read_file_raw(str(local_target)).content == "one\r\nthree\r\n"


def test_registered_search_uses_live_environment_cwd(tmp_path: Path):
    (tmp_path / "outside.py").write_text("old-cwd-marker\n", encoding="utf-8")
    subdir = tmp_path / "sub"
    subdir.mkdir()
    (subdir / "inside.py").write_text("live-cwd-marker\n", encoding="utf-8")
    task_id = "local-file-speed-live-cwd"
    env = LocalEnvironment(cwd=str(tmp_path))
    register_task_env_overrides(
        task_id, {"env_type": "local", "cwd": str(tmp_path), "docker_image": "live-cwd"}
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    try:
        owner = _get_file_ops(task_id)
        assert owner.env is env
        env.execute("cd sub; pwd")
        assert env.cwd == str(subdir)
        result = _dispatch_json(
            "search_files", {"pattern": "live-cwd-marker", "path": "."}, task_id
        )
        old = _dispatch_json(
            "search_files", {"pattern": "old-cwd-marker", "path": "."}, task_id
        )
        assert result["matches"] == [
            {"path": "./inside.py", "line": 1, "content": "live-cwd-marker"}
        ]
        assert old["total_count"] == 0
    finally:
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


def _exercise_dead_cwd_search(tmp_path: Path, lose: Callable[[Path], None]) -> None:
    work = tmp_path / "work"
    work.mkdir()
    data = tmp_path / "data"
    data.mkdir()
    (data / "needle.txt").write_text("dead-cwd-needle\n", encoding="utf-8")
    task_id = "local-file-speed-deleted-cwd"
    env = _RecordingLocalEnvironment(cwd=str(work))
    register_task_env_overrides(
        task_id, {"env_type": "local", "cwd": str(work), "docker_image": "deleted-cwd"}
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    absolute: dict[str, object] = {"pattern": "dead-cwd-needle", "path": str(data)}
    newest = {**absolute, "pattern": "*.txt", "target": "files", "order": "modified"}
    try:
        assert _get_file_ops(task_id).env is env
        lose(work)  # before any search, so the rg lookup and version probe are cold
        cold = _dispatch_json("search_files", newest, task_id)
        assert cold.get("files") == [str(data / "needle.txt")], cold
        bootstrap = len(env.commands)
        recovered = _dispatch_json("search_files", absolute, task_id)
        assert recovered.get("error") is None, recovered
        assert recovered["matches"] == [
            {"path": str(data / "needle.txt"), "line": 1, "content": "dead-cwd-needle"}
        ]
        assert env.cwd == str(work)
        refused = _dispatch_json("search_files", {**absolute, "path": "."}, task_id)
        assert len(env.commands) == bootstrap
        upstream = ShellFileOperations(env).search("dead-cwd-needle").to_dict()
        assert refused == upstream, refused
        assert str(work) in _text(refused["error"])
        assert "was not searched" in _text(refused["error"])
    finally:
        if work.exists():  # pytest's tmp_path cleanup cannot open a mode-000 directory
            work.chmod(0o700)
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


@pytest.mark.platforms("macos")
@pytest.mark.parametrize(
    "lose", [shutil.rmtree, lambda work: work.chmod(0)], ids=["deleted", "mode-000"]
)
def test_registered_search_with_dead_cwd_stays_strict_macos(
    tmp_path: Path, lose: Callable[[Path], None]
) -> None:
    _exercise_dead_cwd_search(tmp_path, lose)


@pytest.mark.platforms("linux")
def test_registered_search_with_deleted_cwd_stays_strict_linux(tmp_path: Path) -> None:
    _exercise_dead_cwd_search(tmp_path, shutil.rmtree)


def test_filename_modified_order_and_live_cwd(local_owner, tmp_path: Path):
    owner, _env, _module = local_owner
    subdir = tmp_path / "sub"
    subdir.mkdir()
    older = subdir / "older-target.py"
    newer = subdir / "newer-target.py"
    older.write_text("x\n", encoding="utf-8")
    newer.write_text("x\n", encoding="utf-8")
    os.utime(older, (1, 1))
    result = owner.search(
        "target.py", path=str(subdir), target="files", order="modified"
    )
    assert result.files == [str(newer), str(older)]


def test_filename_discovery_lists_matching_directories_and_pages_exactly(local_owner, tmp_path: Path, monkeypatch):
    owner, _env, _module = local_owner
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("ignored-hit/\n", encoding="utf-8")
    for name in ("a-hit", "b-hit/c-hit", ".hidden-hit", "ignored-hit", "skip"):
        (tmp_path / name).mkdir(parents=True)
    for name in ("d-hit", "skip/e-hit"):
        (tmp_path / name).write_text("x\n", encoding="utf-8")
    # With several threads, ripgrep can list the two files in another order on each call.
    (tmp_path / "ripgreprc").write_text("--threads=1\n", encoding="utf-8")
    monkeypatch.setenv("RIPGREP_CONFIG_PATH", str(tmp_path / "ripgreprc"))
    whole = owner.search("*-hit", path=str(tmp_path), target="files", limit=50)
    monkeypatch.setattr(owner.shell, "run", lambda *_a, **_k: pytest.fail("shell spawned"))
    pages = [owner.search("*-hit", path=str(tmp_path), target="files", limit=2, offset=n) for n in (0, 2, 4)]
    dirs = [str(tmp_path / name) for name in ("a-hit", "b-hit", "b-hit/c-hit")]
    assert whole.files[:3] == dirs and sorted(whole.files[3:]) == [str(tmp_path / "d-hit"), str(tmp_path / "skip/e-hit")]
    assert [row for page in pages for row in page.files] == whole.files and whole.total_count == 5
    assert [page.next_offset for page in pages[:2]] == [2, 4] and not pages[2].truncated


def test_unresolvable_rg_returns_native_error(local_owner, tmp_path: Path, monkeypatch):
    owner, _env, _module = local_owner
    monkeypatch.setattr(owner.shell, "resolve_command", lambda _command: None)
    result = owner.searcher._search_with_rg("needle", str(tmp_path), None, 50, 0, "content", 0)
    assert result.error == "Content search requires ripgrep (rg)."


def test_zero_match_hint_lists_five_paths_and_counts_the_rest(
    local_owner, tmp_path: Path
) -> None:
    owner, env, _module = local_owner
    names = [f"variant-{index}.txt" for index in range(7)]
    for name in names:
        (tmp_path / name).write_text("Needle\n", encoding="utf-8")
    template = type(ShellFileOperations(env).searcher)._ZERO_MATCH_PROBES[0][1]
    for search_owner in (owner, ShellFileOperations(env)):
        result = search_owner.search("needle", path=str(tmp_path))
        assert result.total_count == 0
        warning = result.warning
        assert warning is not None
        head, marker, _tail = warning.partition(" (+2 more) ")
        assert marker, warning
        listed = head.rpartition(": ")[2].split(", ")
        assert len(listed) == 5 and len(set(listed)) == 5
        assert set(listed) <= {str(tmp_path / name) for name in names}
        assert warning == template.format(
            total=7, n=7, paths=", ".join(listed) + " (+2 more)"
        )


@pytest.mark.parametrize(
    "environment_path",
    [
        "terminal_backends.docker.DockerEnvironment",
        "terminal_backends.ssh.SSHEnvironment",
        "terminal_backends.modal.ModalEnvironment",
        "terminal_backends.managed_modal.ManagedModalEnvironment",
        "terminal_backends.daytona.DaytonaEnvironment",
        "terminal_backends.vercel_sandbox.VercelSandboxEnvironment",
    ],
)
def test_typed_remote_environment_keeps_shell_owner(
    environment_path: str, tmp_path: Path
):
    module_name, class_name = environment_path.rsplit(".", 1)
    environment_type = getattr(importlib.import_module(module_name), class_name)
    env = environment_type.__new__(environment_type)
    env.cwd = "/remote/work"
    calls: list[str] = []

    def execute(command: str, **_kwargs):
        calls.append(command)
        return {"output": "", "returncode": 1}

    env.execute = execute
    task_id = f"remote-{class_name}"
    register_task_env_overrides(
        task_id,
        {
            "env_type": "remote-test",
            "cwd": "/remote/work",
            "docker_image": "remote-test",
        },
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    try:
        selected = _get_file_ops(task_id)
        assert type(selected) is ShellFileOperations
        assert selected.env is env
    finally:
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


def test_local_looking_transport_keeps_shell_owner():
    class LocalLookingTransport:
        cwd = "/remote/work"

        def execute(self, _command: str, **_kwargs):
            return {"output": "", "returncode": 1}

    task_id = "local-looking-transport"
    register_task_env_overrides(
        task_id,
        {
            "env_type": "remote-test",
            "cwd": "/remote/work",
            "docker_image": "remote-test",
        },
    )
    env = LocalLookingTransport()
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    try:
        selected = _get_file_ops(task_id)
        assert type(selected) is ShellFileOperations
        assert selected.env is env
    finally:
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


def test_local_search_policy_invariants_match_shell(local_owner, tmp_path: Path):
    owner, env, _module = local_owner
    visible = tmp_path / "visible.py"
    hidden = tmp_path / ".hidden" / "inside.py"
    hidden.parent.mkdir()
    visible.write_text("needle\n", encoding="utf-8")
    hidden.write_text("needle\n", encoding="utf-8")
    shell = ShellFileOperations(env)
    for args in (
        ("needle", str(tmp_path), None, 50, 0, "content", 0),
        ("needle", str(hidden.parent), "*.py", 50, 0, "content", 0),
        ("needle\\n", str(tmp_path), None, 50, 0, "content", 0),
    ):
        assert (
            owner.searcher._search_with_rg(*args).to_dict()
            == shell.searcher._search_with_rg(*args).to_dict()
        )
    assert (
        owner.search("[", path=str(tmp_path)).error
        == shell.search("[", path=str(tmp_path)).error
    )


@pytest.mark.platforms("macos")
def test_bsd_directory_search_prints_only_matching_visible_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in (".git", ".hidden", "visible-target.py", "unrelated"):
        (tmp_path / name).mkdir()
    (tmp_path / ".hidden" / "hidden-target.py").mkdir()
    env = LocalEnvironment(cwd=str(tmp_path))
    shell = ShellFileOperations(env)
    outputs: list[str] = []
    real_exec = shell.shell.run

    def recording(
        command: str, cwd: str | None = None, timeout: int | None = None,
    ) -> ExecuteResult:
        result = real_exec(command, cwd=cwd, timeout=timeout)
        if command.startswith("find -H ") and "-printf" not in command:
            outputs.append(result.stdout)
        return result

    monkeypatch.setattr(shell.shell, "run", recording)
    result = shell.search("*target.py*", path=str(tmp_path), target="files")
    expected = [str(tmp_path / "visible-target.py")]
    # Observe real BSD output before hidden-ancestor filtering can mask a bad prune arm.
    assert len(outputs) == 1
    assert outputs[0].splitlines() == expected
    assert result.error is None
    assert result.files == expected


def test_local_search_policy_matrix_matches_shell(local_owner, tmp_path: Path):
    owner, env, _module = local_owner
    shell = ShellFileOperations(env)
    (tmp_path / ".git").mkdir()
    (tmp_path / ".gitignore").write_text("ignored.py\n", encoding="utf-8")
    (tmp_path / "visible.py").write_text(
        "Needle\nneedle\nline two\nvisibility-marker\n", encoding="utf-8"
    )
    (tmp_path / "ignored.py").write_text(
        "needle\nvisibility-marker\n", encoding="utf-8"
    )
    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "hidden.py").write_text(
        "hidden-only-marker\nvisibility-marker\n", encoding="utf-8"
    )
    older = tmp_path / "older-target.py"
    newer = tmp_path / "newer-target.py"
    older.write_text("x\n", encoding="utf-8")
    newer.write_text("x\n", encoding="utf-8")
    os.utime(older, (1, 1))
    os.utime(newer, (2, 2))

    cases = (
        ("needle", str(tmp_path), "content", "*.py", 0, "discovery"),
        ("needle", str(hidden), "content", "*.py", 0, "discovery"),
        ("needle\\nline", str(tmp_path), "content", None, 0, "discovery"),
        ("target.py", str(tmp_path), "files", None, 0, "modified"),
        ("[", str(tmp_path), "content", None, 0, "discovery"),
        ("needle", f"{tmp_path},{hidden}", "content", None, 0, "discovery"),
    )
    for pattern, path, target, file_glob, context, order in cases:
        local = owner.search(
            pattern,
            path=path,
            target=target,
            file_glob=file_glob,
            context=context,
            order=order,
        )
        baseline = shell.search(
            pattern,
            path=path,
            target=target,
            file_glob=file_glob,
            context=context,
            order=order,
        )
        if order == "discovery":
            assert {match.path for match in local.matches} == {
                match.path for match in baseline.matches
            }
            assert local.files == baseline.files
        else:
            assert local.to_dict() == baseline.to_dict()
    filename_glob = owner.search("*.py", path=str(tmp_path), target="files")
    assert set(filename_glob.files) == set(shell.search("*.py", path=str(tmp_path), target="files").files)
    assert str(tmp_path / "ignored.py") not in filename_glob.files
    ignored_listing = owner.search("ignored.py", path=str(tmp_path), target="files")
    assert not ignored_listing.files and ".gitignore" in (ignored_listing.warning or "")
    default_visibility = owner.search("visibility-marker", path=str(tmp_path))
    assert {match.path for match in default_visibility.matches} == {
        str(tmp_path / "visible.py")
    }
    assert all(
        "ignored.py" not in match.path and ".hidden" not in match.path
        for match in default_visibility.matches
    )
    hidden_visibility = owner.search("visibility-marker", path=str(hidden))
    assert {match.path for match in hidden_visibility.matches} == {
        str(hidden / "hidden.py")
    }
    hidden_result = owner.search(
        "hidden-only-marker", path=str(hidden), file_glob="*.py"
    )
    assert hidden_result.total_count == 1
    multiline = owner.search("needle\\nline", path=str(tmp_path))
    assert multiline.warning is not None and "multiline" in multiline.warning
    invalid_order = owner.search("needle", path=str(tmp_path), order="invalid")
    assert (
        invalid_order.error
        == shell.search("needle", path=str(tmp_path), order="invalid").error
    )
    invalid_regex = owner.search("[", path=str(tmp_path))
    assert invalid_regex.error is not None and "regex" in invalid_regex.error.lower()
    missing = owner.search("needle", path=str(tmp_path / "visibl.py"))
    assert missing.error is not None and "visible.py" in missing.error
    case_hint = owner.search("NEEDLE", path=str(tmp_path))
    assert case_hint.total_count == 0
    assert case_hint.warning is not None and "case" in case_hint.warning.lower()
    hidden_hint = owner.search("hidden-only-marker", path=str(tmp_path))
    assert hidden_hint.warning is not None and "hidden" in hidden_hint.warning.lower()
    (tmp_path / "literal.py").write_text("literal[marker]\n", encoding="utf-8")
    literal_hint = owner.search("literal[marker]", path=str(tmp_path))
    assert (
        literal_hint.warning is not None and "literal" in literal_hint.warning.lower()
    )


@pytest.mark.platforms("macos")
def test_macos_local_search_uses_protected_exclusions_and_common_root(
    local_owner, tmp_path: Path, monkeypatch
):
    owner, env, _module = local_owner
    home = tmp_path / "home"
    home.mkdir()
    protected = home / "Documents"
    protected.mkdir()
    (protected / "private.py").write_text("needle\n", encoding="utf-8")
    public = home / "public"
    public.mkdir()
    (public / "visible.py").write_text("needle\n", encoding="utf-8")
    monkeypatch.setattr("tools.builtin.files.search._HOME", str(home))
    env.execute("cd home; pwd")
    assert env.cwd == str(home)
    broad_local = owner.search("needle", path=".")
    broad_shell = ShellFileOperations(env).search("needle", path=".")
    assert broad_local.to_dict() == broad_shell.to_dict()
    assert (
        broad_local.warning is not None and "protected" in broad_local.warning.lower()
    )
    assert {match.path for match in broad_local.matches} == {"./public/visible.py"}
    assert all("Documents" not in match.path for match in broad_local.matches)
    explicit = owner.search("needle", path=str(protected))
    shell_explicit = ShellFileOperations(env).search("needle", path=str(protected))
    assert explicit.to_dict() == shell_explicit.to_dict()
    assert {match.path for match in explicit.matches} == {str(protected / "private.py")}
    files = owner.search("*.py", path=f"{home},{public}", target="files")
    shell_files = ShellFileOperations(env).search(
        "*.py", path=f"{home},{public}", target="files"
    )
    assert files.to_dict() == shell_files.to_dict()
    assert files.warning is not None and files.warning.startswith(
        "path contained 2 entries; searched 2 that exist"
    )
    assert set(files.files) == {str(public / "visible.py")}


def test_remote_registry_never_reads_host_files(tmp_path: Path):
    secret = tmp_path / "host-secret.txt"
    secret.write_text("host-secret-marker\n", encoding="utf-8")
    from terminal_backends.ssh import SSHEnvironment

    env = SSHEnvironment.__new__(SSHEnvironment)
    env.cwd = str(tmp_path)
    calls: list[str] = []

    def execute(command: str, **_kwargs):
        calls.append(command)
        return {"output": "", "returncode": 1}

    env.execute = execute
    task_id = "remote-ssh-missing"
    register_task_env_overrides(
        task_id,
        {
            "env_type": "remote-test",
            "cwd": str(tmp_path),
            "docker_image": "remote-test",
        },
    )
    _active_environments[task_id] = env
    clear_file_ops_cache(task_id)
    try:
        owner = _get_file_ops(task_id)
        assert owner.env is env
        search = _dispatch_json(
            "search_files",
            {"pattern": "host-secret-marker", "path": str(secret)},
            task_id,
        )
        read = _dispatch_json("read_file", {"path": str(secret)}, task_id)
        assert "host-secret-marker" not in json.dumps(search)
        assert "host-secret-marker" not in json.dumps(read)
        assert calls
    finally:
        clear_file_ops_cache(task_id)
        _active_environments.pop(task_id, None)
        clear_task_env_overrides(task_id)


def test_missing_rg_uses_inherited_shell_fallback(
    local_owner, tmp_path: Path, monkeypatch
):
    owner, env, _module = local_owner
    (tmp_path / "fallback.txt").write_text("fallback-needle\n", encoding="utf-8")
    shell_owner = ShellFileOperations(env)
    for operations in (owner, shell_owner):
        original = operations.shell.resolve_command
        monkeypatch.setattr(
            operations.shell, "resolve_command",
            lambda command, resolve=original: None if command == "rg" else resolve(command),
        )
    local = owner.search("fallback-needle", path=str(tmp_path / "fallback.txt")).to_dict()
    shell = shell_owner.search("fallback-needle", path=str(tmp_path / "fallback.txt")).to_dict()
    assert local == shell
    assert local["total_count"] == 1
    assert local["matches"][0]["content"] == "fallback-needle"
    assert env.commands


def _exercise_local_runner_preserves_eof_row_timeout_and_byte_outcomes(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, module = local_owner
    command = [sys.executable, "-c", "import sys; sys.stdout.write('one\\ntwo')"]
    eof = owner.searcher._run_local_rg(
        command, cwd=str(tmp_path), max_lines=2, merge_stderr=False
    )
    assert eof.reason is module._StopReason.EOF
    assert eof.result.stdout == "one\ntwo"
    rows = owner.searcher._run_local_rg(
        command, cwd=str(tmp_path), max_lines=1, merge_stderr=False
    )
    assert rows.reason is module._StopReason.ROW_LIMIT
    assert rows.result.stdout == "one\n"
    monkeypatch.setattr("tools.file_operations_local.get_max_bytes", lambda: 4)
    bounded = owner.searcher._run_local_rg(
        command, cwd=str(tmp_path), max_lines=2, merge_stderr=False
    )
    assert bounded.reason is module._StopReason.BYTE_LIMIT
    assert bounded.result.stdout == "one\n"
    slow = owner.searcher._run_local_rg(
        [sys.executable, "-c", "import time; time.sleep(10)"],
        cwd=str(tmp_path),
        timeout=0.05,
        max_lines=1,
        merge_stderr=False,
    )
    assert slow.reason is module._StopReason.TIMEOUT
    assert slow.result.exit_code == 124


@pytest.mark.platforms("macos")
def test_local_runner_preserves_eof_row_timeout_and_byte_outcomes_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_preserves_eof_row_timeout_and_byte_outcomes(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_local_runner_preserves_eof_row_timeout_and_byte_outcomes_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_preserves_eof_row_timeout_and_byte_outcomes(
        local_owner, tmp_path, monkeypatch
    )


def _peak_runner_buffers(module, run: Callable[[], object]) -> int:
    """Largest ``len(pending) + len(output)`` observed inside the real runner
    frame (and its nested closures) at every traced line while ``run`` executes."""
    runner_code = module.LocalSearcher._run_local_rg.__code__
    traced = {
        runner_code,
        *(const for const in runner_code.co_consts if hasattr(const, "co_code")),
    }
    peak = 0

    def observe(frame, _event: str, _arg: object):
        nonlocal peak
        if frame.f_code in traced:
            pending = frame.f_locals.get("pending")
            output = frame.f_locals.get("output")
            if isinstance(pending, bytearray) and isinstance(output, bytearray):
                peak = max(peak, len(pending) + len(output))
        return observe

    def select_frames(frame, _event: str, _arg: object):
        return observe if frame.f_code in traced else None

    previous = sys.gettrace()
    sys.settrace(select_frames)
    try:
        run()
    finally:
        sys.settrace(previous)
    return peak


def _exercise_local_runner_admits_bytes_within_budget(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    # The output budget bounds retained output plus the record in flight at every
    # step: a 64 KiB read chunk is scratch, never copied wholesale into pending.
    owner, _env, module = local_owner
    monkeypatch.setattr("tools.file_operations_local.get_max_bytes", lambda: 20)
    unterminated = _child(
        "import sys; sys.stdout.write('z' * 65536); sys.stdout.flush()"
    )
    outcomes: list[object] = []
    peak = _peak_runner_buffers(
        module,
        lambda: outcomes.append(
            owner.searcher._run_local_rg(
                unterminated, cwd=str(tmp_path), max_lines=50, merge_stderr=False
            )
        ),
    )
    single = outcomes[-1]
    assert isinstance(single, module._LocalRgOutcome)
    assert single.reason is module._StopReason.BYTE_LIMIT
    assert single.result.stdout == ""
    assert peak <= 20
    # A record ahead of the offset that the budget cannot hold is refused too:
    # it is never retained for classification, so the page reports no progress
    # instead of silently exceeding the bound.
    huge_then_short = _child(
        "import sys; sys.stdout.write('z' * 65536 + '\\nok\\n'); sys.stdout.flush()"
    )
    peak = _peak_runner_buffers(
        module,
        lambda: outcomes.append(
            owner.searcher._run_local_rg(
                huge_then_short,
                cwd=str(tmp_path),
                max_lines=50,
                merge_stderr=False,
                skip_records=1,
            )
        ),
    )
    skipped_huge = outcomes[-1]
    assert isinstance(skipped_huge, module._LocalRgOutcome)
    assert skipped_huge.reason is module._StopReason.BYTE_LIMIT
    assert skipped_huge.skipped == 0
    assert skipped_huge.result.stdout == ""
    assert peak <= 20
    # Many small records arriving in one chunk are admitted one at a time up to
    # the budget, before and after a skipped prefix.
    many = _child(
        "import sys; sys.stdout.write(''.join('r%02d\\n' % i for i in range(3000))); sys.stdout.flush()"
    )
    for skip_records, expected in (
        (0, "r00\nr01\nr02\nr03\nr04\n"),
        (2, "r02\nr03\nr04\nr05\nr06\n"),
    ):
        peak = _peak_runner_buffers(
            module,
            lambda: outcomes.append(
                owner.searcher._run_local_rg(
                    many,
                    cwd=str(tmp_path),
                    max_lines=50,
                    merge_stderr=False,
                    skip_records=skip_records,
                )
            ),
        )
        bounded = outcomes[-1]
        assert isinstance(bounded, module._LocalRgOutcome)
        assert bounded.reason is module._StopReason.BYTE_LIMIT
        assert bounded.skipped == skip_records
        assert bounded.result.stdout == expected
        assert peak <= 20
    # A timeout keeps the partial record only past the offset and inside the
    # requested row window, and keeping it stays within a budget that exactly
    # fits the retained bytes.  The 2 s deadline only has to outlast the child's
    # startup and flush; the partial record is never followed by more output.
    timeout_budget = _budget_for(b"one\n", b"tw")
    monkeypatch.setattr(
        "tools.file_operations_local.get_max_bytes", lambda: timeout_budget
    )
    stalled = _child(
        "import sys, time; sys.stdout.write('one\\n'); sys.stdout.flush(); "
        "sys.stdout.write('tw'); sys.stdout.flush(); time.sleep(30)"
    )
    for max_lines, skip_records, expected in (
        (2, 0, "one\ntw"),
        (1, 0, "one\n"),
        (2, 2, ""),
    ):
        peak = _peak_runner_buffers(
            module,
            lambda: outcomes.append(
                owner.searcher._run_local_rg(
                    stalled,
                    cwd=str(tmp_path),
                    timeout=2.0,
                    max_lines=max_lines,
                    merge_stderr=False,
                    skip_records=skip_records,
                )
            ),
        )
        timed_out = outcomes[-1]
        assert isinstance(timed_out, module._LocalRgOutcome)
        assert timed_out.reason is module._StopReason.TIMEOUT
        assert timed_out.result.exit_code == 124
        assert timed_out.skipped == min(skip_records, 1)
        assert timed_out.result.stdout == expected
        assert peak <= timeout_budget


@pytest.mark.platforms("macos")
def test_local_runner_admits_bytes_within_budget_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_admits_bytes_within_budget(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_local_runner_admits_bytes_within_budget_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_admits_bytes_within_budget(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_child_environment_is_sanitized_terminal_env(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, env, module = local_owner
    # Synthetic values only: a blocklisted name the sanitizer must strip and a
    # nonsecret session overlay it must propagate.  The child reports booleans.
    monkeypatch.setenv("OPENAI_API_KEY", "local-file-speed-synthetic-canary")
    env.env["LOCAL_FILE_SPEED_OVERLAY"] = "session-overlay"
    outcome = owner.searcher._run_local_rg(
        _child(
            "import json, os; print(json.dumps({'canary': 'OPENAI_API_KEY' in os.environ,"
            " 'overlay': os.environ.get('LOCAL_FILE_SPEED_OVERLAY') == 'session-overlay'}))"
        ),
        cwd=str(tmp_path),
        max_lines=1,
        merge_stderr=False,
    )
    assert outcome.reason is module._StopReason.EOF
    assert _json_payload(outcome.result.stdout) == {"canary": False, "overlay": True}
    shell = env.execute(
        'printf "%s" "${OPENAI_API_KEY:-absent}:${LOCAL_FILE_SPEED_OVERLAY:-absent}"'
    )
    assert shell["output"].strip() == "absent:session-overlay"


@pytest.mark.platforms("macos")
def test_child_environment_is_sanitized_terminal_env_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_child_environment_is_sanitized_terminal_env(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_child_environment_is_sanitized_terminal_env_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_child_environment_is_sanitized_terminal_env(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("windows")
def test_windows_host_runs_shell_search_fallback(tmp_path: Path):
    from tools.file_operations_local import LocalFileOperations

    target = tmp_path / "windows-fallback.txt"
    target.write_text("windows-needle\n", encoding="utf-8")
    env = _RecordingLocalEnvironment(cwd=str(tmp_path))
    owner = LocalFileOperations(env)
    assert owner.searcher._native_search_enabled() is False
    result = owner.search("windows-needle", path=str(tmp_path))
    assert result.total_count == 1
    assert env.commands


def _child(script: str) -> list[str]:
    return [sys.executable, "-c", script]


class _CountingStdout(io.BufferedReader):
    """The child's real stdout reader, counting how often the owner closes it."""

    def __init__(self, stream: IO[bytes]) -> None:
        assert isinstance(stream, io.BufferedReader), stream
        super().__init__(stream.detach())
        self.close_count = 0

    def close(self) -> None:
        self.close_count += 1
        super().close()


class _RecordingPopen:
    """Popen replacement for the owner's spawn seam: records every spawn, wraps stdout
    in ``_CountingStdout`` and, when ``scripts`` is given, runs the next scripted
    Python child in place of the real rg argv (a fault fixture inside the guard)."""

    def __init__(self, scripts: list[str] | None = None) -> None:
        self._popen = subprocess.Popen
        self.scripts = scripts
        self.spawned: list[subprocess.Popen[bytes]] = []
        self.counters: list[_CountingStdout] = []
        self.argv: list[list[str]] = []

    def __call__(
        self,
        argv: Sequence[str],
        *,
        stdin: int,
        stdout: int,
        stderr: int,
        start_new_session: bool,
        cwd: str,
        env: dict[str, str] | None = None,
    ) -> subprocess.Popen[bytes]:
        command = list(argv)
        self.argv.append(command)
        if self.scripts is not None:
            assert argv[0].endswith("/rg"), argv
            command = _child(self.scripts.pop(0))
        proc = self._popen(
            command,
            stdin=stdin,
            stdout=stdout,
            stderr=stderr,
            start_new_session=start_new_session,
            cwd=cwd,
            env=env,
        )
        assert proc.stdout is not None
        counted = _CountingStdout(proc.stdout)
        proc.stdout = counted
        self.spawned.append(proc)
        self.counters.append(counted)
        return proc


def _kill_fault() -> None:
    raise OSError("kill fault")


def _assert_reaped(proc: subprocess.Popen[bytes], counted: _CountingStdout) -> None:
    assert proc.poll() is not None
    assert counted.closed
    assert counted.close_count == 1


def _assert_gone(pid: int, pgid: int) -> None:
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    with pytest.raises(ProcessLookupError):
        os.killpg(pgid, 0)


def _finalize_group(pid: int, pgid: int) -> None:
    try:
        os.killpg(pgid, 9)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.01)


def _cleanup_spawned(spawned: list[subprocess.Popen[bytes]]) -> None:
    for proc in spawned:
        if proc.poll() is not None:
            continue
        _finalize_group(proc.pid, proc.pid)
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2)


def _exercise_files_search_timeout_marks_truncation(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, module = local_owner
    listed = tmp_path / "listed.py"
    listed.write_text("x\n", encoding="utf-8")
    assert owner.search("*.py", path=str(tmp_path), target="files").files == [
        str(listed)
    ]
    stalled = _RecordingPopen([
        f"import sys, time; print({str(listed)!r}, flush=True); time.sleep(30)"
    ])
    native_runner = owner.searcher._run_local_rg

    def bounded_runner(
        argv: Sequence[str],
        *,
        cwd: str,
        max_lines: int,
        merge_stderr: bool,
        skip_records: int,
        is_record: Callable[[str], bool],
        row_mark: str = "",
    ):
        return native_runner(
            argv,
            cwd=cwd,
            timeout=2,
            max_lines=max_lines,
            merge_stderr=merge_stderr,
            skip_records=skip_records,
            is_record=is_record,
            row_mark=row_mark,
        )

    monkeypatch.setattr(module.subprocess, "Popen", stalled)
    monkeypatch.setattr(owner.searcher, "_run_local_rg", bounded_runner)
    try:
        timed_out = owner.search("*.py", path=str(tmp_path), target="files")
    finally:
        monkeypatch.undo()
        _cleanup_spawned(stalled.spawned)
    assert "--files" in stalled.argv[0]
    assert timed_out.files == [str(listed)]
    assert timed_out.total_count == 1
    assert timed_out.limit_reason == "search_timeout"
    assert timed_out.truncated is True
    payload = timed_out.to_dict()
    assert payload["truncated"] is True
    assert payload["total_count_is_lower_bound"] is True
    _assert_reaped(stalled.spawned[-1], stalled.counters[-1])


@pytest.mark.platforms("macos")
def test_files_search_timeout_marks_truncation_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_files_search_timeout_marks_truncation(local_owner, tmp_path, monkeypatch)


@pytest.mark.platforms("linux")
def test_files_search_timeout_marks_truncation_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_files_search_timeout_marks_truncation(local_owner, tmp_path, monkeypatch)


def _exercise_modified_order_failure_keeps_native_error(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, module = local_owner
    target = tmp_path / "target.py"
    target.write_text("x\n", encoding="utf-8")
    # Real bootstrap first: the modified-order capability probe runs against host rg.
    assert owner.search(
        "target.py", path=str(tmp_path), target="files", order="modified"
    ).files == [str(target)]
    failing = _RecordingPopen(["import sys; sys.exit(2)", "import sys; sys.exit(2)"])
    monkeypatch.setattr(module.subprocess, "Popen", failing)
    try:
        modified = owner.search(
            "target.py", path=str(tmp_path), target="files", order="modified"
        )
        discovery = owner.search("target.py", path=str(tmp_path), target="files")
    finally:
        monkeypatch.undo()
        _cleanup_spawned(failing.spawned)
    assert "--sortr=modified" in failing.argv[0]
    assert "--sortr=modified" not in failing.argv[1]
    assert modified.error == (
        "Exact modification-time order failed; ripgrep 14+ is required. "
        "Upgrade ripgrep or use order='discovery'."
    )
    assert discovery.error == "File search failed while running ripgrep."
    for proc, counted in zip(failing.spawned, failing.counters, strict=True):
        _assert_reaped(proc, counted)


@pytest.mark.platforms("macos")
def test_modified_order_failure_keeps_native_error_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_modified_order_failure_keeps_native_error(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_modified_order_failure_keeps_native_error_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_modified_order_failure_keeps_native_error(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_local_runner_cancels_live_child_and_closes_pipe(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, module = local_owner
    recorder = _RecordingPopen()
    monkeypatch.setattr(module.subprocess, "Popen", recorder)
    ready = tmp_path / "ready"
    ready_event = threading.Event()
    runner_thread_id = threading.get_ident()

    def interrupt_when_ready():
        while not ready_event.wait(0.01):
            if ready.exists():
                ready_event.set()
                break
        if ready_event.is_set():
            time.sleep(0.01)
            module.tool_interrupt.set_interrupt(True, thread_id=runner_thread_id)

    thread = threading.Thread(target=interrupt_when_ready)
    thread.start()
    try:
        outcome = owner.searcher._run_local_rg(
            _child(
                f"from pathlib import Path; Path({str(ready)!r}).touch(); print('ready', flush=True); import time; time.sleep(30)"
            ),
            cwd=str(tmp_path),
            max_lines=5,
            merge_stderr=False,
        )
    finally:
        ready_event.set()
        thread.join(timeout=2)
        module.tool_interrupt.set_interrupt(False, thread_id=runner_thread_id)
    assert not thread.is_alive()
    assert outcome.reason is module._StopReason.INTERRUPTED
    _assert_reaped(recorder.spawned[0], recorder.counters[0])


@pytest.mark.platforms("macos")
def test_local_runner_cancels_live_child_and_closes_pipe_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_cancels_live_child_and_closes_pipe(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_local_runner_cancels_live_child_and_closes_pipe_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_cancels_live_child_and_closes_pipe(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_public_content_search_consumes_live_interrupt_timeout_and_diagnostics(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, module = local_owner
    fixture = tmp_path / "fixture.py"
    fixture.write_text("needle\n", encoding="utf-8")
    assert owner.search("needle", path=str(tmp_path)).total_count == 1
    ready = tmp_path / "runner.ready"
    partial_ready = tmp_path / "partial.ready"
    rg_child = _RecordingPopen([
        f"from pathlib import Path; print({str(fixture)!r} + ':1:needle', flush=True); Path({str(ready)!r}).touch(); import time; time.sleep(30)",
        f"from pathlib import Path; import sys,time; sys.stdout.write({str(fixture)!r} + ':1:needle'); sys.stdout.flush(); Path({str(partial_ready)!r}).touch(); time.sleep(30)",
        "import sys; sys.stdout.write('rg: invalid regex: [\\n'); sys.exit(2)",
        f"import sys; sys.stdout.write({str(fixture)!r} + ':1:needle\\nrg: unreadable file\\n'); sys.exit(2)",
    ])
    spawned = rg_child.spawned
    counters = rg_child.counters
    monkeypatch.setattr(module.subprocess, "Popen", rg_child)
    search_thread_id = threading.get_ident()
    notifier_done = threading.Event()

    def interrupt_after_ready() -> None:
        # The scripted child must start before it writes the ready file. Under load that
        # took more than 2 s, so this bound only guards against a child that never starts.
        # Stop as soon as the search ends, so an early failure does not leave this thread spinning.
        deadline = time.monotonic() + 30
        while not ready.exists() and time.monotonic() < deadline:
            if notifier_done.wait(0.01):
                return
        if ready.exists():
            module.tool_interrupt.set_interrupt(True, thread_id=search_thread_id)
            notifier_fired.set()

    notifier = threading.Thread(target=interrupt_after_ready)
    notifier_fired = threading.Event()
    notifier.start()
    try:
        interrupted = owner.search("needle", path=str(tmp_path))
    finally:
        notifier_done.set()
        notifier.join(timeout=2)
        module.tool_interrupt.set_interrupt(False, thread_id=search_thread_id)
        monkeypatch.undo()
        _cleanup_spawned(spawned)
    assert not notifier.is_alive()
    assert notifier_fired.is_set()
    assert interrupted.error == "Search interrupted before completion."
    assert interrupted.total_count == 0
    _assert_reaped(spawned[-1], counters[-1])

    native_runner = owner.searcher._run_local_rg
    timeout_outcomes = []

    def short_timeout(*args, **kwargs):
        outcome = native_runner(*args, timeout=0.5, **kwargs)
        timeout_outcomes.append(outcome)
        return outcome

    monkeypatch.setattr(module.subprocess, "Popen", rg_child)
    try:
        monkeypatch.setattr(owner.searcher, "_run_local_rg", short_timeout)
        timed_out = owner.search("needle", path=str(tmp_path))
        assert partial_ready.exists()
        timed_out_runner = next(
            outcome
            for outcome in timeout_outcomes
            if outcome.reason is module._StopReason.TIMEOUT
        )
        assert timed_out_runner.result.stdout == f"{fixture}:1:needle"
        assert [
            (match.path, match.line_number, match.content)
            for match in timed_out.matches
        ] == [
            (str(fixture), 1, "needle"),
        ]
        assert timed_out.total_count == 1
        assert timed_out.truncated is True
        assert timed_out.limit_reason == "search_timeout"
        _assert_reaped(spawned[-1], counters[-1])
        monkeypatch.setattr(owner.searcher, "_run_local_rg", native_runner)
        pure_diagnostic = owner.search("needle", path=str(tmp_path))
        assert pure_diagnostic.error == "Search failed: rg: invalid regex: ["
        assert pure_diagnostic.total_count == 0
        _assert_reaped(spawned[-1], counters[-1])
        partial_diagnostic = owner.search("needle", path=str(tmp_path))
        assert partial_diagnostic.error is None
        assert [
            (match.path, match.line_number, match.content)
            for match in partial_diagnostic.matches
        ] == [
            (str(fixture), 1, "needle"),
        ]
        _assert_reaped(spawned[-1], counters[-1])
    finally:
        module.tool_interrupt.set_interrupt(False, thread_id=search_thread_id)
        monkeypatch.undo()
        _cleanup_spawned(spawned)


@pytest.mark.platforms("macos")
def test_public_content_search_consumes_live_interrupt_timeout_and_diagnostics_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_public_content_search_consumes_live_interrupt_timeout_and_diagnostics(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_public_content_search_consumes_live_interrupt_timeout_and_diagnostics_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_public_content_search_consumes_live_interrupt_timeout_and_diagnostics(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_native_lifecycle(local_owner, tmp_path: Path, monkeypatch):
    owner, _env, module = local_owner
    recorder = _RecordingPopen()
    spawned = recorder.spawned
    counters = recorder.counters
    monkeypatch.setattr(module.subprocess, "Popen", recorder)
    monkeypatch.setattr(module, "get_max_bytes", lambda: 32)
    saturated = owner.searcher._run_local_rg(
        _child(
            "import sys,time; sys.stdout.write('x'*1048576); sys.stdout.flush(); time.sleep(30)"
        ),
        cwd=str(tmp_path),
        max_lines=5,
        merge_stderr=False,
    )
    assert saturated.reason is module._StopReason.BYTE_LIMIT
    assert len(saturated.result.stdout.encode()) <= 32
    descendant = tmp_path / "descendant.pid"
    ready = tmp_path / "descendant.ready"
    descendant_pid = 0
    pgid = 0
    try:
        held_stdout = owner.searcher._run_local_rg(
            _child(
                f"import subprocess,sys; subprocess.Popen([sys.executable,'-c',{('from pathlib import Path; import os,time; Path(' + repr(str(descendant)) + ').write_text(str(os.getpid())); Path(' + repr(str(ready)) + ').touch(); time.sleep(600)')!r}], pass_fds=(1,)); print('leader', flush=True)"
            ),
            cwd=str(tmp_path),
            timeout=1,
            max_lines=5,
            merge_stderr=False,
        )
        pgid = spawned[-1].pid
        descendant_pid = int(descendant.read_text(encoding="utf-8"))
        assert ready.exists()
        assert held_stdout.reason is module._StopReason.TIMEOUT
        _assert_gone(descendant_pid, pgid)
    finally:
        if pgid:
            _finalize_group(descendant_pid, pgid)
    closed_stdout = owner.searcher._run_local_rg(
        _child("import os,time; os.close(1); time.sleep(30)"),
        cwd=str(tmp_path),
        max_lines=5,
        merge_stderr=False,
    )
    assert closed_stdout.reason is module._StopReason.EOF
    original_killpg = module.os.killpg
    monkeypatch.setattr(
        module.os, "killpg", lambda *_args: (_ for _ in ()).throw(PermissionError())
    )
    fallback = owner.searcher._run_local_rg(
        _child("import time; time.sleep(30)"),
        cwd=str(tmp_path),
        timeout=0.05,
        max_lines=1,
        merge_stderr=False,
    )
    assert fallback.reason is module._StopReason.TIMEOUT
    monkeypatch.setattr(module.os, "killpg", original_killpg)
    for proc, counted in zip(spawned, counters, strict=True):
        _assert_reaped(proc, counted)


@pytest.mark.platforms("macos")
def test_local_runner_reaps_pipe_edge_cases_macos(
    local_owner, tmp_path: Path, monkeypatch
):
    _exercise_native_lifecycle(local_owner, tmp_path, monkeypatch)


@pytest.mark.platforms("linux")
def test_local_runner_reaps_pipe_edge_cases_linux(
    local_owner, tmp_path: Path, monkeypatch
):
    _exercise_native_lifecycle(local_owner, tmp_path, monkeypatch)


def _exercise_local_runner_closes_pipe_on_select_read_and_kill_failures(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    owner, _env, module = local_owner
    popen_original = _RecordingPopen()
    spawned = popen_original.spawned
    counters = popen_original.counters
    select_original = module.select.select

    def select_fault(*args, **kwargs):
        if spawned:
            raise OSError("select fault")
        return select_original(*args, **kwargs)

    monkeypatch.setattr(module.subprocess, "Popen", popen_original)
    monkeypatch.setattr(module.select, "select", select_fault)
    before = len(spawned)
    with pytest.raises(OSError, match="select fault"):
        owner.searcher._run_local_rg(
            _child("import time; time.sleep(30)"),
            cwd=str(tmp_path),
            max_lines=1,
            merge_stderr=False,
        )
    assert len(spawned) == before + 1
    _assert_reaped(spawned[-1], counters[-1])
    monkeypatch.undo()

    read_original = module.os.read
    read_while_live: list[bool] = []

    def popen_then_read_fault(*args, **kwargs):
        proc = popen_original(*args, **kwargs)
        stdout = proc.stdout
        assert stdout is not None

        def read_fault(fd, size):
            if fd == stdout.fileno():
                read_while_live.append(proc.poll() is None)
                raise OSError("read fault")
            return read_original(fd, size)

        monkeypatch.setattr(module.os, "read", read_fault)
        return proc

    monkeypatch.setattr(module.subprocess, "Popen", popen_then_read_fault)
    before = len(spawned)
    with pytest.raises(OSError, match="read fault"):
        owner.searcher._run_local_rg(
            _child("import sys,time; print('ready', flush=True); time.sleep(600)"),
            cwd=str(tmp_path),
            max_lines=1,
            merge_stderr=False,
        )
    assert len(spawned) == before + 1
    assert read_while_live == [True]
    _assert_reaped(spawned[-1], counters[-1])
    monkeypatch.undo()

    monkeypatch.setattr(
        module,
        "_kill_process_group_posix",
        lambda _owner: (_ for _ in ()).throw(PermissionError()),
    )

    def kill_fails(*args, **kwargs):
        proc = popen_original(*args, **kwargs)
        monkeypatch.setattr(proc, "kill", _kill_fault)
        return proc

    monkeypatch.setattr(module.subprocess, "Popen", kill_fails)
    try:
        with pytest.raises(RuntimeError, match="could not be stopped"):
            owner.searcher._run_local_rg(
                _child("import time; time.sleep(30)"),
                cwd=str(tmp_path),
                timeout=0.05,
                max_lines=1,
                merge_stderr=False,
            )
    finally:
        # Undo restores the real kill on the deliberately stranded child, then this
        # finalizer stops it on every outcome so no test leaks a process.
        proc = spawned[-1]
        monkeypatch.undo()
        proc.kill()
        proc.wait(timeout=2)
    _assert_reaped(proc, counters[-1])


@pytest.mark.platforms("macos")
def test_local_runner_closes_pipe_on_select_read_and_kill_failures_macos(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_closes_pipe_on_select_read_and_kill_failures(
        local_owner, tmp_path, monkeypatch
    )


@pytest.mark.platforms("linux")
def test_local_runner_closes_pipe_on_select_read_and_kill_failures_linux(
    local_owner, tmp_path: Path, monkeypatch
) -> None:
    _exercise_local_runner_closes_pipe_on_select_read_and_kill_failures(
        local_owner, tmp_path, monkeypatch
    )


def _exercise_local_runner_preserves_ordinary_exit_codes_and_merged_diagnostics(
    local_owner, tmp_path: Path
) -> None:
    owner, _env, _module = local_owner
    zero = owner.searcher._run_local_rg(
        _child("print('payload')"), cwd=str(tmp_path), max_lines=2, merge_stderr=True
    )
    one = owner.searcher._run_local_rg(
        _child("import sys; print('nomatch'); sys.exit(1)"),
        cwd=str(tmp_path),
        max_lines=2,
        merge_stderr=True,
    )
    two = owner.searcher._run_local_rg(
        _child("import sys; print('rg: bad pattern', file=sys.stderr); sys.exit(2)"),
        cwd=str(tmp_path),
        max_lines=2,
        merge_stderr=True,
    )
    assert (zero.result.exit_code, one.result.exit_code, two.result.exit_code) == (
        0,
        1,
        2,
    )
    assert zero.result.stdout == "payload\n"
    assert one.result.stdout == "nomatch\n"
    assert two.result.stdout == "rg: bad pattern\n"


@pytest.mark.platforms("macos")
def test_local_runner_preserves_ordinary_exit_codes_and_merged_diagnostics_macos(
    local_owner, tmp_path: Path
) -> None:
    _exercise_local_runner_preserves_ordinary_exit_codes_and_merged_diagnostics(
        local_owner, tmp_path
    )


@pytest.mark.platforms("linux")
def test_local_runner_preserves_ordinary_exit_codes_and_merged_diagnostics_linux(
    local_owner, tmp_path: Path
) -> None:
    _exercise_local_runner_preserves_ordinary_exit_codes_and_merged_diagnostics(
        local_owner, tmp_path
    )


def _stock_native_owner(tmp_path: Path) -> ShellFileOperations:
    """The stock upstream owner on a real local environment, with the deterministic
    modified-order fixture the registry parity case uses."""
    (tmp_path / "one.py").write_text("needle first\nneedle second\n", encoding="utf-8")
    (tmp_path / "two.py").write_text("other\n", encoding="utf-8")
    os.utime(tmp_path / "one.py", (1, 1))
    os.utime(tmp_path / "two.py", (2, 2))
    owner = ShellFileOperations(LocalEnvironment(cwd=str(tmp_path)))
    assert owner._native_read_enabled(), "native rg lane must be active for this case"
    return owner


def _is_rg_argv(argv: object) -> bool:
    """An argv ripgrep child, as opposed to the shell child of a capability probe.

    ``monkeypatch.setattr(module.subprocess, "Popen", ...)`` rebinds the attribute on the
    shared stdlib module, so every spawn in the process arrives at the wrapper; only the
    native lane's own children are in scope here.
    """
    if not isinstance(argv, (list, tuple)) or not argv:
        return False
    # The native POSIX launcher may lower ripgrep's priority with an exec-in-place prefix.
    command = argv[3:] if os.path.basename(str(argv[0])) == "nice" and len(argv) >= 4 and argv[1] == "-n" else argv
    return bool(command) and os.path.basename(str(command[0])).startswith("rg")


def _rg_spawns(recorded: list[tuple[object, subprocess.Popen]]) -> list[subprocess.Popen]:
    return [proc for argv, proc in recorded if _is_rg_argv(argv)]


def _exercise_native_rg_records_the_group_it_spawned(tmp_path: Path, monkeypatch) -> None:
    """The stock native rg lane owns a fresh process group and must record it at spawn.

    ``_kill_process_group_posix`` re-raises ``ProcessLookupError`` when ``os.getpgid``
    finds nothing AND no group was recorded, so the recorded group is the whole reason
    the shared teardown can stay on its own error paths.
    """
    module = importlib.import_module("tools.builtin.files.search")
    owner = _stock_native_owner(tmp_path)
    popen_original = module.subprocess.Popen
    recorded: list[tuple[object, subprocess.Popen]] = []

    def record(*args, **kwargs):
        proc = popen_original(*args, **kwargs)
        recorded.append((args[0] if args else kwargs.get("args"), proc))
        return proc

    monkeypatch.setattr(module.subprocess, "Popen", record)
    result = owner.searcher._dispatch_search("*.py", ".", "files", None, 1, 0, "content", 0, "modified")
    assert result.error is None
    assert result.files == ["./two.py"]
    assert result.truncated is True
    spawned = _rg_spawns(recorded)
    assert spawned, "the native lane must spawn rg itself"
    for proc in spawned:
        # start_new_session=True makes each child its own session and group leader, so the
        # group the teardown has to signal is exactly the child's own pid.
        assert getattr(proc, "_hermes_pgid", None) == proc.pid
        assert proc.returncode is not None, "every spawned child is reaped before returning"


@pytest.mark.platforms("macos")
def test_native_rg_records_the_group_it_spawned_macos(tmp_path: Path, monkeypatch) -> None:
    _exercise_native_rg_records_the_group_it_spawned(tmp_path, monkeypatch)


@pytest.mark.platforms("linux")
def test_native_rg_records_the_group_it_spawned_linux(tmp_path: Path, monkeypatch) -> None:
    _exercise_native_rg_records_the_group_it_spawned(tmp_path, monkeypatch)


def _exercise_native_rg_survives_a_child_gone_before_teardown(tmp_path: Path, monkeypatch) -> None:
    """A child that disappears between the caller's ``poll()`` and the teardown's
    ``os.getpgid`` must not turn a completed search into ``[Errno 3] No such process``.

    That is the observed failure: rg exits in that window, the escaping
    ``ProcessLookupError`` is stringified by ``search_files_tool`` and replaces the whole
    result AFTER its output was already drained. The window is forced here instead of
    raced — the real child really exits and is really reaped before the teardown runs, so
    the assertion is deterministic rather than a microsecond-wide flake.
    """
    module = importlib.import_module("tools.builtin.files.search")
    owner = _stock_native_owner(tmp_path)
    popen_original = module.subprocess.Popen
    recorded: list[tuple[object, subprocess.Popen]] = []

    def popen_gone_before_teardown(*args, **kwargs):
        proc = popen_original(*args, **kwargs)
        argv = args[0] if args else kwargs.get("args")
        recorded.append((argv, proc))
        if not _is_rg_argv(argv):
            return proc
        real_poll = proc.poll
        pending = [True]

        def poll_running_once():
            if pending[0]:
                pending[0] = False
                # Block until the real child has exited and been reaped, then answer the
                # teardown gate the way the observed schedule did: still running to the
                # caller, already gone to os.getpgid.
                proc.wait(timeout=60)
                return None
            return real_poll()

        proc.poll = poll_running_once
        return proc

    monkeypatch.setattr(module.subprocess, "Popen", popen_gone_before_teardown)
    result = owner.searcher._dispatch_search("*.py", ".", "files", None, 1, 0, "content", 0, "modified")
    assert result.error is None, result.error
    assert result.files == ["./two.py"], "the drained output must survive the teardown"
    assert result.truncated is True
    spawned = _rg_spawns(recorded)
    assert spawned, "the native lane must spawn rg itself"
    for proc in spawned:
        assert getattr(proc, "_hermes_pgid", None) == proc.pid
        assert proc.returncode is not None


@pytest.mark.platforms("macos")
def test_native_rg_survives_a_child_gone_before_teardown_macos(tmp_path: Path, monkeypatch) -> None:
    _exercise_native_rg_survives_a_child_gone_before_teardown(tmp_path, monkeypatch)


@pytest.mark.platforms("linux")
def test_native_rg_survives_a_child_gone_before_teardown_linux(tmp_path: Path, monkeypatch) -> None:
    _exercise_native_rg_survives_a_child_gone_before_teardown(tmp_path, monkeypatch)
