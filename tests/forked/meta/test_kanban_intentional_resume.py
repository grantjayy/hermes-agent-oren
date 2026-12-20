# FORK-FILE kanban-intentional-resume
"""A checkpoint can resume once, but is still evidence against duplicate work."""

from collections.abc import Iterator
from pathlib import Path
import sqlite3
import time
from typing import Literal

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as dispatch


Pause = Literal["needs_input", "dependency", "scheduled"]
CHECKPOINT = "Continue review of https://github.com/example/project/pull/0"


@pytest.fixture
def board(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[sqlite3.Connection]:
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    # Comments, releases and even a second claim can share one clock tick.
    monkeypatch.setattr(time, "time", lambda: 1_800_000_000.0)
    kb.init_db()
    with kbc.connect_closing() as conn:
        yield conn


def _checkpoint(conn: sqlite3.Connection) -> tuple[str, int]:
    task_id = kb.create_task(conn, title="Finish review", assignee="default")
    claimed = kb.claim_task(conn, task_id)
    assert claimed is not None and claimed.current_run_id is not None
    kb.add_comment(conn, task_id, "default", CHECKPOINT)
    return task_id, claimed.current_run_id


def _release(conn: sqlite3.Connection, task_id: str, run_id: int, pause: Pause) -> None:
    if pause == "dependency":
        parent = kb.create_task(conn, title="Check results")
        kb.link_tasks(conn, parent, task_id, expected_child_run_id=run_id)
        assert kb.block_task(
            conn, task_id, kind=pause, reason="Wait for results", expected_run_id=run_id
        )
        parked = kb.get_task(conn, task_id)
        assert parked is not None and parked.status == "todo"
        assert not dispatch.dispatch_once(conn, dry_run=True).spawned
        assert kb.complete_task(conn, parent, result="Results verified")
    else:
        if pause == "scheduled":
            assert kb.schedule_task(
                conn, task_id, reason="Wait for response", expected_run_id=run_id
            )
        else:
            assert kb.block_task(
                conn,
                task_id,
                kind=pause,
                reason="Which option?",
                expected_run_id=run_id,
            )
        assert not dispatch.dispatch_once(conn, dry_run=True).spawned
        kb.add_comment(conn, task_id, "operator", "Use the first option")
        assert kb.unblock_task(conn, task_id)
    ready = kb.get_task(conn, task_id)
    assert ready is not None and ready.status == "ready"


@pytest.mark.parametrize(
    ("pause", "outcome"),
    [
        ("needs_input", "reclaimed"),
        ("dependency", "spawn_failed"),
        ("scheduled", "crashed"),
        ("needs_input", "auth"),
    ],
)
def test_resume_is_spent_at_claim_even_if_launch_or_worker_fails(
    board: sqlite3.Connection,
    monkeypatch: pytest.MonkeyPatch,
    pause: Pause,
    outcome: str,
) -> None:
    task_id, first = _checkpoint(board)
    _release(board, task_id, first, pause)
    kb.add_comment(board, task_id, "operator", "Keep the same branch")
    attempts: list[kb.Task] = []

    def launch(task: kb.Task, workspace: str, *, board: str | None) -> int | None:
        attempts.append(task)
        if outcome == "spawn_failed":
            raise RuntimeError("Launcher stopped")
        if outcome == "auth":
            raise RuntimeError("Provider authentication failed")
        if outcome == "crashed":
            return 70001
        return None

    monkeypatch.setattr(dispatch, "_process_fingerprint", lambda pid: None)
    preview = dispatch.dispatch_once(board, dry_run=True)
    tick = dispatch.dispatch_once(board, spawn_fn=launch)
    assert tick.respawn_guarded == []
    assert preview.spawned == [(task_id, "default", "")]
    assert len(attempts) == 1, tick
    resumed = attempts[0]
    assert (resumed.id, resumed.assignee, resumed.status) == (
        task_id,
        "default",
        "running",
    )
    assert resumed.current_run_id is not None and resumed.current_run_id > first
    assert CHECKPOINT in kb.build_worker_context(board, task_id)
    if outcome in ("spawn_failed", "auth"):
        assert tick.spawned == []
    else:
        assert [row[0] for row in tick.spawned] == [task_id]
        if outcome == "crashed":
            monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
            monkeypatch.setattr(kb, "_pid_alive", lambda pid: False)
        else:
            assert not dispatch.dispatch_once(board, spawn_fn=launch).spawned
            assert kb.reclaim_task(board, task_id)

    reason = "blocker_auth" if outcome == "auth" else "active_pr"
    retry = dispatch.dispatch_once(board, spawn_fn=launch)
    if outcome == "crashed":
        assert retry.crashed == [task_id]
    assert retry.respawn_guarded == [(task_id, reason)]
    assert dispatch.dispatch_once(board, spawn_fn=launch).respawn_guarded == [
        (task_id, reason)
    ]
    assert len(attempts) == 1
    ready = kb.get_task(board, task_id)
    assert ready is not None and ready.status == "ready"
    assert [(r.id, r.outcome) for r in kb.list_runs(board, task_id)] == [
        (first, "scheduled" if pause == "scheduled" else "blocked"),
        (resumed.current_run_id, "spawn_failed" if outcome == "auth" else outcome),
    ]


@pytest.mark.parametrize(
    "case",
    ["new_link", "while_parked", "timer", "promote", "link", "synthetic", "status"],
)
def test_only_a_released_worker_checkpoint_can_resume(
    board: sqlite3.Connection, case: str
) -> None:
    task_id, first = _checkpoint(board)
    if case == "new_link":
        _release(board, task_id, first, "needs_input")
        kb.add_comment(board, task_id, "default", CHECKPOINT)
    elif case == "while_parked":
        assert kb.block_task(board, task_id, kind="needs_input", expected_run_id=first)
        kb.add_comment(board, task_id, "default", CHECKPOINT)
        assert kb.unblock_task(board, task_id)
    elif case == "timer":
        assert kb.schedule_task(
            board, task_id, until="2000-01-01T00:00:00Z", expected_run_id=first
        )
    elif case in ("promote", "status"):
        assert kb.block_task(board, task_id, kind="needs_input", expected_run_id=first)
        if case == "promote":
            assert kb.promote_task(board, task_id, actor="operator") == (True, None)
        else:
            with kb.write_txn(board):
                board.execute(
                    "UPDATE tasks SET status = 'ready' WHERE id = ?", (task_id,)
                )
                kb._append_event(board, task_id, "status", {"status": "ready"})
    else:
        assert kb.reclaim_task(board, task_id)
        if case == "link":
            parent = kb.create_task(board, title="Later prerequisite")
            assert kb.link_tasks(board, parent, task_id)
            assert kb.complete_task(board, parent, result="Satisfied")
        else:
            assert kb.block_task(
                board, task_id, kind="needs_input", reason="Reclassify"
            )
            assert kb.unblock_task(board, task_id)

    before = kb.list_runs(board, task_id)
    tick = dispatch.dispatch_once(board, spawn_fn=lambda *args, **kwargs: None)
    assert tick.respawn_guarded == [(task_id, "active_pr")]
    assert tick.spawned == []
    assert kb.list_runs(board, task_id) == before


def test_consumed_resume_cannot_be_reused_during_the_claim_window(
    board: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id, first = _checkpoint(board)
    _release(board, task_id, first, "needs_input")
    real_claim = kb.claim_task

    def competing_claim(
        conn: sqlite3.Connection,
        tid: str,
        *,
        ttl_seconds: int | None,
        expect_assignee: str,
    ) -> kb.Task | None:
        # The dispatch lock excludes other ticks, not manual claim/reclaim.
        with kbc.connect_closing() as other:
            assert real_claim(other, tid) is not None
            assert kb.reclaim_task(other, tid)
        return real_claim(
            conn, tid, ttl_seconds=ttl_seconds, expect_assignee=expect_assignee
        )

    monkeypatch.setattr(kb, "claim_task", competing_claim)
    tick = dispatch.dispatch_once(board, spawn_fn=lambda *args, **kwargs: None)
    assert tick.spawned == []
    assert [run.outcome for run in kb.list_runs(board, task_id)] == [
        "blocked",
        "reclaimed",
    ]
    assert dispatch.dispatch_once(board, dry_run=True).respawn_guarded == [
        (task_id, "active_pr")
    ]


def test_unblock_waits_for_remaining_parent_then_finishes(
    board: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_id, first = _checkpoint(board)
    # A checkpoint from an earlier second does not need same-tick tie breaking.
    monkeypatch.setattr(time, "time", lambda: 1_800_000_001.0)
    parent = kb.create_task(board, title="Confirm input")
    kb.link_tasks(board, parent, task_id, expected_child_run_id=first)
    assert kb.block_task(board, task_id, kind="needs_input", expected_run_id=first)
    assert kb.unblock_task(board, task_id)
    waiting = kb.get_task(board, task_id)
    assert waiting is not None and waiting.status == "todo"
    assert not dispatch.dispatch_once(board, dry_run=True).spawned
    assert kb.complete_task(board, parent, result="Confirmed")
    tick = dispatch.dispatch_once(board, spawn_fn=lambda *args, **kwargs: None)
    assert [row[0] for row in tick.spawned] == [task_id]
    running = kb.get_task(board, task_id)
    assert running is not None and running.current_run_id is not None
    assert kb.complete_task(
        board, task_id, result="Review finished", expected_run_id=running.current_run_id
    )
    assert not dispatch.dispatch_once(board, dry_run=True).spawned
    assert [run.outcome for run in kb.list_runs(board, task_id)] == [
        "blocked",
        "completed",
    ]


def test_host_refusal_preserves_cooldown_and_does_not_restore_the_resume(
    board: sqlite3.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    from hermes_cli.kanban_worker_preflight import ProfileConfigUnavailable

    task_id, first = _checkpoint(board)
    _release(board, task_id, first, "needs_input")

    def unavailable(task: kb.Task, workspace: str, *, board: str | None) -> None:
        raise ProfileConfigUnavailable("Configuration backend offline")

    tick = dispatch.dispatch_once(board, spawn_fn=unavailable)
    assert not tick.spawned and not tick.auto_blocked
    task = kb.get_task(board, task_id)
    assert task is not None and task.consecutive_failures == 0
    assert dispatch.dispatch_once(board, dry_run=True).respawn_guarded == [
        (task_id, "infrastructure_cooldown")
    ]
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    assert dispatch.dispatch_once(board, spawn_fn=unavailable).respawn_guarded == [
        (task_id, "active_pr")
    ]
    assert [run.outcome for run in kb.list_runs(board, task_id)] == [
        "blocked",
        "spawn_failed",
    ]
