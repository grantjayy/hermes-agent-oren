# FORK-FILE kanban-idle-board-count
"""A Kanban board with no card to start does not open the other boards' databases, and the host-wide cap holds."""

from __future__ import annotations

from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def counts(tmp_path, monkeypatch):
    """Two boards, one worker running on the second. Yields the calls that open the other boards."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    monkeypatch.setattr(kbd, "_memory_pressure_level", lambda: "normal")
    kb.init_db()
    kb.create_board("second")
    with kbc.connect(board="second") as conn:
        assert kb.claim_task(conn, kb.create_task(conn, title="busy", assignee="alice")) is not None
    calls = []
    real = kbd.count_running_tasks_other_boards
    monkeypatch.setattr(kbd, "count_running_tasks_other_boards", lambda *a, **k: calls.append(a) or real(*a, **k))
    return calls


def _tick(conn, spawns, cap):
    return kbd.dispatch_once(
        conn, spawn_fn=lambda task, *a, **k: spawns.append(task.id), max_in_progress=cap)


def test_an_idle_board_opens_no_other_board(counts, monkeypatch):
    spawns = []
    with kbc.connect() as conn:
        monkeypatch.setattr(kbd, "_memory_pressure_level", iter(["ok"]).__next__)
        result = _tick(conn, spawns, 1)
    assert counts == [] and spawns == [] and result.memory_pressure is None


@pytest.mark.parametrize("cap, started", [(1, 0), (2, 1), (3, 2)])
def test_a_board_with_cards_keeps_the_host_cap(counts, cap, started):
    spawns = []
    with kbc.connect() as conn:
        for title in "abc":
            kb.create_task(conn, title=title, assignee="alice")
        _tick(conn, spawns, cap)
    assert len(counts) == 1 and len(spawns) == started


@pytest.mark.parametrize("enabled", [True, False])
def test_a_waiting_review_counts_as_a_card_to_start(counts, monkeypatch, enabled):
    monkeypatch.setattr(kbd, "review_dispatch_enabled", lambda: enabled)
    with kbc.connect() as conn:
        card = kb.create_task(conn, title="review me", assignee="alice")
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (card,))
        conn.commit()
        _tick(conn, [], 1)
    assert len(counts) == enabled


@pytest.mark.parametrize("cap, reported", [(1, None), (2, "critical")])
def test_an_idle_board_reports_memory_pressure_unless_the_host_is_full(counts, monkeypatch, cap, reported):
    # A tick decides and reports from one reading; a second one would raise StopIteration.
    monkeypatch.setattr(kbd, "_memory_pressure_level", iter(["critical"]).__next__)
    with kbc.connect() as conn:
        assert _tick(conn, [], cap).memory_pressure == reported
