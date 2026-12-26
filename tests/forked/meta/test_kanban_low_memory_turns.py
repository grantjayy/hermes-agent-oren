# FORK-FILE kanban-low-memory-turns
"""While memory is low, a board that does not go first starts its cards one at a time."""

from __future__ import annotations

import json
from itertools import count
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

LOW, ENOUGH = 15, 17  # GB available, with the limit at 16
HOURS_APART = count(100_000, 100_000)  # each test has a time of its own, so that no wait goes from one to the next


@pytest.fixture
def host(tmp_path, monkeypatch):
    """Boards on a host with 15 GB available. `tick(board)` gives the cards it started, by title."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    from hermes_cli import profiles
    monkeypatch.setattr(profiles, "profile_exists", lambda name: True)
    start_time = next(HOURS_APART)

    class Host:
        now = start_time
        available = LOW

        def __init__(self, **setting):
            kanban = {"low_memory": {"below_gb": 16, "first_boards": ["build-*"], **setting}} if setting != {"off": True} else {}
            (home / "config.yaml").write_text(json.dumps({"kanban": kanban}), encoding="utf-8")

        def cards(self, board, *titles, **card):
            kb.create_board(board)
            with kbc.connect_closing(board=board) as conn:
                return [kb.create_task(conn, title=title, assignee="alice", **card) for title in titles]

        def tick(self, board, after=0):
            self.now += after
            started = []
            with kbc.connect_closing(board=board) as conn:
                self.result = kbd.dispatch_once(conn, board=board, spawn_fn=lambda card, *a, **k: started.append(card.title))
            return started

    def start(**setting):
        made = Host(**setting)
        monkeypatch.setattr(kbd.time, "monotonic", lambda: made.now)
        monkeypatch.setattr(kbd, "_memory_pressure_level", lambda *a: "ok")
        monkeypatch.setattr(kbd, "_system_memory_sample", lambda: {} if made.available is None else {
            "mem_available_kib": made.available * 1024**2, "mem_total_kib": 64 * 1024**2})
        return made

    return start


def test_a_burst_starts_one_card_every_two_minutes(host):
    machine = host()
    machine.cards("helpers", "a", "b", "c")
    assert machine.tick("helpers") == ["a"]
    assert machine.tick("helpers", after=119) == []
    assert machine.result.memory_pressure == "low"
    assert machine.tick("helpers", after=1) == ["b"]


def test_a_card_never_waits_longer_than_the_limit(host):
    machine = host(max_wait_seconds=100)
    machine.cards("helpers", "a", "b", "c")
    assert machine.tick("helpers") == ["a"]
    assert machine.tick("helpers", after=99) == []
    assert machine.tick("helpers", after=1) == ["b"]
    assert machine.tick("helpers", after=15) == ["c"]


def test_one_board_does_not_use_up_the_turn_of_another(host):
    machine = host()
    machine.cards("experiment", "a", "b")
    machine.cards("helpers", "c")
    assert machine.tick("experiment") == ["a"]
    assert machine.tick("helpers") == ["c"]


def test_a_waiting_review_takes_a_turn_too(host):
    machine = host()
    [card] = machine.cards("helpers", "review me")
    machine.cards("helpers", "a")
    with kbc.connect_closing(board="helpers") as conn:
        conn.execute("UPDATE tasks SET status = 'review' WHERE id = ?", (card,))
        conn.commit()
    assert len(machine.tick("helpers")) == 1
    assert machine.tick("helpers", after=119) == []
    assert len(machine.tick("helpers", after=1)) == 1


@pytest.mark.parametrize("board, available, setting", [
    ("build-1", LOW, {}), ("helpers", ENOUGH, {}), ("helpers", None, {}), ("helpers", LOW, {"off": True})])
def test_nothing_else_is_limited(host, board, available, setting):
    machine = host(**setting)
    machine.available = available
    machine.cards(board, "a", "b", "c")
    assert machine.tick(board) == ["a", "b", "c"]
    assert machine.result.memory_pressure is None


def test_the_setting_applies_without_a_restart(host):
    machine = host(off=True)
    machine.cards("helpers", "a", "b")
    host()
    assert machine.tick("helpers") == ["a"]
