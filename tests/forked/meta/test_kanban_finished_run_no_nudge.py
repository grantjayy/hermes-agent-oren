# FORK-FILE kanban-finished-run-no-nudge
"""A worker whose own run the board has ended is not told to hand in its card once more."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent.kanban_stop import build_kanban_stop_nudge
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc

# What the transcript shows when the handoff ran inside Code Mode: another tool's name.
CODE_MODE = [
    {"role": "assistant", "tool_calls": [{"id": "1", "function": {"name": "execute_code", "arguments": "{}"}}]},
    {"role": "tool", "name": "execute_code", "tool_call_id": "1", "content": "completed"},
    {"role": "assistant", "content": "Done."},
]


@pytest.fixture
def worker(tmp_path, monkeypatch):
    """A claimed card on a real board, and this process as its worker."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.delenv("HERMES_KANBAN_STOP_NUDGE", raising=False)
    kb.init_db()
    with kbc.connect_closing() as conn:
        card = kb.claim_task(conn, kb.create_task(conn, title="build", assignee="alice"))
    monkeypatch.setenv("HERMES_KANBAN_TASK", card.id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(card.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_DB", str(kb.kanban_db_path()))
    return card


def test_an_open_run_is_nudged(worker):
    assert worker.id in build_kanban_stop_nudge(messages=CODE_MODE)


def test_a_card_completed_inside_code_mode_is_not_nudged(worker):
    with kbc.connect_closing() as conn:
        assert kb.complete_task(conn, worker.id, summary="built", expected_run_id=worker.current_run_id)
    assert build_kanban_stop_nudge(messages=CODE_MODE) is None


def test_the_worker_is_judged_by_its_own_run_when_another_one_has_the_card(worker, monkeypatch):
    with kbc.connect_closing() as conn:
        assert kb.request_review(conn, worker.id, summary="please look", expected_run_id=worker.current_run_id)
        reviewer = kb.claim_review_task(conn, worker.id)
    assert reviewer.current_run_id != worker.current_run_id
    assert build_kanban_stop_nudge(messages=CODE_MODE) is None
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(reviewer.current_run_id))
    assert build_kanban_stop_nudge(messages=CODE_MODE)


def test_an_unreadable_board_keeps_the_nudge_and_is_not_created(worker, monkeypatch, tmp_path):
    missing = tmp_path / "missing.db"
    monkeypatch.setenv("HERMES_KANBAN_DB", str(missing))
    assert build_kanban_stop_nudge(messages=CODE_MODE)
    assert not missing.exists()
