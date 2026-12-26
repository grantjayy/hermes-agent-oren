# FORK-FILE kanban-low-memory-turns
"""Turns for Kanban cards while memory is low (``kanban.low_memory``).

A burst of cards takes the memory that the boards in ``first_boards`` need. So while less than ``below_gb``
is available, any other board starts its next card ``seconds_apart`` after its last one. A card that has
waited ``max_wait_seconds`` may start regardless. Both clocks are what the board recorded, so every process
that dispatches keeps the same ones.
"""

from __future__ import annotations

import sqlite3
import time
from fnmatch import fnmatchcase
from typing import Any, Callable, Mapping, Optional, Sequence


def cards_with_a_turn(
    conn: sqlite3.Connection, board: str, cards: Sequence[str], setting: Any, memory: Callable[[], Mapping[str, Any]],
) -> Optional[set[str]]:
    """The *cards* of *board* that may start now, or ``None`` when nothing limits them."""
    from hermes_cli.kanban_db_dispatch import _positive_int  # a mistyped number means its default, not a failed tick

    if not isinstance(setting, dict) or any(fnmatchcase(board, str(name)) for name in setting.get("first_boards") or ()):
        return None
    available = memory().get("mem_available_kib")
    if available is None or available >= _positive_int(setting.get("below_gb"), 0) * 1024**2:
        return None
    now = int(time.time())
    last = conn.execute("SELECT created_at FROM task_events WHERE kind = 'spawned' ORDER BY id DESC LIMIT 1").fetchone()
    if last is None or now - last[0] >= _positive_int(setting.get("seconds_apart"), 120):
        return set(cards)
    # A card waits since it was created, since it was released, or since its last run ended, whichever came last.
    waited = conn.execute(
        f"SELECT id FROM tasks t WHERE id IN ({','.join('?' * len(cards))}) AND max(created_at,"
        " coalesce((SELECT max(created_at) FROM task_events WHERE task_id = t.id"
        " AND kind IN ('promoted', 'promoted_manual', 'unblocked', 'status')), 0),"
        " coalesce((SELECT max(ended_at) FROM task_runs WHERE task_id = t.id), 0)) <= ?",
        (*cards, now - _positive_int(setting.get("max_wait_seconds"), 1800)))
    return {row[0] for row in waited}
