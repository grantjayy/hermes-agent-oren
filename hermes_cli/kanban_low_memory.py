# FORK-FILE kanban-low-memory-turns
"""Turns for Kanban cards while memory is low (``kanban.low_memory``).

A burst of cards takes the memory that the boards in ``first_boards`` need. So while less than ``below_gb``
is available, any other board starts its next card ``seconds_apart`` after its last one. A card that has
waited ``max_wait_seconds`` may start regardless.
"""

from __future__ import annotations

import time
from fnmatch import fnmatchcase
from typing import Any, Callable, Iterable, Mapping, Optional

# Per board: since when each startable card waits, and when the last card started. Only the process that
# dispatches needs them, and a restart just starts the waits again.
_waiting_since: dict[Optional[str], dict[str, float]] = {}
_last_start: dict[Optional[str], float] = {}


def cards_with_a_turn(
    board: Optional[str], cards: Iterable[str], setting: Any, memory: Callable[[], Mapping[str, Any]],
) -> Optional[set[str]]:
    """The *cards* of *board* that may start now, or ``None`` when nothing limits them."""
    from hermes_cli.kanban_db_dispatch import _positive_int  # a mistyped number means its default, not a failed tick

    if not isinstance(setting, dict) or any(fnmatchcase(board or "", str(name)) for name in setting.get("first_boards") or ()):
        return None
    now, before = time.monotonic(), _waiting_since.get(board, {})
    waiting = _waiting_since[board] = {card: before.get(card, now) for card in cards}
    available = memory().get("mem_available_kib")
    if available is None or available >= _positive_int(setting.get("below_gb"), 0) * 1024**2:
        return None
    if now - _last_start.get(board, float("-inf")) >= _positive_int(setting.get("seconds_apart"), 120):
        return set(waiting)
    longest = _positive_int(setting.get("max_wait_seconds"), 1800)
    return {card for card, since in waiting.items() if now - since >= longest}


def note_start(board: Optional[str]) -> None:
    """A card of *board* just started."""
    _last_start[board] = time.monotonic()
