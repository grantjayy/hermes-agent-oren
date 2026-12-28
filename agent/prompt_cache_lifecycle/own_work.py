# FORK-FILE tool-wait-cache-warming
"""Whether work a session started is still running and will wake it when it ends.

A session that ended its turn on a background process, a delegation or a Kanban card comes back by itself, so
its prompt cache is worth keeping even when no person types into it. A plugin that wakes sessions adds its own
answer with :func:`register_wake_source`.
"""

from __future__ import annotations

import contextlib
import logging
import sqlite3
from typing import Any, Callable

logger = logging.getLogger(__name__)

#: How long after its turn ended a session is kept warm for the work it waits on.
WAIT_SECONDS = 30 * 60.0
#: Card states in which something is moving. A blocked, planned or untriaged card can sit for days.
_MOVING = ("ready", "running", "review")

WakeSource = Callable[[str], bool]
_sources: list[WakeSource] = []


def register_wake_source(source: WakeSource) -> Callable[[], None]:
    """Add ``source(session_key) -> bool``: whether something it tracks will wake that session. It runs on the
    turn and timer threads, so it must be quick. Returns the function that removes it."""
    _sources.append(source)

    def remove() -> None:
        with contextlib.suppress(ValueError):
            _sources.remove(source)

    return remove


def _processes(key: str) -> bool:
    from terminal_backends.process_registry import process_registry

    return process_registry._any_running(
        lambda s: s.session_key == key and not s.exited and (s.notify_on_complete or bool(s.watch_patterns)))


def _delegations(key: str) -> bool:
    from agent.subagents.background import _LIVE_STATES, list_async_delegations

    return any(d.get("session_key") == key and d.get("status") in _LIVE_STATES for d in list_async_delegations())


def _cards(key: str) -> bool:
    """A moving card on any board whose notice goes to the chat (and thread) this session key names."""
    from hermes_cli import kanban_db
    from hermes_cli.kanban_db_boards import list_boards

    query = (
        "SELECT 1 FROM kanban_notify_subs s JOIN tasks t ON t.id = s.task_id "
        f"WHERE t.status IN ({', '.join('?' * len(_MOVING))}) AND s.chat_id != '' "
        "AND instr(?, ':' || s.chat_id || ':') AND (s.thread_id = '' OR instr(?, ':' || s.thread_id || ':')) LIMIT 1")
    route = f":{key}:"
    for board in list_boards(include_archived=False):
        path = kanban_db.kanban_db_path(board=board["slug"])
        if not path.exists():
            continue
        try:
            with contextlib.closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                if conn.execute(query, (*_MOVING, route, route)).fetchone():
                    return True
        except sqlite3.Error:
            logger.debug("own work: board %s is not readable", board["slug"], exc_info=True)
    return False


def awaits_own_work(agent: Any) -> bool:
    """Whether something *agent*'s session started will start its next turn. A source that fails counts as no."""
    key = str(getattr(agent, "_gateway_session_key", None) or "")
    if not key:
        return False
    for source in (_processes, _delegations, _cards, *_sources):
        try:
            if source(key):
                return True
        except Exception:  # health: allow BLE001 -- warming is best effort and must not disturb a turn; logged
            logger.debug("own work: a wake source failed", exc_info=True)
    return False
