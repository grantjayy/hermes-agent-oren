# FORK-FILE session-fingerprint-reuse
"""Fingerprints of a session window that hash a row only when it differs from the last read of the same store.

The change watcher reads up to 10,000 rows after each change to a chat, and nearly all of them are as they were. A
fingerprint depends on nothing but its row, so an equal row keeps the one it had. The rows themselves are still read
every time: no journal has to name what changed.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from typing import Any

from persistence.housekeeping.maintenance import SessionFingerprint, session_fingerprints

# By database file, for one selection of columns: each row of the last window and its fingerprint.
_LAST: dict[str, tuple[tuple[Any, ...], dict[Any, tuple[tuple[Any, ...], SessionFingerprint]]]] = {}


def reused_fingerprints(
    conn: sqlite3.Connection, rows: Iterable[tuple[Any, ...]], fields: tuple[str, ...], *, branch_idx: int | None,
) -> dict[str, SessionFingerprint]:
    """What ``session_fingerprints`` returns for these *rows*, plain tuples of the main database of *conn*."""
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    selection = (fields, branch_idx)
    last = _LAST.get(path)
    known = last[1] if last is not None and last[0] == selection else {}
    id_idx = fields.index("id")
    window: dict[Any, tuple[tuple[Any, ...], SessionFingerprint]] = {}
    for row in rows:
        sid = row[id_idx]
        if not sid:
            continue
        entry = known.get(sid)
        if entry is None or entry[0] != row:
            entry = row, session_fingerprints((row,), fields, branch_idx=branch_idx)[str(sid)]
        window[sid] = entry
    _LAST[path] = selection, window
    return {str(sid): fingerprint for sid, (_, fingerprint) in window.items()}
