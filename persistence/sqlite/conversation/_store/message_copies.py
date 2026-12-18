# FORK-FILE quiet-client-events
"""Every stored copy of named messages across a resume lineage (``MessageRepository.read_message_copies``), and the
prompt a row answers (``MessageRepository.read_answered_prompt``)."""

from __future__ import annotations

import json
from typing import Any, Optional, Sequence

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _resume_lineage_ids, _row_to_message_dict


def get_message_copies(holder: StoreHolder, session_id: str, message_uids: Sequence[str], *,
                       include_ancestors: bool = True) -> list[dict[str, Any]]:
    """The stored rows of *session_id* (or the lineage a display resume materializes) carrying one of
    *message_uids*, active, compaction-archived and rewound alike, in id order."""
    session_ids = _resume_lineage_ids(holder, session_id) if include_ancestors else [session_id]
    uids = sorted({uid for uid in message_uids if uid})
    if not session_ids or not uids:
        return []
    rows = holder._read_all(
        "SELECT * FROM messages WHERE session_id IN (SELECT value FROM json_each(?))"
        " AND message_uid IN (SELECT value FROM json_each(?)) ORDER BY id",
        (json.dumps(session_ids), json.dumps(uids)))
    return [_row_to_message_dict(holder, row, warn_context="get_message_copies", summary_flag=True) for row in rows]


def get_answered_prompt(holder: StoreHolder, message_id: int) -> Optional[dict[str, Any]]:
    """The newest display-visible, not ``hidden`` user row before *message_id* in the session holding it."""
    rows = holder._read_all(
        "SELECT p.* FROM messages p INDEXED BY idx_messages_session_id"
        " WHERE p.session_id = (SELECT session_id FROM messages WHERE id = ?) AND p.role = 'user' AND p.id < ?"
        " AND (p.active = 1 OR p.compacted = 1) AND COALESCE(p.display_kind, '') <> 'hidden'"
        " ORDER BY p.id DESC LIMIT 1", (message_id, message_id))
    return _row_to_message_dict(holder, rows[0], warn_context="get_answered_prompt", summary_flag=True) if rows else None
