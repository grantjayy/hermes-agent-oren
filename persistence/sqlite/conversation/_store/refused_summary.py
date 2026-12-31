# FORK-FILE refused-turn-boundary
"""The refusal cleanup of a turn whose first row a compaction already folded into its summary."""


from __future__ import annotations
from typing import Optional
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _decode_content
from persistence.sqlite.conversation._store.mutation_transcript import rewind_in_transaction


def cut_after_summary(holder: StoreHolder, session_id: str, boundary_row_id: Optional[int]) -> bool:
    """Soft-delete every active row after the summary that holds *boundary_row_id*, the row that started a refused
    turn. False, with nothing changed, when no summary holds it: the caller then cuts at the row itself. The
    message that started the turn is not tagged as refused, because the model still reads it in the summary."""
    if not isinstance(boundary_row_id, int) or boundary_row_id <= 0:
        return False

    def _do(conn) -> bool:
        summary_id = _summary_holding(conn, session_id, boundary_row_id)
        if summary_id is None:
            return False
        tail = conn.execute(
            "SELECT MIN(id) FROM messages WHERE session_id = ? AND active = 1 AND id > ?",
            (session_id, summary_id)).fetchone()[0]
        if tail is not None:
            rewind_in_transaction(holder, conn, session_id, tail, any_role=True)
        return True

    return bool(holder._execute_write(_do))


def _summary_holding(conn, session_id: str, row_id: int) -> Optional[int]:
    """The latest summary, when a compaction folded *row_id*'s message into it, else None.

    The built-in compressor flags its summary. A context engine plugin stores its own as an ordinary user row at the
    head of the transcript; what tells it from a message that the compaction kept is that no older row has its uid."""
    from session_rules.turns import user_originated_turn_view
    folded = conn.execute(
        "SELECT id, active, compacted FROM messages WHERE session_id = ? AND message_uid = "
        "(SELECT message_uid FROM messages WHERE id = ? AND session_id = ? AND role = 'user') ORDER BY id DESC LIMIT 1",
        (session_id, row_id, session_id)).fetchone()
    if folded is None or folded["active"] or not folded["compacted"]:
        return None
    head = conn.execute(
        "SELECT id, role, content, display_kind, message_uid, _compressed_summary FROM messages "
        "WHERE session_id = ? AND active = 1 AND role NOT IN ('session_meta', 'system') "
        "ORDER BY _compressed_summary DESC, CASE WHEN _compressed_summary THEN -id ELSE id END LIMIT 1",
        (session_id,)).fetchone()
    if head is None or head["role"] != "user" or head["id"] < folded["id"]:
        return None
    if head["_compressed_summary"]:
        # A summary that also carries a live message is cut inside the row, by the caller's rewind.
        live = user_originated_turn_view({"role": "user", "content": _decode_content(head["content"])})
        return head["id"] if live is None else None
    copy = conn.execute(
        "SELECT 1 FROM messages WHERE session_id = ? AND message_uid = ? AND id < ? LIMIT 1",
        (session_id, head["message_uid"], head["id"])).fetchone()
    return head["id"] if copy is None and head["message_uid"] and not head["display_kind"] else None
