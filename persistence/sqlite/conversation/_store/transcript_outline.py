# FORK-FILE messages-only-page
"""The newest rows of a chat but its tool results and its reasoning (``MessageRepository.read_transcript_outline``).

The messages-only page walks hundreds of tool rows to find a few messages. Read whole, each row costs its reasoning,
its provider reasoning items and its tool result, and the page then needs one more read for the cursor of the
message it stops at. This read leaves those in the store and names the cursor of every row a page can stop at. Which
rows a page has, their order and their cursors come from the helpers of the full read (``transcript_paging``,
``lineage_tail``), so tool results take part until the page is cut and are dropped after that.
"""

from __future__ import annotations

from typing import Any, NamedTuple, Optional

from persistence.conversation.messages import TranscriptCursor, TranscriptRead, TranscriptView
from persistence.core.identity import MessageId, SessionId
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.lineage_tail import _reach, _read_suffix, _suffix_starts, slice_lineage_rows
from persistence.sqlite.conversation._store.messages import (
    _active_clause, _dedupe_display_generations, _display_rows_from_conn, _display_set, _ensure_display_order,
    _resume_lineage_ids, _row_to_message_dict,
)
from persistence.sqlite.conversation._store.messages_sql import _lineage_rows_sql
from persistence.sqlite.conversation._store.sql_common import _in_one_read
from persistence.sqlite.conversation._store.stored_reads import _transcript_cursor_slot, _transcript_durable_firsts
from persistence.sqlite.conversation._store.tool_preview import OUTLINE, outline_columns
from persistence.sqlite.conversation._store.transcript_paging import _read_plain_page

#: The most rows of a lineage one outline hands out, in sizes of its request: a wider search than asked for (the
#: search grows by this factor too) is not read again for the next page, and a whole lineage is not decoded.
_WINDOW = 4


class _Rows(NamedTuple):
    """The rows of a page, whether older ones follow, and the cursor key ``(position, durable id)`` of its ``_ends``."""

    rows: list[Any]
    has_more: bool
    keys: dict[int, tuple[int, int]]


def get_outline(holder: StoreHolder, session_id: str, request: TranscriptRead) -> Optional[tuple[
        list[dict[str, Any]], bool, Optional[TranscriptCursor], dict[MessageId, TranscriptCursor]]]:
    """``(rows, has_more, next cursor, cursors by row id)``, or None for a chat whose display index is not built yet."""
    if not request.latest or request.offset or not request.limit or request.limit < 0:
        raise ValueError("an outline is a latest read with a positive limit and no offset")
    session_ids = _resume_lineage_ids(holder, session_id) if request.include_lineage else [session_id]
    if request.before_cursor is not None and not request.before_cursor.matches_lineage(session_ids):
        raise ValueError("before_cursor does not belong to this session lineage")
    if len(session_ids) > 1:
        found = _lineage_rows(holder, session_ids, request, request.limit)
    elif request.view is not TranscriptView.DISPLAY:
        found = _plain_rows(holder, session_id, request, request.limit)
    elif _ensure_display_order(holder, session_id):
        found = _indexed_rows(holder, session_id, request, request.limit)
    else:
        return None

    root = SessionId(session_ids[0])
    cursors = {MessageId(row_id): TranscriptCursor.for_lineage(
        position=int(position), durable_id=MessageId(int(durable)), view=request.view, lineage_root=root)
        for row_id, (position, durable) in found.keys.items()}
    next_cursor = cursors[found.rows[0]["id"]] if found.has_more else None
    rows = [_row_to_message_dict(holder, row, warn_context="get_outline", summary_flag=True)
            for row in found.rows if row["role"] != "tool"]
    return rows, found.has_more, next_cursor, cursors


def _only_calls(row: Any) -> bool:
    content = row["content"]
    blank = content is None or isinstance(content, str) and not content.strip()
    return row["role"] == "tool" or bool(
        row["role"] == "assistant" and row["tool_calls"] and blank and not row["codex_message_items"])


def _ends(rows: list[Any]) -> list[Any]:
    """The rows a page can start at: the first one, and those with something to read. Finding a row's durable id
    reads the row again, so the many rows that only call tools go without a cursor."""
    return [row for index, row in enumerate(rows) if not index or not _only_calls(row)]


def _clause(view: TranscriptView) -> str:
    return _active_clause(view is TranscriptView.ALL, view is TranscriptView.DISPLAY)


def _plain_rows(holder: StoreHolder, session_id: str, request: TranscriptRead, limit: int) -> _Rows:
    rows, has_more, _next = _read_plain_page(
        holder, session_id, view=request.view, active_clause=_clause(request.view), limit=limit, offset=0, latest=True,
        after_id=None, before_cursor=request.before_cursor, with_pagination=True, tool_preview_chars=OUTLINE,
        extra_whole_tool_names=frozenset())
    return _Rows(rows, has_more, {row["id"]: (row["id"], row["id"]) for row in _ends(rows)})


def _indexed_rows(holder: StoreHolder, session_id: str, request: TranscriptRead, limit: int) -> _Rows:
    cursor = request.before_cursor

    def read(conn):
        before = None
        if cursor is not None:
            slot = _transcript_cursor_slot(conn, session_id, int(cursor.durable_id))
            before = cursor.position if slot is None else slot
        found = _display_rows_from_conn(conn, session_id, limit=limit + 1, latest=True, after=before,
                                        tool_preview_chars=OUTLINE)
        rows = found[-limit:]
        durable = _transcript_durable_firsts(conn, session_id, _ends(rows))
        return _Rows(rows, len(found) > limit, {row["id"]: (row["display_order"], durable[row["id"]]) for row in _ends(rows)})
    return _in_one_read(holder, read)


def _lineage_rows(holder: StoreHolder, session_ids: list[str], request: TranscriptRead, limit: int) -> _Rows:
    display, clause, cursor = request.view is TranscriptView.DISPLAY, _clause(request.view), request.before_cursor
    # The display key of a tool result holds its body, so this read still needs the bodies.
    columns = holder._read_retrying_ioerr(lambda conn: outline_columns(conn, "messages", tool_bodies=True))

    def page(rows: list[Any], size: int) -> tuple[list[Any], bool]:
        return slice_lineage_rows(rows, first_ids, positions, limit=size, offset=0, latest=True, before_cursor=cursor)

    def keyed(rows: list[Any], has_more: bool) -> _Rows:
        return _Rows(rows, has_more, {row["id"]: (positions[row["id"]], first_ids[row["id"]]) for row in _ends(rows)})

    for start, since in _suffix_starts(holder, session_ids, limit, cursor):
        suffix = _read_suffix(holder, session_ids, start, display=display, active_clause=clause, since=since,
                              columns=columns)
        if suffix is None:
            break
        first_ids: dict[int, int] = {}
        positions: dict[int, int] = {}
        members: dict = {}
        rows = _dedupe_display_generations(holder, suffix.rows, drop_removed=display, first_ids=first_ids,
                                           sort_positions=positions, members=members)
        # The two conditions of ``read_lineage_tail_page``: past the reach the rows left out change nothing.
        reach = _reach(suffix, since, members)
        if cursor is None or int(cursor.durable_id) > reach:
            shown, more = page([row for row in rows if positions[row["id"]] > reach], _WINDOW * limit)
            if more or len(shown) > 1:
                return keyed(shown if more else shown[1:], True)  # the first one proves that older rows follow
    first_ids, positions = {}, {}
    sql = _lineage_rows_sql(columns, session_ids, clause)
    whole = _display_set(holder, sql, session_ids) if display else holder._read_all(sql, session_ids)
    return keyed(*page(_dedupe_display_generations(holder, whole, drop_removed=display, first_ids=first_ids,
                                                   sort_positions=positions), _WINDOW * limit))
