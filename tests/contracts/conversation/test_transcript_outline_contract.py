# FORK-FILE messages-only-page
"""Contract cases for ``MessageRepository.read_transcript_outline``.

The messages-only page finds a few messages among many tool rows. The outline gives it the rows of
``read_transcript_page`` without tool results and reasoning, and the cursor of each row it can stop at.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage, TranscriptRead, TranscriptView
from persistence.conversation.sessions import NewSession
from persistence.core.identity import SessionId

ONE = SessionId("outline-one")
TIP = SessionId("outline-tip")
READ = TranscriptRead(view=TranscriptView.DISPLAY, limit=5, latest=True, include_lineage=True)


def _turn(turn: int, clock: float) -> list[NewMessage]:
    def message(step: int, role, content, **fields) -> NewMessage:
        return NewMessage(role=role, content=content, timestamp=clock + step, **fields)

    call = {"id": f"call-{turn}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    return [message(0, "user", f"ask {turn}"),
            message(1, "assistant", "", tool_calls=(call,), reasoning="why", reasoning_details=({"text": "why"},)),
            message(2, "tool", f"result {turn}", tool_name="terminal", tool_call_id=f"call-{turn}"),
            message(3, "assistant", f"reply {turn}", reasoning="why")]


@pytest.fixture
def store(backend, scope_a):
    """``ONE``: a chat with an archived part. ``TIP``: its continuation after a rotation, with copied rows."""
    store = backend.open(scope_a)
    store.sessions.create(NewSession(session_id=ONE, source="desktop", model="mock"))
    for turn in range(6):
        store.messages.append_batch(ONE, _turn(turn, 1_780_000_000.0 + 10 * turn))
        if turn == 2:
            store.messages.compact(ONE, [NewMessage(role="user", content="summary", timestamp=1_780_000_025.0)],
                                   watermark=store.messages.active_watermark(ONE))
    return store


def _rotate(store) -> None:
    carried = store.messages.read_transcript(ONE)[-4:]
    store.lineage.publish_compression_child(
        ONE, CompressionChild(session_id=TIP, source="desktop", model="mock"),
        [NewMessage(role=row.role, content=row.content, timestamp=row.timestamp, message_uid=row.message_uid,
                    tool_calls=tuple(row.tool_calls or ()), tool_name=row.tool_name, tool_call_id=row.tool_call_id)
         for row in carried], require_compression_lease=False)
    for turn in range(6, 9):
        store.messages.append_batch(TIP, _turn(turn, 1_780_000_000.0 + 10 * turn))


@pytest.mark.parametrize("view", [TranscriptView.DISPLAY, TranscriptView.ACTIVE])
@pytest.mark.parametrize("rotated", [False, True])
def test_an_outline_walk_gives_the_rows_and_cursors_of_the_full_read(store, view, rotated):
    if rotated:
        _rotate(store)
    chat, read = TIP if rotated else ONE, replace(READ, view=view)
    full = store.messages.read_transcript_page(chat, replace(read, limit=500)).rows
    walked, request = [], read
    while True:
        page = store.messages.read_transcript_outline(chat, request)
        walked[:0] = page.rows
        for row in page.rows:
            older = [other.id for other in full].index(row.id)
            if row.content and older:
                start = store.messages.read_transcript_page(chat, replace(read, limit=len(full) - older)).next_cursor
                assert page.cursors[row.id] == start
        if not page.has_more:
            assert page.next_cursor is None
            break
        assert page.next_cursor is not None
        request = replace(read, before_cursor=page.next_cursor)
    kept = [row for row in full if row.role != "tool"]
    assert len(kept) < len(full) and any(row.reasoning for row in kept)
    assert walked == [replace(row, reasoning=None, reasoning_details=None) for row in kept]


def test_an_outline_is_a_latest_read_of_its_own_chat(store):
    store.sessions.create(NewSession(session_id=SessionId("other"), source="desktop", model="mock"))
    for request in (replace(READ, latest=False), replace(READ, offset=1), replace(READ, limit=None), replace(READ, limit=0)):
        with pytest.raises(ValueError):
            store.messages.read_transcript_outline(ONE, request)
    cursor = store.messages.read_transcript_outline(ONE, READ).next_cursor
    with pytest.raises(ValueError):
        store.messages.read_transcript_outline(SessionId("other"), replace(READ, before_cursor=cursor))
    assert store.messages.read_transcript_outline(SessionId("other"), READ).rows == ()
