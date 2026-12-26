# FORK-FILE messages-only-page
"""The messages-only view of a chat (``conversation_only=true``) and the tool calls behind it.

A page holds the user and assistant messages a person can read, each reduced to what a chat view draws. The
tool calls that ran after a message are only counted; the count comes with a cursor that names them, and
``tool_calls_after`` reads them when the user asks. Both walk the same display rows the full transcript
serves, as the profile shows them, so a hidden row is hidden here too and its calls are not counted.

A cursor names the message, not the calls, so it still answers after more calls or a reply arrived.

The paging is adapted from YichengQiao/hermes-agent, branch ``fix/session-conversation-paging``
(upstream issue NousResearch/hermes-agent#174644).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

from persistence.conversation.messages import (
    TranscriptCursor, TranscriptOutline, TranscriptPage, TranscriptRead, TranscriptRow, TranscriptView,
)
from persistence.core.conventions import RowVisibility

#: The most rows one page of the transcript route reads; a walk over tool rows asks for no larger page.
ROW_PAGE = 500
#: Rows read for each message a page still wants before the walk knows how many tool rows the chat has, and how much
#: larger a read is after one without a message. The store searches for a page in the same steps (``lineage_tail``).
_GROWTH = 4

ReadPage = Callable[[TranscriptRead], TranscriptPage]
#: Stored rows as the profile's clients are shown them, one for one.
Show = Callable[[Sequence[TranscriptRow]], list[dict[str, Any]]]

_CHAT_ROLES = frozenset({"user", "assistant"})
# What a chat view needs of a row: its text, its identity and how to draw it. An allow list, so a new stored
# column (reasoning, provider replay data) never reaches this page unnoticed.
_MESSAGE_KEYS = ("id", "session_id", "role", "timestamp", "active", "compacted", "message_uid",
                 "absorbed_message_uids", "display_kind", "display_metadata")
_CUT_KEYS = ("content_truncated", "content_bytes", "content_chars")
_IMAGE_TYPES = frozenset({"image", "image_url", "input_image"})


@dataclass(frozen=True, slots=True)
class ToolCallCursor:
    """Names the tool calls that ran after one message, or before the first one (no message).

    ``before`` is where a backward read that meets them all can start (None: at the newest row). A compaction can give the
    message a new row id, so its ``message_uid`` names it too.
    """

    view: TranscriptView
    before: Optional[TranscriptCursor]
    message_id: Optional[int] = None
    message_uid: str = ""

    def encode(self) -> str:
        return ".".join((self.view.value, self.before.encode() if self.before else "",
                         str(self.message_id or ""), self.message_uid))

    @classmethod
    def decode(cls, token: str) -> ToolCallCursor:
        view, _, rest = token.partition(".")
        before, _, rest = rest.partition(".")
        message_id, separator, uid = rest.partition(".")
        # ``all`` would read rows an undo removed, which no page shows.
        if view not in ("active", "display") or not separator or (message_id and not message_id.isdecimal()):
            raise ValueError("invalid tool call cursor")
        cursor = cls(TranscriptView(view), TranscriptCursor.decode(before) if before else None,
                     int(message_id) if message_id else None, uid)
        if cursor.before is not None and cursor.before.view is not cursor.view:
            raise ValueError("invalid tool call cursor")
        return cursor

    def names(self, row: dict[str, Any]) -> bool:
        return self.message_id is not None and (
            row["id"] == self.message_id or bool(self.message_uid) and row.get("message_uid") == self.message_uid)


@dataclass(frozen=True, slots=True)
class ConversationPage:
    messages: list[dict[str, Any]]
    #: The calls before the first message, on the page that reaches the start of the chat.
    tool_calls_before: Optional[dict[str, Any]] = None
    has_more: bool = False
    next_cursor: Optional[TranscriptCursor] = None


@dataclass(frozen=True, slots=True)
class _Step:
    """One row of a walk: as clients see it, and where the store read it."""

    row: dict[str, Any]
    batch: TranscriptRead
    page: TranscriptPage
    index: int

    def cursor(self, read: ReadPage) -> Optional[TranscriptCursor]:
        """The store's own cursor for this row: the next page starts right before it."""
        if isinstance(self.page, TranscriptOutline) and self.page.cursors:
            return self.page.cursors[self.row["id"]]
        if self.index == 0:
            return self.page.next_cursor
        return read(replace(self.batch, limit=len(self.page.rows) - self.index)).next_cursor


@dataclass(slots=True)
class _Gap:
    """The tool calls between two messages. *before*: the start of the read that met the newer message, so a read
    from there meets the results too, wherever the walk went on to its next read."""

    before: Optional[TranscriptCursor] = None
    count: int = 0

    def add(self, step: _Step) -> None:
        self.count += len(_calls(step.row))

    def wire(self, view: TranscriptView, message: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        if not self.count:
            return None
        named = () if message is None else (message["id"], message.get("message_uid") or "")
        return {"count": self.count, "cursor": ToolCallCursor(view, self.before, *named).encode()}


def _readable(row: dict[str, Any]) -> bool:
    """A message a person can read: text, an image, or the public commentary beside a tool call."""
    if row["role"] not in _CHAT_ROLES or row.get("display_kind") == "hidden":
        return False
    if row.get("display_commentary"):
        return True
    content = row.get("display_content", row.get("content"))
    if isinstance(content, list):
        return any(
            isinstance(part, str) and part.strip()
            or isinstance(part, dict) and (
                part.get("type") in _IMAGE_TYPES
                or str(part.get("text") or "").strip()
            )
            for part in content
        )
    return bool(content.strip() if isinstance(content, str) else content)


def without_image_data(content: Any) -> Any:
    """*content* with each image part reduced to its type: a client still shows that an image was sent, and one photo
    is larger than the rest of the page."""
    if not isinstance(content, list):
        return content
    return [{"type": part["type"]} if isinstance(part, dict) and part.get("type") in _IMAGE_TYPES else part
            for part in content]


def _calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    calls = row.get("tool_calls")
    if row["role"] != "assistant" or row.get("display_kind") == "hidden" or not isinstance(calls, list):
        return []
    return [call for call in calls if isinstance(call, dict)]


def _message(row: dict[str, Any], gap: _Gap, view: TranscriptView) -> dict[str, Any]:
    out = {key: row[key] for key in _MESSAGE_KEYS if row.get(key) is not None}
    out["content"] = row.get("display_content", row.get("content"))
    if row.get("display_commentary"):
        out["display_commentary"] = row["display_commentary"]
    if calls := gap.wire(view, row):
        out["tool_calls_after"] = calls
    return out


def _next_size(batch: TranscriptRead, first: int, seen: int, found: int, wanted: int) -> int:
    """How many rows to read next: as many as the *wanted* messages take when they lie as far apart as the *found*
    ones of the *seen* rows. A guess: a walk that falls short reads again."""
    size = seen * (wanted - found) // found if found else (batch.limit or ROW_PAGE) * _GROWTH
    return min(ROW_PAGE, max(first, size))


def _walk(read: ReadPage, show: Show, query: TranscriptRead, roles: frozenset[str],
          wanted: Optional[int] = None) -> Iterator[_Step]:
    """Every row of *roles* from the start of *query* on, newest first for a ``latest`` query. *wanted*: the caller
    stops at that many readable messages, so read no more rows than they probably take."""
    batch, seen, found_messages = query, 0, 0
    while True:
        page = read(batch)
        found = [(index, row) for index, row in enumerate(page.rows) if row.role in roles]
        shown = show([row for _, row in found]) if found else []
        steps = [_Step(row, batch, page, index) for (index, _), row in zip(found, shown, strict=True)]
        yield from reversed(steps) if query.latest else steps
        if not page.has_more:
            return
        size = ROW_PAGE
        if wanted is not None:
            seen += batch.limit or 0
            found_messages += sum(map(_readable, shown))
            size = _next_size(batch, query.limit or ROW_PAGE, seen, found_messages, wanted)
        batch = replace(batch, limit=size, before_cursor=page.next_cursor,
                        offset=0 if query.latest else batch.offset + len(page.rows))


def _only_calls(row: TranscriptRow) -> bool:
    """*row* calls tools and says nothing: no display rule changes it, and a page needs only its number of calls."""
    return (row.role == "assistant" and isinstance(row.tool_calls, list) and bool(row.tool_calls)
            and (row.content is None or isinstance(row.content, str) and not row.content.strip())
            and not row.codex_message_items and not row.compressed_summary)


def _counting(show: Show) -> Show:
    """*show* for a page that counts tool calls: most rows of a chat only call tools, and drawing their labels costs
    more than the rest of the page."""
    def shown(rows: Sequence[TranscriptRow]) -> list[dict[str, Any]]:
        speaking = [row for row in rows if not _only_calls(row)]
        drawn = iter(show(speaking) if speaking else [])
        return [{"id": row.id, "role": row.role, "display_kind": row.display_kind, "tool_calls": row.tool_calls}
                if _only_calls(row) else next(drawn) for row in rows]
    return shown


def conversation_page(read: ReadPage, show: Show, query: TranscriptRead) -> ConversationPage:
    """The page *query* asks for, its ``limit`` and ``offset`` counted in readable messages. *read* can be the
    store's outline read for a ``latest`` query: the page shows no reasoning and no tool result."""
    if not query.limit:
        return ConversationPage([])
    # The page never shows a tool result, so the shortest preview keeps their bodies out of the read.
    rows = replace(query, offset=0, tool_preview_chars=1)
    if not query.latest:
        return _oldest_page(_walk(read, _counting(show), rows, _CHAT_ROLES), query)
    last = query.offset + query.limit
    rows = replace(rows, limit=min(ROW_PAGE, _GROWTH * last))
    return _latest_page(read, _walk(read, _counting(show), rows, _CHAT_ROLES, wanted=last + 1), query)


def _latest_page(read: ReadPage, walk: Iterator[_Step], query: TranscriptRead) -> ConversationPage:
    messages: list[dict[str, Any]] = []
    skip, gap, oldest = query.offset, _Gap(query.before_cursor), None
    for step in walk:
        gap.add(step)  # a message's own calls run after its text
        if not _readable(step.row):
            continue
        if oldest is not None and len(messages) == query.limit:
            return ConversationPage(messages[::-1], None, True, oldest.cursor(read))
        if skip:
            skip -= 1
        else:
            messages.append(_message(step.row, gap, query.view))
            oldest = step
        gap = _Gap(step.batch.before_cursor)
    return ConversationPage(messages[::-1], gap.wire(query.view))


def _oldest_page(walk: Iterator[_Step], query: TranscriptRead) -> ConversationPage:
    end = query.offset + (query.limit or 0)
    start, found = _Gap(), []  # found: each message with the calls after it
    for step in walk:
        if _readable(step.row):
            if len(found) == end:  # the calls after the last message end here
                break
            found.append((step.row, _Gap()))
        (found[-1][1] if found else start).add(step)
    return ConversationPage([_message(row, gap, query.view) for row, gap in found[query.offset:]],
                            None if query.offset else start.wire(query.view))


def tool_calls_after(
    read: ReadPage, show: Show, following: Callable[[dict[str, Any]], Sequence[TranscriptRow]],
    query: TranscriptRead, cursor: ToolCallCursor,
) -> Optional[list[dict[str, Any]]]:
    """The calls *cursor* names, oldest first, each with its result (None: the store has none). None when the
    chat no longer shows the message. *following* reads the stored rows after a row, oldest first, every visibility."""
    rows: list[dict[str, Any]] = []
    first = replace(query, view=cursor.view, limit=ROW_PAGE, latest=True, before_cursor=cursor.before)
    for step in _walk(read, show, first, _CHAT_ROLES | {"tool"}):
        named = cursor.names(step.row)
        if named or not _readable(step.row):
            rows.append(step.row)
        else:
            rows = []  # those calls belong to this newer message
        if named:
            break
    else:
        if cursor.message_id is not None:
            return None
    rows.reverse()
    calls, waiting = _paired(rows)
    last = next((row for row in reversed(rows) if _calls(row)), None)
    if last is not None and any(call["message_id"] == last["id"] for call in waiting.values()):
        # A prompt queued while a tool runs is stored between the call and its result.
        _settle(waiting, show(_step_results(following(last))))
    return calls


def _step_results(rows: Iterable[TranscriptRow]) -> list[TranscriptRow]:
    """The tool rows among *rows* (of every visibility) that a chat still shows, up to the next assistant step,
    whose calls may reuse the same ids."""
    results = []
    for row in rows:
        if row.role == "assistant" and row.tool_calls:
            break
        if row.role == "tool" and row.visibility is not RowVisibility.REWOUND:
            results.append(row)
    return results


def _paired(rows: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[Any, dict[str, Any]]]:
    """The calls of *rows* in order, and by id those that found no result."""
    calls: list[dict[str, Any]] = []
    waiting: dict[Any, dict[str, Any]] = {}
    for row in rows:
        _settle(waiting, [row])
        labels = row.get("tool_call_labels") or {}
        for call in _calls(row):
            nested = call.get("function")
            function = nested if isinstance(nested, dict) else call
            entry = {"id": call.get("id"), "name": function.get("name"), "arguments": function.get("arguments"),
                     "message_id": row["id"], "timestamp": row["timestamp"], "result": None}
            if call.get("id") in labels:
                entry["labels"] = labels[call["id"]]
            calls.append(entry)
            waiting[call.get("id")] = entry
    return calls, waiting


def _settle(waiting: dict[Any, dict[str, Any]], rows: Iterable[dict[str, Any]]) -> None:
    for row in rows:
        if row["role"] != "tool" or row.get("display_kind") == "hidden":
            continue
        call = waiting.pop(row.get("tool_call_id"), None)
        if call is not None:
            call["result"] = {"message_id": row["id"], "timestamp": row["timestamp"],
                              "content": row.get("display_content", row.get("content")),
                              **{key: row[key] for key in _CUT_KEYS if key in row}}
