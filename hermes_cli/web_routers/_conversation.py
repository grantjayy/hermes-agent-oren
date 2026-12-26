# FORK-FILE messages-only-page
"""The messages-only view of a chat (``conversation_only=true``) and the tool calls behind it.

A page holds the user and assistant messages a person can read, each reduced to what a chat view draws. The
tool calls that ran after a message are only counted; the count comes with a cursor that names them, and
``tool_calls_after`` reads them when the user asks. Both walk the same display rows the full transcript
serves, as the profile shows them, so a hidden row is hidden here too and its calls are not counted. That is
always the display transcript, compacted turns included.

A hidden prompt that began a turn leaves a marker without its text: an app has to know that the answers before and
after it belong to different turns. It comes with the message after it and does not count towards a page's size.

A cursor names the message, not the calls, so it still answers after more calls or a reply arrived. It works only
in the chat that gave it.

The paging is adapted from YichengQiao/hermes-agent, branch ``fix/session-conversation-paging``
(upstream issue NousResearch/hermes-agent#174644).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from typing import Any, Optional

from persistence.conversation.messages import (
    TranscriptCursor, TranscriptOutline, TranscriptPage, TranscriptRead, TranscriptRow, TranscriptView,
)
from gateway.internal_event_display import _lcm_summary
from session_rules.recovery import _call_names, _matching_call_indices
from session_rules.steered_results import joined_running_turn
from session_rules.turns import (
    TOOL_CALL_UID, coalesce_tool_call_id, is_compaction_summary_message, restates_inflight_request, ordered_tool_call_uids,
    tool_call_id_variants,
)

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
# What a marker says of the hidden prompt it stands for.
_MARKER_KEYS = ("id", "session_id", "role", "timestamp", "message_uid")
_CUT_KEYS = ("content_truncated", "content_bytes", "content_chars")
_TEXT_TYPES = frozenset({"text", "input_text", "output_text"})
_IMAGE_TYPES = frozenset({"image", "image_url", "input_image"})
# Where an image part holds its picture, by the fields each provider's shape has for it.
_IMAGE_KEYS = ("image_url", "source")


@dataclass(frozen=True, slots=True)
class ToolCallCursor:
    """Names the tool calls that ran after one message, or before the first one (no message).

    ``chat`` is the tag of the lineage's first session, as in ``TranscriptCursor``. ``before`` is where a backward read
    that meets the calls can start (None: at the newest row). A compaction can give the message a new row id, so its
    ``message_uid`` names it too.
    """

    chat: str
    before: Optional[TranscriptCursor]
    message_id: Optional[int] = None
    message_uid: str = ""

    def encode(self) -> str:
        return ".".join((self.chat, self.before.encode() if self.before else "",
                         str(self.message_id or ""), self.message_uid))

    @classmethod
    def decode(cls, token: str, lineage: Sequence[str]) -> ToolCallCursor:
        """The cursor *token* holds; a ``ValueError`` for one that no chat of *lineage* (its session ids) gave."""
        chat, _, rest = token.partition(".")
        before, _, rest = rest.partition(".")
        message_id, separator, uid = rest.partition(".")
        if not separator or (message_id and not message_id.isdecimal()):
            raise ValueError("invalid tool call cursor")
        cursor = cls(chat, TranscriptCursor.decode(before) if before else None, int(message_id) if message_id else None, uid)
        if chat not in map(TranscriptCursor.lineage_tag_for, lineage):
            raise ValueError("the cursor does not belong to this chat")
        if cursor.before is not None and cursor.before.view is not TranscriptView.DISPLAY:
            raise ValueError("invalid tool call cursor")
        return cursor

    def names(self, row: dict[str, Any]) -> bool:
        return self.message_id is not None and (
            row["id"] == self.message_id or bool(self.message_uid) and row.get("message_uid") == self.message_uid)


@dataclass(frozen=True, slots=True)
class ConversationPage:
    #: The messages, and the markers of hidden prompts between them.
    messages: list[dict[str, Any]]
    #: How many of them are messages.
    returned: int = 0
    #: The calls before the first message, on the page that reaches the start of the chat.
    tool_calls_before: Optional[dict[str, Any]] = None
    has_more: bool = False
    next_cursor: Optional[TranscriptCursor] = None


@dataclass(frozen=True, slots=True)
class _Step:
    """One row of a walk as clients see it, with the page it came in and where the read of that page started."""

    row: dict[str, Any]
    page: TranscriptPage
    before: Optional[TranscriptCursor]
    #: The row is a hidden prompt that began a turn.
    marker: bool = False


@dataclass(slots=True)
class _Gap:
    """The tool calls between two messages. *before*: the start of the read that met the newer message, so a read
    from there meets the calls, wherever the walk went on to its next read."""

    before: Optional[TranscriptCursor] = None
    count: int = 0

    def add(self, step: _Step) -> None:
        self.count += len(_calls(step.row))

    def wire(self, chat: str, message: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        if not self.count:
            return None
        named = () if message is None else (message["id"], message.get("message_uid") or "")
        return {"count": self.count, "cursor": ToolCallCursor(chat, self.before, *named).encode()}


def _public_part(part: Any) -> Optional[dict[str, Any]]:
    """The text or the image of one content part, in fields of its own; None for any other part (thinking, a tool's
    input or result, audio)."""
    if isinstance(part, str):
        part = {"type": "text", "text": part}
    if not isinstance(part, dict):
        return None
    kind = part.get("type", "text")
    if kind in _TEXT_TYPES:
        text = part.get("text") or part.get("content")
        return {"type": kind, "text": text} if isinstance(text, str) and text.strip() else None
    if kind in _IMAGE_TYPES:
        return {"type": kind, **{key: part[key] for key in _IMAGE_KEYS if key in part}}
    return None


def _public_content(row: dict[str, Any]) -> Any:
    """What *row* says: its text, or the list of its text and image parts."""
    content = row.get("display_content", row.get("content"))
    if isinstance(content, dict):
        content = [content]
    if isinstance(content, list):
        return [public for part in content if (public := _public_part(part)) is not None]
    return content if isinstance(content, str) else None


def _readable(row: dict[str, Any]) -> bool:
    """A message a person can read: text, an image, or the public commentary beside a tool call."""
    if row["role"] not in _CHAT_ROLES or row.get("display_kind") == "hidden":
        return False
    content = _public_content(row)
    return bool(row.get("display_commentary") or (content.strip() if isinstance(content, str) else content))


def _began_turn(stored: TranscriptRow, shown: dict[str, Any]) -> bool:
    """Whether *shown* is a hidden prompt that began a turn, and not text the agent's own machinery wrote into one: a
    compaction's summary or its re-stated request, a recovery notice, the LCM plugin's context summary, background
    results that joined a running turn."""
    if stored.role != "user" or shown.get("display_kind") != "hidden" or joined_running_turn(shown):
        return False
    row = stored.as_wire_row()
    if stored.compressed_summary or is_compaction_summary_message(row) or restates_inflight_request(row) or _lcm_summary(row):
        return False
    # A prompt stored without a kind is hidden for its text (a notice), or, emptied, as a copy of an internal event.
    return stored.display_kind is not None or shown.get("display_content") == ""


def without_image_data(content: Any) -> Any:
    """*content* of a page with each image part reduced to its type: a client still shows that an image was sent, and
    one photo is larger than the rest of the page."""
    if not isinstance(content, list):
        return content
    return [{"type": part["type"]} if part["type"] in _IMAGE_TYPES else part for part in content]


def _calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    calls = row.get("tool_calls")
    if row["role"] != "assistant" or row.get("display_kind") == "hidden" or not isinstance(calls, list):
        return []
    return [call for call in calls if isinstance(call, dict)]


def _message(step: _Step, gap: _Gap, chat: str) -> dict[str, Any]:
    row = step.row
    if step.marker:
        out = {**{key: row[key] for key in _MARKER_KEYS if row.get(key) is not None}, "display_kind": "hidden", "content": None}
    else:
        out = {key: row[key] for key in _MESSAGE_KEYS if row.get(key) is not None}
        out["content"] = _public_content(row)
        if row.get("display_commentary"):
            out["display_commentary"] = row["display_commentary"]
    if calls := gap.wire(chat, row):
        out["tool_calls_after"] = calls
    return out


def _next_size(batch: TranscriptRead, seen: int, found: int, wanted: int) -> int:
    """How many rows to read next: as many as the *wanted* messages take when they lie as far apart as the *found*
    ones of the *seen* rows, but no fewer than *wanted*. A guess: a walk that falls short reads again, which costs less
    than rows read for nothing, each a random read on a cold disk."""
    size = seen * (wanted - found) // found if found else (batch.limit or ROW_PAGE) * _GROWTH
    return min(ROW_PAGE, max(wanted, size))


def _walk(read: ReadPage, show: Show, query: TranscriptRead, roles: frozenset[str],
          wanted: Optional[int] = None) -> Iterator[_Step]:
    """Every row of *roles* from the start of *query* on, newest first for a ``latest`` query. *wanted*: the caller
    stops at that many readable messages, so read no more rows than they probably take."""
    batch, seen, found_messages = query, 0, 0
    while True:
        page = read(batch)
        found = [row for row in page.rows if row.role in roles]
        shown = show(found) if found else []
        steps = [_Step(row, page, batch.before_cursor, _began_turn(stored, row))
                 for stored, row in zip(found, shown, strict=True)]
        yield from reversed(steps) if query.latest else steps
        if not page.has_more:
            return
        size = ROW_PAGE
        if wanted is not None:
            seen += batch.limit or 0
            found_messages += sum(map(_readable, shown))
            size = _next_size(batch, seen, found_messages, wanted)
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


def conversation_page(read: ReadPage, show: Show, query: TranscriptRead, chat: str) -> ConversationPage:
    """The page *query* asks for, its ``limit`` and ``offset`` counted in readable messages. *read* is the store's
    outline read for a ``latest`` query: the page shows no reasoning and no tool result, and an outline names the
    cursor of each message. *chat* is the lineage's tag, for the cursors of the calls."""
    if not query.limit:
        return ConversationPage([])
    # The page never shows a tool result, so the shortest preview keeps their bodies out of the read.
    rows = replace(query, offset=0, tool_preview_chars=1)
    if not query.latest:
        return _oldest_page(_walk(read, _counting(show), rows, _CHAT_ROLES), query, chat)
    last = query.offset + query.limit
    rows = replace(rows, limit=min(ROW_PAGE, _GROWTH * last))
    return _latest_page(_walk(read, _counting(show), rows, _CHAT_ROLES, wanted=last + 1), query, chat)


def _latest_page(walk: Iterator[_Step], query: TranscriptRead, chat: str) -> ConversationPage:
    messages: list[dict[str, Any]] = []
    count, skip, gap, oldest = 0, query.offset, _Gap(query.before_cursor), None
    for step in walk:
        gap.add(step)  # a message's own calls run after its text
        readable = _readable(step.row)
        if not readable and not step.marker:
            continue
        if readable and oldest is not None and count == query.limit:
            assert isinstance(oldest.page, TranscriptOutline)
            return ConversationPage(messages[::-1], count, None, True, oldest.page.cursors[oldest.row["id"]])
        if readable and skip:
            skip -= 1
        elif readable or messages or not query.offset:  # else the message after the marker was skipped
            messages.append(_message(step, gap, chat))
            count += readable
            oldest = step
        gap = _Gap(step.before)
    return ConversationPage(messages[::-1], count, gap.wire(chat))


def _oldest_page(walk: Iterator[_Step], query: TranscriptRead, chat: str) -> ConversationPage:
    end = query.offset + (query.limit or 0)
    count, start = 0, _Gap()
    found: list[tuple[int, _Step, _Gap]] = []  # each entry with the messages before it and the calls after it
    for step in walk:
        readable = _readable(step.row)
        if readable and count == end:  # the calls after the last message end here
            break
        if readable or step.marker:
            found.append((count, step, _Gap()))
            count += readable
        (found[-1][2] if found else start).add(step)
    else:
        # Markers after the chat's last message come with the page that has it.
        end = end + 1 if count > query.offset or not query.offset else 0
    shown = [entry for entry in found if query.offset <= entry[0] < end]
    return ConversationPage([_message(step, gap, chat) for _, step, gap in shown], sum(not step.marker for _, step, _ in shown),
                            None if query.offset else start.wire(chat))


def tool_calls_after(
    read: ReadPage, show: Show, later: Callable[[dict[str, Any]], Optional[TranscriptCursor]],
    query: TranscriptRead, cursor: ToolCallCursor,
) -> Optional[list[dict[str, Any]]]:
    """The calls *cursor* names, oldest first, each with its result (None: the chat shows none). None when the
    chat no longer shows the message. *later* tells where a backward read starts that meets the rows stored after a row."""
    rows: list[dict[str, Any]] = []
    newer: list[dict[str, Any]] = []
    first = replace(query, limit=ROW_PAGE, latest=True, before_cursor=cursor.before)
    for step in _walk(read, show, first, _CHAT_ROLES | {"tool"}):
        named = cursor.names(step.row)
        rows.append(step.row)
        if named:
            break
        if step.marker or _readable(step.row):  # the calls so far belong to this newer message
            newer += rows
            rows = []
    else:
        if cursor.message_id is not None:
            return None
    rows.reverse()
    newer.reverse()
    calls = _paired(rows, newer)
    waiting = {call["message_id"] for call in calls if call["result"] is None}
    if waiting and cursor.before is not None:
        # A prompt queued while a tool runs is stored between the call and its result, so the result can be past the
        # start of that read.
        last = next(row for row in reversed(rows) if row["id"] in waiting)
        calls = _paired(rows, _rows_after(read, show, first, last, later(last)))
    return calls


def _rows_after(read: ReadPage, show: Show, query: TranscriptRead, row: dict[str, Any],
                start: Optional[TranscriptCursor]) -> list[dict[str, Any]]:
    """The shown rows between *row* and *start*, or the newest ones when *start* lies before *row* (it named a copy
    of an older message)."""
    for before in dict.fromkeys((start, None)):
        shown = show(read(replace(query, limit=ROW_PAGE + 1, before_cursor=before)).rows)
        at = next((index for index, other in enumerate(shown) if other["id"] == row["id"]), None)
        if at is not None:
            return shown[at + 1:]
    return []


@dataclass(frozen=True, slots=True)
class _Occurrences:
    """The calls of one assistant row in the form the shared pairing rule takes, and what the client gets of each."""

    variants: list[frozenset[str]]
    uids: list[Optional[str]]
    primary: list[str]
    names: list[frozenset[str]]
    entries: list[dict[str, Any]]

    @classmethod
    def of(cls, row: dict[str, Any], calls: list[dict[str, Any]]) -> _Occurrences:
        labels, uids = row.get("tool_call_labels") or {}, row.get("tool_call_uids")
        entries = []
        for call in calls:
            nested = call.get("function")
            function = nested if isinstance(nested, dict) else call
            entry = {"id": call.get("id"), "name": function.get("name"), "arguments": function.get("arguments"),
                     "message_id": row["id"], "timestamp": row["timestamp"], "result": None}
            if call.get("id") in labels:
                entry["labels"] = labels[call["id"]]
            entries.append(entry)
        return cls([tool_call_id_variants(call) for call in calls], ordered_tool_call_uids(calls, json.loads(uids) if uids else None),
                   [coalesce_tool_call_id(call) for call in calls], [_call_names(call) for call in calls], entries)

    def matches(self, result: dict[str, Any]) -> list[dict[str, Any]]:
        hits = _matching_call_indices({**result, TOOL_CALL_UID: result.get("tool_call_uid")}, self.variants, self.uids,
                                      call_primary_ids=self.primary, call_names=self.names)
        return [self.entries[index] for index in hits]


def _paired(rows: Sequence[dict[str, Any]], newer: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """The calls of *rows* in order, with their results from *rows* and the *newer* ones. A result belongs to the
    nearest call before it that it names, a hidden call's included, and calls that share an id take theirs in order."""
    calls: list[dict[str, Any]] = []
    steps: list[_Occurrences] = []
    shown_ids = {row["id"] for row in rows}
    for row in (*rows, *(row for row in newer if row["id"] not in shown_ids)):
        made = row.get("tool_calls")
        if row["role"] == "assistant" and isinstance(made, list):
            steps.append(_Occurrences.of(row, [call for call in made if isinstance(call, dict)]))
            if row["id"] in shown_ids and _calls(row):
                calls += steps[-1].entries
        elif row["role"] == "tool" and row.get("display_kind") != "hidden":
            named = next((entries for step in reversed(steps) if (entries := step.matches(row))), [])
            if call := next((entry for entry in named if entry["result"] is None), None):
                call["result"] = {"message_id": row["id"], "timestamp": row["timestamp"],
                                  "content": row.get("display_content", row.get("content")),
                                  **{key: row[key] for key in _CUT_KEYS if key in row}}
    return calls
