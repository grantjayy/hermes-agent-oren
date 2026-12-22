# FORK-FILE quiet-client-events
"""Session previews as a profile that hides internal events shows them (``display.hide_internal_events``).

The store derives the previews every client lists: a chat's first prompt (``sql_common._sql_preview_raw``), a
branch's first prompt after its fork (``portability.hydrate_branch_first_messages``), a segment's newest reply
(``stored_reads._last_reply``), the newest dialogue line a roster or profile card shows, and the prompt timeline.
For a profile that opted in, none of them is an internal event (``gateway.internal_event_display.proves_internal``:
proven by the stored row or by a stored copy of its ``message_uid`` in the lineage, never by text), the deliberate
silence answering one, or a row already ``hidden``; a first or branch prompt is also one a transcript shows,
neither a row an undo took back (kept with neither ``active`` nor ``compacted`` set) nor a model-only join
(``messages._is_model_only_row``). Each takes the next row that profile's transcript shows. A profile that did not opt
in reads nothing more. The model's own session browse (``list_recent_sessions``) does not come here: it is model input.

A first or branch prompt reads one candidate, which decides almost every chat, and only when that one is not shown the
same capped candidate set the newest-reply preview already reads (``_CANDIDATES``), proven in one batch: however many
events a chat holds, a preview runs the same statements. When
every candidate is an event, its silence, a join or undone, the preview is empty, never the event. A newest line or
reply proves only the prompts its choice depends on. Proving a prompt its own row does not prove reads its stored
copies (``_copy_proven_uids``): the live ones by their uid index, the archived ones, a walk of every archived row,
once per state of the lineage's archive. Reads run one statement at a time
and never inside another open read: a read-only store's reads share its writer lock, which is not re-entrant. The
option is read from the profile owning the ``state.db``; listings also serve recovery and routing, so a malformed
value is logged and every event shows (``lenient_hides``).
"""
from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite._state.common import _json_or, _shape_preview
from persistence.sqlite.conversation._store.compression import _CHAIN_STEP_SQL, _walk_compression_chain
from persistence.sqlite.conversation._store.messages import (
    _decode_content, _decode_display_metadata, _is_model_only_row, _resume_lineage_ids,
)
from persistence.sqlite.conversation._store.messages_sql import DISPLAY_VISIBLE_SQL
from persistence.sqlite.conversation._store.sql_common import _PREVIEW_ELIGIBLE_SQL, _PREVIEW_RAW_SELECT
from persistence.sqlite.conversation._store.stored_reads import _LAST_REPLIES_SQL, _last_reply

Read = Callable[[str, tuple], list]
Lineage = Callable[[], Sequence[str]]

_PROVENANCE = "m.id, m.timestamp, m.role, m.display_kind, m.display_metadata, m.platform_message_id, m.message_uid"
# The candidates a preview considers: the cap ``stored_reads._LAST_REPLIES_SQL`` already puts on a newest-reply read.
_CANDIDATES = 8


def _prompts_sql(bound: str, order: str, index: str) -> str:
    """The first eligible prompts (the last bound value caps them), in the order the preview heads take the first one,
    with the bits ``_shown_prompt`` reads."""
    return (f"SELECT {_PREVIEW_RAW_SELECT} AS _preview_raw, {_PROVENANCE}, m.active, m.compacted"
            f" FROM messages m{index}"
            f" WHERE m.session_id = ? AND m.role = 'user' AND m.content IS NOT NULL AND {_PREVIEW_ELIGIBLE_SQL}"
            f"{bound} ORDER BY {order} LIMIT ?")


# ``_sql_preview_raw``'s rows, and ``hydrate_branch_first_messages``' two, in their order.
_FIRST_PROMPTS_SQL = _prompts_sql("", "m.timestamp, m.id", " INDEXED BY idx_messages_session")
_PROMPTS_SINCE_SQL = _prompts_sql(" AND m.timestamp >= ?", "m.timestamp, m.id", " INDEXED BY idx_messages_session")
_PROMPTS_AFTER_SQL = _prompts_sql(" AND m.id > ?", "m.id", "")
# ``picker_session_facts``' reply candidates with their ids, and the prompt a reply answers.
_REPLIES_SQL = "SELECT id, " + _LAST_REPLIES_SQL.format(visible=DISPLAY_VISIBLE_SQL).removeprefix("SELECT ")
_ANSWERED_SQL = (f"SELECT {_PROVENANCE} FROM messages m INDEXED BY idx_messages_session_id"
                 " WHERE m.session_id = ? AND m.role = 'user' AND m.id < ? AND (m.active = 1 OR m.compacted = 1)"
                 " AND COALESCE(m.display_kind, '') <> 'hidden' ORDER BY m.id DESC LIMIT 1")
# The newest-dialogue reads' candidates (``latest_dialogue_message``, the Bots roster), newest first.
_DIALOGUE_SQL = (f"SELECT {_PROVENANCE}, m.content, m.tool_calls FROM messages m INDEXED BY idx_messages_session_id"
                 " WHERE m.session_id = ? AND m.role IN ('user', 'assistant') AND m.active = 1"
                 " AND m.content IS NOT NULL AND TRIM(m.content) != '' AND COALESCE(m.display_kind, '') <> 'hidden'"
                 f" ORDER BY m.id DESC LIMIT {_CANDIDATES}")
_ROWS_SQL = f"SELECT {_PROVENANCE} FROM messages m WHERE m.id IN (SELECT value FROM json_each(?))"
# ``message_copies.get_message_copies``' user rows (only those prove an event), with the columns the proof reads. The
# role is tested first: ``message_uid`` is stored behind the message body, so testing it reads the whole body.
_COPIES_SQL = (f"SELECT {_PROVENANCE} FROM messages m INDEXED BY {{index}}"
               " WHERE m.session_id IN (SELECT value FROM json_each(?)) AND m.active = {active} AND m.role = 'user'"
               " AND m.message_uid IN (SELECT value FROM json_each(?))")
_LIVE_COPIES_SQL = _COPIES_SQL.format(index="idx_messages_session_uid", active=1)
_ARCHIVED_COPIES_SQL = _COPIES_SQL.format(index="idx_messages_session_active", active=0)
# Which rows a lineage has archived, from the index alone.
_ARCHIVE_STATE_SQL = ("SELECT COUNT(*), SUM(m.id) FROM messages m INDEXED BY idx_messages_session_active"
                      " WHERE m.session_id IN (SELECT value FROM json_each(?)) AND m.active = 0")
# (state.db, lineage) -> (its archive state, {uid: an archived copy proves it internal}). An archived row's provenance
# is final (the writers that stamp a display kind address live rows, or archive the row in the same transaction), so an
# answer holds until a row enters or leaves the archive. One entry per listed lineage; entries are replaced, never
# mutated, so concurrent listings at worst repeat a read.
_archived_proofs: dict[tuple[str, tuple[str, ...]], tuple[tuple, dict[str, bool]]] = {}


def hides(holder: StoreHolder) -> bool:
    """The opt-in of the profile owning *holder*'s ``state.db``."""
    from gateway.internal_event_display import lenient_hides  # the gateway imports persistence: bound at call time
    return lenient_hides(Path(holder.db_path).parent)


def _lineage(holder: StoreHolder, session_id: str) -> Lineage:
    """The sessions a stored copy of a message of *session_id* can be in (``get_message_copies``), read once."""
    return cache(lambda: tuple(_resume_lineage_ids(holder, session_id)))


def _message(row) -> dict[str, Any]:
    """A read row with its content and display metadata decoded; ``_stored`` keeps the content cell as stored and
    ``tool_calls`` stays the stored cell, as ``_last_reply`` takes it."""
    message = dict(row)
    message["display_metadata"] = _decode_display_metadata(message.get("display_metadata"))
    if "content" in message:
        message["_stored"] = message["content"]
        message["content"] = _decode_content(message["content"])
    return message


def _copy_proven_uids(db_path: Path, read: Read, lineage: Lineage, uids: Sequence[str]) -> set[str]:
    """The *uids* a stored user row of the lineage proves internal. The archive state is read before the archived
    rows: a row archived in between is then stored under the older state, which no later read matches."""
    from gateway.internal_event_display import proves_internal  # the gateway imports persistence

    def proven_by(sql: str, wanted: Sequence[str]) -> set[str]:
        copies = map(_message, read(sql, (sessions, json.dumps(wanted))))
        return {copy["message_uid"] for copy in copies if proves_internal(copy)}
    ids = tuple(lineage())
    sessions = json.dumps(ids)
    proven = proven_by(_LIVE_COPIES_SQL, uids)
    state = tuple(read(_ARCHIVE_STATE_SQL, (sessions,))[0])
    known_state, known = _archived_proofs.get((str(db_path), ids), (state, {}))
    if known_state != state:
        known = {}
    unread = [uid for uid in uids if uid not in known]
    if unread:
        archived = proven_by(_ARCHIVED_COPIES_SQL, unread)
        known = {**known, **{uid: uid in archived for uid in unread}}
        _archived_proofs[str(db_path), ids] = (state, known)
    return proven | {uid for uid in uids if known[uid]}


def _internal_ids(db_path: Path, read: Read, lineage: Lineage, rows: Sequence[Mapping[str, Any]]) -> frozenset:
    """The ids of *rows* that are internal events, by themselves or by a stored copy of their ``message_uid``
    (``gateway.internal_event_display._copy_proven_uids``)."""
    from gateway.internal_event_display import proves_internal  # the gateway imports persistence
    internal = {row["id"] for row in rows if proves_internal(row)}
    unproven = sorted({row["message_uid"] for row in rows if row["id"] not in internal and row.get("message_uid")
                       and row.get("role") == "user" and row.get("display_kind") != "hidden"})
    if unproven:
        proven = _copy_proven_uids(db_path, read, lineage, unproven)
        internal |= {row["id"] for row in rows if row["id"] not in internal and row.get("message_uid") in proven
                     and row.get("role") == "user" and row.get("display_kind") != "hidden"}
    return frozenset(internal)


def _silence(message: Mapping[str, Any]) -> bool:
    """An assistant row that is the model's deliberate silence, as the transcript projection judges one."""
    from gateway.response_filters import is_intentional_silence_response
    tool_calls = message.get("tool_calls")
    calls = _json_or(tool_calls, [], "Ignoring undecodable tool_calls on a preview candidate") if tool_calls else None
    return message.get("role") == "assistant" and not calls and is_intentional_silence_response(message.get("content"))


def _shown_prompt(holder: StoreHolder, prompt: Mapping[str, Any]) -> bool:
    """A candidate a transcript shows (``messages_sql._DISPLAY_ACTIVE_CLAUSE`` and ``DISPLAY_VISIBLE_SQL``): live or
    compaction-archived, and not a model-only join. A join (micro-compaction's merge of adjacent user turns) is never
    shown: its originals are, and a branch copies the join without them, so its text can carry an event the proof by
    the join's own identity cannot see. An undone prompt keeps its row with neither bit set."""
    return bool(prompt["active"] or prompt["compacted"]) and not _is_model_only_row(holder, prompt)


def _first_shown_raw(holder: StoreHolder, session_id: str, sql: str, bound: tuple) -> str:
    """The ``_preview_raw`` of the first of *sql*'s candidate prompts that a transcript shows and that is not an
    internal event, else empty. The rule runs on the capped candidates, not in the statement: the cap is what
    bounds a preview's reads, so undone or joined rows that fill it leave the preview empty."""
    lineage = _lineage(holder, session_id)
    for cap in (1, _CANDIDATES):
        candidates = holder._read_all(sql, (session_id, *bound, cap))
        prompts = [prompt for prompt in map(_message, candidates) if _shown_prompt(holder, prompt)]
        internal = _internal_ids(holder.db_path, holder._read_all, lineage, prompts)
        for prompt in prompts:
            if prompt["id"] not in internal:
                return prompt["_preview_raw"] or ""
        if len(candidates) < cap:
            break
    return ""


def _first_prompt(holder: StoreHolder, session_id: str) -> str:
    return _shape_preview(_first_shown_raw(holder, session_id, _FIRST_PROMPTS_SQL, ()))


def _branch_prompt(holder: StoreHolder, row: Mapping[str, Any]) -> str:
    """``hydrate_branch_first_messages``' prompt: the first after the fork row, else since the branch started, in
    the session holding the fork boundary."""
    target = row.get("_lineage_root_id") or row["id"]
    fork_id = row.get("fork_after_row_id")
    if isinstance(fork_id, int) and not isinstance(fork_id, bool):
        return _shape_preview(_first_shown_raw(holder, target, _PROMPTS_AFTER_SQL, (fork_id,)))
    started = float(row.get("started_at") or 0) - 0.001
    return _shape_preview(_first_shown_raw(holder, target, _PROMPTS_SINCE_SQL, (started,)))


def _shown_list_row(holder: StoreHolder, row: Mapping[str, Any]) -> Mapping[str, Any]:
    shown = dict(row)
    if row.get("preview"):
        shown["preview"] = _first_prompt(holder, row["id"])
    if row.get("first_branch_message"):
        shown["first_branch_message"] = _branch_prompt(holder, row)
    return shown


def shown_list_rows(holder: StoreHolder, rows: Sequence[Mapping[str, Any]]) -> Sequence[Mapping[str, Any]]:
    """Listing rows (``list_sessions_rich`` shape, each ``id`` the session its preview was read from) with their
    ``preview`` and a branch's ``first_branch_message`` as the profile shows them. The option is read once per
    listing: a config read costs about as much as the listing query's per-row work."""
    if not any(row.get("preview") or row.get("first_branch_message") for row in rows) or not hides(holder):
        return rows
    return [_shown_list_row(holder, row) if row.get("preview") or row.get("first_branch_message") else row
            for row in rows]


def shown_previews(holder: StoreHolder, previews: Mapping[str, str]) -> dict[str, str]:
    """``session_previews_batch``' ``{session_id: preview}`` as the profile shows them."""
    if not any(previews.values()) or not hides(holder):
        return dict(previews)
    return {sid: _first_prompt(holder, sid) if preview else preview for sid, preview in previews.items()}


def _shown_last_reply(holder: StoreHolder, segment: str) -> Optional[str]:
    """``_last_reply`` over the same candidates less each silence answering an internal event. ``_last_reply`` takes
    the newest that shows text, so a silence older than that reply is never proven."""
    lineage = _lineage(holder, segment)

    def answers_internal(reply) -> bool:
        prompt = holder._read_all(_ANSWERED_SQL, (segment, reply["id"]))
        return bool(prompt) and bool(_internal_ids(holder.db_path, holder._read_all, lineage, [_message(prompt[0])]))
    candidates = [{**_message(row), "role": "assistant"} for row in holder._read_all(_REPLIES_SQL, (segment,))]
    return _last_reply((reply["content"], bool(reply["_compressed_summary"]), reply.get("tool_calls"))
                       for reply in candidates if not (_silence(reply) and answers_internal(reply)))


def shown_picker_facts(holder: StoreHolder, segments: Mapping[str, Mapping[str, Any]],
                       replies: Mapping[str, Optional[str]]) -> tuple[dict, dict]:
    """``stored_reads.picker_session_facts``' segment rows (``_preview_raw``) and last replies as the profile
    shows them."""
    if not hides(holder):
        return dict(segments), dict(replies)
    return ({sid: {**row, "_preview_raw": _first_shown_raw(holder, sid, _FIRST_PROMPTS_SQL, ())}
             if _shape_preview(row["_preview_raw"]) else row for sid, row in segments.items()},
            {segment: None if reply is None else _shown_last_reply(holder, segment)
             for segment, reply in replies.items()})


def _newest_shown(db_path: Path, read: Read, lineage: Lineage, session_id: str) -> Optional[tuple]:
    """``(stored content,)`` of the newest candidate user or assistant row that is neither an internal event nor the
    silence answering one, else None. A silence whose prompt is past the candidates is not taken: what it answers
    is unknown. A prompt is proven only when the line depends on it, and by a stored copy only when its own row
    proves nothing: a newer reply that is not a silence shows whatever it answers, and the copy proof
    (``_copy_proven_uids``) can walk the lineage's archived rows."""
    from gateway.internal_event_display import proves_internal  # the gateway imports persistence
    candidates = [_message(row) for row in read(_DIALOGUE_SQL, (session_id,))]
    prompts = [row for row in candidates if row["role"] == "user"]
    copy_proven = cache(lambda: _internal_ids(db_path, read, lineage, prompts))  # one batch, read at the first need
    turn: list[dict[str, Any]] = []  # rows newer than the prompt they answer, newest first
    for message in candidates:
        if message["role"] != "user":
            turn.append(message)
            continue
        if turn and not _silence(turn[0]):
            return (turn[0]["_stored"],)
        answering = proves_internal(message) or (bool(message.get("message_uid")) and message["id"] in copy_proven())
        shown = next((reply for reply in turn if not (answering and _silence(reply))), None)
        if shown is not None or not answering:
            return ((shown or message)["_stored"],)
        turn = []
    complete = len(candidates) < _CANDIDATES  # the read reached the session's first row: no prompt precedes *turn*
    return next(((reply["_stored"],) for reply in turn if complete or not _silence(reply)), None)


def shown_newest_message(holder: StoreHolder, session_id: str, newest):
    """*newest* (``latest_dialogue_message``'s row, its stored content first, or None) as the profile shows it.
    Call it after that read closed."""
    if newest is None or not hides(holder):
        return newest
    return _newest_shown(holder.db_path, holder._read_all, _lineage(holder, session_id), session_id)


def shown_roster_message(holder: StoreHolder, conn, root_id: str, tip: str, newest):
    """The Bots roster's *newest* row of *tip* (root *root_id*) as the profile shows it, read on the roster's own
    connection: that read refuses to reopen a store a registry sweep closed, so this one stays on it."""
    if newest is None or not hides(holder):
        return newest
    chain = _walk_compression_chain(root_id, lambda current: conn.execute(_CHAIN_STEP_SQL, (current,)).fetchone())
    return _newest_shown(holder.db_path, lambda sql, params: conn.execute(sql, params).fetchall(), lambda: chain, tip)


def shown_timeline(holder: StoreHolder, session_id: str, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Prompt timeline *entries* (``row_id`` each) less the internal events: a typed one never reaches the timeline
    (``timeline._prompt_preview``), so in practice an older build's untyped copy of one."""
    if not entries or not hides(holder):
        return entries
    rows = holder._read_all(_ROWS_SQL, (json.dumps([entry["row_id"] for entry in entries]),))
    internal = _internal_ids(holder.db_path, holder._read_all, _lineage(holder, session_id),
                             [_message(row) for row in rows])
    return [entry for entry in entries if entry["row_id"] not in internal]
