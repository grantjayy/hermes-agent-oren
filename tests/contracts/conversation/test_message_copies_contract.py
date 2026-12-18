# FORK-FILE quiet-client-events
"""Contract cases for ``MessageRepository.read_message_copies`` and ``read_answered_prompt``.

A compaction or a carry copies a message under its ``message_uid``; an older build's copy can lose the
original's ``display_kind`` and ``platform_message_id``. ``read_message_copies`` returns the original and
every copy of each named uid across the resume lineage (archived and rewound rows included), in id order,
so a reader can prove what a copy was from its original. ``read_answered_prompt`` returns the prompt a
row answers, so a page that starts at a reply can read what it replies to.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from persistence import RowVisibility
from persistence.conversation.messages import NewMessage
from persistence.conversation.sessions import NewSession
from persistence.core.identity import MessageId, SessionId

ROOT = SessionId("copies-root")
TIP = SessionId("copies-tip")
OTHER = SessionId("copies-other")
T0 = datetime(2026, 12, 1, 9, 0, 0, tzinfo=UTC)


def _new(role, content, i, **kwargs):
    return NewMessage(role=role, content=content, timestamp=(T0 + timedelta(seconds=i)).timestamp(), **kwargs)


def _seed(backend, scope):
    store = backend.open(scope)
    for sid, parent in ((ROOT, None), (TIP, ROOT), (OTHER, None)):
        store.sessions.create(NewSession(session_id=sid, source="cli", parent_session_id=parent))
    repo = store.messages
    original = repo.append(ROOT, _new("user", "wake", 0, message_uid="uid-wake", display_kind="internal_notification",
                                      platform_message_id='["kanban-wake","route","w1"]'))
    repo.append(ROOT, _new("user", "hello", 1, message_uid="uid-hello"))
    store.sessions.end(ROOT, "compression")
    copy = repo.append(TIP, _new("user", "wake", 0, message_uid="uid-wake"))
    rewound = repo.append(TIP, _new("user", "wake", 0, message_uid="uid-wake"))
    repo.deactivate_message(TIP, rewound)
    repo.append(OTHER, _new("user", "wake", 0, message_uid="uid-wake", display_kind="internal_notification"))
    return repo, (original, copy, rewound)


def test_copies_of_a_uid_span_the_lineage_in_id_order(backend, scope_a):
    """CONTRACT: the original and each copy, whatever its visibility, with the fields each copy kept."""
    repo, (original, copy, rewound) = _seed(backend, scope_a)
    rows = repo.read_message_copies(TIP, ["uid-wake"])
    assert [(row.id, row.session_id) for row in rows] == [(original, ROOT), (copy, TIP), (rewound, TIP)]
    assert [(row.display_kind, row.platform_message_id) for row in rows] == [
        ("internal_notification", '["kanban-wake","route","w1"]'), (None, None), (None, None)]
    assert rows[2].visibility is RowVisibility.REWOUND


def test_copies_stay_within_the_read_and_the_named_uids(backend, scope_a):
    """CONTRACT: ``include_lineage=False`` reads the session alone; another session's copy and an
    unnamed uid never appear; no uid reads nothing."""
    repo, (_original, copy, rewound) = _seed(backend, scope_a)
    assert [row.id for row in repo.read_message_copies(TIP, ["uid-wake"], include_lineage=False)] == [copy, rewound]
    assert [row.content for row in repo.read_message_copies(TIP, ["uid-hello", "uid-none"])] == ["hello"]
    assert repo.read_message_copies(TIP, []) == ()


def test_the_answered_prompt_is_the_newest_shown_prompt_before_the_row(backend, scope_a):
    """CONTRACT: the session holding the row is read: its newest earlier user row that is neither rewound
    nor ``hidden``; none before the session's first prompt (another session's earlier row is not it) or
    for an id no row has."""
    store = backend.open(scope_a)
    for sid in (ROOT, OTHER):
        store.sessions.create(NewSession(session_id=sid, source="cli"))
    repo = store.messages
    repo.append(ROOT, _new("user", "elsewhere", 0))
    first = repo.append(OTHER, _new("user", "first", 1, message_uid="uid-first"))
    reply = repo.append(OTHER, _new("assistant", "[SILENT]", 2))
    prompt = repo.append(OTHER, _new("user", "second", 3))
    repo.append(OTHER, _new("user", "decision", 4, display_kind="hidden"))
    rewound = repo.append(OTHER, _new("user", "retried", 5))
    repo.deactivate_message(OTHER, rewound)
    silence = repo.append(OTHER, _new("assistant", "[SILENT]", 6))
    answered = repo.read_answered_prompt(silence)
    assert (answered.id, answered.session_id, answered.content) == (prompt, OTHER, "second")
    assert repo.read_answered_prompt(reply).message_uid == "uid-first"
    assert repo.read_answered_prompt(first) is None
    assert repo.read_answered_prompt(MessageId(silence + 1000)) is None
