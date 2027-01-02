# FORK-FILE settled-display-copies
"""A compaction save reads only the messages whose place in the shown history can change.

A context engine that does not mark the messages it kept leaves each first copy shown beside its new copy. Both
already have the same slot and key, yet every later save read all these pairs again while it held the store's
writer. A managed worker's save walked the whole chat there. The result must stay the one that a walk of the whole
chat gives.
"""
import json

import pytest

from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store import display_reconcile, uid_rows
from persistence.sqlite.conversation._store.messages import (
    append_messages_batch, archive_and_compact, get_messages, get_messages_as_conversation,
)
from persistence.sqlite.conversation._store.sessions import create_session
from tests.persistence_sqlite.workers._runtime_worker import worker_store

SID = "chat"
KEPT = 6
SHOWN = "session_id = ? AND (active = 1 OR compacted = 1)"


def _turn(number):
    call = {"id": f"call-{number}", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}
    return [{"role": "user", "content": f"question {number}"},
            {"role": "assistant", "content": "", "tool_calls": [call]},
            {"role": "tool", "content": f"output {number}", "tool_call_id": call["id"], "tool_name": "terminal"},
            {"role": "assistant", "content": f"answer {number}"}]


def _compact(db, number, save=None):
    """One compaction that keeps the last messages without marking them (``tail_count=0``)."""
    live = get_messages_as_conversation(db, SID, include_row_ids=True)
    messages = [{"role": "user", "content": f"[summary {number}]"}, *live[-KEPT:]]
    (save or (lambda *args, **options: archive_and_compact(db, *args, **options)))(SID, messages, tail_count=0)


def _worker_save(db, tmp_path):
    from persistence.sqlite.authority._runtime_ends import begin_runtime_epoch
    from persistence.sqlite.workers._executions import register_worker_execution

    scope = dict(epoch=begin_runtime_epoch(db, instance_id="test"), execution_id="worker", session_id=SID, generation=0)
    register_worker_execution(db, **scope, kind="compute", adoption_secret="private")
    return worker_store(db, scope, tmp_path / "outbox").archive_and_compact


@pytest.fixture(params=["uid index", "uid side table"])
def db(request, tmp_path):
    with StoreHolder(tmp_path / "state.db") as holder:
        create_session(holder, SID, source="test")
        if request.param == "uid side table":  # a store that had history before the index existed
            holder._execute_write(lambda conn: conn.execute(f"DROP INDEX {uid_rows.UID_INDEX}"))
            for _ in range(3):
                uid_rows.backfill_uid_rows(holder)
            assert holder._execute_write(uid_rows.uid_keys_source) == uid_rows.UID_ROWS_TABLE
            assert holder._execute_write(uid_rows.uid_source)
        yield holder


@pytest.fixture
def long_chat(db):
    for number in range(5):
        append_messages_batch(db, SID, [m for turn in range(3) for m in _turn(f"{number}.{turn}")])
        _compact(db, number)
    return db


def _places(conn):
    return [tuple(row) for row in conn.execute(
        "SELECT id, display_order, hex(display_identity) FROM messages WHERE session_id = ? ORDER BY id", (SID,))]


def _pairs(conn):
    return [json.loads(row[0]) for row in conn.execute(
        f"SELECT json_group_array(id) FROM (SELECT id, message_uid FROM messages WHERE {SHOWN} ORDER BY id) "
        "GROUP BY message_uid HAVING COUNT(*) > 1 ORDER BY MIN(id)", (SID,))]


def _walked(db, check):
    """The places after a reconciliation with *check* (``None``: a walk of the whole chat), rolled back again."""
    def walk(conn):
        conn.execute("SAVEPOINT walk")
        display_reconcile.reconcile_display_orders(db, conn, SID, check)
        places = _places(conn)
        conn.execute("ROLLBACK TO walk")
        conn.execute("RELEASE walk")
        return places
    return db._execute_write(walk)


@pytest.mark.parametrize("saver", ["owner", "managed worker"])
def test_a_save_does_not_read_settled_copies_again(db, monkeypatch, tmp_path, saver):
    save = _worker_save(db, tmp_path) if saver == "managed worker" else None
    read = []

    def counted(pages):
        def reader(*args):
            for page in pages(*args):
                rows = list(page)
                read.append(len(rows))
                yield rows
        return reader

    for reader in ("_rows_by_id", "_all_rows"):
        monkeypatch.setattr(display_reconcile, reader, counted(getattr(display_reconcile, reader)))
    per_save = []
    for number in range(8):
        append_messages_batch(db, SID, [m for turn in range(3) for m in _turn(f"{number}.{turn}")])
        read.clear()
        _compact(db, number, save)
        per_save.append(sum(read))
    assert len(db._execute_write(_pairs)) >= KEPT * 7, "the pairs are there"
    assert per_save[-1] == per_save[1], f"rows read per save: {per_save}"

    shown = [m["content"] for m in get_messages(db, SID, include_compacted=True) if m["role"] == "tool"]
    assert shown == [f"output {number}.{turn}" for number in range(8) for turn in range(3)]
    assert _walked(db, None) == db._execute_write(_places)


def _own_slot(conn, pair):
    conn.execute("UPDATE messages SET display_order = id WHERE id = ?", (pair[1],))


def _foreign_key(conn, pair):
    conn.execute("UPDATE messages SET display_identity = zeroblob(32) WHERE id = ?", (pair[1],))


def _first_copy_taken_back(conn, pair):
    conn.execute("UPDATE messages SET active = 0, compacted = 0 WHERE id = ?", (pair[0],))


def _both_active(conn, pair):
    conn.execute("UPDATE messages SET active = 1, compacted = 0 WHERE id IN (?, ?)", pair)


def _other_message_with_the_same_key(conn, pair):
    conn.execute("UPDATE messages SET message_uid = 'another message' WHERE id = ?", (pair[1],))


def _both_on_a_foreign_slot(conn, pair):
    conn.execute("UPDATE messages SET display_order = ? WHERE id IN (?, ?)", (pair[0] + 1, *pair))


def _earlier_row_without_a_uid_has_the_same_key(conn, pair):
    earlier = conn.execute("SELECT MIN(id) FROM messages WHERE session_id = ? AND role = 'user'", (SID,)).fetchone()[0]
    for row_id in pair:
        conn.execute("UPDATE messages SET (role, content, timestamp, tool_calls, tool_call_id, tool_name) = (SELECT "
                     "role, content, timestamp, tool_calls, tool_call_id, tool_name FROM messages WHERE id = ?) "
                     "WHERE id = ?", (earlier, row_id))
    conn.execute("UPDATE messages SET message_uid = NULL WHERE id = ?", (earlier,))
    # The trigger cleared the slot and the key of the changed rows.
    conn.execute("UPDATE messages SET display_order = ?, display_identity = (SELECT display_identity FROM messages "
                 "WHERE id = ?) WHERE id IN (?, ?)", (pair[0], earlier, *pair))


def _single_row_on_a_foreign_slot(conn, pair):
    conn.execute("UPDATE messages SET display_order = ? WHERE id = (SELECT MAX(id) FROM (SELECT id FROM messages "
                 f"WHERE {SHOWN} AND _compressed_summary = 0 GROUP BY message_uid HAVING COUNT(*) = 1))", (pair[0], SID))


def _edited(conn, pair):
    conn.execute("UPDATE messages SET content = 'edited' WHERE id = ?", (pair[1],))


@pytest.mark.parametrize("damage", [
    None, _own_slot, _foreign_key, _first_copy_taken_back, _both_active, _other_message_with_the_same_key,
    _both_on_a_foreign_slot, _earlier_row_without_a_uid_has_the_same_key,
    _single_row_on_a_foreign_slot, _edited])
def test_the_result_is_the_one_of_a_full_walk(long_chat, damage):
    db = long_chat
    if damage:
        pair = db._execute_write(_pairs)[3]
        before = db._execute_write(_places)
        db._execute_write(lambda conn: damage(conn, pair))
    check = display_reconcile.check_display_keys(db, SID)
    assert check is not None

    short = _walked(db, check)
    assert short == _walked(db, None)
    if damage in (_own_slot, _foreign_key, _single_row_on_a_foreign_slot):
        assert short == before, "the damage is repaired"
