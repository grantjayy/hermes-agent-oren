# FORK-FILE session-watch-journal-read
"""The session watcher re-reads only the rows its change journal names, and reports what a full read reports."""

from __future__ import annotations

import random
import sqlite3
from contextlib import closing

import pytest

from persistence_assembly import open_persistence, profile_scope
from tui_gateway import change_notice_log as notices
from tui_gateway import server


class _Watch:
    def __init__(self, home, total):
        self.db = home / "state.db"
        with open_persistence(profile_scope(home=home), eager=True):
            pass
        self.write(*(f"INSERT INTO sessions(id, source, title, message_count, cwd, started_at, last_activity_at) "
                     f"VALUES ('s{i}', 'cli', 'Chat {i}', 1, '/repo', {i}, {i})" for i in range(total)))
        self.fast, self.full = self.sig(), self.sig()
        self.logs = notices.ChangeNoticeLog(), notices.ChangeNoticeLog()
        notices.seed_session_baseline(self.fast)
        notices.seed_session_baseline(self.full)

    def sig(self):
        return notices.ProfileSessionSig(
            db_path=self.db, db_identity=server._db_identity(self.db), sig=server._session_rows_sig(self.db, None)[0])

    def write(self, *statements):
        with closing(sqlite3.connect(self.db)) as conn:
            for sql in statements:
                conn.execute(sql)
            conn.commit()

    def poll(self, monkeypatch):
        """The notice of the journal read and of the full read, for the same change."""
        after_fast, after_full = self.sig(), self.sig()
        fast = notices.diff_profile_sessions("default", self.fast, after_fast, self.logs[0])
        with monkeypatch.context() as patch:
            patch.setattr(notices, "_read_journaled_window", lambda before, after: None)
            full = notices.diff_profile_sessions("default", self.full, after_full, self.logs[1])
        self.fast, self.full = after_fast, after_full
        return fast, full


@pytest.fixture(params=["whole store", "larger than the window"])
def watch(tmp_path, monkeypatch, request):
    if request.param != "whole store":
        real = notices._read_session_window
        monkeypatch.setattr(notices, "MAX_TRACKED_ROWS", 40)
        monkeypatch.setattr(notices, "_read_session_window", lambda *a, **k: real(*a, **{"max_rows": 40, **k}))
    return _Watch(tmp_path, 60)


def _touched(db, revision):
    with closing(sqlite3.connect(db)) as conn:
        return {r[0] for r in conn.execute("SELECT session_id FROM sessions_change_journal WHERE revision > ?", (revision,))}


@pytest.mark.parametrize("seed", range(4))
def test_random_edits_give_the_same_notices(watch, monkeypatch, seed):
    rng = random.Random(seed)
    for step in range(60):
        revision = watch.fast.revision
        edits = []
        for n in range(rng.choice((1, 1, 2, 5))):
            sid = f"s{rng.randrange(60)}"
            edits.append(rng.choice((
                f"UPDATE sessions SET title = 't{step}-{n}' WHERE id = '{sid}'",
                f"UPDATE sessions SET message_count = message_count + 1, last_activity_at = {1000 + step} WHERE id = '{sid}'",
                f"UPDATE sessions SET archived = 1 - archived WHERE id = '{sid}'",
                f"DELETE FROM sessions WHERE id = '{sid}'",
                f"INSERT OR IGNORE INTO sessions(id, source, title, started_at, last_activity_at) "
                f"VALUES ('n{step}-{n}', 'cli', 'New {step}-{n}', {1000 + step}, {1000 + step})",
            )))
        watch.write(*edits)
        fast, full = watch.poll(monkeypatch)
        if fast != full:
            # A larger store's full read also names rows that nobody wrote, when they move into its window, and takes
            # a known row that comes back into it for a new one in the project tree.
            assert watch.full.truncated and not full["full_refresh"], (step, edits)
            fast = fast or {}
            assert fast.get("deleted_ids") == full.get("deleted_ids"), (step, edits)
            extra = set(full.get("session_ids", ())) ^ set(fast.get("session_ids", ()))
            assert extra <= set(full.get("session_ids", ())) - _touched(watch.db, revision), (step, edits)
            assert {k: v for k, v in fast.items() if k not in ("session_ids", "seq", "tree_changed")} == {
                k: v for k, v in full.items() if k not in ("session_ids", "seq", "tree_changed")} or not fast
            assert full["tree_changed"] or not fast.get("tree_changed"), (step, edits)


def test_an_ordinary_change_reads_no_window(tmp_path, monkeypatch):
    watch = _Watch(tmp_path, 60)
    reads = []
    real = notices._read_session_window
    monkeypatch.setattr(notices, "_read_session_window",
                        lambda *a, **k: reads.append(k.get("max_rows", notices.MAX_TRACKED_ROWS)) or real(*a, **k))
    watch.write("UPDATE sessions SET title = 'renamed' WHERE id = 's5'")
    after = watch.sig()
    assert notices.diff_profile_sessions("default", watch.fast, after, watch.logs[0])["session_ids"] == ["s5"]
    assert reads == [0]


def test_a_bulk_change_still_asks_for_a_full_refresh(watch, monkeypatch):
    watch.write("UPDATE sessions SET title = title || '!'",
                *(f"INSERT INTO sessions(id, source, started_at) VALUES ('b{i}', 'cli', 1)" for i in range(80)))
    fast, full = watch.poll(monkeypatch)
    assert fast == full and fast["full_refresh"]


def test_a_missing_trigger_falls_back(tmp_path, monkeypatch):
    watch = _Watch(tmp_path, 10)
    with closing(sqlite3.connect(watch.db)) as conn:
        name = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'sessions_list_revision%'").fetchone()[0]
    watch.write(f'DROP TRIGGER "{name}"', "UPDATE sessions SET title = 'unseen' WHERE id = 's5'")
    assert notices._read_journaled_window(watch.fast, watch.sig()) is None
