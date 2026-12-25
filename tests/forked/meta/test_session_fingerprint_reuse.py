# FORK-FILE session-fingerprint-reuse
"""The change watcher hashes only the rows that differ from its last read, and gets the window of a first read."""

from __future__ import annotations

import random
import sqlite3
from contextlib import closing

import pytest

from persistence.housekeeping.maintenance import session_fingerprints
from persistence.sqlite.housekeeping import fingerprint_reuse
from persistence_assembly import open_persistence, open_persistence_reader, profile_scope


class _Store:
    def __init__(self, home, total):
        self.db = home / "state.db"
        home.mkdir(exist_ok=True)
        with open_persistence(profile_scope(home=home), eager=True):
            pass
        self.write(*(f"INSERT INTO sessions(id, source, title, message_count, cwd, started_at, last_activity_at) "
                     f"VALUES ('s{i}', 'cli', 'Chat {i}', 1, '/repo', {i}, {i})" for i in range(total)))

    def write(self, *statements):
        with closing(sqlite3.connect(self.db)) as conn:
            for sql in statements:
                conn.execute(sql)
            conn.commit()

    def window(self, max_rows, since=None):
        with open_persistence_reader(self.db) as store:
            return store.maintenance.session_change_window(max_rows=max_rows, since_revision=since, max_outside=64)

    def first_window(self, max_rows, since=None):
        """The same read by a process that has not read the store before."""
        kept = dict(fingerprint_reuse._LAST)
        fingerprint_reuse._LAST.clear()
        try:
            return self.window(max_rows, since)
        finally:
            fingerprint_reuse._LAST.clear()
            fingerprint_reuse._LAST.update(kept)


@pytest.fixture(autouse=True)
def nothing_read_before(monkeypatch):
    monkeypatch.setattr(fingerprint_reuse, "_LAST", {})


@pytest.fixture
def hashed(monkeypatch):
    """The ids whose rows were hashed for a window."""
    ids = []

    def record(rows, fields, **kwargs):
        rows = list(rows)
        ids.extend(row[fields.index("id")] for row in rows)
        return session_fingerprints(rows, fields, **kwargs)

    monkeypatch.setattr(fingerprint_reuse, "session_fingerprints", record)
    return ids


@pytest.mark.parametrize("max_rows", [1000, 40], ids=["whole store", "larger than the window"])
@pytest.mark.parametrize("seed", range(3))
def test_every_window_is_the_window_of_a_first_read(tmp_path, max_rows, seed):
    store, rng = _Store(tmp_path, 60), random.Random(seed)
    since = store.window(max_rows).revision
    for step in range(50):
        for n in range(rng.choice((1, 1, 3))):
            sid = f"s{rng.randrange(60)}"
            store.write(rng.choice((
                f"UPDATE sessions SET title = 't{step}-{n}' WHERE id = '{sid}'",
                f"UPDATE sessions SET title = NULL WHERE id = '{sid}'",
                f"UPDATE sessions SET message_count = message_count + 1, last_activity_at = {1000 + step} WHERE id = '{sid}'",
                f"UPDATE sessions SET archived = 1 - archived WHERE id = '{sid}'",
                f"UPDATE sessions SET model_config = '{{\"_branched_from\": \"s0\"}}' WHERE id = '{sid}'",
                f"UPDATE sessions SET model_config = NULL WHERE id = '{sid}'",
                f"DELETE FROM sessions WHERE id = '{sid}'",
                f"INSERT INTO sessions(id, source, title, started_at) VALUES ('n{step}-{n}', 'cli', 'New {step}-{n}', {1000 + step})",
            )))
        again, first = store.window(max_rows, since), store.first_window(max_rows, since)
        assert again == first and list(again.rows) == list(first.rows)
        since = again.revision


def test_only_changed_rows_are_hashed(tmp_path, hashed):
    store = _Store(tmp_path, 60)
    store.window(1000)
    assert len(hashed) == 60
    hashed.clear()
    store.window(1000)
    assert hashed == []
    # A branch marker has no trigger and no journal entry, and is seen all the same.
    store.write("UPDATE sessions SET title = 'renamed' WHERE id = 's5'",
                "UPDATE sessions SET model_config = '{\"_branched_from\": \"s5\"}' WHERE id = 's7'")
    assert store.window(1000).rows["s7"].is_branch
    assert sorted(hashed) == ["s5", "s7"]


def test_stores_do_not_share_rows_and_keep_only_their_last_window(tmp_path):
    one, two = _Store(tmp_path / "one", 50), _Store(tmp_path / "two", 50)
    two.write("UPDATE sessions SET cwd = '/other'")
    assert one.window(1000).rows != two.window(1000).rows
    assert one.window(1000) == one.first_window(1000) and two.window(1000) == two.first_window(1000)
    one.window(10)
    assert sorted(len(rows) for _, rows in fingerprint_reuse._LAST.values()) == [10, 50]
