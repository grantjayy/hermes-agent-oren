# FORK-FILE newest-session-search
"""Newest-first session search returns the plain statement's exact page while it reads only the newest matches."""

from __future__ import annotations

import random
import sqlite3
from contextlib import closing

import pytest

from persistence.conversation.search import SearchSort
from persistence.sqlite.conversation._store import newest_search
from persistence.sqlite.conversation._store import search as store_search
from persistence_assembly import open_persistence, profile_scope

_FILTERS = dict(
    include_inactive=False, source_filter=None, exclude_sources=None, role_filter=["user", "assistant"], after_ts=None,
    before_ts=None, session_ids=None, compacted_in_session=None, sender_scope=None,
)
_NEWEST = store_search._FTS_ORDER_BY["newest"]


def _store(tmp_path, stamps):
    """A real store with one matching message per stamp, in id order."""
    with open_persistence(profile_scope(home=tmp_path), eager=True):
        pass
    db = tmp_path / "state.db"
    rng = random.Random(7)
    with closing(sqlite3.connect(db)) as conn:
        conn.executemany(
            "INSERT INTO sessions(id, source, title, started_at) VALUES (?, 'cli', ?, 0)",
            [(f"s{i}", f"Chat {i}") for i in range(9)],
        )
        conn.executemany(
            "INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            [(f"s{rng.randrange(9)}", rng.choice(("user", "assistant", "tool")),
              "needle " * rng.randint(1, 4) + "hay " * rng.randint(0, 30), stamp) for stamp in stamps],
        )
        conn.commit()
    return db


def _both(db, limit=10, offset=0, **filters):
    with closing(sqlite3.connect(db)) as conn:
        conn.row_factory = sqlite3.Row
        sql, params = store_search._fts_match_sql(
            "messages_fts", "needle", _NEWEST, conn=conn, limit=limit, offset=offset, **{**_FILTERS, **filters})
        page = newest_search.read_newest_page(conn, "messages_fts", sql, params, limit=limit, offset=offset)
        plain = conn.execute(sql, params).fetchall()
    return page and [tuple(r) for r in page], [tuple(r) for r in plain]


@pytest.mark.parametrize("limit, offset", [(10, 0), (10, 25), (1, 0)])
@pytest.mark.parametrize("shape", ["rising", "ties", "one_stamp", "backdated", "shuffled"])
def test_the_page_is_the_plain_page(tmp_path, shape, limit, offset):
    rng = random.Random(shape)
    stamps = {
        "rising": [1000.0 + i for i in range(1500)],
        "ties": [1000.0 + i // 40 for i in range(1500)],  # rank orders a tie, also across the id bound
        "one_stamp": [1000.0] * 1500,
        "backdated": [1000.0 + (i if rng.random() > 0.03 else rng.randrange(1500)) for i in range(1500)],
        "shuffled": [1000.0 + rng.randrange(1500) for _ in range(1500)],
    }[shape]
    page, plain = _both(_store(tmp_path, stamps), limit, offset)
    assert len(plain) == limit
    assert page is None or page == plain
    if shape == "rising":
        assert page is not None


def test_an_old_id_with_the_newest_time_is_found(tmp_path):
    db = _store(tmp_path, [9999.0] + [1000.0 + i for i in range(1500)])
    page, plain = _both(db, role_filter=None)
    assert plain[0][0] == 1
    assert page is None or page == plain


@pytest.mark.parametrize("filters", [
    {"role_filter": ["tool"]}, {"session_ids": ["s3"]}, {"before_ts": 1200.0}, {"after_ts": 2400.0},
])
def test_filters_hold(tmp_path, filters):
    page, plain = _both(_store(tmp_path, [1000.0 + i for i in range(1500)]), **filters)
    assert page is None or page == plain


def test_two_pages_over_two_sessions_split_a_tie_like_the_plain_statement(tmp_path, monkeypatch):
    """With several sessions SQLite can take another plan under the id bound and order a full tie differently."""
    db = _store(tmp_path, [])
    with closing(sqlite3.connect(db)) as conn:
        conn.executemany("INSERT INTO messages(session_id, role, content, timestamp) VALUES (?, 'user', ?, ?)",
                         [(f"s{1 - i % 2}", f"needle {i}", 1000.0 + i // 2) for i in range(40)])
        conn.commit()

    def pages():
        with open_persistence(profile_scope(home=tmp_path)) as store:
            return [store.search.search_messages(
                "needle", sort=SearchSort.NEWEST, session_ids=["s0", "s1"], limit=limit, offset=offset)
                for limit, offset in ((5, 0), (5, 5), (2**63 - 1, 0))]

    fast = pages()
    monkeypatch.setattr(store_search, "read_newest_page", lambda *a, **k: None)
    assert fast == pages()


def test_few_matches_are_left_to_the_plain_statement(tmp_path):
    page, plain = _both(_store(tmp_path, [1000.0 + i for i in range(30)]))
    assert page is None and len(plain) == 10


def test_the_public_search_reads_a_fraction_of_the_matches(tmp_path, monkeypatch):
    _store(tmp_path, [1000.0 + i for i in range(1500)])

    def search():
        with open_persistence(profile_scope(home=tmp_path)) as store:
            return store.search.search_messages("needle", sort=SearchSort.NEWEST, limit=10)

    taken = []
    real = newest_search.read_newest_page
    monkeypatch.setattr(store_search, "read_newest_page", lambda *a, **k: taken.append(real(*a, **k)) or taken[-1])
    fast = search()
    monkeypatch.setattr(store_search, "read_newest_page", lambda *a, **k: None)
    assert fast == search() and len(fast) == 10
    assert taken and taken[0] is not None
