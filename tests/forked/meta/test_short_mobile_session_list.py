# FORK-FILE short-mobile-session-list
"""``sessions.short_list_user_agent`` shortens the list for the client that asks for everything."""

from contextlib import closing

import pytest
from fastapi.testclient import TestClient

BACKGROUND = ("cron", "webhook", "kanban", "oneshot", "tool")
CHATS = {"desktop-chat", "discord-chat", "pinned-chat"}
# A pin keeps an archived chat listed, as in the desktop sidebar; `total` counts unarchived chats.
KEPT = CHATS | {"old-pinned-chat"}
PHONE = {"User-Agent": "ktor-client"}
SWEEP = {"archived": "include", "limit": 100}


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture()
def client(home, monkeypatch):
    monkeypatch.setenv("HERMES_DASHBOARD_SESSION_TOKEN", "short-list-token")
    from hermes_cli import web_server
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "short-list-token")
    with open_persistence(profile_scope()) as store:
        for session_id, source, flags in (
            ("desktop-chat", "desktop", {}), ("discord-chat", "discord", {}),
            ("pinned-chat", "desktop", {"pinned": True}), ("old-chat", "desktop", {"archived": True}),
            ("old-pinned-chat", "desktop", {"pinned": True, "archived": True}),
            *((f"{source}-run", source, {}) for source in BACKGROUND),
        ):
            seed_session(store, session_id, source, **flags)
            seed_messages(store, session_id, {"role": "user", "content": "hello"})
        seed_session(store, "subagent-run", "subagent", parent_session_id="desktop-chat",
                     model_config={"_delegate_from": "desktop-chat"})
        seed_messages(store, "subagent-run", {"role": "user", "content": "audit"})
    with closing(TestClient(web_server.app, raise_server_exceptions=False)) as c:
        c.headers["Authorization"] = "Bearer short-list-token"
        yield c


def _configure(home, agent, show_subagents=False):
    (home / "config.yaml").write_text(
        f"sessions:\n  short_list_user_agent: '{agent}'\n  show_subagents: {str(show_subagents).lower()}\n")


def _listed(client, headers=PHONE, **params):
    body = client.get("/api/sessions", params={**SWEEP, **params}, headers=headers).json()
    return {row["id"] for row in body["sessions"]}, body["total"]


@pytest.mark.parametrize("order", ["created", "recent"])
@pytest.mark.parametrize("show_subagents", [False, True])
def test_the_phone_gets_unarchived_and_pinned_chats_only(home, client, order, show_subagents):
    _configure(home, "ktor-client", show_subagents)
    assert _listed(client, order=order) == (KEPT, 3)


def test_pages_cover_every_chat(home, client):
    _configure(home, "ktor-client")
    pages = [_listed(client, limit=1, offset=offset) for offset in range(3)]
    assert set().union(*(ids for ids, _total in pages)) == KEPT
    assert {total for _ids, total in pages} == {3}


def test_only_the_last_page_of_a_full_pass_is_logged(home, client, caplog):
    _configure(home, "ktor-client")
    with caplog.at_level("INFO"):
        _listed(client)
        for offset in range(3):
            _listed(client, limit=1, offset=offset)
        _listed(client, {"User-Agent": "Mozilla/5.0"}, limit=5, offset=5)
    passes = [r.getMessage() for r in caplog.records if "mobile session list" in r.getMessage()]
    assert passes == ["mobile session list: full pass, profile=default total=3"]


def test_turning_the_setting_off_restores_the_full_list_at_once(home, client):
    _configure(home, "ktor-client")
    assert _listed(client) == (KEPT, 3)
    _configure(home, "")
    everything, total = _listed(client)
    assert everything == KEPT | {"old-chat"} | {f"{s}-run" for s in BACKGROUND}
    assert total == 10


def test_other_requests_are_unchanged(home, client):
    requests = [
        ({"User-Agent": "Mozilla/5.0"}, {}),
        (PHONE, {"source": "cron"}),
        (PHONE, {"sources": "cron,kanban"}),
        (PHONE, {"exclude_sources": "cron"}),
        (PHONE, {"archived": "only"}),
    ]
    _configure(home, "")
    before = [_listed(client, headers, **params) for headers, params in requests]
    _configure(home, "ktor-client")
    assert [_listed(client, headers, **params) for headers, params in requests] == before
    assert before[1] == ({"cron-run"}, 1)
    assert "old-chat" in before[4][0]
