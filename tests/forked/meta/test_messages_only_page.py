# FORK-FILE messages-only-page
"""``conversation_only=true``: a chat page with only what a person can read, and its tool calls on request.

The page counts the calls between two messages and names them with a cursor;
``GET /api/sessions/{id}/tool-calls`` loads them. The first two tests are adapted from the branch the paging
comes from (YichengQiao/hermes-agent, ``fix/session-conversation-paging``).
"""
from __future__ import annotations

import json
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from persistence.conversation.lineage import CompressionChild
from persistence.conversation.messages import NewMessage
from persistence.sqlite._holder import StoreHolder
from persistence_assembly import open_persistence, profile_scope
from session_rules.turns import SUMMARY_PREFIX
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_messages, seed_session

MESSAGES = "/api/sessions/chat/messages"
TOOL_CALLS = "/api/sessions/chat/tool-calls"
LATEST = {"conversation_only": True, "include_compacted": True, "order": "latest"}


def _call(call_id, name="terminal", arguments="{}"):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _user(text, **fields):
    return {"role": "user", "content": text, **fields}


def _assistant(text, *call_ids, **fields):
    return {"role": "assistant", "content": text, "tool_calls": [_call(c) for c in call_ids] or None, **fields}


def _result(call_id, text="done", **fields):
    return {"role": "tool", "content": text, "tool_name": "terminal", "tool_call_id": call_id, **fields}


SUMMARY = _user(SUMMARY_PREFIX + "summary")


@pytest.fixture
def chat(tmp_path, monkeypatch):
    """``(store, client)`` of the launch profile; its ``chat`` session is empty."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    from hermes_cli.web_routers.sessions import manage_router

    app = FastAPI()
    app.include_router(manage_router)
    with open_persistence(profile_scope(home=home)) as store, TestClient(app) as client:
        seed_session(store, "chat", "desktop")
        yield store, client


def _get(client, path=MESSAGES, status=200, **params):
    response = client.get(path, params=params)
    assert response.status_code == status, response.text
    return response.json()


def _texts(body):
    return [message["content"] for message in body["messages"]]


def _pages(client, limit, **params):
    """Every page back from the newest, oldest page first."""
    pages, cursor = [], {}
    while True:
        body = _get(client, **LATEST, limit=limit, **params, **cursor)
        pages.insert(0, body)
        if not body["pagination"]["has_more"]:
            assert body["pagination"]["next_cursor"] is None
            return pages
        assert body["pagination"]["returned"] == limit and body["tool_calls_before"] is None
        cursor = {"before_cursor": body["pagination"]["next_cursor"]}


def _loaded(client, calls, **params):
    """The ids of the calls a count names, loaded through its cursor."""
    if calls is None:
        return []
    body = _get(client, TOOL_CALLS, cursor=calls["cursor"], **params)
    assert body["pagination"]["total"] == calls["count"]
    return [call["id"] for call in body["tool_calls"]]


def test_pages_cross_a_thousand_tool_rows_and_keep_a_stable_cursor(chat):
    store, client = chat
    seed_messages(store, "chat", *[_user(f"chat-{i}") if i % 2 == 0 else _assistant(f"chat-{i}") for i in range(6)])
    seed_messages(store, "chat", *[row for i in range(500)
                                   for row in (_assistant("", f"c{i}"), _result(f"c{i}", "x" * 2048))])
    raw = _get(client, order="latest", include_compacted=True, limit=2)
    assert [m["role"] for m in raw["messages"]] == ["assistant", "tool"]
    store.messages.compact("chat", [NewMessage.from_live(SUMMARY)],
                           watermark=store.messages.active_watermark("chat"))
    empty = _get(client, **LATEST, limit=0)
    assert empty["messages"] == [] and empty["pagination"]["next_cursor"] is None
    cursor = {}
    for start in (4, 2, 0):
        body = _get(client, **LATEST, limit=2, **cursor)
        assert _texts(body) == [f"chat-{start}", f"chat-{start + 1}"]
        assert body["pagination"]["returned"] == 2 and body["pagination"]["has_more"] is bool(start)
        if start == 4:
            assert body["messages"][-1]["tool_calls_after"]["count"] == 500
        cursor = {"before_cursor": body["pagination"]["next_cursor"]}
        seed_messages(store, "chat", _user(f"live-{start}"), _assistant(f"live-{start}"))
    assert cursor["before_cursor"] is None


def test_limit_and_offset_count_visible_messages(chat):
    store, client = chat
    seed_messages(store, "chat", _user("[System: recovery]"), _assistant("  ", reasoning="thinking only"),
                  _user("question"), _assistant("Checking.", "c"), _result("c"),
                  _user("internal", display_kind="hidden"), _assistant("answer"))
    oldest = _get(client, conversation_only=True, limit=2, offset=1)
    assert _texts(oldest) == ["Checking.", None, "answer"] and oldest["pagination"]["returned"] == 2
    latest = _get(client, conversation_only=True, limit=2, offset=1, order="latest")
    assert _texts(latest) == ["question", "Checking."]
    assert latest["pagination"]["has_more"] is False and latest["pagination"]["next_cursor"] is None
    for body in (oldest, latest):
        checking = next(m for m in body["messages"] if m["content"] == "Checking.")
        assert _loaded(client, checking["tool_calls_after"]) == ["c"]


def test_a_page_carries_only_what_a_person_reads(chat):
    store, client = chat
    commentary = [{"type": "message", "role": "assistant", "phase": "commentary",
                   "content": [{"type": "output_text", "text": "Reading the log."}]}]
    seed_messages(
        store, "chat",
        _user("why did it fail?", api_content="SECRET-api", display_metadata={"submission_id": "s1"}, timestamp=1.0),
        {**_assistant("", reasoning="SECRET-reasoning", reasoning_content="SECRET-content",
                      reasoning_details=[{"text": "SECRET-details"}], codex_message_items=commentary,
                      codex_reasoning_items=[{"encrypted_content": "SECRET-replay"}]),
         "tool_calls": [_call("c1", arguments='{"command": "SECRET-argument"}')], "timestamp": 2.0},
        _result("c1", "SECRET-result", timestamp=3.0),
        _assistant("The disk is full.", reasoning="SECRET-reasoning", finish_reason="stop", timestamp=4.0))
    response = client.get(MESSAGES, params={**LATEST, "limit": 10})
    assert "SECRET" not in response.text
    question, reading, answer = response.json()["messages"]
    assert question.pop("message_uid") and question.pop("id")
    assert question == {"session_id": "chat", "role": "user", "content": "why did it fail?", "timestamp": 1.0,
                        "active": 1, "compacted": 0, "display_metadata": {"submission_id": "s1"}}
    # A public comment beside a call is readable though the stored text is empty.
    assert reading["content"] == "" and reading["display_commentary"] == ["Reading the log."]
    assert reading["tool_calls_after"]["count"] == 1
    assert set(answer) == {"id", "session_id", "role", "content", "timestamp", "active", "compacted", "message_uid"}


def test_the_tool_calls_of_a_message_load_with_arguments_and_results(chat):
    store, client = chat
    seed_messages(
        store, "chat", _user("check both"),
        {"role": "assistant", "content": "", "reasoning": "SECRET", "tool_calls": [
            _call("a", "read_file", '{"path": "a.log"}'), _call("b", "read_file", '{"path": "b.log"}')]},
        _result("b", "B" * 50, tool_name="read_file"), _result("a", "A" * 50, tool_name="read_file"),
        _assistant("", "c"), _result("c"), _assistant("Both are fine."))
    [question, answer] = _get(client, **LATEST, limit=10)["messages"]
    assert "tool_calls_after" not in answer
    cursor = question["tool_calls_after"]["cursor"]
    response = client.get(TOOL_CALLS, params={"cursor": cursor, "tool_preview_chars": 20})
    body = response.json()
    assert "SECRET" not in response.text
    assert body["pagination"] == {"limit": 500, "offset": 0, "returned": 3, "total": 3, "has_more": False}
    first, second, third = body["tool_calls"]
    assert (first["id"], first["name"], first["arguments"]) == ("a", "read_file", '{"path": "a.log"}')
    assert first["message_id"] == second["message_id"] != third["message_id"]
    assert first["result"]["content"].startswith("A" * 20) and second["result"]["content"].startswith("B" * 20)
    assert first["result"]["content_truncated"] is True and first["result"]["content_chars"] == 50
    assert third["result"]["content"] == "done" and "content_truncated" not in third["result"]
    # The cut result is whole on the existing single-row route.
    whole = _get(client, f"{MESSAGES}/{first['result']['message_id']}")
    assert whole["message"]["content"] == "A" * 50
    tail = _get(client, TOOL_CALLS, cursor=cursor, limit=1, offset=1)
    assert [call["id"] for call in tail["tool_calls"]] == ["b"]
    assert tail["pagination"] == {"limit": 1, "offset": 1, "returned": 1, "total": 3, "has_more": True}
    etag = response.headers["etag"]
    again = client.get(TOOL_CALLS, params={"cursor": cursor, "tool_preview_chars": 20}, headers={"If-None-Match": etag})
    assert again.status_code == 304


def test_a_running_turn_counts_its_calls_and_an_old_cursor_still_names_them(chat):
    store, client = chat
    seed_messages(store, "chat", _user("deploy"), _assistant("", "a"), _result("a"), _assistant("", "b"))
    [prompt] = _get(client, **LATEST, limit=10)["messages"]
    cursor = prompt["tool_calls_after"]["cursor"]
    running = _get(client, TOOL_CALLS, cursor=cursor)["tool_calls"]
    assert [(call["id"], call["result"] and call["result"]["content"]) for call in running] == [("a", "done"), ("b", None)]
    seed_messages(store, "chat", _result("b", "deployed"), _assistant("It is live.", "z"), _result("z"), _user("thanks"))
    finished = _get(client, TOOL_CALLS, cursor=cursor)["tool_calls"]
    assert [(call["id"], call["result"]["content"]) for call in finished] == [("a", "done"), ("b", "deployed")]


def test_a_prompt_queued_while_a_tool_runs_does_not_hide_the_result(chat):
    store, client = chat
    # Some providers number the calls of each step from zero, so the next step repeats the id.
    seed_messages(store, "chat", _user("deploy"), _assistant("", "call_0"), _user("and tell me"),
                  _result("call_0", "deployed"), _assistant("", "call_0"), _user("hurry"))
    deploy, tell, hurry = _get(client, **LATEST, limit=10)["messages"]
    [first] = _get(client, TOOL_CALLS, cursor=deploy["tool_calls_after"]["cursor"])["tool_calls"]
    assert first["result"]["content"] == "deployed"
    [second] = _get(client, TOOL_CALLS, cursor=tell["tool_calls_after"]["cursor"])["tool_calls"]
    assert second["result"] is None
    assert "tool_calls_after" not in hurry


@pytest.mark.parametrize("limit", [1, 2, 3, 40])
def test_a_result_that_a_compaction_moved_behind_its_summary_is_found_from_every_page(chat, limit):
    store, client = chat
    seed_messages(store, "chat", _user("one"), _assistant("Checking.", "a"), _result("a"), _assistant("two", "b"),
                  _result("b"), _user("three"))
    carried = [row.as_wire_row() for row in store.messages.read_transcript("chat")[-4:]]
    store.messages.compact("chat", [NewMessage.from_live(row) for row in (SUMMARY, *carried)], carried_tail_count=4,
                           watermark=store.messages.active_watermark("chat"))
    shown = {message["content"]: message for body in _pages(client, limit) for message in body["messages"]}
    assert set(shown) == {"one", "Checking.", "two", "three"}
    for text in ("Checking.", "two"):
        [call] = _get(client, TOOL_CALLS, cursor=shown[text]["tool_calls_after"]["cursor"])["tool_calls"]
        assert call["result"]["content"] == "done"


def test_calls_before_the_first_message_are_counted_at_the_start_of_the_chat(chat):
    store, client = chat
    seed_messages(store, "chat", _assistant("", "a", "b"), _result("a"), _result("b"))
    running = _get(client, **LATEST, limit=1)
    assert running["messages"] == [] and _loaded(client, running["tool_calls_before"]) == ["a", "b"]
    seed_messages(store, "chat", _assistant("Found one problem."), _user("fix it"))
    newest, start = reversed(_pages(client, 1))
    assert _texts(newest) == ["fix it"] and _texts(start) == ["Found one problem."]
    for body in (start, _get(client, conversation_only=True, order="oldest", limit=1)):
        assert _loaded(client, body["tool_calls_before"]) == ["a", "b"]
    assert _get(client, conversation_only=True, order="oldest", limit=1, offset=1)["tool_calls_before"] is None


def _rotate(store, parent, child, *, carried):
    """Continue *parent* in *child*, as a compression does: a summary, then copies of the newest rows."""
    tail = [row.as_wire_row() for row in store.messages.read_transcript(parent)[-carried:]]
    store.lineage.publish_compression_child(
        parent, CompressionChild(session_id=child, source="desktop", model="fake-model"),
        [NewMessage.from_live(row) for row in (SUMMARY, *tail)], require_compression_lease=False)


def _seed_rotated_chat(store):
    """A chat whose compression carried its newest rows into a continuation, which then compacted in place."""
    seed_messages(store, "chat", *[row for i in range(9) for row in (
        _user(f"ask-{i}"), _assistant("", f"a{i}", f"b{i}"), _result(f"a{i}"), _result(f"b{i}"),
        _assistant(f"note-{i}" if i % 3 == 0 else "", f"c{i}"), _result(f"c{i}"), _assistant(f"reply-{i}"))])
    _rotate(store, "chat", "chat-2", carried=9)
    for turns in (range(9, 12), range(12, 14)):
        store.messages.compact("chat-2", [NewMessage.from_live(SUMMARY)],
                               watermark=store.messages.active_watermark("chat-2"))
        seed_messages(store, "chat-2", *[row for i in turns for row in (
            _user(f"ask-{i}"), _assistant("", f"a{i}"), _result(f"a{i}"), _assistant(f"reply-{i}"))])


def _expected_runs(client):
    """The oracle: each message of the full transcript with the ids of the calls up to the next one."""
    runs = [(None, [])]
    for row in _get(client, include_compacted=True, order="latest", limit=500)["messages"]:
        shown = row.get("display_kind") != "hidden"
        text = row.get("display_content", row["content"])
        if shown and row["role"] in ("user", "assistant") and text.strip():
            runs.append((text, []))
        if shown and row["role"] == "assistant":
            runs[-1][1].extend(call["id"] for call in row["tool_calls"] or [])
    return runs


@pytest.mark.parametrize("limit", [1, 2, 7, 100])
def test_every_page_size_gives_each_message_and_each_call_once(chat, limit):
    store, client = chat
    _seed_rotated_chat(store)
    expected = _expected_runs(client)
    assert sum(len(calls) for _, calls in expected) == 32 and len(expected) == 32
    pages = _pages(client, limit)
    runs = [(None, _loaded(client, pages[0]["tool_calls_before"]))]
    for body in pages:
        runs += [(m["content"], _loaded(client, m.get("tool_calls_after"))) for m in body["messages"]]
    assert runs == expected
    forward = _get(client, conversation_only=True, include_compacted=True, order="oldest", limit=limit, offset=3)
    assert [(m["content"], _loaded(client, m.get("tool_calls_after"))) for m in forward["messages"]] == (
        expected[4:4 + limit])


def test_a_cursor_from_before_a_compression_still_names_the_calls(chat):
    store, client = chat
    seed_messages(store, "chat", _user("one"), _assistant("", "a"), _result("a"), _assistant("two", "b"), _result("b"))
    loaded = _get(client, **LATEST, limit=10)["messages"]
    _rotate(store, "chat", "chat-2", carried=2)
    seed_messages(store, "chat-2", _user("three"))
    assert [_loaded(client, message["tool_calls_after"]) for message in loaded] == [["a"], ["b"]]


def test_a_cursor_that_names_nothing_here_is_refused(chat):
    store, client = chat
    seed_messages(store, "chat", _user("one"), _assistant("", "a"), _result("a"), _user("two"),
                  _assistant("", "b"), _result("b"), _assistant("three"))
    seed_session(store, "other", "desktop")
    seed_messages(store, "other", _user("theirs"))
    one, two, _ = _get(client, **LATEST, limit=10)["messages"]
    _get(client, "/api/sessions/other/tool-calls", 400, cursor=one["tool_calls_after"]["cursor"])
    page = _get(client, **LATEST, limit=1, before_cursor=_get(client, **LATEST, limit=1)["pagination"]["next_cursor"])
    paged = page["messages"][0]["tool_calls_after"]["cursor"]
    assert _loaded(client, {"count": 1, "cursor": paged}) == ["b"]
    _get(client, "/api/sessions/other/tool-calls", 400, cursor=paged)
    tag, _, rest = paged.partition(".")
    for bad in ("", "x", tag, f"{tag}..", f"{tag}..x.", f"{tag}.x.1.", "display..1.", f"{'0' * len(tag)}.{rest}"):
        _get(client, TOOL_CALLS, 400, cursor=bad)
    _get(client, "/api/sessions/missing/tool-calls", 404, cursor=paged)
    store.messages.rewind_user_turn("chat", -1)
    _get(client, TOOL_CALLS, 404, cursor=two["tool_calls_after"]["cursor"])
    assert _loaded(client, one["tool_calls_after"]) == ["a"]


def _marks(messages):
    """Each entry's text, or the calls of a marker."""
    return [m["content"] if m.get("display_kind") != "hidden" else ("turn", (m.get("tool_calls_after") or {}).get("count", 0))
            for m in messages]


@pytest.mark.parametrize("limit", [1, 2, 3, 10])
def test_a_hidden_prompt_that_began_a_turn_leaves_a_marker(chat, limit):
    store, client = chat
    hidden = {"display_kind": "hidden", "display_metadata": {"k": "SECRET"}, "api_content": "SECRET"}
    seed_messages(store, "chat", _user("SECRET first", **hidden), _assistant("", "z"), _result("z"), _assistant("one"),
                  _user("ask"), _assistant("two", "a"), _result("a"), _user("SECRET explain", **hidden),
                  _assistant("", "b"), _result("b"), _assistant("three", "c"), _result("c"),
                  _user("[System: SECRET nudge]"), _assistant("four"), _user("SECRET last", **hidden), _assistant("", "d"))
    expected = [("turn", 1), "one", "ask", "two", ("turn", 1), "three", "four", ("turn", 1)]
    pages, cursor = [], {}
    while True:
        body = _get(client, **LATEST, limit=limit, **cursor)
        pages.insert(0, body)
        assert body["pagination"]["returned"] == sum(m.get("display_kind") != "hidden" for m in body["messages"]) <= limit
        if not body["pagination"]["has_more"]:
            break
        cursor = {"before_cursor": body["pagination"]["next_cursor"]}
    shown = [m for body in pages for m in body["messages"]]
    assert _marks(shown) == expected and "SECRET" not in json.dumps(pages)
    assert pages[0]["tool_calls_before"] is None
    explain = shown[4]
    assert set(explain) == {"id", "session_id", "role", "timestamp", "message_uid", "display_kind", "content", "tool_calls_after"}
    assert explain["role"] == "user" and explain["content"] is None
    loaded = [_loaded(client, m.get("tool_calls_after")) for m in shown]
    assert loaded == [["z"], [], [], ["a"], ["b"], ["c"], [], ["d"]]
    # Counted by offset, from either end, a marker comes with the message after it, once.
    for order in ("latest", "oldest"):
        parts = [_get(client, conversation_only=True, order=order, limit=limit, offset=offset)["messages"]
                 for offset in range(0, 6, limit)]
        assert _marks([m for part in (parts if order == "oldest" else parts[::-1]) for m in part]) == expected


def test_a_compaction_summary_leaves_no_marker(chat):
    store, client = chat
    seed_messages(store, "chat", _user("ask"), _assistant("one"))
    store.messages.compact("chat", [NewMessage.from_live({**SUMMARY, "display_kind": "hidden"})],
                           watermark=store.messages.active_watermark("chat"))
    seed_messages(store, "chat", _assistant("two"))
    assert _marks(_get(client, **LATEST, limit=10)["messages"]) == ["ask", "one", "two"]


@pytest.mark.parametrize("copied", [False, True])
@pytest.mark.parametrize("limit", [1, 10])
def test_results_that_joined_a_running_turn_leave_no_marker(tmp_path, chat, limit, copied):
    store, client = chat
    (tmp_path / ".hermes" / "config.yaml").write_text("display:\n  hide_internal_events: true\n")
    joined = {"display_kind": "process_complete", "display_metadata": {"joined_running_turn": True}}
    seed_messages(store, "chat", _user("ship it"), _assistant("On it.", "a"), _result("a"), _user("a job finished", **joined),
                  _assistant("", "b"), _result("b"), _assistant("Shipped."))
    if copied:  # a compaction carries the row on without its kind and metadata
        tail = [row.as_wire_row() for row in store.messages.read_transcript("chat")]
        tail[3] = {key: value for key, value in tail[3].items() if key not in joined}
        store.messages.compact("chat", [NewMessage.from_live(row) for row in (SUMMARY, *tail)], carried_tail_count=len(tail),
                               watermark=store.messages.active_watermark("chat"))
    shown = [message for body in _pages(client, limit) for message in body["messages"]]
    assert _marks(shown) == ["ship it", "On it.", "Shipped."]
    assert _loaded(client, shown[1]["tool_calls_after"]) == ["a", "b"]


@pytest.mark.parametrize("hides", [True, False])
@pytest.mark.parametrize("limit", [1, 2, 10])
def test_internal_events_stay_hidden(tmp_path, chat, limit, hides):
    store, client = chat
    (tmp_path / ".hermes" / "config.yaml").write_text(f"display:\n  hide_internal_events: {json.dumps(hides)}\n")
    wake = {"display_kind": "internal_notification", "message_id": json.dumps(["kanban-wake", "agent:main:local:s", "u1"],
                                                                                separators=(",", ":"))}
    seed_messages(store, "chat", _user("ship it"), _assistant("On it."), _user("[Kanban] Card finished", **wake),
                  _assistant("", "a"), _result("a"), _assistant("[SILENT]"), _user("status?"), _assistant("Shipped."))
    pages = _pages(client, limit)
    shown = [message for body in pages for message in body["messages"]]
    if not hides:
        assert [m["content"] for m in shown] == ["ship it", "On it.", "[Kanban] Card finished", "[SILENT]",
                                                 "status?", "Shipped."]
        return
    assert _marks(shown) == ["ship it", "On it.", ("turn", 1), "status?", "Shipped."]
    # The full transcript shows a hidden wake's tool calls, so the count does too, under the wake's marker.
    calls = _get(client, TOOL_CALLS, cursor=shown[2]["tool_calls_after"]["cursor"])
    assert [call["id"] for call in calls["tool_calls"]] == ["a"]
    assert "Kanban" not in json.dumps([pages, calls]) and "SILENT" not in json.dumps([pages, calls])


def test_the_calls_of_a_hidden_reply_are_not_offered(chat):
    store, client = chat
    seed_messages(store, "chat", _user("go"), _assistant("held", "a", display_kind="hidden"), _result("a"),
                  _assistant("", "b"), _result("b"), _assistant("ok"))
    [go, _] = _get(client, **LATEST, limit=10)["messages"]
    assert _loaded(client, go["tool_calls_after"]) == ["b"]


def _sqlite_steps(monkeypatch, read) -> int:
    """SQLite VM instructions *read* spends, in hundreds, whichever connection it opens."""
    steps, borrow = [0], StoreHolder._read_ctx

    def tick():
        steps[0] += 1
        return 0

    @contextmanager
    def counted(self, *args, **kwargs):
        with borrow(self, *args, **kwargs) as conn:
            conn.set_progress_handler(tick, 100)
            try:
                yield conn
            finally:
                conn.set_progress_handler(None, 0)

    with monkeypatch.context() as patched:
        patched.setattr(StoreHolder, "_read_ctx", counted)
        read()
    return steps[0]


@pytest.mark.parametrize("rotated", [False, True])
def test_a_page_reads_about_the_rows_it_spans(chat, monkeypatch, rotated):
    store, client = chat
    seed_messages(store, "chat", *[row for i in range(60) for row in (
        _user(f"ask-{i}"), *[row for j in range(10) for row in (_assistant("", f"c{i}-{j}"), _result(f"c{i}-{j}", "x" * 500))],
        _assistant(f"reply-{i}"))])
    if rotated:
        _rotate(store, "chat", "chat-2", carried=3)
    page = _get(client, **LATEST, limit=10)
    assert _texts(page) == [text for i in range(55, 60) for text in (f"ask-{i}", f"reply-{i}")]
    spanned = 5 * 22  # rows from ask-55 on
    whole = _sqlite_steps(monkeypatch, lambda: _get(client, include_compacted=True, order="latest", limit=spanned))
    # The walk reads ahead in steps, so a little more than those rows; a second read of the last step, or a jump
    # to the largest one, takes more than four times as much.
    assert 0 < _sqlite_steps(monkeypatch, lambda: _get(client, **LATEST, limit=10)) < 2 * whole


def test_structured_content_leaves_only_its_text_and_images(chat):
    store, client = chat
    seed_messages(
        store, "chat", _user({"type": "image_url", "image_url": {"url": "data:image/png;base64,SECRET"}}),
        _assistant([{"type": "thinking", "thinking": "SECRET", "signature": "SECRET"},
                    {"type": "text", "text": "Here.", "cache_control": {"type": "SECRET"}},
                    {"type": "tool_use", "id": "t", "name": "n", "input": {"k": "SECRET"}}], "a"), _result("a"),
        _user([{"type": "input_audio", "input_audio": {"data": "SECRET"}}]), _assistant("", "b"), _result("b"),
        _user([{"type": "tool_result", "content": "SECRET"}, {"type": "text", "text": "ok?"}]),
        _assistant([{"type": "thinking", "text": "SECRET"}]), _user([{"type": "text", "content": "ask"}]))
    response = client.get(MESSAGES, params={**LATEST, "limit": 10, "inline_images": False})
    assert "SECRET" not in response.text
    shown = response.json()["messages"]
    assert [m["content"] for m in shown] == [
        [{"type": "image_url"}], [{"type": "text", "text": "Here."}], [{"type": "text", "text": "ok?"}],
        [{"type": "text", "text": "ask"}]]
    # What is no message on the page is no boundary for its calls either, however images are asked for.
    for inline in (True, False):
        assert _loaded(client, shown[1]["tool_calls_after"], inline_images=inline) == ["a", "b"]


def _results(client, calls):
    return [call["result"] and call["result"]["content"]
            for call in _get(client, TOOL_CALLS, cursor=calls["cursor"])["tool_calls"]]


def test_calls_that_share_an_id_get_their_own_results(chat):
    store, client = chat
    two = {"role": "assistant", "content": "", "tool_calls": [_call("x", "read_file"), _call("x", "write_file")]}
    seed_messages(store, "chat", _user("one"), two, {**_result("x", "READ"), "tool_name": "read_file"},
                  {**_result("x", "WROTE"), "tool_name": "write_file"},
                  _user("two"), {"role": "assistant", "content": "", "tool_calls": [{**_call("c"), "call_id": "alias"}]},
                  _result("alias", "ALIAS"),
                  _user("three"), _assistant("", "h"), _assistant("", "h", display_kind="hidden"), _result("h", "HIDDEN"),
                  _user("four"), _assistant("", "p"), _assistant("Meanwhile.", "q"), _result("q", "Q"), _result("p", "P"))
    shown = {m["content"]: m.get("tool_calls_after") for m in _get(client, **LATEST, limit=10)["messages"]}
    assert _results(client, shown["one"]) == ["READ", "WROTE"]
    assert _results(client, shown["two"]) == ["ALIAS"]
    assert _results(client, shown["three"]) == [None]
    assert _results(client, shown["four"]) == ["P"] and _results(client, shown["Meanwhile."]) == ["Q"]


def test_a_result_is_the_one_the_transcript_shows(chat):
    store, client = chat
    # Undone in the continuation: the parent's copy of the result must not come back.
    seed_messages(store, "chat", _user("start"), _assistant("", "a"), _user("queued"), _result("a", "OK"), _assistant("done"))
    _rotate(store, "chat", "chat-2", carried=3)
    store.messages.rewind_user_turn("chat-2", -1)
    raw = _get(client, include_compacted=True, order="latest", limit=50)["messages"]
    assert not [row for row in raw if row["role"] == "tool"]
    [start] = _get(client, **LATEST, limit=10)["messages"]
    assert _results(client, start["tool_calls_after"]) == [None]


def test_a_result_stored_by_the_continuation_is_found(chat):
    store, client = chat
    seed_messages(store, "chat", _user("start"), _assistant("", "a"), _user("queued"))
    _rotate(store, "chat", "chat-2", carried=1)
    seed_messages(store, "chat-2", _result("a", "LATE"), _assistant("done"))
    start, *_ = _get(client, **LATEST, limit=10)["messages"]
    assert start["content"] == "start" and _results(client, start["tool_calls_after"]) == ["LATE"]


def test_a_chat_without_a_display_index_pages_while_a_turn_runs(chat, monkeypatch):
    from persistence.sqlite.conversation.messages import SQLiteMessageRepository as Repository

    store, client = chat
    seed_messages(store, "chat", *[_user(str(i)) for i in range(12)])
    raw_holder(store)._execute_write(
        lambda conn: conn.execute("UPDATE messages SET display_order = NULL, display_identity = NULL"))
    monkeypatch.setattr("hermes_cli.web_routers.sessions._queue_display_index_heal", lambda *args: None)
    real, grown = Repository.read_transcript_page, []

    def growing(self, *args, **kwargs):
        page = real(self, *args, **kwargs)
        if not grown:
            grown.append(True)
            seed_messages(store, "chat", _user("new"))
        return page
    monkeypatch.setattr(Repository, "read_transcript_page", growing)
    first = _get(client, **LATEST, limit=2)
    second = _get(client, **LATEST, limit=2, before_cursor=first["pagination"]["next_cursor"])
    assert grown and (_texts(first), _texts(second)) == (["10", "11"], ["8", "9"])


def test_a_cursor_works_only_in_its_own_chat(chat):
    store, client = chat
    seed_session(store, "other", "desktop")
    for sid in ("chat", "other"):
        seed_messages(store, sid, _assistant("", f"{sid}-call"), _result(f"{sid}-call"), _user("hi"), _assistant("", "n"))
    page = _get(client, **LATEST, limit=10)
    for calls in (page["tool_calls_before"], page["messages"][0]["tool_calls_after"]):
        _get(client, "/api/sessions/other/tool-calls", 400, cursor=calls["cursor"])
        assert _loaded(client, calls)


@pytest.mark.parametrize("compacted", [True, False])
def test_the_page_is_the_display_transcript_whatever_include_compacted_says(chat, compacted):
    store, client = chat
    seed_messages(store, "chat", _user("old"), _assistant("", "a"), _result("a"), _assistant("answer"))
    store.messages.compact("chat", [NewMessage.from_live(SUMMARY)], watermark=store.messages.active_watermark("chat"))
    seed_messages(store, "chat", _user("new"))
    asked = {**LATEST, "include_compacted": compacted}
    page = _get(client, **asked, limit=2)
    assert _texts(page) == ["answer", "new"]
    older = _get(client, **asked, limit=2, before_cursor=page["pagination"]["next_cursor"])
    assert _texts(older) == ["old"] and _loaded(client, older["messages"][0]["tool_calls_after"]) == ["a"]


def test_a_request_without_the_parameter_still_reads_every_row(chat):
    store, client = chat
    seed_messages(store, "chat", _user("go"), _assistant("", "a", reasoning="why"), _result("a"), _assistant("ok"))
    body = _get(client, order="latest", limit=10)
    assert set(body) == {"session_id", "profile", "messages", "pagination", "capabilities"}
    assert "session-history-reads-v1" in body["capabilities"]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "tool", "assistant"]
    assert body["messages"][1]["reasoning"] == "why" and "tool_calls_after" not in body["messages"][0]


def test_images_can_come_without_their_data(chat):
    store, client = chat
    photo = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "A" * 5000}}
    seed_messages(store, "chat", _user([{"type": "text", "text": "what is this?"}, photo]), _assistant("a cat"), _user([photo]))

    assert _texts(_get(client, **LATEST))[0][1] == photo
    assert _texts(_get(client, inline_images=False, **LATEST)) == [
        [{"type": "text", "text": "what is this?"}, {"type": "image_url"}], "a cat", [{"type": "image_url"}]]
