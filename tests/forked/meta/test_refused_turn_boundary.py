# FORK-FILE refused-turn-boundary
"""A safety-refused gateway turn is taken out of the model context alone.

The refusal names the stored row that started the turn. The gateway's turn result dropped that name, so the
cleanup guessed the newest message a person wrote. After a compaction that is the summary, and a refused
background turn then took the whole conversation with it.

A compaction during the turn can fold that first row into its summary. The cleanup then keeps the latest
summary and removes only the rows after it.
"""
import asyncio
from types import SimpleNamespace

import pytest

from agent.conversation_loop import _content_policy_blocked_result
from gateway.config import GatewayConfig, Platform
from gateway.platforms.event import MessageEvent
from gateway.run import GatewayRunner
from gateway.run_turn_runner import TurnRunner
from gateway.session import AsyncSessionStore, SessionSource, SessionStore
from gateway.session_results import execution_result
from gateway.turn_context import TurnContext
from persistence.conversation.messages import ConversationRequest, NewMessage, TranscriptView
from session_rules.summary_markers import _MERGED_PRIOR_CONTEXT_HEADER, _MERGED_SUMMARY_DELIMITER, _SUMMARY_END_MARKER
from session_rules.turns import SUMMARY_PREFIX
from tests.fixtures.storage_read import conversation, session_row, transcript_rows
from tests.fixtures.storage_seed import seed_messages
from persistence_assembly import close_stores_under
from tests.gateway.test_local_viewer_events_submit import _gateway_runner, _RecordingAgent

SUMMARY = "[Current user objective preserved from compacted history]\nship it\n\n---\n\nEverything so far."
EARLIER = [
    {"role": "user", "content": SUMMARY},
    {"role": "assistant", "content": "on it"},
    {"role": "user", "content": "[card one done]", "display_kind": "internal_notification"},
    {"role": "assistant", "content": "noted"},
]
TOOL_ROUND = [
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
    {"role": "tool", "content": "ran", "tool_call_id": "c1"},
]


def _gateway_result(platform, refusal):
    """*refusal* as the gateway's in-process turn runner hands it on."""

    class _RefusedAgent(_RecordingAgent):
        def run_conversation(self, message, **kwargs):
            return refusal

    ctx = TurnContext(
        source=SessionSource(platform=platform, chat_id="c", user_id="u"),
        message="hi", history=[], session_id="sid", session_key="key", user_config={},
        AIAgent=_RefusedAgent, resolve_display_setting=lambda *_a: False,
        _run_still_current=lambda: True, _hooks_ref=SimpleNamespace(loaded_hooks=False))
    token = execution_result.set({})
    try:
        turn = TurnRunner(_gateway_runner(), ctx)
        turn._approval_owner = (SimpleNamespace(sessions={"sid": SimpleNamespace(tool_progress_mode=None)},
                                                profile_id="p", adopt_agent=lambda *a: None), "sid", 1)
        return turn.run_sync()
    finally:
        execution_result.reset(token)


def _after_refusal(tmp_path, platform, refused_turn, *, compactions=(), later=(), seen=None):
    """Store EARLIER and *refused_turn*, refuse it, and return ``(model rows, refused rows on screen)``.

    Each of *compactions* replaces the active rows while the turn runs, as ``(new rows, rows kept from the end)``.
    Each of *later* is a further turn, refused as well. *seen* takes the model rows and the stored count."""

    async def run():
        store = SessionStore(tmp_path / "sessions", GatewayConfig())
        runner = object.__new__(GatewayRunner)
        runner.session_store, runner._async_session_store = store, AsyncSessionStore(store)
        runner._session_db = object()

        async def noop(*_a, **_k):
            return None

        runner._refresh_agent_cache_message_count = noop
        runner._evict_cached_agent = lambda *_a, **_k: None
        source = SessionSource(platform=platform, chat_id="c", user_id="u")
        entry = store.get_or_create_session(source)
        sid = entry.session_id
        db = store._persistence_for_session_id(sid)
        seed_messages(db, sid, *EARLIER)

        async def refuse(turn, compactions=()):
            first_row = seed_messages(db, sid, *turn)[0]
            uid = next(row["message_uid"] for row in transcript_rows(db, sid) if row["id"] == first_row)
            for new_rows, kept in compactions:
                tail = [m for m in conversation(db, sid) if m["role"] != "session_meta"][-kept:] if kept else []
                db.messages.compact(sid, [NewMessage.from_live(m) for m in [*new_rows, *tail]], carried_tail_count=kept)
            # The agent names the row's live copy while there is one, else the row that it first stored.
            first_row = next((row["id"] for row in transcript_rows(db, sid)
                              if row["message_uid"] == uid and row["active"]), first_row)
            # The live agent holds a session store, so its rows are already written.
            result = _gateway_result(platform, {
                **_content_policy_blocked_result([], 1, final_response="refused", error_detail="x",
                                                 boundary_row_id=first_row), "agent_persisted": True})
            text = turn[0]["content"]
            await runner._hmwa_persist_turn_transcript(
                event=MessageEvent(text=text, source=source, message_id="m"), source=source, session_entry=entry,
                session_key=entry.session_key, agent_result=result, agent_messages=[],
                prepared=runner._PreparedTurn([], "", text, None, None, None, sid, "o"), response="refused",
                agent_failed_early=True, hidden_reasoning_incomplete=False, is_context_overflow_failure=False)

        await refuse(refused_turn, compactions)
        for turn in later:
            await refuse(turn)
        rows = [m for m in conversation(db, sid) if m["role"] != "session_meta"]
        model = [m["content"] for m in rows]
        if seen is not None:
            seen.update(rows=rows, counted=session_row(db, sid)["message_count"])
        shown = [m["content"] for m in conversation(db, sid, ConversationRequest(view=TranscriptView.DISPLAY))
                 if m.get("display_kind") == "content_refused"]
        close_stores_under(db.scope.profile_dir)
        return model, shown

    return asyncio.run(run())


@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.DISCORD])
@pytest.mark.parametrize("kind", ["internal_notification", "process_complete", "async_delegation_complete"])
def test_a_refused_background_turn_leaves_the_conversation(tmp_path, platform, kind):
    refused = [{"role": "user", "content": "[card two done]", "display_kind": kind}, *TOOL_ROUND]
    model, shown = _after_refusal(tmp_path, platform, refused)
    assert model == [SUMMARY, "on it", "[card one done]", "noted"]
    assert shown == ["[card two done]"]


@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.DISCORD])
def test_a_refused_turn_goes_with_the_steer_it_took(tmp_path, platform):
    refused = [{"role": "user", "content": "the refused ask"}, *TOOL_ROUND, {"role": "user", "content": "also this"}]
    model, shown = _after_refusal(tmp_path, platform, refused)
    assert model == [SUMMARY, "on it", "[card one done]", "noted"]
    assert shown == ["the refused ask"]


NEWER = SUMMARY.replace("Everything so far.", "Everything until the last compaction.")
PLUGIN_SUMMARY = {"role": "user", "content": NEWER}  # a context engine plugin: nothing in the row says summary
BUILT_IN_SUMMARY = {"role": "user", "content": f"{SUMMARY_PREFIX}\nall of it\n\n{_SUMMARY_END_MARKER}",
                    "_compressed_summary": True}


@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.DISCORD])
@pytest.mark.parametrize("started_by", [{}, {"display_kind": "process_complete"}])
@pytest.mark.parametrize("compactions", [
    [([PLUGIN_SUMMARY], 2)],
    [([PLUGIN_SUMMARY], 0)],
    [([{"role": "user", "content": SUMMARY}], 3), ([PLUGIN_SUMMARY], 2)],
], ids=["once", "nothing-after-it", "twice"])
def test_a_turn_compacted_before_its_refusal_keeps_the_summary(tmp_path, platform, started_by, compactions):
    refused = [{"role": "user", "content": "the long ask", **started_by}, *TOOL_ROUND, *TOOL_ROUND]
    model, shown = _after_refusal(tmp_path, platform, refused, compactions=compactions)
    assert model == [NEWER]
    assert shown == []  # the ask is part of the summary, so it is not called refused


def test_a_steer_after_the_compaction_does_not_become_the_cut(tmp_path):
    refused = [{"role": "user", "content": "the long ask"}, *TOOL_ROUND, *TOOL_ROUND,
               {"role": "user", "content": "also this"}]
    model, _shown = _after_refusal(tmp_path, Platform.LOCAL, refused, compactions=[([PLUGIN_SUMMARY], 3)])
    assert model == [NEWER]


HELLO = [{"role": "user", "content": "hello"}, {"role": "assistant", "content": "hi"}]
DONE_ASK = [*HELLO, {"role": "user", "content": "an earlier ask"}]


@pytest.mark.parametrize("last", [{"role": "user", "content": "also this"},
                                  {"role": "user", "content": "[card two done]", "display_kind": "process_complete"}])
@pytest.mark.parametrize("first, summary", [
    (HELLO, BUILT_IN_SUMMARY),
    (DONE_ASK, {**BUILT_IN_SUMMARY, "role": "assistant"}),  # its role alternates with the row before it
], ids=["user-row", "assistant-row"])
def test_the_built_in_summary_stays_behind_the_first_messages_it_keeps(tmp_path, first, summary, last):
    refused = [{"role": "user", "content": "the long ask"}, *TOOL_ROUND, *TOOL_ROUND, last, *TOOL_ROUND]
    model, shown = _after_refusal(tmp_path, Platform.LOCAL, refused, compactions=[([*first, summary], 5)])
    assert model == [*(m["content"] for m in first), summary["content"]]
    assert shown == []


@pytest.mark.parametrize("later", [[], [{"role": "user", "content": "also this"}]], ids=["", "steered"])
@pytest.mark.parametrize("first, row", [
    ([], {}),
    ([], {"display_kind": "internal_notification"}),
    (DONE_ASK, {"role": "assistant"}),
], ids=["ask", "notification", "assistant-row"])
def test_what_shares_the_built_in_summary_row_goes_with_the_turn(tmp_path, first, row, later):
    """The compressor puts the running request behind its summary when no row of its own would alternate."""
    shared = {**BUILT_IN_SUMMARY, **row, "display_metadata": {"data_use": ["no_training"]},
              "content": BUILT_IN_SUMMARY["content"] + "\n\n[STILL IN PROGRESS]\nthe long ask"}
    refused = [{"role": "user", "content": "the long ask"}, *TOOL_ROUND, *TOOL_ROUND, *later]
    seen = {}
    model, shown = _after_refusal(tmp_path, Platform.LOCAL, refused, seen=seen,
                                  compactions=[([*first, shared], 2 + len(later))])
    assert model == [*(m["content"] for m in first), BUILT_IN_SUMMARY["content"]]
    assert shown == []
    # A connector's rule on who may process its results still binds the summary of them.
    assert seen["rows"][-1]["data_use"] == ["no_training"]
    assert seen["counted"] == len(model)


def test_a_reply_that_shares_the_built_in_summary_row_takes_its_tool_calls_along(tmp_path):
    shared = {**BUILT_IN_SUMMARY, "role": "assistant", "tool_calls": TOOL_ROUND[0]["tool_calls"],
              "content": f"{_MERGED_PRIOR_CONTEXT_HEADER}\nworking\n\n{_MERGED_SUMMARY_DELIMITER}\n\n"
                         + BUILT_IN_SUMMARY["content"]}
    refused = [{"role": "user", "content": "the long ask"}, *TOOL_ROUND, *TOOL_ROUND]
    seen = {}
    model, _shown = _after_refusal(tmp_path, Platform.LOCAL, refused, compactions=[([*DONE_ASK, shared], 1)], seen=seen)
    assert model == [*(m["content"] for m in DONE_ASK), BUILT_IN_SUMMARY["content"]]
    assert not seen["rows"][-1].get("tool_calls")


def test_a_turn_that_still_has_its_first_row_goes_whole_after_a_compaction(tmp_path):
    """The compaction kept the whole turn after its summary, so the row that started it is the cut."""
    refused = [{"role": "user", "content": "the refused ask"}, *TOOL_ROUND]
    model, _shown = _after_refusal(tmp_path, Platform.LOCAL, refused, compactions=[([PLUGIN_SUMMARY], 3)])
    assert model == [NEWER]


def test_the_next_refusal_takes_only_its_own_turn(tmp_path):
    refused = [{"role": "user", "content": "the long ask"}, *TOOL_ROUND, *TOOL_ROUND]
    model, shown = _after_refusal(tmp_path, Platform.LOCAL, refused, compactions=[([PLUGIN_SUMMARY], 2)],
                                  later=[[{"role": "user", "content": "one more"}, *TOOL_ROUND]])
    assert model == [NEWER]
    assert shown == ["one more"]
