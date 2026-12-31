# FORK-FILE refused-turn-boundary
"""A safety-refused gateway turn is taken out of the model context alone.

The refusal names the stored row that started the turn. The gateway's turn result dropped that name, so the
cleanup guessed the newest message a person wrote. After a compaction that is the summary, and a refused
background turn then took the whole conversation with it.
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
from persistence.conversation.messages import ConversationRequest, TranscriptView
from tests.fixtures.storage_read import conversation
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


def _after_refusal(tmp_path, platform, refused_turn):
    """Store EARLIER and *refused_turn*, refuse it, and return ``(model rows, refused rows on screen)``."""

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
        first_row = seed_messages(db, sid, *refused_turn)[0]
        # The live agent holds a session store, so its rows are already written.
        result = _gateway_result(platform, {
            **_content_policy_blocked_result([], 1, final_response="refused", error_detail="x",
                                             boundary_row_id=first_row), "agent_persisted": True})
        text = refused_turn[0]["content"]
        await runner._hmwa_persist_turn_transcript(
            event=MessageEvent(text=text, source=source, message_id="m"), source=source, session_entry=entry,
            session_key=entry.session_key, agent_result=result, agent_messages=[],
            prepared=runner._PreparedTurn([], "", text, None, None, None, sid, "o"), response="refused",
            agent_failed_early=True, hidden_reasoning_incomplete=False, is_context_overflow_failure=False)
        model = [m["content"] for m in conversation(db, sid) if m["role"] != "session_meta"]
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
