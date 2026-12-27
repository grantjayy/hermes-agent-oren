# FORK-FILE compaction-reply-budget
"""Compaction must not undo itself by putting the previous reply's tool rounds back.

The cases come from the open upstream proposal and run the real compaction commit against a real
store with a stub engine. The fixtures belong to the upstream test of the same guard.
"""

from types import SimpleNamespace

import pytest

from agent.conversation_compression_reply_anchor import _ensure_compressed_keeps_last_assistant_reply
from agent.model_metadata import estimate_messages_tokens_rough as cost
from agent.model_metadata import estimate_request_tokens_rough
from persistence.conversation.messages import ConversationRequest, TranscriptView
from tests.agent.test_compression_last_assistant_anchor import (
    FOLLOWER,
    REPLY,
    SUMMARY,
    _assert_no_same_role_adjacency,
    _compress,
    _count_reply,
    _seed,
    _tool_chain,
)
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_seed import seed_messages


@pytest.mark.parametrize("kept_final", [False, True])
def test_mid_turn_replay_keeps_archived_tool_round_in_display_only(tmp_path, kept_final):
    """An old round can leave the prompt without disappearing from the chat."""
    large, dump, small, result = _tool_chain("bulk", "check")
    large["content"] = "Reading the full report."
    dump["content"] = "data " * 24000
    small["content"] = "Checking the totals."
    db, session_id, _, agent = _seed(
        tmp_path, [("user", "Review this report."), large, dump, small, result], [], FOLLOWER,
    )
    seed_messages(db, session_id, {"role": "user", "content": FOLLOWER}, *_tool_chain("current"))
    messages = conversation(db, session_id, ConversationRequest(include_row_ids=True))
    tail = messages[-4:] if kept_final else messages[-3:]
    fold = [{"role": "user", "content": SUMMARY}, *({**m, "_compaction_tail": True} for m in tail)]
    agent.context_compressor.compress.return_value = fold
    before = cost(messages)
    reclaimed = before - cost(fold)

    out = _compress(agent, messages)
    live = conversation(db, session_id)
    for view in (out, live):
        _assert_no_same_role_adjacency(view)
        assert view[-1]["role"] == "tool"
    display = conversation(db, session_id, ConversationRequest(view=TranscriptView.DISPLAY))

    assert before - cost(live) >= reclaimed // 2
    assert [m["tool_call_id"] for m in live if m["role"] == "tool"] == ["check", "current"]
    assert [m.get("content") for m in live[1:5]] == [small["content"], "ok", REPLY.strip(), FOLLOWER]
    assert [m["tool_call_id"] for m in display if m["role"] == "tool"] == ["bulk", "check", "current"]
    assert _count_reply(live) == _count_reply(display) == 1
    assert [m.get("content") for m in display].count(large["content"]) == 1


@pytest.mark.parametrize("overhead", ["system", "tools", "none"])
@pytest.mark.parametrize("mid_turn", [True, False], ids=["mid-turn", "preflight"])
def test_replay_respects_request_headroom(tmp_path, overhead, mid_turn):
    """Half the transcript savings can still put a schema-heavy request over the trigger."""
    call, report = _tool_chain("previous")
    call["content"], report["content"] = "Reading the report.", "x" * 9000
    db, sid, _, agent = _seed(tmp_path, [("user", "q" * 40000), call, report], [], FOLLOWER)
    current = _tool_chain("current") if mid_turn else []
    seed_messages(db, sid, {"role": "user", "content": FOLLOWER}, *current)
    messages = conversation(db, sid, ConversationRequest(include_row_ids=True))
    agent.context_compressor.compress.return_value = [
        {"role": "user", "content": SUMMARY}, *({**m, "_compaction_tail": True} for m in messages[-len(current) - 1:]),
    ]
    prompt = agent._cached_system_prompt = "p" * 16000 if overhead == "system" else "sys"
    schemas = agent.tools = [{"type": "function", "function": {
        "name": "f", "description": "d" * 16000 if overhead == "tools" else "read",
    }}]
    agent.context_compressor.threshold_tokens = 5500

    active = ["current"] if mid_turn else []
    out = _compress(agent, messages)
    for rows in (out, conversation(db, sid)):
        assert estimate_request_tokens_rough(rows, system_prompt=prompt, tools=schemas) < 5500
        tools = [m["tool_call_id"] for m in rows if m["role"] == "tool"]
        assert tools == (["previous"] if overhead == "none" else []) + active
        assert _count_reply(rows) == 1
    display = conversation(db, sid, ConversationRequest(view=TranscriptView.DISPLAY))
    assert [m["tool_call_id"] for m in display if m["role"] == "tool"] == ["previous", *active]


@pytest.mark.parametrize("fits", [True, False], ids=["whole-batch", "cut-between-results"])
def test_mid_turn_budget_replays_parallel_results_together(tmp_path, fits):
    call, small, other, bulk = _tool_chain("status", "report")
    call["content"] = "Checking both sources."
    call["tool_calls"].extend(other["tool_calls"])
    if not fits:
        bulk["content"] = "data " * 24000
    # Results arrived out of order. The small result fits by itself in either case.
    db, sid, _, agent = _seed(tmp_path, [("user", "Review both."), call, bulk, small], [], FOLLOWER)
    seed_messages(db, sid, {"role": "user", "content": FOLLOWER}, *_tool_chain("current"))
    messages = conversation(db, sid, ConversationRequest(include_row_ids=True))
    agent.context_compressor.compress.return_value = [
        {"role": "user", "content": SUMMARY}, *({**m, "_compaction_tail": True} for m in messages[-3:]),
    ]

    out = _compress(agent, messages)
    live = conversation(db, sid)
    display = conversation(db, sid, ConversationRequest(view=TranscriptView.DISPLAY))
    for view, keep in ((out, fits), (live, fits), (display, True)):
        calls = [tc["id"] for row in view for tc in row.get("tool_calls") or []]
        results = [row["tool_call_id"] for row in view if row["role"] == "tool"]
        assert calls == (["status", "report", "current"] if keep else ["current"])
        assert results == (["report", "status", "current"] if keep else ["current"])
        assert _count_reply(view) == 1


def test_mid_turn_replay_shares_one_budget_across_missing_groups():
    first, earlier, kept, middle, last, later = _tool_chain("first", "kept", "last")
    first["content"], last["content"] = "First check.", "Last check."
    earlier["content"] = later["content"] = "x" * 8000
    middle["content"] = "y" * 20000
    final = {"role": "assistant", "content": REPLY}
    active = [{"role": "user", "content": FOLLOWER}, *_tool_chain("current")]
    original = [
        {"role": "user", "content": "q" * 2000},
        first, earlier, kept, middle, last, later, final, *active,
    ]
    compressed = [{"role": "user", "content": SUMMARY}, kept, middle, *active]

    _ensure_compressed_keeps_last_assistant_reply(original, compressed)

    # Either missing group fits by itself. The retained middle costs nothing to restore.
    assert [m["tool_call_id"] for m in compressed if m["role"] == "tool"] == ["kept", "last", "current"]
    assert _count_reply(compressed) == 1
    _assert_no_same_role_adjacency(compressed)


def test_mid_turn_replay_keeps_a_large_final_answer():
    call, result = _tool_chain("previous")
    call["content"] = "Checking the report."
    final = {"role": "assistant", "content": "verdict " * 400}
    active = [{"role": "user", "content": FOLLOWER}, *_tool_chain("current")]
    original = [{"role": "user", "content": "x" * 40000}, call, result, final, *active]
    compressed = [{"role": "user", "content": SUMMARY + "s" * 13500}, *active]
    agent = SimpleNamespace(
        context_compressor=SimpleNamespace(threshold_tokens=5500), _cached_system_prompt="p" * 6000, tools=[],
    )
    assert estimate_request_tokens_rough(compressed, system_prompt=agent._cached_system_prompt) < 5500

    _ensure_compressed_keeps_last_assistant_reply(original, compressed, agent=agent)

    # The closing answer alone crosses the trigger. Keep it once, without the earlier tool round.
    assert estimate_request_tokens_rough(compressed, system_prompt=agent._cached_system_prompt) > 5500
    assert compressed[1]["content"] == final["content"]
    assert compressed[2:] == active
