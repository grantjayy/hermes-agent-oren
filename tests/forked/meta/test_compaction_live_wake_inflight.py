# FORK-FILE compaction-live-wake-inflight
"""Compaction in the middle of a machinery wake turn must restate that wake.

A kanban, background-process or delegation notification reaches the agent as a
user-role row typed ``display_kind="internal_notification"`` (or another
machinery kind). When the agent's work on that wake grows past the context
threshold, compaction re-appends "the active request" after the handoff.
``_find_inflight_user_task`` skipped every ``display_kind`` row, so it walked
past the live wake and restated an older user row, or an older summary
carrier's merged replay. The model then resumed a finished task and often
answered with a silent reply, so the live work was dropped.

Adapted from upstream PR NousResearch/hermes-agent#154683.
"""

import json
import logging
import time
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from agent.completion_notices.rendering import TimelineNotification, format_process_notification
from agent.compaction.context_compressor import (
    _INFLIGHT_TASK_REPLAY_HEADER, _SUMMARY_END_MARKER, SUMMARY_PREFIX, ContextCompressor,
)
from agent.compaction._engine_bindings import finalize_context_engine_compression_notification
from agent.compaction.conversation_compression import _fold_todo_snapshot
from agent.compaction.transcript_anchors import _ensure_compressed_has_user_turn
from agent.compaction.modes.manual import compress_now, parse_compress_args
from agent.compaction._scaffolding import is_user_role_scaffolding
from agent.message_metadata import MERGED_TURN_PREFIX, stamp_message_timestamp, stamp_message_uid
from agent.prompt_builder import steer_user_row
from agent.turn_context import _preflight_request_tokens
from agent.compaction.turn.preflight_flow import run_turn_start_compaction
from agent.turn_empty_response import _notification_turn_without_tool_round
from agent.turn_iteration_prep import prepare_iteration
from agent.compaction.turn.preflight_flow import TurnCompactionGuard
from agent.compaction.turn.preflight_flow import compress_after_tool_results
from agent.turn_request_assembly import assemble_api_request
from gateway.config import Platform
from gateway.response_filters import display_kind_for_event
from gateway.run_notifications import _mark_internal_notification, _watch_notification_metadata
from hermes_cli.cli_chat_turn_mixin import CLIChatTurnMixin
from persistence.conversation.messages import ConversationRequest, NewMessage
from persistence.sqlite.conversation._store import coverage
from session_rules.turns import COMPRESSION_CONTINUATION_USER_CONTENT, repair_message_sequence
from tests.agent.test_in_place_preflight_rewind import _aux_llm, _resume
from tests.agent.test_synthetic_turn_display_kind import _build
from tests.fixtures.storage_read import conversation
from tests.fixtures.storage_holder import raw_holder
from tests.fixtures.storage_seed import seed_session
from tools.todo_tool import TODO_INJECTION_FOOTER, TODO_INJECTION_HEADER, TodoStore

HUMAN_ASK = "HUMAN_ASK_sentinel_please_study_all_lessons"
OLD_WAKE = "[kanban] Task t_old completed. OLD_WAKE_sentinel"
LIVE_WAKE = "[kanban] Task t_live completed. LIVE_WAKE_sentinel"
PRIOR_ANSWER = "PRIOR_ANSWER_sentinel: the earlier work is finished."
PROCESS_OUTPUT = "PROCESS_OUTPUT_sentinel"
PROCESS_EVENT = {"type": "completion", "exit_code": 0, "session_id": "proc_example", "command": "make build",
                 "output": PROCESS_OUTPUT}
FOLLOWUP_OUTPUT = "FOLLOWUP_OUTPUT_sentinel"
FOLLOWUP_EVENT = {**PROCESS_EVENT, "session_id": "proc_next", "output": FOLLOWUP_OUTPUT}
DELEGATION_EVENT = {"type": "async_delegation", "delegation_id": "example", "goal": "Gather input",
                    "status": "completed", "summary": FOLLOWUP_OUTPUT}
# The open item of the checklist the live store holds, as the list shows it.
LIST_ITEM = "- [>] 1. Follow up (in_progress)"
# A saved item quoting the frame a restated request opens with: the checklist's own words, never a frame.
QUOTED_ITEM = f"Verify exact transcript label: {_INFLIGHT_TASK_REPLAY_HEADER} in model context only"


def _tool_pairs(count: int, start: int = 0) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    for i in range(start, start + count):
        turns.append({"role": "assistant", "content": "",
                      "tool_calls": [{"id": f"c{i}", "function": {"name": "read_file", "arguments": "{}"}}]})
        turns.append({"role": "tool", "tool_call_id": f"c{i}", "content": ("file text " * 200) + f" {i}"})
    return turns


def _wake(text: str, kind: str = "internal_notification") -> dict[str, Any]:
    return {"role": "user", "content": text, "display_kind": kind}


def _transcript(live_kind: str = "internal_notification") -> list[dict[str, Any]]:
    """Human ask answered; stale wake answered silently; live wake still running tools."""
    return [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": HUMAN_ASK},
        {"role": "assistant", "content": "On it, I'll report back."},
        _wake(OLD_WAKE),
        {"role": "assistant", "content": "[SILENT]"},
        _wake(LIVE_WAKE, live_kind),
        *_tool_pairs(40),
    ]


def _text(message: dict[str, Any]) -> str:
    content = message.get("content")
    return content if isinstance(content, str) else str(content)


def _compressor() -> ContextCompressor:
    with patch("agent.compaction.context_compressor.get_model_context_length", return_value=100_000):
        compressor = ContextCompressor(model="test", quiet_mode=True, protect_first_n=2, protect_last_n=2)
    compressor.tail_token_budget = 500
    return compressor


def _compress(compressor: ContextCompressor, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = "## Summary\nRead many files for the current task."
    with patch("agent.compaction.context_compressor.call_llm", return_value=response):
        return compressor.compress(messages, current_tokens=200_000, force=True)


def _restated_after_handoff(compressed: list[dict[str, Any]]) -> str:
    idx = max(i for i, m in enumerate(compressed)
              if SUMMARY_PREFIX[:60] in _text(m) or _SUMMARY_END_MARKER in _text(m))
    return _text(compressed[idx]).split(_SUMMARY_END_MARKER)[-1] + "".join(
        _text(m) for m in compressed[idx + 1:] if m.get("role") == "user")


def test_live_wake_is_the_inflight_task():
    picked = ContextCompressor._find_inflight_user_task(_transcript())
    assert picked is not None and LIVE_WAKE in _text(picked)


def test_every_machinery_kind_counts_as_the_live_task():
    for kind in ("internal_notification", "process_complete", "async_delegation_complete"):
        picked = ContextCompressor._find_inflight_user_task(_transcript(kind))
        assert picked is not None and LIVE_WAKE in _text(picked), kind


def test_answered_wake_is_not_replayed():
    messages = [*_transcript(), {"role": "assistant", "content": "Done -- summary sent to the user."}]
    assert ContextCompressor._find_inflight_user_task(messages) is None


def test_stale_wake_never_beats_a_newer_human_ask():
    """Only the newest user row may be a machinery wake; an older notification stays excluded."""
    messages = [
        {"role": "system", "content": "You are Hermes."},
        _wake(OLD_WAKE),
        {"role": "assistant", "content": "[SILENT]"},
        {"role": "user", "content": HUMAN_ASK},
        *_tool_pairs(5),
    ]
    picked = ContextCompressor._find_inflight_user_task(messages)
    assert picked is not None and HUMAN_ASK in _text(picked)


def test_older_wake_behind_a_newer_non_wake_row_stays_excluded():
    """Only the newest real user row can qualify as a wake; an older wake behind it never does."""
    messages = [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": HUMAN_ASK},
        {"role": "assistant", "content": "On it, I'll report back."},
        _wake(OLD_WAKE),
        *_tool_pairs(2),
        {"role": "user", "content": "Composer control send.", "display_kind": "hidden"},
        *_tool_pairs(2, start=2),
    ]
    picked = ContextCompressor._find_inflight_user_task(messages)
    assert picked is None or OLD_WAKE not in _text(picked)


def test_compress_restates_the_live_wake_not_an_older_row():
    restated = _restated_after_handoff(_compress(_compressor(), _transcript()))
    assert LIVE_WAKE in restated
    assert OLD_WAKE not in restated and HUMAN_ASK not in restated


def test_live_wake_survives_later_synthetic_todo_snapshot():
    """A post-compaction todo snapshot is not a newer real user task."""
    messages = _transcript()
    messages.append({
        "role": "user",
        "content": "[ACTIVE TODOS] Continue the wake task.",
        "_todo_snapshot_synthetic": True,
    })
    messages.extend(_tool_pairs(1, start=40))
    picked = ContextCompressor._find_inflight_user_task(messages)
    assert picked is not None and LIVE_WAKE in _text(picked)


def test_second_compaction_restates_the_live_wake_not_the_earlier_restatement():
    """An earlier compaction restated an older wake; a later one mid-way through a new wake restates the new one."""
    compressor = _compressor()
    first = _compress(compressor, [
        {"role": "system", "content": "You are Hermes."},
        {"role": "user", "content": HUMAN_ASK},
        {"role": "assistant", "content": "On it, I'll report back."},
        _wake(OLD_WAKE),
        *_tool_pairs(40),
    ])
    assert OLD_WAKE in _restated_after_handoff(first)

    second_turn = [
        *first,
        {"role": "assistant", "content": "NO_REPLY"},
        _wake(LIVE_WAKE),
        *_tool_pairs(40, start=100),
    ]
    picked = ContextCompressor._find_inflight_user_task(second_turn)
    assert picked is not None and LIVE_WAKE in _text(picked)

    restated = _restated_after_handoff(_compress(compressor, second_turn))
    assert LIVE_WAKE in restated
    assert OLD_WAKE not in restated


@pytest.mark.parametrize("with_uid", [True, False], ids=["uid", "no-uid"])
def test_wake_surviving_after_the_summary_stays_after_the_prior_answer(with_uid):
    """A wake opens the next turn and compaction runs before its first model call: the wake survives in
    the tail, after the previous turn's answer. It is already the live request there. Restating it moved
    it in front of that answer (uid-stamped rows) or showed it twice (rows without a uid), and the turn
    lost the quiet exit an unanswered notification gets."""
    rows = [{"role": "user", "content": HUMAN_ASK}, *_tool_pairs(40),
            {"role": "assistant", "content": PRIOR_ANSWER}, _wake(LIVE_WAKE)]
    for row in rows:
        stamp_message_timestamp(row)
        if with_uid:
            stamp_message_uid(row)

    compressed = _compress(_compressor(), [{"role": "system", "content": "You are Hermes."}, *rows])

    assert [i for i, m in enumerate(compressed) if LIVE_WAKE in _text(m)] == [len(compressed) - 1]
    assert _text(compressed[-2]) == PRIOR_ANSWER
    assert compressed[-1].get("message_uid") == rows[-1].get("message_uid")
    assert ContextCompressor._find_inflight_user_task(compressed) is compressed[-1]
    assert _notification_turn_without_tool_round(compressed)


def _process_text(event: dict[str, Any] = PROCESS_EVENT) -> str:
    text = format_process_notification(event)
    assert text is not None
    return text


def _process_completion(platform: Platform, event: dict[str, Any] = PROCESS_EVENT) -> dict[str, Any]:
    """A single background-process completion as the gateway delivers it on *platform*."""
    metadata = _watch_notification_metadata(event, SimpleNamespace(platform=platform))
    return {"role": "user", "content": _mark_internal_notification(_process_text(event)),
            "display_kind": display_kind_for_event(SimpleNamespace(metadata=metadata, internal=True))}


@pytest.mark.parametrize(("platform", "kind"), [
    (Platform.LOCAL, "process_complete"),
    (Platform.SLACK, "internal_notification"),
], ids=["local", "messaging"])
def test_typed_process_completion_after_an_answered_wake_is_the_live_task(platform, kind):
    """A typed single completion opens with the same process prefix as untyped process scaffolding.
    Skipping it reached the older, already answered wake and restated that one as the active request."""
    completion = _process_completion(platform)
    assert completion["display_kind"] == kind
    messages = [
        {"role": "system", "content": "You are Hermes."},
        _wake(OLD_WAKE),
        {"role": "assistant", "content": "[SILENT]"},
        completion,
        *_tool_pairs(40),
    ]

    assert ContextCompressor._find_inflight_user_task(messages) is completion

    compressed = _compress(_compressor(), messages)
    restated = _restated_after_handoff(compressed)
    assert PROCESS_OUTPUT in restated and OLD_WAKE not in restated
    assert sum(PROCESS_OUTPUT in _text(m) for m in compressed) == 1


def test_untyped_process_row_inside_the_wake_turn_stays_transparent():
    """The finite-turn stop gate appends an untyped completion in the middle of the wake's own turn. It is
    not a newer task: the wake behind it stays live."""
    messages = [
        *_transcript(),
        {"role": "assistant", "content": "Interim answer while the build runs."},
        {"role": "user", "content": _process_text()},
        *_tool_pairs(2, start=40),
    ]
    picked = ContextCompressor._find_inflight_user_task(messages)
    assert picked is not None and LIVE_WAKE in _text(picked)


def _carrier(live: str, **row: Any) -> dict[str, Any]:
    """A summary a compaction merged in front of the row it was folded into: that row's text follows the end marker."""
    return {"role": "user", "content": f"{SUMMARY_PREFIX}\n## Goal\nWork.\n\n{_SUMMARY_END_MARKER}\n\n{live}",
            "_compressed_summary": True, **row}


# What follows the earlier answer -> whether the notification carried after the summary is still the task.
_CARRIED = {
    "unanswered": lambda: ([_carrier(_process_text(), display_kind="process_complete"), *_tool_pairs(40)], True),
    "answered": lambda: ([_carrier(_process_text(), display_kind="process_complete"), *_tool_pairs(40),
                          {"role": "assistant", "content": "Done."}], False),
    # Without the kind the same text is untyped scaffolding; the text never decides.
    "untyped": lambda: ([_carrier(_process_text()), *_tool_pairs(40)], False),
    "summary-only": lambda: ([_carrier("", display_kind="process_complete"), *_tool_pairs(40)], False),
    "list-only": lambda: ([_carrier(_checklist(), display_kind="process_complete"), *_tool_pairs(40)], False),
    "newer-human": lambda: ([_carrier(_process_text(), display_kind="process_complete"), *_tool_pairs(2),
                             {"role": "user", "content": HUMAN_ASK}, *_tool_pairs(38, start=2)], False),
}


@pytest.mark.parametrize("case", list(_CARRIED))
def test_notification_after_the_summary_is_the_task_until_answered(case):
    """A summary merged into a notification's own row leaves the notification after the end marker. Only that text,
    not the row's summary, is the task still being worked: the next compaction restates it once. An answered or
    untyped row, a summary with nothing after it and a newer request from a person are not."""
    rows, live = _CARRIED[case]()
    messages = [{"role": "system", "content": "You are Hermes."}, {"role": "assistant", "content": PRIOR_ANSWER}, *rows]

    picked = ContextCompressor._find_inflight_user_task(messages)

    if case == "newer-human":
        assert picked is not None and _text(picked) == HUMAN_ASK
        return
    assert (picked is rows[0]) if live else (picked is None)
    if live:
        compressed = _compress(_compressor(), messages)
        text = "\n".join(_text(m) for m in compressed)
        assert _restated_after_handoff(compressed).count(_process_text()) == 1 and text.count(PROCESS_OUTPUT) == 1
        assert "## Goal\nWork." not in text


@pytest.mark.parametrize("carried", ["same", "same-without-uids", "other", "same-without-uids-list-moved"])
def test_restored_anchor_skips_a_notification_already_after_the_summary(carried):
    """The summary was merged into the notification's own row. Restoring that notification as the user's turn put a
    second copy in front of the earlier answer; a different notification after the summary does not count. Without
    uids the text decides, and the list a join put behind the notification is no part of it: the fold can move that
    list off the summary row."""
    wake = (_wake(LIVE_WAKE) if carried == "same-without-uids"
            else _wake(f"{LIVE_WAKE}\n\n{_checklist()}") if carried == "same-without-uids-list-moved"
            else _stamped([_wake(LIVE_WAKE)])[0])
    original = [{"role": "assistant", "content": PRIOR_ANSWER}, wake, *_tool_pairs(2)]
    held = _stamped([_wake(OLD_WAKE)])[0] if carried == "other" else wake
    compressed = [{"role": "assistant", "content": PRIOR_ANSWER},
                  _carrier(OLD_WAKE if carried == "other" else LIVE_WAKE, display_kind="internal_notification",
                           **({"message_uid": held["message_uid"]} if "message_uid" in held else {})),
                  *_tool_pairs(2)]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    copies = [m for m in compressed if LIVE_WAKE in _text(m)]
    assert (outcome, len(copies)) == (("inserted", 1) if carried == "other" else ("already_present", 1))


def test_carried_notification_never_hides_a_turn_the_anchor_restores():
    """A typed process completion opens with the process prefix, so the anchor never restores it and keeps looking
    for a person's turn, as before. Carrying it after the summary changes nothing about that."""
    completion = _stamped([_process_completion(Platform.LOCAL)])[0]
    original = [{"role": "user", "content": HUMAN_ASK}, {"role": "assistant", "content": PRIOR_ANSWER}, completion,
                *_tool_pairs(2)]
    compressed = [{"role": "assistant", "content": PRIOR_ANSWER},
                  _carrier(_text(completion), display_kind="process_complete", message_uid=completion["message_uid"]),
                  *_tool_pairs(2)]

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    assert outcome == "inserted" and [_text(m) for m in compressed].count(HUMAN_ASK) == 1


@pytest.mark.parametrize("after_marker", ["notification", "restated-request"])
def test_restatement_from_a_summary_row_takes_only_what_follows_its_marker(after_marker):
    """Restating from a row a summary was merged into takes only what follows the end marker, as a row of its own.
    The notification there keeps the row's kind and uid, but the restatement is no second summary: the next
    compaction must still find the task in it. A person's request restated there stays the person's, without the
    notification's kind."""
    carrier = _carrier(_process_text() if after_marker == "notification" else "", display_kind="process_complete",
                       message_uid="carried-uid")
    if after_marker == "restated-request":
        carrier["content"] += f"\n\n{_INFLIGHT_TASK_REPLAY_HEADER}\n{HUMAN_ASK}"
    assert ContextCompressor._find_inflight_user_task([carrier, *_tool_pairs(2)]) is carrier
    # The summary leads and an assistant row is last, so the restatement is appended as its own row.
    compressed = [{"role": "user", "content": f"{SUMMARY_PREFIX}\n## Goal\nNew.\n\n{_SUMMARY_END_MARKER}",
                   "_compressed_summary": True}, {"role": "assistant", "content": "Interim."}]

    _compressor()._reappend_inflight_user_task(compressed, carrier)

    restated = compressed[2:]
    assert len(restated) == 1 and not ContextCompressor._is_context_summary_message(restated[0])
    assert "## Goal\nWork." not in _text(restated[0])
    assert ContextCompressor._find_inflight_user_task([*compressed, *_tool_pairs(2)]) is restated[0]
    if after_marker == "notification":
        assert (restated[0]["display_kind"], restated[0]["message_uid"]) == ("process_complete", "carried-uid")
        assert _text(restated[0]) == f"{_INFLIGHT_TASK_REPLAY_HEADER}\n{_process_text()}"
    else:
        assert not restated[0].get("display_kind") and _text(restated[0]).endswith(f"\n{HUMAN_ASK}")


def _with_todo_snapshot(messages: list[dict[str, Any]], reloaded: bool) -> list[dict[str, Any]]:
    """*messages* with the live todo list folded in as compaction does; *reloaded* drops the runtime flag
    the store does not keep."""
    store = TodoStore()
    store.write([{"id": "1", "content": "Follow up", "status": "in_progress"}])
    _fold_todo_snapshot(SimpleNamespace(_todo_store=store, _repair_message_sequence=lambda _m: None), messages)
    assert messages[-1]["role"] == "user" and messages[-1].get("_todo_snapshot_synthetic")
    if reloaded:
        return [{k: v for k, v in m.items() if k != "_todo_snapshot_synthetic"} for m in messages]
    return messages


@pytest.mark.parametrize("reloaded", [False, True], ids=["flagged", "reloaded-text-only"])
def test_todo_snapshot_after_the_final_answer_does_not_reopen_the_wake(reloaded):
    """The wake turn ends with a text answer and a todo list stays active. The first compaction keeps
    the wake and its answer in the tail and leaves the snapshot after the answer. The second compaction
    must not restate the answered wake as unfinished."""
    compressor = _compressor()
    first = _compress(compressor, [
        {"role": "system", "content": "You are Hermes."},
        _wake(OLD_WAKE),
        *_tool_pairs(40),
        {"role": "assistant", "content": PRIOR_ANSWER},
        _wake(LIVE_WAKE),
        *_tool_pairs(1, start=100),
        {"role": "assistant", "content": "Done."},
    ])
    assert any(LIVE_WAKE in _text(m) for m in first)
    later = _with_todo_snapshot(first, reloaded)

    assert ContextCompressor._find_inflight_user_task(later) is None
    assert not any(_INFLIGHT_TASK_REPLAY_HEADER in _text(m) for m in _compress(compressor, later))


@pytest.mark.parametrize("reloaded", [False, True], ids=["flagged", "reloaded-text-only"])
def test_todo_snapshot_does_not_end_work_still_in_progress(reloaded):
    """With no final answer the wake is still being worked, whether the snapshot is last or tool work
    follows it."""
    work = _with_todo_snapshot(_transcript(), reloaded)
    for messages in (work, [*work, *_tool_pairs(1, start=40)]):
        picked = ContextCompressor._find_inflight_user_task(messages)
        assert picked is not None and LIVE_WAKE in _text(picked)


# The tests below drive the turn's own compaction callers (turn start, after tool results, manual) with the
# default compressor in a 100k window, a live todo list and the summary fixture model, and read what the
# model is sent next and what the session saved.

@pytest.fixture
def live_agent(tmp_path, monkeypatch):
    from persistence_assembly import open_persistence, profile_scope
    from run_agent import AIAgent

    def summarize(**kwargs):
        response = _aux_llm(**kwargs)
        message = response.choices[0].message
        if "This session contains no user-authored turns." in kwargs["messages"][0]["content"]:
            message.content = (
                "## Historical Task Snapshot\nNone. This session contains no user-authored turns.\n\n"
                + message.content
            )
        return response

    monkeypatch.setattr("agent.compaction.context_compressor.call_llm", summarize)
    monkeypatch.setattr("agent.title_generator.call_llm", _aux_llm)
    monkeypatch.setattr("agent.compaction.context_compressor.get_model_context_length", lambda *_args, **_kwargs: 100_000)
    monkeypatch.setattr("agent.process_bootstrap.OpenAI", MagicMock())
    db = open_persistence(profile_scope(home=tmp_path))
    seed_session(db, "sid", "test")
    agent = AIAgent(persistence=db, session_id="sid", api_key="test-key", model="test/model",
                    base_url="https://openrouter.ai/api/v1", quiet_mode=True, skip_context_files=True,
                    skip_memory=True, enabled_toolsets=[])
    agent._compression_feasibility_checked = True
    agent.context_compressor = ContextCompressor(model="test", quiet_mode=True)
    agent._todo_store = TodoStore()
    agent._todo_store.write([{"id": "1", "content": "Follow up", "status": "in_progress"}])
    agent._current_turn_timestamp = time.time()
    yield db, agent
    db.close()


def _stamped(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in rows:
        stamp_message_timestamp(row)
        stamp_message_uid(row)
    return rows


def _work(count: int, start: int) -> list[dict[str, Any]]:
    """Tool rounds that fill the window: reads, or for a later turn (``start`` > 0) a dozen saved notes first."""
    rounds = _tool_pairs(count, start)
    for i, row in enumerate(rounds):
        if row["role"] == "tool":
            row["content"] = "Saved." if start and i < 24 else f"line {start + i} delta " * (2700 if start else 1000)
        elif start and i < 24:
            row["tool_calls"][0]["function"] = {
                "name": "write_file", "arguments": json.dumps({"path": f"note-{i}.md", "content": "report text " * 410})}
    return _stamped(rounds)


def _report_usage(agent, rows: list[dict[str, Any]]) -> None:
    agent.context_compressor.update_from_response(
        {"prompt_tokens": _preflight_request_tokens(agent, rows, ""), "completion_tokens": 10})


def _wake_turn(agent, db, history: list[dict[str, Any]], wake: dict[str, Any]):
    """``wake`` opens a turn over the saved ``history``: compaction before its first model call, then more
    tool work and compaction again. Returns both iterations' prepared requests."""
    db.messages.compact("sid", [NewMessage.from_live(m) for m in history])
    agent._persist_user_message_idx = len(history)
    _report_usage(agent, history)
    start = run_turn_start_compaction(
        agent, messages=[*history, wake], system_message="", active_system_prompt="", conversation_history=history,
        current_turn_user_idx=len(history), user_message=wake["content"], effective_task_id="sid")
    first = prepare_iteration(agent, messages=start.messages, api_call_count=0, user_message=wake["content"],
                              current_turn_user_idx=start.current_turn_user_idx)
    rounds = _work(18, 200)
    _report_usage(agent, [*first.messages, *rounds[:-2]])
    after = compress_after_tool_results(
        agent, turn_compaction_guard=TurnCompactionGuard(), messages=[*first.messages, *rounds], system_message="", user_message=wake["content"],
        active_system_prompt="", conversation_history=start.conversation_history, compression_attempts=0,
        max_compression_attempts=3, effective_task_id="sid", final_response=None, turn_exit_reason=None,
        current_turn_user_idx=first.current_turn_user_idx)
    assert start.compressed and after.compression_attempts == 1
    return first, prepare_iteration(agent, messages=after.messages, api_call_count=1, user_message=wake["content"],
                                    current_turn_user_idx=after.current_turn_user_idx)


def _request(agent, ready) -> list[dict[str, Any]]:
    return assemble_api_request(
        agent, messages=ready.messages, current_turn_user_idx=ready.current_turn_user_idx, _ext_prefetch_cache="",
        _plugin_user_context="", active_system_prompt="",
        pending_moa_prepared_request=None, request_logger=logging.getLogger(__name__)).api_messages


def _after_handoff(rows: list[dict[str, Any]]) -> str:
    """What the model reads after the last summary boundary."""
    return "\n".join(_text(m) for m in rows).rsplit(_SUMMARY_END_MARKER, 1)[-1]


def test_checklist_refresh_keeps_the_saved_handoff(live_agent):
    """The checklist folded onto a surviving wake is quoted in the next summary. Refreshing it must not
    cut from that quote through the boundary and the restated wake, in the saved session or the request."""
    db, agent = live_agent
    history = _stamped([{"role": "user", "content": HUMAN_ASK}, *_work(24, 0),
                        {"role": "assistant", "content": PRIOR_ANSWER}])
    _, ready = _wake_turn(agent, db, history, _stamped([_wake(LIVE_WAKE)])[0])

    for rows in (_request(agent, ready), conversation(db, "sid")):
        text = "\n".join(_text(m) for m in rows)
        assert text.count(_SUMMARY_END_MARKER) == 1 and "Numbered steps." in text and "Early ones done." in text
        live = _after_handoff(rows)
        assert live.count(LIVE_WAKE) == 1 and live.count(TODO_INJECTION_HEADER) == 1


@pytest.mark.parametrize("platform", [Platform.LOCAL, Platform.SLACK, Platform.DISCORD], ids=lambda p: p.value)
def test_typed_completion_keeps_its_kind_through_the_checklist(live_agent, platform):
    """A typed process completion after an answered wake gets the checklist at turn start. As a separate row
    the pre-call repair merged it in and dropped the kind, so the next compaction restated the answered wake."""
    db, agent = live_agent
    completion = _stamped([_process_completion(platform)])[0]
    history = _stamped([_wake(OLD_WAKE), *_work(24, 0), {"role": "assistant", "content": "[SILENT]"}])

    first, ready = _wake_turn(agent, db, history, completion)

    assert _notification_turn_without_tool_round(first.messages)
    picked = ContextCompressor._find_inflight_user_task(ready.messages)
    assert picked is not None and PROCESS_OUTPUT in _text(picked)
    live = _after_handoff(_request(agent, ready))
    assert live.count(PROCESS_OUTPUT) == 1 and OLD_WAKE not in live


def _answered_then_compacted_twice(db, agent, wake: dict[str, Any]) -> list[dict[str, Any]]:
    """A silently answered wake, then *wake* worked through a compaction and answered, then two manual
    compactions between turns with the checklist active. Returns the live rows."""
    history = _stamped([_wake(OLD_WAKE), {"role": "assistant", "content": "[SILENT]"}])
    db.messages.compact("sid", [NewMessage.from_live(m) for m in history])
    agent._persist_user_message_idx = len(history)
    rows = _stamped([*history, wake, *_tool_pairs(160)])
    _report_usage(agent, rows[:-2])
    worked = compress_after_tool_results(
        agent, turn_compaction_guard=TurnCompactionGuard(), messages=rows, system_message="", user_message=wake["content"], active_system_prompt="",
        conversation_history=history, compression_attempts=0, max_compression_attempts=3, effective_task_id="sid",
        final_response=None, turn_exit_reason=None, current_turn_user_idx=len(history))
    assert worked.compression_attempts == 1
    ready = prepare_iteration(agent, messages=worked.messages, api_call_count=1, user_message=wake["content"],
                              current_turn_user_idx=worked.current_turn_user_idx)
    rows = [*ready.messages, {"role": "assistant", "content": "Done."}]
    for pass_index in range(2):
        if pass_index == 1:
            # The first pass folds all tool rounds before the checklist into its summary.
            # Prepend an answered wake with tool work so pass two has a real window but no new task.
            rows[:0] = [
                _wake(OLD_WAKE),
                *_tool_pairs(12, start=160),
                {"role": "assistant", "content": "[SILENT]"},
            ]
        result = compress_now(agent, _stamped(rows), parse_compress_args(""), system_message="",
                              skip_without_window=True)
        finalize_context_engine_compression_notification(agent, committed=result.committed)
        assert result.committed
        rows = result.after_messages
    return rows


@pytest.mark.parametrize("live_kind", ["local", "slack", "kanban"])
def test_answered_notification_never_opens_the_next_question(live_agent, live_kind):
    """A silently answered wake, then a newer notification worked through a compaction and answered. Two
    compactions between turns, with the checklist active, must not restore the old wake as the user's
    turn: it landed in the checklist after the answer and opened the next question."""
    db, agent = live_agent
    wake = (_wake(LIVE_WAKE) if live_kind == "kanban"
            else _process_completion(Platform.LOCAL if live_kind == "local" else Platform.SLACK))
    rows = _answered_then_compacted_twice(db, agent, wake)

    assert ContextCompressor._find_inflight_user_task(rows) is None
    question = {"role": "user", "content": "NEW_QUESTION_sentinel"}
    nxt = prepare_iteration(agent, messages=[*rows, question], api_call_count=0, user_message=question["content"],
                            current_turn_user_idx=len(rows))
    live = _after_handoff(_request(agent, nxt))
    assert OLD_WAKE not in live and "NEW_QUESTION_sentinel" in live


@pytest.mark.parametrize("intent", ["human", "steer", "answered-wake"])
def test_between_turns_anchor_restores_human_intent_only(intent):
    """Between turns only a summary, the answer and the checklist remain. A person's ask or steer is still
    restored as before; a notification a reply already answered is not human intent."""
    rows = {"human": [{"role": "user", "content": HUMAN_ASK}],
            "steer": [{"role": "user", "content": "Start."}, *_tool_pairs(1), steer_user_row(HUMAN_ASK)],
            "answered-wake": [_wake(OLD_WAKE)]}[intent]
    original = [*rows, {"role": "assistant", "content": "Done."}]
    carrier = {"role": "user", "content": f"{SUMMARY_PREFIX}\n## Goal\nWork.\n\n{_SUMMARY_END_MARKER}"}
    compressed = _with_todo_snapshot([carrier, {"role": "assistant", "content": "Done."}], reloaded=False)

    outcome = _ensure_compressed_has_user_turn(original, compressed)

    restored = [m for m in compressed if HUMAN_ASK in _text(m) or OLD_WAKE in _text(m)]
    if intent == "answered-wake":
        assert (outcome, restored) == ("nothing_in_flight", [])
    else:
        assert outcome == "merged" and len(restored) == 1 and HUMAN_ASK in _text(restored[0])


def _checklist() -> str:
    """The task-list text a compaction between turns leaves in its own row after the final answer."""
    return _with_todo_snapshot([{"role": "assistant", "content": "Done."}], reloaded=False)[-1]["content"]


# The generated user rows a compaction can leave after the final answer, as live and reloaded lists hold them.
_GENERATED_ROWS = {
    "flagged": lambda: [{"role": "user", "content": _checklist(), "_todo_snapshot_synthetic": True}],
    "reloaded-text-only": lambda: [{"role": "user", "content": _checklist()}],
    "placeholder-then-checklist": lambda: [
        {"role": "user", "content": f"{COMPRESSION_CONTINUATION_USER_CONTENT}\n\n{_checklist()}"}],
    "placeholder-checklist-placeholder": lambda: [
        {"role": "user", "content": COMPRESSION_CONTINUATION_USER_CONTENT},
        {"role": "user", "content": _checklist(), "_todo_snapshot_synthetic": True},
        {"role": "user", "content": COMPRESSION_CONTINUATION_USER_CONTENT}],
}
_NEXT_TASKS = {
    "human": lambda: {"role": "user", "content": HUMAN_ASK},
    "steer": lambda: steer_user_row(HUMAN_ASK),
    "local": lambda: _process_completion(Platform.LOCAL, FOLLOWUP_EVENT),
    "messaging": lambda: _process_completion(Platform.SLACK, FOLLOWUP_EVENT),
}


@pytest.mark.parametrize("generated", list(_GENERATED_ROWS))
@pytest.mark.parametrize("task", list(_NEXT_TASKS))
def test_next_task_keeps_its_row_when_it_follows_a_generated_checklist(task, generated):
    """The pre-call repair joins the next task onto the checklist row the compaction left. Joined behind the
    list, the task lost its kind and looked like scaffolding, so the next compaction dropped it. The task's
    own row survives instead: its text first, the list once after it, no placeholder."""
    nxt = _stamped([_NEXT_TASKS[task]()])[0]
    nxt["_row_id"] = 90
    identity = (nxt["content"], nxt.get("display_kind"), nxt["message_uid"])
    rows = [{"role": "assistant", "content": "Done."}, *_GENERATED_ROWS[generated](), nxt]

    repair_message_sequence(None, rows)

    assert [m["role"] for m in rows] == ["assistant", "user"] and rows[-1] is nxt
    assert (nxt["content"], nxt.get("display_kind"), nxt["message_uid"], nxt["_row_id"]) == (
        f"{identity[0]}\n\n{_checklist()}", *identity[1:], 90)
    assert not {"_todo_snapshot_synthetic", MERGED_TURN_PREFIX} & set(nxt)
    # A second pass changes nothing.
    assert repair_message_sequence(None, rows) == 0 and rows[-1]["content"] == f"{identity[0]}\n\n{_checklist()}"
    # A reload hands back the saved list row before the saved task: the join keeps one list.
    reloaded = [{"role": "assistant", "content": "Done."}, {"role": "user", "content": _checklist()}, dict(nxt)]
    repair_message_sequence(None, reloaded)
    assert reloaded[-1]["content"] == nxt["content"]


@pytest.mark.parametrize("incoming", ["untyped-process", "recovery-nudge", "placeholder", "display-marker"])
def test_scaffolding_after_the_checklist_keeps_the_ordinary_join(incoming):
    """Only a task takes over the join. Untyped process scaffolding, a flagged nudge, the placeholder and a
    display-only marker are joined onto the list row as before, and nothing reads them as the task in flight."""
    row = {"untyped-process": {"role": "user", "content": _process_text()},
           "recovery-nudge": {"role": "user", "content": "Continue.", "_empty_recovery_synthetic": True},
           "placeholder": {"role": "user", "content": COMPRESSION_CONTINUATION_USER_CONTENT},
           "display-marker": {"role": "user", "content": "[Model switched to example]", "display_kind": "model_switch"},
           }[incoming]
    generated = _GENERATED_ROWS["flagged"]()[0]
    rows = [{"role": "assistant", "content": "Done."}, generated, row]

    repair_message_sequence(None, rows)

    assert rows[-1] is generated and generated["content"] == f"{_checklist()}\n\n{row['content']}"
    assert ContextCompressor._find_inflight_user_task(rows) is None


# The earlier row -> the row ids today's join leaves on it: (its own id, ids it absorbed).
_ORDINARY_JOINS = {
    # A person's text around a quoted list is a real unanswered turn: it keeps its id and absorbs the next.
    "person-quoting-the-list": ({"role": "user", "content": f"Why is this still open?\n\n{TODO_INJECTION_HEADER}"
                                 "\n- [>] 1. Follow up (in_progress)\n[End of preserved task list]"}, (7, [8])),
    # A heading quoted inside a person's sentence opens no list, even at the start of the text.
    "person-opening-with-the-heading": ({"role": "user", "content": f"{TODO_INJECTION_HEADER}? Why is this here?"},
                                        (7, [8])),
    # A model-switch marker is no list: the join adopts the plain row's id and absorbs the marker's.
    "model-switch-marker": ({"role": "user", "content": "[Model switched to example]",
                             "display_kind": "model_switch"}, (8, [7])),
}


@pytest.mark.parametrize("earlier", list(_ORDINARY_JOINS))
def test_other_earlier_rows_keep_the_ordinary_join(earlier):
    """A row is generated only when list blocks and placeholders are all it holds. Every other earlier row keeps
    today's join, with the merge prefix and the row ids it records."""
    row, ids = _ORDINARY_JOINS[earlier]
    prev = {**row, "_row_id": 7}
    rows = [{"role": "assistant", "content": "Done."}, prev, {"role": "user", "content": HUMAN_ASK, "_row_id": 8}]

    repair_message_sequence(None, rows)

    assert rows[-1] is prev and prev["content"] == f"{row['content']}\n\n{HUMAN_ASK}"
    assert prev[MERGED_TURN_PREFIX] == row["content"] and (prev["_row_id"], prev["_absorbed_row_ids"]) == ids


# A user row that opens with the list heading -> whether the scaffolding check reads it as a saved list.
_HEADING_ROWS = {
    "saved-list": (lambda: _GENERATED_ROWS["flagged"]()[0], True),
    "saved-list-reloaded-text-only": (lambda: _GENERATED_ROWS["reloaded-text-only"]()[0], True),
    "question-opening-with-the-heading": (
        lambda: {"role": "user", "content": f"{TODO_INJECTION_HEADER}? Which items are open?"}, False),
}


@pytest.mark.parametrize("row", list(_HEADING_ROWS))
def test_only_a_heading_on_its_own_line_opens_a_saved_list(row):
    """The scaffolding check reads a list as the join and the strip do: its heading on a line of its own, with or
    without the flag a reload drops. A question that opens with the heading and goes on in that line is a person's."""
    build, generated = _HEADING_ROWS[row]
    assert is_user_role_scaffolding(build()) is generated


def _over_the_threshold(agent, rows: list[dict[str, Any]], start: int = 200,
                        saves: bool = True) -> list[dict[str, Any]]:
    """Tool rounds after *rows* through one past the first that reaches the compaction threshold; reads only, without
    the dozen saved notes first, unless *saves*."""
    rounds = _work(40, start) if saves else _work(40, start)[24:]
    for end in range(2, len(rounds) + 1, 2):
        if _preflight_request_tokens(agent, [*rows, *rounds[:end]], "") >= agent.context_compressor.threshold_tokens:
            return rounds[:end + 2]
    raise AssertionError("the tool rounds never reached the compaction threshold")


# The next notification after the saved checklist, as each source delivers it.
_FOLLOWS = {
    "local": lambda: _process_completion(Platform.LOCAL, FOLLOWUP_EVENT),
    "messaging": lambda: _process_completion(Platform.SLACK, FOLLOWUP_EVENT),
    "kanban": lambda: _wake(LIVE_WAKE),
    "async": lambda: _process_completion(Platform.LOCAL, DELEGATION_EVENT),
}


def _live_once(agent, db, ready, text: str, uid: str, item: str | None = LIST_ITEM) -> None:
    """What the model is sent next, the saved rows and both reloads hold one boundary and the task's exact text once,
    after it and after the earlier answer if that is still there, with the list once and no earlier notification;
    exactly one live row holds the task's uid. A summary may quote a person's ask, so only the text outside the
    summary counts as a copy. *item* is the open item the one list shows, or None when no list may remain; a
    question can quote the list's heading, so the list is counted by its item, as the whole rendered block with
    the one footer that closes it. The one live row holding the uid holds the task itself."""
    for sent in (_request(agent, ready), conversation(db, "sid"), _resume(db)[0],
                 conversation(db, "sid", ConversationRequest(repair_alternation=True))):
        copies = sum(_text(m).rsplit(_SUMMARY_END_MARKER, 1)[-1].count(text) for m in sent)
        live = _after_handoff(sent)
        assert "\n".join(_text(m) for m in sent).count(_SUMMARY_END_MARKER) == 1 and copies == live.count(text) == 1
        assert OLD_WAKE not in live and PROCESS_OUTPUT not in live
        assert live.count(TODO_INJECTION_HEADER) == text.count(TODO_INJECTION_HEADER) + (item is not None)
        assert live.count(LIST_ITEM) == (item == LIST_ITEM) and (item is None or live.count(item) == 1)
        assert live.count(TODO_INJECTION_FOOTER) == (item is not None)
        assert item is None or live.count(f"{TODO_INJECTION_HEADER}\n{item}\n{TODO_INJECTION_FOOTER}") == 1
        holder = next(i for i, m in enumerate(sent) if text in _text(m).rsplit(_SUMMARY_END_MARKER, 1)[-1])
        assert all(i < holder for i, m in enumerate(sent) if m["role"] == "assistant" and _text(m) == "Done.")
    with raw_holder(db)._read_ctx() as conn:
        held = conn.execute("SELECT message_uid, absorbed_message_uids, content FROM messages "
                            "WHERE session_id = 'sid' AND active = 1").fetchall()
    owners = [row[2] for row in held if row[0] == uid or uid in (row[1] or "")]
    assert sum(row[0] == uid for row in held) <= 1 and len(owners) == 1
    assert owners[0].rsplit(_SUMMARY_END_MARKER, 1)[-1].count(text) == 1


# A person's next question: a plain ask, or one opening with the quoted list heading and a question mark.
_ASKS = {"human": HUMAN_ASK, "opening": f"{TODO_INJECTION_HEADER}? Which items are open?"}
# The store refilled between the two compactions: the open item its list then shows, and the items it holds.
_REFILLS = {
    "changed": ("- [>] 2. Check again (in_progress)", [{"id": "1", "content": "Follow up", "status": "completed"},
                                                        {"id": "2", "content": "Check again", "status": "in_progress"}]),
    "completed": (None, [{"id": "1", "content": "Follow up", "status": "completed"}]),
}


@pytest.mark.parametrize("load", ["resident", "reloaded-with-ids", "reloaded-without-ids"])
@pytest.mark.parametrize("follow", ["human", *_FOLLOWS])
def test_next_task_after_the_checklist_survives_its_own_compaction(live_agent, monkeypatch, follow, load):
    """After the answered notification and two compactions between turns, the next task opens behind the saved
    checklist. Its tool work then crosses the threshold, twice: each compaction after the tool results must take
    that task, not the list, as the one in flight, keep it once after the boundary in what the model is sent and in
    the saved rows, never restore a second copy in front of the earlier answer, and commit by naming every row it
    held (the checklist row and the task are archived, never cloned behind the new history)."""
    db, agent = live_agent
    _next_task_through_two_commits(db, agent, monkeypatch, follow, load)


@pytest.mark.parametrize("load", ["resident", "reloaded-with-ids", "reloaded-without-ids"])
@pytest.mark.parametrize("follow", ["local", "kanban", "async"])
def test_carried_notification_keeps_the_only_list_with_an_empty_store(live_agent, monkeypatch, follow, load):
    """A resumed session holds the saved checklist but no todo result refills the store. The notification after it is
    worked through two compactions with no reply: the first leaves it after the summary with the list behind it,
    and the second must restate both. That list is the only one; the empty store cannot put it back."""
    db, agent = live_agent
    _next_task_through_two_commits(db, agent, monkeypatch, follow, load, store="empty")


@pytest.mark.parametrize("refill", list(_REFILLS))
@pytest.mark.parametrize("follow", ["local", "kanban", "async"])
def test_refilled_store_replaces_the_carried_list(live_agent, monkeypatch, follow, refill):
    """The list carried with the notification is stale once the store holds a list again before the second
    compaction: a changed list replaces it, a finished one removes it. Neither shows the carried item again."""
    db, agent = live_agent
    _next_task_through_two_commits(db, agent, monkeypatch, follow, "reloaded-with-ids", store="empty", refill=refill)


@pytest.mark.parametrize("store", ["live", "empty"])
@pytest.mark.parametrize("load", ["resident", "reloaded-with-ids", "reloaded-without-ids"])
def test_question_opening_with_the_list_heading_survives_its_own_compaction(live_agent, monkeypatch, load, store):
    """A person opens a question with the list heading they see, followed by a question mark. The heading is no list
    there: the question is the task in flight through both compactions, word for word, with the saved list once
    after it, whether the store still holds the list or is empty."""
    db, agent = live_agent
    _next_task_through_two_commits(db, agent, monkeypatch, "opening", load, store=store)


@pytest.mark.parametrize(("follow", "store", "refill"), [
    ("kanban", "empty", None), ("async", "empty", None), ("local", "empty", None),
    ("kanban", "empty", "changed"), ("kanban", "empty", "completed"), ("kanban", "live", None),
], ids=["cold-kanban", "cold-async", "cold-local", "changed", "completed", "warm"])
def test_saved_item_quoting_the_frame_keeps_the_notification(live_agent, monkeypatch, follow, store, refill):
    """A saved checklist item quotes the frame a restated request opens with. The quote is the item's words, not a
    frame: every compaction keeps the notification once, with the whole list, the refilled list or none. The third
    reads the frame the second wrote in front of the notification, with the only list still behind it."""
    db, agent = live_agent
    agent._todo_store.write([{"id": "1", "content": QUOTED_ITEM, "status": "in_progress"}])
    _next_task_through_two_commits(db, agent, monkeypatch, follow, "reloaded-with-ids", store=store, refill=refill,
                                   saved_item=QUOTED_ITEM, commits=3)


@pytest.mark.parametrize("refill", [None, "emptied", *_REFILLS])
@pytest.mark.parametrize("follow", ["kanban", "local", "async"])
def test_summary_merged_onto_the_saved_list_restates_the_notification(live_agent, monkeypatch, follow, refill):
    """The first compaction leaves the notification after its summary and the store's list on a row of its own. Reads
    with no saved notes first then cross the threshold, and the next summary merges in front of that row, which holds
    only the list. A list is no request: the notification is restated there, with the list behind it until the store
    keeps, replaces or removes it. A third compaction restates the same."""
    db, agent = live_agent
    _next_task_through_two_commits(db, agent, monkeypatch, follow, "reloaded-with-ids", refill=refill, reads=True,
                                   commits=3)


def _next_task_through_two_commits(db, agent, monkeypatch, follow: str, load: str, *, store: str = "live",
                                   refill: str | None = None, saved_item: str = "Follow up", commits: int = 2,
                                   reads: bool = False) -> None:
    """The next task after the saved checklist, worked through two committed compactions after tool results (or
    *commits*). *store* "empty" is a resumed session whose store nothing refilled; *refill* writes the store before
    the second one, or "emptied" leaves it empty. *saved_item* is the open item the store held when the checklist was
    saved. With *reads* the work after the first compaction is reads only."""
    rows = _answered_then_compacted_twice(db, agent, _process_completion(Platform.LOCAL))
    if store == "empty":
        agent._todo_store = TodoStore()
    history = {"resident": lambda: rows, "reloaded-with-ids": lambda: _resume(db)[0],
               "reloaded-without-ids": lambda: conversation(db, "sid", ConversationRequest(repair_alternation=True))}
    cli = SimpleNamespace(conversation_history=list(history[load]()))
    if follow in _ASKS:
        text, kind = _ASKS[follow], None
        CLIChatTurnMixin._chat_stage_user_message(cli, agent, text)
    else:
        completion = _FOLLOWS[follow]()
        text, kind = completion["content"], completion["display_kind"]
        CLIChatTurnMixin._chat_stage_user_message(
            cli, agent, TimelineNotification(text, "Process completed.", completion["display_kind"]))
    turn = _build(agent, user_message=text, conversation_history=cli.conversation_history[:-1], task_id="sid")
    ready = prepare_iteration(agent, messages=turn.messages, api_call_count=0, user_message=text,
                              current_turn_user_idx=turn.current_turn_user_idx)
    rounds = _over_the_threshold(agent, ready.messages)
    worked = [*ready.messages, *rounds]
    task = ContextCompressor._find_inflight_user_task(worked)
    assert task is not None and task is cli.conversation_history[-1] and _text(task).startswith(text)
    uid = task["message_uid"]
    assert agent._flush_messages_to_session_db(worked[:-1], turn.conversation_history) is not False
    _report_usage(agent, worked[:-2])
    list_rows = _active_list_rows(db)
    assert len(list_rows) == 1
    proofs: list[Any] = []
    prove = coverage._proved_coverage

    def recorded(*args: Any, **kwargs: Any) -> Any:
        proofs.append(prove(*args, **kwargs))
        return proofs[-1]

    # None means the commit could not name a held row and archived by the watermark instead.
    monkeypatch.setattr(coverage, "_proved_coverage", recorded)

    guard = TurnCompactionGuard()
    after = compress_after_tool_results(
        agent, turn_compaction_guard=guard, messages=worked, system_message="", user_message=text, active_system_prompt="",
        conversation_history=turn.conversation_history, compression_attempts=0, max_compression_attempts=3,
        effective_task_id="sid", final_response=None, turn_exit_reason=None,
        current_turn_user_idx=ready.current_turn_user_idx)

    assert after.compression_attempts == 1 and len(proofs) == 1 and proofs[0] is not None
    # The saved list row leaves the live rows once. The join retired it onto the answer before it, so it is
    # archived as summarized history with that row, or rewound with it when the compaction carries the answer.
    with raw_holder(db)._read_ctx() as conn:
        state = tuple(conn.execute("SELECT active, compacted FROM messages WHERE id = ?", list_rows).fetchone())
    carried = any(m.get("role") == "assistant" and _text(m) == "Done." for m in after.messages)
    assert state == ((0, 0) if carried else (0, 1))
    saved = conversation(db, "sid")
    # The commit cloned nothing behind the new history: the saved rows are the ones the turn holds.
    assert [(m["role"], _text(m)) for m in saved] == [(m["role"], _text(m)) for m in after.messages]
    nxt = prepare_iteration(agent, messages=after.messages, api_call_count=len(rounds) // 2, user_message=text,
                            current_turn_user_idx=after.current_turn_user_idx)
    # The list is never the task in flight: the task is, still unanswered, the text after the last boundary.
    picked = ContextCompressor._find_inflight_user_task(nxt.messages)
    assert picked is not None
    restated = _text(picked).rsplit(_SUMMARY_END_MARKER, 1)[-1]
    assert restated.count(text) == 1
    if store == "live":
        # The store's list rides on a row of its own, never on the task.
        assert restated.count(TODO_INJECTION_HEADER) == text.count(TODO_INJECTION_HEADER)
    if kind is not None:
        # The first commit left the notification on its own typed row after the end marker, unframed: the shape the
        # next compaction lost. A saved item can quote the frame; only that item may hold it.
        assert picked.get("display_kind") == kind
        assert _INFLIGHT_TASK_REPLAY_HEADER not in restated.replace(saved_item, "")
    item = f"- [>] 1. {saved_item} (in_progress)"
    _live_once(agent, db, nxt, text, uid, item)

    # More tool work on the same task crosses the threshold again, with no answer in between.
    if refill == "emptied":
        agent._todo_store = TodoStore()
    elif refill:
        item, refilled = _REFILLS[refill]
        agent._todo_store.write([{**entry, "content": saved_item} if entry["id"] == "1" else entry
                                 for entry in refilled])
    # Nothing refilled the store since the list was saved: the list carried with the task is the only one.
    only_list = (store == "empty" and refill is None) or refill == "emptied"
    ready, previous, calls = nxt, after, len(rounds) // 2
    for count in range(2, commits + 1):
        # The first request after compaction fits; later tool work is what refills the window.
        _report_usage(agent, ready.messages)
        more = _over_the_threshold(agent, ready.messages, start=200 + 400 * (count - 1), saves=not reads)
        again = [*ready.messages, *more]
        assert ContextCompressor._find_inflight_user_task(again) is picked
        if count > 2:
            # The last commit framed the notification after the summary, the only list behind it. This one must take
            # that frame, never a quote of it inside the list.
            framed = _text(picked).rsplit(_SUMMARY_END_MARKER, 1)[-1]
            assert framed.lstrip().startswith(_INFLIGHT_TASK_REPLAY_HEADER)
            assert not only_list or item in framed
        assert agent._flush_messages_to_session_db(again[:-1], previous.conversation_history) is not False
        _report_usage(agent, again[:-2])
        last = compress_after_tool_results(
            agent, turn_compaction_guard=guard, messages=again, system_message="", user_message=text, active_system_prompt="",
            conversation_history=previous.conversation_history, compression_attempts=previous.compression_attempts,
            max_compression_attempts=3, effective_task_id="sid", final_response=None, turn_exit_reason=None,
            current_turn_user_idx=ready.current_turn_user_idx)

        assert last.compression_attempts == count and len(proofs) == count and proofs[-1] is not None
        stored = [(m["role"], _text(m)) for m in conversation(db, "sid")]
        assert stored == [(m["role"], _text(m)) for m in last.messages]
        calls += len(more) // 2
        ready = prepare_iteration(agent, messages=last.messages, api_call_count=calls, user_message=text,
                                  current_turn_user_idx=last.current_turn_user_idx)
        picked = ContextCompressor._find_inflight_user_task(ready.messages)
        assert picked is not None and _text(picked).rsplit(_SUMMARY_END_MARKER, 1)[-1].count(text) == 1
        if reads and count == 2:
            # The summary merged onto the saved list's own row, untyped, and the task was restated there.
            assert ContextCompressor._has_merged_inflight_replay(picked) and picked.get("display_kind") is None
        _live_once(agent, db, ready, text, uid, item)
        previous = last


@pytest.mark.parametrize("store", ["live", "empty"])
@pytest.mark.parametrize("load", ["resident", "reloaded-with-ids"])
def test_quoted_list_heading_keeps_the_question_and_the_list(live_agent, load, store):
    """A person quotes the list's heading inside a question after the saved checklist. A quote is not a list: the
    question keeps the words after the quote and the saved list item stays once after it, before and after the
    next compaction, whether the store still holds the list or is empty."""
    db, agent = live_agent
    rows = _answered_then_compacted_twice(db, agent, _process_completion(Platform.LOCAL))
    if store == "empty":
        agent._todo_store = TodoStore()
    text = f"{HUMAN_ASK} Why do I see {TODO_INJECTION_HEADER}? Which items are open?"
    cli = SimpleNamespace(conversation_history=list(rows if load == "resident" else _resume(db)[0]))
    CLIChatTurnMixin._chat_stage_user_message(cli, agent, text)
    turn = _build(agent, user_message=text, conversation_history=cli.conversation_history[:-1], task_id="sid")
    ready = prepare_iteration(agent, messages=turn.messages, api_call_count=0, user_message=text,
                              current_turn_user_idx=turn.current_turn_user_idx)
    live = _after_handoff(_request(agent, ready))
    assert live.count(text) == 1 and live.count(LIST_ITEM) == 1
    rounds = _over_the_threshold(agent, ready.messages)
    worked = [*ready.messages, *rounds]
    assert agent._flush_messages_to_session_db(worked[:-1], turn.conversation_history) is not False
    _report_usage(agent, worked[:-2])

    after = compress_after_tool_results(
        agent, turn_compaction_guard=TurnCompactionGuard(), messages=worked, system_message="", user_message=text, active_system_prompt="",
        conversation_history=turn.conversation_history, compression_attempts=0, max_compression_attempts=3,
        effective_task_id="sid", final_response=None, turn_exit_reason=None,
        current_turn_user_idx=ready.current_turn_user_idx)

    assert after.compression_attempts == 1
    nxt = prepare_iteration(agent, messages=after.messages, api_call_count=len(rounds) // 2, user_message=text,
                            current_turn_user_idx=after.current_turn_user_idx)
    for sent in (_request(agent, nxt), conversation(db, "sid"), _resume(db)[0],
                 conversation(db, "sid", ConversationRequest(repair_alternation=True))):
        live = _after_handoff(sent)
        assert "\n".join(_text(m) for m in sent).count(_SUMMARY_END_MARKER) == 1
        assert live.count(text) == 1 and live.count(LIST_ITEM) == 1


def _active_list_rows(db) -> list[int]:
    """Ids of the live rows that open with the task-list header on a line of its own."""
    with raw_holder(db)._read_ctx() as conn:
        return [int(row["id"]) for row in conn.execute(
            "SELECT id, content FROM messages WHERE session_id = 'sid' AND active = 1 AND role = 'user' ORDER BY id")
            if isinstance(row["content"], str) and row["content"].startswith(f"{TODO_INJECTION_HEADER}\n")]
