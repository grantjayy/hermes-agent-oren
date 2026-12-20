# FORK-FILE kanban-role-guidance
"""Exercise the session's real tool surface, board read and stable prompt tier."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.agent_init import _load_tools
from agent.delegation_context import (
    DELEGATED_CHILD_ENV_MARKER,
    delegated_child_context,
    non_dispatcher_owned_context,
)
from agent.system_prompt import build_system_prompt_parts
from hermes_cli import kanban_db as kb
from hermes_cli.kanban_db_connect import connect_closing
from hermes_constants import get_hermes_home
from tests.agent.test_system_prompt import _make_agent
from tools.calls import handle_function_call
from tools.deferral import scoped_deferrable_names
from tools.schemas import get_tool_definitions


@pytest.fixture
def card(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HERMES_KANBAN_DB", str(tmp_path / "board.db"))
    with connect_closing() as conn:
        task_id = kb.create_task(
            conn, title="Check the release notes", assignee="worker"
        )
        task = kb.claim_task(conn, task_id)
        assert task and task.current_run_id and task.claim_lock
    monkeypatch.setenv("HERMES_KANBAN_TASK", task_id)
    monkeypatch.setenv("HERMES_KANBAN_RUN_ID", str(task.current_run_id))
    monkeypatch.setenv("HERMES_KANBAN_CLAIM_LOCK", task.claim_lock)
    return task_id


def _load(
    *, deferred: bool = True, denied: bool = False, code: bool = True
) -> SimpleNamespace:
    defer = ["kanban_block"]
    if code:
        defer.append("execute_code")
    if deferred:
        defer.append("kanban_show")
    (get_hermes_home() / "config.yaml").write_text(
        json.dumps({"tools": {"tool_search": {"defer": defer}}}), encoding="utf-8"
    )
    agent = _make_agent(
        quiet_mode=True,
        skip_context_files=True,
        enabled_toolsets=["kanban", "code_execution"],
    )
    _load_tools(agent, agent.enabled_toolsets, ["kanban"] if denied else None)
    return agent


def _prompt(agent: SimpleNamespace, fallback: bool) -> str:
    if fallback:
        del agent._kanban_worker_guidance
    return build_system_prompt_parts(agent)["stable"]


@pytest.mark.parametrize("fallback", [False, True], ids=["init", "fallback"])
@pytest.mark.parametrize("deferred", [False, True], ids=["direct", "deferred"])
def test_assigned_role(
    card: str, monkeypatch: pytest.MonkeyPatch, deferred: bool, fallback: bool
) -> None:
    agent = _load(deferred=deferred)
    names = {t["function"]["name"] for t in agent.tools}
    assert "tool_call" in names
    assert ("kanban_show" in names) is not deferred
    assert not names.intersection({"kanban_list", "kanban_unblock"})
    result = handle_function_call(
        "tool_call" if deferred else "kanban_show",
        {"calls": [{"name": "kanban_show", "arguments": {}}]} if deferred else {},
        enabled_toolsets=agent.enabled_toolsets,
        disabled_toolsets=agent.disabled_toolsets,
    )
    assert json.loads(result)["task"]["id"] == card
    # Compression rebuilds reuse the initial decision, not the current process environment.
    if not fallback:
        monkeypatch.delenv("HERMES_KANBAN_TASK")
    prompt = _prompt(agent, fallback)
    assert "kanban_show()" in prompt
    assert "$HERMES_KANBAN_WORKSPACE" in prompt
    assert "kanban_heartbeat" in prompt and "kanban_block" in prompt
    assert "kanban_complete" in prompt
    if deferred:
        assert "tool_call" in prompt
    assert "If follow-up work appears, create it" not in prompt
    assert "Then `kanban_complete` your own task" not in prompt
    assert "do not create follow-up cards" in prompt
    assert "explicitly assigns routing-only decomposition" in prompt
    assert "routing is the deliverable" in prompt
    assert "kanban_request_review" in prompt and "kanban_request_changes" in prompt
    assert agent.valid_tool_names == names


@pytest.mark.parametrize("fallback", [False, True], ids=["init", "fallback"])
def test_disabled_session_does_not_borrow_another_catalog(
    card: str, fallback: bool
) -> None:
    allowed = _load()
    denied = _load(denied=True)
    assert (
        "tool_call" in denied.valid_tool_names
        and "kanban_show" not in denied.valid_tool_names
    )
    result = handle_function_call(
        "tool_call",
        {"calls": [{"name": "kanban_show", "arguments": {}}]},
        enabled_toolsets=denied.enabled_toolsets,
        disabled_toolsets=denied.disabled_toolsets,
    )
    assert "not available" in json.loads(result)["error"]
    assert "kanban_show()" not in _prompt(denied, fallback)
    isolated = _load(denied=True, code=False)
    assert not {"kanban_show", "tool_call"} & isolated.valid_tool_names
    assert "kanban_show()" not in _prompt(isolated, fallback)
    assert "kanban_show()" in _prompt(allowed, fallback)


def test_deferred_catalog_alone_is_not_a_call_path(card: str) -> None:
    agent = _load()
    raw = get_tool_definitions(
        agent.enabled_toolsets,
        agent.disabled_toolsets,
        quiet_mode=True,
        skip_tool_search_assembly=True,
    )
    assert "kanban_show" in scoped_deferrable_names(raw)
    agent.tools = [t for t in agent.tools if t["function"]["name"] != "tool_call"]
    agent.valid_tool_names.remove("tool_call")
    assert "tool_search" in agent.valid_tool_names
    assert "kanban_show()" not in _prompt(agent, fallback=True)


@pytest.mark.parametrize("fallback", [False, True], ids=["init", "fallback"])
def test_unowned_sessions(
    card: str, monkeypatch: pytest.MonkeyPatch, fallback: bool
) -> None:
    with non_dispatcher_owned_context():
        cron = _load()
        assert "kanban_show()" not in _prompt(cron, fallback)
    with delegated_child_context():
        assert "kanban_show()" not in _prompt(_load(), fallback)
    with monkeypatch.context() as child:
        child.setenv(DELEGATED_CHILD_ENV_MARKER, str(get_hermes_home()))
        assert "kanban_show()" not in _prompt(_load(), fallback)
    monkeypatch.delenv("HERMES_KANBAN_TASK")
    assert "kanban_show()" not in _prompt(_load(), fallback)
    chat = _load(deferred=False)
    assert {"kanban_show", "kanban_list"} <= chat.valid_tool_names
    if not fallback:
        monkeypatch.setenv("HERMES_KANBAN_TASK", card)
    assert "kanban_show()" not in _prompt(chat, fallback)
