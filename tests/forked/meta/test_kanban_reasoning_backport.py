# FORK-FILE kanban-reasoning-backport
"""Backport upstream PR 107957: set a Kanban worker's reasoning effort at creation."""
import json
import os
from types import SimpleNamespace

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


def test_tool_and_cli_creation_reach_owner_policy(tmp_path, monkeypatch):
    """The dispatched worker carries only claim identity; the profile owner resolves the
    created reasoning level from the card into the policy its agent runs with."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    from tools import kanban_tools as kt
    from hermes_cli import kanban as kc
    from gateway.session_contract import SessionActor
    from gateway.session_kanban import build_kanban_policy

    profile = tmp_path / "profiles" / "worker"
    profile.mkdir(parents=True)
    (profile / "config.yaml").write_text("{}\n")  # a bare dir is not a live profile
    kb.init_db()
    tool_id = json.loads(kt._handle_create(
        {"title": "deep", "assignee": "worker", "reasoning_effort": "xhigh"}))["task_id"]
    cli_id = json.loads(kc.run_slash("create shallow --assignee worker --reasoning LOW --json"))["id"]
    inherit_id = json.loads(kt._handle_create({"title": "plain", "assignee": "worker"}))["task_id"]
    with kbc.connect_closing() as conn:
        launched = kbd.dispatch_once(conn, spawn_fn=lambda task, workspace, *, board: os.getpid())
        assert sorted(s[0] for s in launched.spawned) == sorted((tool_id, cli_id, inherit_id)), launched
        tasks = {t: kb.get_task(conn, t) for t in (tool_id, cli_id, inherit_id)}
    actor = SessionActor("owner", str(profile), frozenset({"session:create"}), "transport")
    connection = SimpleNamespace(
        authority=SimpleNamespace(profile_id=str(profile)), actor=actor, native_owner=True)
    config = {"model": {"default": "profile-model", "provider": "custom"},
              "agent": {"reasoning_effort": "medium"}}
    reasoning = {}
    for task_id, task in tasks.items():
        params = {"board": kb.get_current_board(), "task_id": task_id, "run_id": task.current_run_id,
                  "claim_lock": task.claim_lock, "db": str(kb.kanban_db_path())}
        policy, _secrets = build_kanban_policy(connection, params, config)
        reasoning[task_id] = policy.reasoning_config
    assert reasoning[tool_id] == {"enabled": True, "effort": "xhigh"}
    assert reasoning[cli_id] == {"enabled": True, "effort": "low"}
    assert reasoning[inherit_id] == {"enabled": True, "effort": "medium"}


def test_invalid_level_creates_nothing(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    from tools import kanban_tools as kt

    kb.init_db()
    out = json.loads(kt._handle_create(
        {"title": "typo", "assignee": "worker", "reasoning_effort": "hgih"}))
    assert "error" in out
    with kbc.connect_closing() as conn:
        assert kb.list_tasks(conn) == []
