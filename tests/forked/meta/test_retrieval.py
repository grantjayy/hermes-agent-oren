# FORK-FILE retrieval
"""Behavioral coverage for shared contextual retrieval."""

from __future__ import annotations

from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import threading
from types import SimpleNamespace
import types

import httpx
import pytest


def _retrieval_module():
    from agent import retrieval_query

    return retrieval_query


class _RecordingProvider:
    name = "recording-external"

    def __init__(self, events: list[tuple[str, object]]) -> None:
        self.events = events

    def get_tool_schemas(self) -> list[dict[str, object]]:
        return []

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs: object) -> None:
        return None

    def on_turn_start(self, turn_number: int, message: str, **kwargs: object) -> None:
        self.events.append(("memory-start", (turn_number, message, kwargs)))

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self.events.append(("prefetch", (query, session_id)))
        return ""


class _NarrowRecordingProvider(_RecordingProvider):
    name = "builtin"

    def on_turn_start(self, turn_number: int, message: str) -> None:
        self.events.append(("narrow-start", (turn_number, message)))


def _chain_agent(memory_manager, events: list[tuple[str, object]]):
    from tests.agent.test_turn_context import _FakeAgent

    agent = _FakeAgent()
    agent._memory_manager = memory_manager
    agent.valid_tool_names = {"skill_view"}
    agent._parent_session_id = ""
    agent._user_id = ""
    agent._emit_status = lambda _message: None
    return agent


class _InterruptingChainAgent:
    """Mix native interrupt control into the upstream turn-context test agent."""

    def __new__(cls, memory_manager, events: list[tuple[str, object]]):
        from agent.interrupt_control import InterruptControlMixin
        from tests.agent.test_turn_context import _FakeAgent

        agent_type = type("InterruptingFakeAgent", (InterruptControlMixin, _FakeAgent), {})
        agent = agent_type()
        agent._memory_manager = memory_manager
        agent.valid_tool_names = {"skill_view"}
        agent._parent_session_id = agent._user_id = ""
        agent._emit_status = lambda _message: None
        agent._pending_redirect_lock = threading.RLock()
        agent._active_children_lock = threading.RLock()
        agent._active_children = []
        agent._execution_thread_id = None
        agent._interrupt_thread_signal_pending = False
        agent._tool_worker_threads = set()
        agent._tool_worker_threads_lock = threading.RLock()
        return agent


def _run_chain(agent, *, display_kind: str | None = None, ra=None):
    from tests.agent.test_turn_context import _build

    return _build(
        agent,
        user_message="retrieve this",
        persist_user_display_kind=display_kind,
        ra=ra or (lambda: types.SimpleNamespace(
            _set_interrupt=lambda _value, _thread_id, **_kwargs: None
        )),
    )


def _set_hook_timeout(monkeypatch: pytest.MonkeyPatch, timeout: float) -> None:
    import hermes_cli.plugins as plugins

    monkeypatch.setattr(
        plugins, "_resolve_hook_callback_timeout", lambda: timeout
    )


def _install_chain_manager(monkeypatch: pytest.MonkeyPatch, expand, pre_llm) -> None:
    import hermes_cli.plugins as plugins
    from hermes_cli.plugins import PluginContext, PluginManager
    from hermes_cli.plugins_manifest import PluginManifest

    plugins._reset_plugin_managers_for_tests()
    manager = PluginManager()
    context = PluginContext(PluginManifest(name="retrieval-chain", source="user"), manager)
    if expand is not None:
        callbacks = expand if isinstance(expand, tuple) else (expand,)
        for callback in callbacks:
            context.register_hook("expand_retrieval_query", callback)
    context.register_hook("pre_llm_call", pre_llm)
    monkeypatch.setattr(plugins, "_plugin_managers_by_home", {})
    monkeypatch.setattr(plugins, "_plugin_manager", manager)


def test_authored_exchanges_project_human_completed_spans() -> None:
    retrieval = _retrieval_module()

    rows = [
        {"role": "user", "content": "first request"},
        {"role": "assistant", "content": "first answer"},
        {"role": "user", "content": "notice", "display_kind": "notification"},
        {"role": "assistant", "content": "notice reply"},
        {"role": "user", "content": "second request"},
        {"role": "assistant", "content": "tool pending", "tool_calls": [{"id": "x"}]},
        {"role": "tool", "content": "result"},
        {"role": "assistant", "content": "second answer"},
        {"role": "user", "content": "current request"},
    ]
    exchanges, status = retrieval.authored_exchanges(rows, len(rows) - 1)
    assert exchanges == [
        {"user": "first request", "assistant": "first answer"},
        {"user": "second request", "assistant": "second answer"},
    ]
    assert status == "complete"


def test_expand_hook_is_a_supported_bounded_native_hook() -> None:
    from hermes_cli.plugins import VALID_HOOKS
    from hermes_cli.plugins_dispatch import _HOOK_TIMEOUT_BOUNDED_HOOKS

    assert "expand_retrieval_query" in VALID_HOOKS
    assert "expand_retrieval_query" in _HOOK_TIMEOUT_BOUNDED_HOOKS


class _AuxiliaryWire:
    """OpenAI-wire boundary recorder for the native auxiliary route."""

    def __init__(self, replies: list[tuple[int, str] | Exception]) -> None:
        self.replies = iter(replies)
        self.calls: list[dict[str, object]] = []

    def send(self, _transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert isinstance(body, dict)
        self.calls.append({
            "host": request.url.host,
            "path": request.url.path,
            "body": body,
            "timeout": request.extensions.get("timeout"),
        })
        reply = next(self.replies)
        if isinstance(reply, Exception):
            raise reply
        status, content = reply
        if status != 200:
            return httpx.Response(status, request=request, json={"error": {"message": "rate limited"}})
        return httpx.Response(200, json={
            "id": "fixture", "object": "chat.completion", "created": 0,
            "model": body["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        }, request=request)


def _install_retrieval_plugin(home: Path, *, retries: int = 0) -> None:
    external = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"])
    source = external / "hermes-query-expansion"
    target = home / "plugins/hermes-query-expansion"
    target.mkdir(parents=True)
    for name in ("__init__.py", "expansion.py", "history.py", "plugin.yaml", "requirements.txt", "README.md"):
        shutil.copyfile(source / name, target / name)
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [hermes-query-expansion]\nauxiliary:\n"
        "  transient_retries: " + str(retries) + "\n"
        "  memory_query_rewrite:\n"
        "    provider: custom\n    model: primary-model\n"
        "    base_url: https://primary.invalid/v1\n    api_key: fixture-primary\n    timeout: 0.5\n"
        "    fallback_chain:\n"
        "      - provider: custom\n        model: fallback-model\n"
        "        base_url: https://fallback.invalid/v1\n"
        "        api_key: fixture-fallback\n        timeout: 0.7\n"
    )


def _install_plugin_package(home: Path, package: str, names: tuple[str, ...]) -> None:
    external = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"])
    source = external / package
    target = home / "plugins" / package
    target.mkdir(parents=True)
    for name in names:
        shutil.copyfile(source / name, target / name)


def test_authored_exchanges_exclude_internal_sidecar_pending_and_image_rows() -> None:
    retrieval = _retrieval_module()
    rows = [
        {"role": "user", "content": "summary", "_compressed_summary": True},
        {"role": "user", "content": "A", "api_content": "A\nprivate sidecar"},
        {"role": "assistant", "content": "answer A"},
        {"role": "user", "content": "notice", "display_kind": "notification"},
        {"role": "assistant", "content": "notice answer"},
        {"role": "user", "content": "B"},
        {"role": "assistant", "content": "calling", "tool_calls": [{"id": "x"}]},
        {"role": "tool", "content": "tool output"},
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]},
        {"role": "assistant", "content": "image answer"},
        {"role": "user", "content": "D"},
        {"role": "assistant", "content": "answer D"},
        {"role": "user", "content": "now"},
    ]
    exchanges, status = retrieval.authored_exchanges(rows, len(rows) - 1)
    assert exchanges == [{"user": "A", "assistant": "answer A"}, {"user": "D", "assistant": "answer D"}]
    assert status == "after_compaction"


def test_authored_exchanges_keeps_four_recent_complete_rows_without_truncation() -> None:
    retrieval = _retrieval_module()
    rows: list[dict[str, object]] = []
    for number in range(6):
        rows.extend([
            {"role": "user", "content": f"request-{number}" + "x" * 400},
            {"role": "assistant", "content": f"answer-{number}" + "y" * 400},
        ])
    rows.append({"role": "user", "content": "current"})
    exchanges, status = retrieval.authored_exchanges(rows, len(rows) - 1)
    assert status == "complete"
    assert [row["user"][:9] for row in exchanges] == ["request-2", "request-3", "request-4", "request-5"]
    assert all(len(row["assistant"]) == 408 for row in exchanges)


def test_authored_exchanges_labels_first_and_unavailable_history() -> None:
    retrieval = _retrieval_module()
    assert retrieval.authored_exchanges([], 0) == ([], "complete")
    rows = [{"role": "user", "content": "notice", "display_kind": "notification"}]
    assert retrieval.authored_exchanges(rows, 1) == ([], "unavailable")


def test_expand_for_turn_skips_trivial_child_and_sidecar_impossible_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    retrieval = _retrieval_module()
    agent = SimpleNamespace(session_id="s", _user_turn_count=1, model="m", platform="cli", _parent_session_id="child")
    row = {"role": "user", "content": "request"}
    calls: list[object] = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *_a, **_k: calls.append(True) or [])
    for original, sidecar in (("ok", True), ("/help", True), ("request", False)):
        assert retrieval.expand_for_turn(agent, current_row=row, original=original, turn_id="t", messages=[row], current_turn_user_idx=0, sidecar_possible=sidecar, consumers=frozenset({"hook"})) is None
    assert not calls


def test_human_view_rejects_display_and_synthetic_rows() -> None:
    retrieval = _retrieval_module()
    assert retrieval.is_human_turn({"role": "user", "content": "real request"})
    assert not retrieval.is_human_turn({"role": "user", "content": "notice", "display_kind": "notification"})
    assert not retrieval.is_human_turn(
        {"role": "user", "content": "recovery", "_empty_recovery_synthetic": True}
    )


def test_expand_for_turn_requires_human_sidecar_and_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    retrieval = _retrieval_module()
    agent = SimpleNamespace(session_id="s", _user_turn_count=3, model="m", platform="cli", _parent_session_id="")
    row = {"role": "user", "content": "real request"}
    calls: list[dict[str, object]] = []
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda _name, **payload: calls.append(payload) or [{"session_id": "s", "turn_id": "t", "query": "real request\nresolved", "diagnostic": "expanded"}])
    for consumers, sidecar, current in ((frozenset(), True, row), (frozenset({"hook"}), False, row), (frozenset({"hook"}), True, {"role": "user", "content": "notice", "display_kind": "notification"})):
        assert retrieval.expand_for_turn(agent, current_row=current, original="real request", turn_id="t", messages=[current], current_turn_user_idx=0, sidecar_possible=sidecar, consumers=consumers) is None
    result = retrieval.expand_for_turn(agent, current_row=row, original="real request", turn_id="t", messages=[row], current_turn_user_idx=0, sidecar_possible=True, consumers=frozenset({"hook"}))
    assert result is not None and result.session_id == "s" and result.turn == 3 and result.original == "real request"
    assert len(calls) == 1


def test_expand_for_turn_rejects_malformed_and_foreign_results(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    retrieval = _retrieval_module()
    agent = SimpleNamespace(session_id="s", _user_turn_count=1, model="m", platform="cli", _parent_session_id="")
    row = {"role": "user", "content": "request"}
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *_a, **_k: ["bad", {}, {"session_id": "other", "turn_id": "t", "query": "request x", "diagnostic": "ok"}])
    with caplog.at_level(logging.WARNING):
        assert retrieval.expand_for_turn(agent, current_row=row, original="request", turn_id="t", messages=[row], current_turn_user_idx=0, sidecar_possible=True, consumers=frozenset({"hook"})) is None
    assert sum("retrieval expansion result" in record.message for record in caplog.records) == 3


def test_memory_query_rewrite_default_resolves_to_dedicated_cerebras_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Behavior contract: with no user override, the rewrite task must NOT inherit the main model
    # ("auto"); it resolves to a dedicated fast route with its own key and a fallback entry.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("CEREBRAS_API_KEY", "fixture-cerebras")
    from hermes_cli import config as config_mod
    config_mod._LOAD_CONFIG_CACHE = {}
    config_mod._RAW_CONFIG_CACHE = {}
    from agent import auxiliary_client
    provider, model, base_url, api_key, _mode = auxiliary_client._resolve_task_provider_model(
        task="memory_query_rewrite"
    )
    assert provider == "custom" and model and model != "auto"
    assert base_url and "cerebras" in base_url
    assert api_key == "fixture-cerebras"
    task_config = auxiliary_client._get_auxiliary_task_config("memory_query_rewrite")
    assert task_config["timeout"] >= 10
    chain = task_config.get("fallback_chain")
    assert isinstance(chain, list) and chain and chain[0]["model"] != model
    # A user override still wins over the default pin.
    (home / "config.yaml").write_text("auxiliary:\n  memory_query_rewrite:\n    provider: custom\n    model: user-model\n    base_url: https://user.invalid/v1\n    api_key: k\n")
    config_mod._LOAD_CONFIG_CACHE = {}
    config_mod._RAW_CONFIG_CACHE = {}
    provider, model, base_url, _key, _mode = auxiliary_client._resolve_task_provider_model(task="memory_query_rewrite")
    assert (provider, model, base_url) == ("custom", "user-model", "https://user.invalid/v1")


def test_expand_for_turn_accepts_rewrite_only_query_and_rejects_blank(monkeypatch: pytest.MonkeyPatch) -> None:
    # The search string is the rewrite alone (no deictic original prefix); the original travels
    # separately on RetrievalQuery.original for consumers that need exact-text matching.
    retrieval = _retrieval_module()
    agent = SimpleNamespace(session_id="s", _user_turn_count=1, model="m", platform="cli", _parent_session_id="")
    row = {"role": "user", "content": "Which version did I pin it at?"}
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *_a, **_k: [{"session_id": "s", "turn_id": "t", "query": "DBHub pinned version", "diagnostic": "expanded"}])
    result = retrieval.expand_for_turn(agent, current_row=row, original=row["content"], turn_id="t", messages=[row], current_turn_user_idx=0, sidecar_possible=True, consumers=frozenset({"hook"}))
    assert result is not None and result.query == "DBHub pinned version" and result.original == row["content"]
    monkeypatch.setattr("hermes_cli.lifecycle.invoke_hook", lambda *_a, **_k: [{"session_id": "s", "turn_id": "t", "query": "   ", "diagnostic": "expanded"}])
    assert retrieval.expand_for_turn(agent, current_row=row, original=row["content"], turn_id="t", messages=[row], current_turn_user_idx=0, sidecar_possible=True, consumers=frozenset({"hook"})) is None


def test_eligible_consumers_requires_external_memory_or_available_skill_loader(monkeypatch: pytest.MonkeyPatch) -> None:
    retrieval = _retrieval_module()
    monkeypatch.setattr("hermes_cli.lifecycle.has_hook", lambda _name: True)
    builtin = SimpleNamespace(name="builtin")
    external = SimpleNamespace(name="honcho")
    assert retrieval.eligible_consumers(SimpleNamespace(_memory_manager=SimpleNamespace(providers=[builtin]), valid_tool_names=set())) == frozenset()
    assert retrieval.eligible_consumers(SimpleNamespace(_memory_manager=SimpleNamespace(providers=[external]), valid_tool_names={"skill_view"})) == frozenset({"memory", "hook"})


@pytest.mark.parametrize(
    ("enabled", "tools", "memory_provider", "expected_requests"),
    [
        (("hermes-query-expansion",), frozenset({"skill_view"}), "builtin", 0),
        (("hermes-query-expansion", "hermes-skill-resolver"), frozenset(), "builtin", 0),
        (("hermes-query-expansion",), frozenset(), "hermes-honcho-memory", 1),
        (("hermes-query-expansion", "hermes-skill-resolver"), frozenset({"skill_view"}), "builtin", 1),
    ],
    ids=("retrieval-alone", "skills-without-loader", "honcho", "skills-with-loader"),
)
def test_native_discovery_derives_retrieval_consumer_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: tuple[str, ...],
    tools: frozenset[str], memory_provider: str, expected_requests: int,
) -> None:
    """Actual plugin discovery and turn setup decide whether the auxiliary route is called."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from agent.memory_manager import MemoryManager
    from agent.memory_provider import MemoryProvider
    from hermes_cli import config as config_mod
    from hermes_cli import plugins as plugins_mod
    from hermes_cli.plugins import discover_plugins
    from plugins.memory import load_memory_provider

    home = tmp_path / "hermes"
    _install_retrieval_plugin(home)
    if "hermes-skill-resolver" in enabled:
        _install_plugin_package(
            home, "hermes-skill-resolver", ("plugin.yaml", "__init__.py", "semantic.py", "requirements.txt")
        )
    if memory_provider == "hermes-honcho-memory":
        _install_plugin_package(
            home,
            "hermes-honcho-memory",
            ("__init__.py", "config.py", "provider.py", "recall.py", "assembly.py", "query.py", "tool_schemas.py", "plugin.yaml", "requirements.txt"),
        )
    (home / "config.yaml").write_text(
        (home / "config.yaml").read_text().replace(
            "enabled: [hermes-query-expansion]", f"enabled: [{', '.join(enabled)}]"
        )
    )
    if memory_provider == "hermes-honcho-memory":
        with (home / "config.yaml").open("a") as config:
            config.write(
                "memory:\n  provider: hermes-honcho-memory\nhermes-honcho-memory:\n"
                "  workspace_id: hermes\n  base_url: https://honcho.invalid\n"
            )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    plugins_mod._reset_plugin_managers_for_tests()
    discover_plugins(force=True)

    auxiliary = _AuxiliaryWire([(200, '{"query":"resolved"}')])
    honcho_calls: list[str] = []

    def wire(transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        if request.url.host == "primary.invalid":
            return auxiliary.send(transport, request)
        assert request.url.host == "honcho.invalid"
        honcho_calls.append(request.url.path)
        if request.url.path.endswith("/workspaces"):
            result: object = {"id": "hermes", "created_at": "2026-09-08T00:00:00Z"}
        elif request.url.path.endswith("/search"):
            result = []
        elif request.url.path.endswith("/context"):
            result = {"id": "fixture", "peer_id": "fixture", "target_id": "fixture", "representation": "", "messages": [], "summary": None, "peer_representation": "", "peer_card": []}
        elif request.url.path.endswith("/chat"):
            result = {"content": None}
        elif request.url.path.endswith("/messages/list"):
            result = {"items": [], "total": 0, "page": 1, "size": 50, "pages": 1}
        else:
            raise AssertionError(f"unexpected Honcho path: {request.url.path}")
        return httpx.Response(200, request=request, json=result)

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", wire)
    token = set_secret_scope({"HONCHO_API_KEY": "fixture-only"})
    manager = MemoryManager()
    try:
        if memory_provider == "hermes-honcho-memory":
            provider = load_memory_provider("hermes-honcho-memory", register_skills=False)
            assert isinstance(provider, MemoryProvider)
            manager.add_provider(provider)
            manager.initialize_all(
                session_id="sess-1", profile_name="fixture", hermes_home=str(home), user_id="user",
                agent_identity="fixture",
            )
            assert manager.get_provider("hermes-honcho-memory") is provider
        else:
            # Native builtin memory is a MemoryStore, not a MemoryProvider. An empty
            # manager is therefore the actual builtin-only shape used by this seam.
            assert manager.providers == []

        agent = _chain_agent(manager, [])
        agent.valid_tool_names = set(tools)
        context = _run_chain(agent)
        assert len(auxiliary.calls) == expected_requests
        if expected_requests:
            body = auxiliary.calls[0]["body"]
            assert isinstance(body, dict)
            messages = body["messages"]
            assert isinstance(messages, list)
            assert json.loads(messages[-1]["content"])["current_intent"] == "retrieve this"
        if memory_provider == "hermes-honcho-memory":
            assert sum(path.endswith("/context") for path in honcho_calls) == 2
            assert any(path.endswith("/sessions/fixture/context") for path in honcho_calls)
            assert not any(path.endswith("/search") for path in honcho_calls)
    finally:
        manager.shutdown_all()
        reset_secret_scope(token)
        plugins_mod._reset_plugin_managers_for_tests()


def test_turn_context_dispatches_shared_query_to_pre_llm_and_memory(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.memory_manager import MemoryManager

    events: list[tuple[str, object]] = []
    memory = MemoryManager()
    memory.add_provider(_RecordingProvider(events))
    agent = _chain_agent(memory, events)

    def expand(**payload: object) -> dict[str, str]:
        assert agent._execution_thread_id is not None
        events.append(("expand", payload))
        return {
            "session_id": "sess-1",
            "turn_id": str(payload["turn_id"]),
            "query": "retrieve this\nresolved",
            "diagnostic": "expanded_first_turn",
        }

    def pre_llm(**payload: object) -> None:
        events.append(("pre-llm", payload))
        return None

    _install_chain_manager(monkeypatch, expand, pre_llm)
    context = _run_chain(agent)

    names = [name for name, _value in events]
    assert names == ["expand", "pre-llm", "memory-start", "prefetch"]
    expanded = dict(events[0][1])
    pre_payload = dict(events[1][1])
    turn_number, original, kwargs = events[2][1]
    query = pre_payload["retrieval_query"]
    assert expanded["turn"] == turn_number == 1
    assert original == "retrieve this"
    assert query is kwargs["retrieval_query"]
    assert query.session_id == agent.session_id
    assert query.turn_id == context.turn_id
    assert query.turn == 1 and query.original == original
    assert pre_payload["available_tools"] == frozenset({"skill_view"})
    assert pre_payload["is_user_turn"] is True


class _RecallProvider(_RecordingProvider):
    """Records what leaves the host and signals when recall is running."""

    def __init__(self, events: list[tuple[str, object]]) -> None:
        super().__init__(events)
        self.running = threading.Event()

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        self.events.append(("prefetch", (query, session_id)))
        self.running.set()
        return "MEMORY " + query


def _concurrent_turn(
    monkeypatch: pytest.MonkeyPatch, hooks: dict[str, object], beside: list[str], *, message: str = "retrieve this",
    prepare=None,
):
    """One real turn build with one ``pre_llm_call`` hook per named plugin, in the given order."""
    import hermes_cli.config as config_mod
    import hermes_cli.plugins as plugins
    from agent.memory_manager import MemoryManager
    from hermes_cli.plugins import PluginContext, PluginManager
    from hermes_cli.plugins_manifest import PluginManifest
    from tests.agent.test_turn_context import _build

    events: list[tuple[str, object]] = []
    provider = _RecallProvider(events)
    memory = MemoryManager()
    memory.add_provider(provider)
    agent = _chain_agent(memory, events)
    plugins._reset_plugin_managers_for_tests()
    manager = PluginManager()
    PluginContext(PluginManifest(name="expander", source="user"), manager).register_hook(
        "expand_retrieval_query", lambda **payload: {
            "session_id": "sess-1", "turn_id": str(payload["turn_id"]), "query": "resolved", "diagnostic": "expanded"})
    for name, hook in hooks.items():
        PluginContext(PluginManifest(name=name, source="user"), manager).register_hook(
            "pre_llm_call", lambda _hook=hook, **_payload: _hook(events, provider))
    monkeypatch.setattr(plugins, "_plugin_managers_by_home", {})
    monkeypatch.setattr(plugins, "_plugin_manager", manager)
    monkeypatch.setattr(config_mod, "read_raw_config_readonly",
                        lambda: {"memory": {"prefetch_alongside_hooks": beside}})
    if prepare is not None:
        prepare(agent, provider)
    context = _build(agent, user_message=message, ra=lambda: types.SimpleNamespace(
        _set_interrupt=lambda _value, _thread_id, **_kwargs: None))
    return context, [name for name, _value in events]


def _guard(events, _provider):
    events.append(("guard", None))


def _slow(events, provider):
    """Returns only once recall runs, so a serial order fails the assertion instead of the clock."""
    events.append(("slow", provider.running.wait(5)))
    return {"context": "SKILLS"}


def test_recall_runs_beside_the_named_last_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    context, names = _concurrent_turn(monkeypatch, {"guard": _guard, "slow": _slow}, ["slow"])
    assert names == ["guard", "memory-start", "prefetch", "slow"]
    assert context.ext_prefetch_cache == "MEMORY retrieve this"
    assert context.plugin_user_context == "SKILLS"


@pytest.mark.parametrize("beside", [[], ["guard"], ["other"], "slow", None])
def test_recall_waits_for_every_hook_unless_the_last_ones_are_named(
    monkeypatch: pytest.MonkeyPatch, beside,
) -> None:
    context, names = _concurrent_turn(
        monkeypatch, {"guard": _guard, "slow": lambda events, _p: events.append(("slow", None))}, beside)
    assert names == ["guard", "slow", "memory-start", "prefetch"]
    assert context.ext_prefetch_cache == "MEMORY retrieve this"


def test_a_vetoed_message_never_reaches_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    def veto(events, _provider):
        events.append(("veto", None))
        return {"action": "block", "message": "withheld"}

    context, names = _concurrent_turn(
        monkeypatch, {"veto": veto, "slow": lambda events, _p: events.append(("slow", None))}, ["slow"])
    assert names == ["veto", "slow"]
    assert context.plugin_block_message == "withheld" and context.ext_prefetch_cache == ""


def test_a_named_plugin_that_blocks_ends_the_turn_and_is_reported(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture,
) -> None:
    def veto(events, provider):
        assert provider.running.wait(5)
        return {"action": "block", "message": "withheld"}

    with caplog.at_level(logging.WARNING):
        context, _names = _concurrent_turn(monkeypatch, {"veto": veto}, ["veto"])
    assert context.plugin_block_message == "withheld" and context.ext_prefetch_cache == ""
    assert "prefetch_alongside_hooks blocked a message" in caplog.text


def test_recall_runs_again_after_turn_start_compaction(monkeypatch: pytest.MonkeyPatch) -> None:
    import agent.turn_context_compaction as compaction_mod

    real = compaction_mod.run_turn_start_compaction

    def compacting(agent, **kwargs):
        outcome = real(agent, **kwargs)
        agent.session_id = "sess-2"
        outcome.compressed = True
        return outcome

    monkeypatch.setattr(compaction_mod, "run_turn_start_compaction", compacting)
    _context, names = _concurrent_turn(monkeypatch, {"slow": _slow}, ["slow"])
    assert names == ["memory-start", "prefetch", "slow", "memory-start", "prefetch"]


def test_recall_falls_back_when_its_thread_cannot_start(monkeypatch: pytest.MonkeyPatch) -> None:
    class Refusing:
        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(_retrieval_module(), "spawn_context_thread", lambda *_args, **_kwargs: Refusing())
    context, names = _concurrent_turn(
        monkeypatch, {"slow": lambda events, _p: events.append(("slow", None))}, ["slow"])
    assert names == ["slow", "memory-start", "prefetch"]
    assert context.ext_prefetch_cache == "MEMORY retrieve this"


def test_recall_indicator_is_shown_once(monkeypatch: pytest.MonkeyPatch) -> None:
    shown: list[tuple[str, int]] = []

    def prepare(agent, _provider):
        agent._memory_manager.describe_recall = lambda: "recalled"
        agent._emit_status = lambda message: shown.append((message, threading.get_ident()))

    _concurrent_turn(monkeypatch, {"slow": _slow}, ["slow"], prepare=prepare)
    assert shown == [("recalled", threading.get_ident())]


def test_turn_context_without_expansion_keeps_native_narrow_memory_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.memory_manager import MemoryManager

    events: list[tuple[str, object]] = []
    memory = MemoryManager()
    memory.add_provider(_RecordingProvider(events))
    memory.add_provider(_NarrowRecordingProvider(events))
    agent = _chain_agent(memory, events)
    payloads: list[dict[str, object]] = []
    _install_chain_manager(monkeypatch, None, lambda **payload: payloads.append(payload))

    _run_chain(agent)

    assert payloads and payloads[0]["is_user_turn"] is True
    assert payloads[0]["retrieval_query"] is None
    assert [name for name, _value in events] == [
        "memory-start", "narrow-start", "prefetch", "prefetch"
    ]
    # Exact native kwargs include model, author metadata, and the previous ask.
    # Equality still proves that no retrieval_query reaches memory without expansion.
    assert events[0][1][2] == {
        "model": "test/model",
        "author_id": None,
        "author_name": None,
        "author_is_bot": False,
        "previous_message": "",
    }
    assert events[1][1] == (1, "retrieve this")


def test_notification_turn_skips_expansion_but_keeps_native_memory_calls(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.memory_manager import MemoryManager

    events: list[tuple[str, object]] = []
    memory = MemoryManager()
    memory.add_provider(_RecordingProvider(events))
    agent = _chain_agent(memory, events)
    payloads: list[dict[str, object]] = []

    def expand(**payload: object) -> dict[str, str]:
        events.append(("expand", payload))
        return {
            "session_id": "sess-1", "turn_id": str(payload["turn_id"]),
            "query": "retrieve this\nresolved", "diagnostic": "expanded",
        }

    _install_chain_manager(monkeypatch, expand, lambda **payload: payloads.append(payload))
    _run_chain(agent, display_kind="notification")

    assert payloads and payloads[0]["is_user_turn"] is False
    assert payloads[0]["retrieval_query"] is None
    assert [name for name, _value in events] == ["memory-start", "prefetch"]
    assert events[0][1][1] == "retrieve this"


def test_expansion_timeout_suppresses_next_turn_and_never_publishes_late_result(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    from agent.memory_manager import MemoryManager

    events: list[tuple[str, object]] = []
    entered = threading.Event()
    release = threading.Event()
    starts = 0
    starts_lock = threading.Lock()
    owned_threads: list[threading.Thread] = []
    _set_hook_timeout(monkeypatch, 0.2)
    memory = MemoryManager()
    memory.add_provider(_RecordingProvider(events))
    agent = _chain_agent(memory, events)
    pre_llm: list[dict[str, object]] = []

    def expand(**payload: object) -> dict[str, str]:
        nonlocal starts
        with starts_lock:
            starts += 1
            owned_threads.append(threading.current_thread())
        entered.set()
        assert release.wait(timeout=5)
        return {
            "session_id": "sess-1", "turn_id": str(payload["turn_id"]),
            "query": "retrieve this\nlate", "diagnostic": "expanded",
        }

    _install_chain_manager(monkeypatch, expand, lambda **payload: pre_llm.append(payload))
    try:
        _run_chain(agent)
        assert entered.is_set()
        _run_chain(agent)
        release.set()
        for thread in owned_threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        _run_chain(agent)
        with starts_lock:
            assert starts == 1
        assert any("skipped after previous timeout" in record.message for record in caplog.records)
        assert len(pre_llm) == 3
        assert [payload["retrieval_query"] for payload in pre_llm] == [None, None, None]
        assert [name for name, _value in events] == [
            "memory-start", "prefetch", "memory-start", "prefetch", "memory-start", "prefetch"
        ]
    finally:
        release.set()
        for thread in owned_threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert [payload["retrieval_query"] for payload in pre_llm] == [None, None, None]


def test_concurrent_sessions_keep_turn_local_retrieval_identity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Both concurrent sessions are admitted and each keeps its own turn-local query.

    The approved unit is one query per eligible human turn, and ``turn_id`` is
    session-qualified, so two sessions can never collide on the dispatch gate: the
    second session's turn is entitled to its own expansion rather than being starved
    by the first.  The fallback to the original query is retained, but it is now
    reached through a real bounded-timeout failure instead of a cross-session
    collision, which is the only way the approved outcome ever promised to reach it.
    """
    from agent.memory_manager import MemoryManager

    received: list[tuple[str, dict[str, object]]] = []
    memory_received: list[tuple[str, int, str, object]] = []
    lock = threading.Lock()
    entered = threading.Event()
    release = threading.Event()
    stalled = threading.Event()
    stall_release = threading.Event()
    starts = 0
    owned_threads: list[threading.Thread] = []
    contexts: dict[str, object] = {}
    event_rows: dict[str, list[tuple[str, object]]] = {}
    errors: list[BaseException] = []

    def expand(**payload: object) -> dict[str, str]:
        nonlocal starts
        with lock:
            starts += 1
            owned_threads.append(threading.current_thread())
        if payload["session_id"] == "session-a":
            entered.set()
            assert release.wait(timeout=5)
        if payload["session_id"] == "session-c":
            stalled.set()
            assert stall_release.wait(timeout=5)
        session_id = str(payload["session_id"])
        turn_id = str(payload["turn_id"])
        message = str(payload["user_message"])
        return {
            "session_id": session_id,
            "turn_id": turn_id,
            "query": message + "\nresolved",
            "diagnostic": "expanded",
        }

    def pre_llm(**payload: object) -> None:
        with lock:
            received.append((str(payload["session_id"]), payload))
        return None

    _install_chain_manager(monkeypatch, expand, pre_llm)

    def run(session_id: str, message: str, key: str) -> None:
        try:
            events: list[tuple[str, object]] = []
            event_rows[key] = events
            memory = MemoryManager()
            memory.add_provider(_RecordingProvider(events))
            agent = _chain_agent(memory, events)
            agent.session_id = session_id
            from tests.agent.test_turn_context import _build
            contexts[key] = _build(
                agent,
                user_message=message,
                ra=lambda: types.SimpleNamespace(_set_interrupt=lambda *_a, **_k: None),
            )
            for name, value in events:
                if name == "memory-start":
                    turn, original, kwargs = value
                    memory_received.append((session_id, turn, original, kwargs.get("retrieval_query")))
        except BaseException as error:
            errors.append(error)

    first = threading.Thread(target=run, args=("session-a", "alpha", "a"))
    second = threading.Thread(target=run, args=("session-b", "beta", "b"))
    try:
        first.start()
        assert entered.wait(timeout=5)
        second.start()
        second.join(timeout=5)
        assert not second.is_alive()
        # session-a is still inside its expansion here, so this is the reversal the
        # old ``starts == 1`` encoded: the second session's turn is ADMITTED, not
        # suppressed, and it completes without waiting for the first.
        with lock:
            assert starts == 2
    finally:
        release.set()
        for thread in (first, second):
            if thread.ident is not None:
                thread.join(timeout=5)
                assert not thread.is_alive()
        for thread in owned_threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
    assert not errors
    with lock:
        first_payload = next(payload for session, payload in received if session == "session-a")
        second_payload = next(payload for session, payload in received if session == "session-b")
    first_memory = next(row for row in memory_received if row[0] == "session-a")
    first_query = first_payload["retrieval_query"]
    assert first_query is first_memory[3]
    assert first_query.session_id == "session-a"
    assert first_query.turn_id == contexts["a"].turn_id
    assert first_query.turn == first_memory[1] == 1
    assert first_query.original == first_memory[2] == "alpha"

    # The property this test is named for, finally provable: with both sessions
    # admitted, session-b's value carries session-b's own identity end to end.  The
    # old test could only assert ``None`` here, which proved nothing about identity.
    second_memory = next(row for row in memory_received if row[0] == "session-b")
    second_start = next(value for name, value in event_rows["b"] if name == "memory-start")
    second_query = second_payload["retrieval_query"]
    assert second_query is second_memory[3] is second_start[2]["retrieval_query"]
    assert second_query.session_id == "session-b"
    assert second_query.turn_id == contexts["b"].turn_id
    assert second_query.turn == second_memory[1] == second_start[0] == 1
    assert second_query.original == second_memory[2] == second_start[1] == "beta"
    # No contamination across the two turns that ran at once.
    assert second_query is not first_query
    assert first_query.turn_id != second_query.turn_id

    later_events: list[tuple[str, object]] = []
    later_memory = MemoryManager()
    later_memory.add_provider(_RecordingProvider(later_events))
    later_agent = _chain_agent(later_memory, later_events)
    later_agent.session_id = "session-b"
    from tests.agent.test_turn_context import _build
    later_context = _build(
        later_agent,
        user_message="beta later",
        ra=lambda: types.SimpleNamespace(_set_interrupt=lambda *_a, **_k: None),
    )
    with lock:
        later_payload = next(
            payload for session, payload in received
            if session == "session-b" and payload["user_message"] == "beta later"
        )
    later_start = next(value for name, value in later_events if name == "memory-start")
    later_query = later_payload["retrieval_query"]
    assert later_query is later_start[2]["retrieval_query"]
    assert later_query.session_id == "session-b" and later_query.turn_id == later_context.turn_id
    assert later_query.turn == later_start[0] == 1
    assert later_query.original == later_start[1] == "beta later"

    # Retained fallback protection, reached through the failure the approved outcome
    # actually names.  ``expand_retrieval_query`` is in _HOOK_TIMEOUT_BOUNDED_HOOKS —
    # the one dispatch property the ``retrieval`` fence owns — so an expansion that
    # cannot finish inside the bound is abandoned and the consumer proceeds on the
    # original query with the narrow native memory call.
    _set_hook_timeout(monkeypatch, 0.2)
    stalled_events: list[tuple[str, object]] = []
    stalled_memory = MemoryManager()
    stalled_memory.add_provider(_RecordingProvider(stalled_events))
    stalled_agent = _chain_agent(stalled_memory, stalled_events)
    stalled_agent.session_id = "session-c"
    try:
        _build(
            stalled_agent,
            user_message="gamma",
            ra=lambda: types.SimpleNamespace(_set_interrupt=lambda *_a, **_k: None),
        )
        assert stalled.wait(timeout=5)
        with lock:
            stalled_payload = next(
                payload for session, payload in received if session == "session-c")
        assert stalled_payload["retrieval_query"] is None
        stalled_start = next(value for name, value in stalled_events if name == "memory-start")
        # Exact native kwargs preserve model, author metadata, and the previous ask
        # while proving that the timed-out expansion omits retrieval_query entirely.
        assert stalled_start == (
            1, "gamma", {"model": "test/model", "author_id": None,
                         "author_name": None, "author_is_bot": False, "previous_message": ""},
        )
    finally:
        stall_release.set()
        for thread in owned_threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
    # One worker per admitted expansion and nothing left running: the abandoned
    # worker was never duplicated, and it joined once its stall was released.
    with lock:
        assert starts == len(owned_threads) == 4


def test_interrupt_binding_preserves_pending_and_routes_blocked_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.memory_manager import MemoryManager
    from tools.context import is_interrupted, is_thread_interrupted

    events: list[tuple[str, object]] = []
    memory = MemoryManager()
    memory.add_provider(_RecordingProvider(events))
    agent = _InterruptingChainAgent(memory, events)
    first_entered = threading.Event()
    second_entered = threading.Event()
    release = threading.Event()
    observed: list[bool] = []

    call_count = 0

    def expand(**payload: object) -> dict[str, str]:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            first_entered.set()
        else:
            second_entered.set()
            assert release.wait(timeout=5)
        observed.append(is_interrupted())
        return {"session_id": str(payload["session_id"]), "turn_id": str(payload["turn_id"]), "query": str(payload["user_message"]) + "\nresolved", "diagnostic": "expanded"}

    _install_chain_manager(monkeypatch, expand, lambda **_payload: None)
    agent._interrupt_requested = True
    from tools import context as interrupt
    _run_chain(agent, ra=lambda: types.SimpleNamespace(_set_interrupt=interrupt.set_interrupt))
    assert first_entered.is_set()
    first_thread = agent._execution_thread_id
    assert first_thread is not None and is_thread_interrupted(first_thread)
    agent._interrupt_requested = False
    errors: list[BaseException] = []

    def run() -> None:
        try:
            _run_chain(agent, ra=lambda: types.SimpleNamespace(_set_interrupt=interrupt.set_interrupt))
        except BaseException as error:
            errors.append(error)

    worker = threading.Thread(target=run)
    try:
        worker.start()
        assert second_entered.wait(timeout=5)
        second_thread = agent._execution_thread_id
        assert second_thread == worker.ident and second_thread != first_thread
        assert agent.interrupt()
        assert is_thread_interrupted(second_thread)
        release.set()
    finally:
        release.set()
        worker.join(timeout=5)
        assert not worker.is_alive()
    assert not errors
    # The native hook runs on its own bounded worker. Interrupt routing targets the
    # conversation execution thread, not that worker; the agent state remains set.
    assert observed == [False, False]
    assert agent._interrupt_requested is True


def test_narrow_pre_llm_callback_receives_only_declared_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.memory_manager import MemoryManager

    memory = MemoryManager()
    memory.add_provider(_RecordingProvider([]))
    agent = _chain_agent(memory, [])
    received: list[str] = []

    def pre_llm(user_message: str) -> None:
        received.append(user_message)
        return None

    _install_chain_manager(monkeypatch, None, pre_llm)
    _run_chain(agent)
    assert received == ["retrieve this"]


def test_turn_context_projects_composite_handoff_but_rejects_pure_summary_and_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.context_compressor import (
        COMPRESSED_SUMMARY_HAS_USER_TURN_KEY,
        COMPRESSED_SUMMARY_METADATA_KEY,
        HISTORICAL_TASK_HEADING,
        SUMMARY_PREFIX,
        _SUMMARY_END_MARKER,
    )
    from agent.memory_manager import MemoryManager
    from tests.agent.test_turn_context import _build

    summary = (
        f"{SUMMARY_PREFIX}\n{HISTORICAL_TASK_HEADING}\n"
        f"User asked: 'old task'\n\n{_SUMMARY_END_MARKER}"
    )
    carrier = {
        "role": "user",
        "content": summary + "\n\nREAL ASK",
        COMPRESSED_SUMMARY_METADATA_KEY: True,
        COMPRESSED_SUMMARY_HAS_USER_TURN_KEY: True,
        "api_content": "must not project",
    }
    payloads: list[dict[str, object]] = []
    _install_chain_manager(monkeypatch, None, lambda **payload: payloads.append(payload))
    agent = _chain_agent(MemoryManager(), [])
    _build(agent, user_message="native original", conversation_history=[carrier])
    assert payloads[-1]["is_user_turn"] is True
    projection = _retrieval_module().human_view(carrier)
    assert projection is not None and projection["content"] == "REAL ASK"
    assert "api_content" not in projection

    for row in (
        {"role": "user", "content": summary, COMPRESSED_SUMMARY_METADATA_KEY: True},
        {"role": "user", "content": "notice", "display_kind": "notification"},
    ):
        assert _retrieval_module().human_view(row) is None


def test_turn_context_resumed_summary_history_is_unavailable_to_expansion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.context_compressor import COMPRESSED_SUMMARY_METADATA_KEY, SUMMARY_PREFIX
    from agent.memory_manager import MemoryManager
    from tests.agent.test_turn_context import _build

    seen: list[dict[str, object]] = []

    def expand(**payload: object) -> dict[str, str]:
        seen.append(payload)
        return {
            "session_id": str(payload["session_id"]), "turn_id": str(payload["turn_id"]),
            "query": str(payload["user_message"]) + "\nresolved", "diagnostic": "expanded",
        }

    _install_chain_manager(monkeypatch, expand, lambda **_payload: None)
    summary = {"role": "user", "content": SUMMARY_PREFIX + "\nold", COMPRESSED_SUMMARY_METADATA_KEY: True}
    memory = MemoryManager()
    memory.add_provider(_RecordingProvider([]))
    _build(_chain_agent(memory, []), user_message="resume", conversation_history=[summary])
    assert seen[-1]["authored_history"] == []
    assert seen[-1]["history_status"] == "unavailable"


@pytest.mark.parametrize("provider,api_mode,has_sidecar", [
    ("moa", "chat_completions", True),
    ("openrouter", "codex_app_server", False),
])
def test_turn_context_expands_only_when_sidecar_is_available(
    monkeypatch: pytest.MonkeyPatch, provider: str, api_mode: str, has_sidecar: bool,
) -> None:
    from agent.memory_manager import MemoryManager
    from tests.agent.test_turn_context import _build

    calls: list[str] = []
    payloads: list[dict[str, object]] = []

    def expand(**payload: object) -> dict[str, object]:
        calls.append(str(payload["user_message"]))
        return {"session_id": payload["session_id"], "turn_id": payload["turn_id"],
                "query": "resolved", "diagnostic": "expanded"}

    def pre_llm(**payload: object) -> str:
        payloads.append(payload)
        return "context to inject"

    _install_chain_manager(monkeypatch, expand, pre_llm)
    events: list[tuple[str, object]] = []
    memory = MemoryManager()
    memory.add_provider(_RecordingProvider(events))
    agent = _chain_agent(memory, events)
    agent.provider = provider
    agent.api_mode = api_mode
    context = _build(agent, user_message="substantive")
    current = context.messages[context.current_turn_user_idx]
    if has_sidecar:
        from agent.retrieval_query import RetrievalQuery

        assert calls == ["substantive"]
        query = payloads[-1]["retrieval_query"]
        assert isinstance(query, RetrievalQuery) and query.query == "resolved"
        assert "context to inject" in current["api_content"]
    else:
        assert not calls and payloads[-1]["retrieval_query"] is None
        assert "api_content" not in current
    assert [name for name, _value in events] == ["memory-start", "prefetch"]


def test_one_expansion_feeds_honcho_recall_and_skill_recommendations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fork_inputs,
) -> None:
    """Exercise the complete native turn path; only provider boundaries are fake."""
    from agent.secret_scope import reset_secret_scope, set_secret_scope
    from hermes_cli import config as config_mod
    from hermes_cli import plugins as plugins_mod
    from hermes_state import SessionDB
    from run_agent import AIAgent

    # A default-home boundary keeps nested runner scratch from inheriting the
    # operator's named profile while SessionDB stamps these fixtures as default.
    home = tmp_path / ".hermes"
    external = Path(os.environ["HERMES_FORK_PLUGINS_ROOT"])
    packages = {
        "hermes-query-expansion": ("__init__.py", "expansion.py", "history.py", "plugin.yaml", "requirements.txt", "README.md"),
        "hermes-skill-resolver": ("__init__.py", "semantic.py", "plugin.yaml", "requirements.txt"),
        "hermes-honcho-memory": ("__init__.py", "provider.py", "recall.py", "assembly.py", "query.py", "tool_schemas.py", "config.py", "plugin.yaml", "requirements.txt", "README.md"),
    }
    for package, names in packages.items():
        destination = home / "plugins" / package
        destination.mkdir(parents=True)
        for name in names:
            shutil.copyfile(external / package / name, destination / name)
    skill = home / "skills" / "fixture"
    skill.mkdir(parents=True)
    (skill / "SKILL.md").write_text(
        "---\nname: fixture\ndescription: Build fixtures\ntriggers: [construct]\n---\nBUILD BODY\n"
    )
    (skill / "references").mkdir()
    (skill / "references" / "fixture.md").write_text("REFERENCE_BODY_SENTINEL build\n")
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [hermes-query-expansion, hermes-skill-resolver]\n"
        "memory:\n  provider: hermes-honcho-memory\n"
        "hermes-honcho-memory:\n  workspace_id: hermes\n  base_url: https://honcho.invalid\n"
        "auxiliary:\n  transient_retries: 0\n  memory_query_rewrite:\n"
        "    provider: custom\n    model: rewrite-model\n    base_url: https://primary.invalid/v1\n"
        "    api_key: fixture-primary\n    timeout: 0.5\n"
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("VOYAGE_AI_API_KEY", "fixture-only")
    monkeypatch.setattr(config_mod, "_LOAD_CONFIG_CACHE", {})
    monkeypatch.setattr(config_mod, "_RAW_CONFIG_CACHE", {})
    plugins_mod._reset_plugin_managers_for_tests()

    assert fork_inputs is not None
    events: list[dict[str, object]] = []
    expansion_payloads: list[dict[str, object]] = []
    voyage_requests: list[dict[str, object]] = []
    honcho_queries: list[tuple[str, str]] = []

    def event(kind: str, **details: object) -> None:
        events.append({"kind": kind, **deepcopy(details)})

    def wire(_transport: httpx.HTTPTransport, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else {}
        host, path = request.url.host, request.url.path
        if host == "primary.invalid":
            assert isinstance(body, dict)
            payload = json.loads(body["messages"][-1]["content"])
            expansion_payloads.append(payload)
            original = payload["current_intent"]
            event("expansion", original=original, payload=payload)
            return httpx.Response(200, request=request, json={
                "id": "rewrite", "object": "chat.completion", "created": 0, "model": "rewrite-model",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": json.dumps({"query": "project-ALPHA resolved " + original})}, "finish_reason": "stop"}],
            })
        if host == "api.voyageai.com":
            assert isinstance(body, dict)
            inputs = body["input"]
            assert isinstance(inputs, list)
            voyage_requests.append(deepcopy(body))
            event("voyage", input_type=body.get("input_type"), inputs=inputs)
            return httpx.Response(200, request=request, json={"data": [
                {"index": index, "embedding": [1.0, 0.0, 0.0, 0.0]}
                for index, _text in enumerate(inputs)
            ]})
        if host == "honcho.invalid":
            assert isinstance(body, dict)
            if path.endswith("/workspaces"):
                result: object = {"id": "hermes", "created_at": "2026-09-08T00:00:00Z"}
            elif path.endswith("/sessions"):
                result = {"id": body["id"], "is_active": True, "workspace_id": "hermes", "created_at": "2026-09-08T00:00:00Z"}
            elif path.endswith("/search"):
                query = body["query"]
                honcho_queries.append(("search", query)); event("honcho-search", query=query)
                result = []
            elif path.endswith("/context"):
                query = request.url.params["search_query"]
                source = "project" if "/sessions/" in path else "peer"
                honcho_queries.append((source, query)); event("honcho-context", source=source, query=query)
                result = {"id": path.split("/")[-2], "peer_id": path.split("/")[-2], "target_id": path.split("/")[-2], "representation": "peer memory for " + query, "messages": [], "summary": None, "peer_representation": "project memory for " + query, "peer_card": []}
            elif path.endswith("/chat"):
                query = body["query"]
                honcho_queries.append(("synthesis", query)); event("honcho-chat", query=query)
                result = {"content": "synthesis for " + query}
            elif path.endswith("/messages/list"):
                result = {"items": [], "total": 0, "page": 1, "size": 50, "pages": 1}
            elif path.endswith("/card"):
                result = {"peer_card": []}
            elif path.endswith("/messages"):
                result = []
            else:
                raise AssertionError(f"unexpected Honcho request: {path}")
            return httpx.Response(200, request=request, json=result)
        raise AssertionError(f"unexpected HTTP host: {host}")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", wire)
    token = set_secret_scope({"HONCHO_API_KEY": "fixture-only"})
    requests: list[dict[str, object]] = []

    def create(**kwargs: object) -> object:
        snapshot = deepcopy(kwargs)
        requests.append(snapshot)
        event("main", request=snapshot)
        return SimpleNamespace(choices=[SimpleNamespace(
            message=SimpleNamespace(role="assistant", content="acknowledged", tool_calls=[]),
            finish_reason="stop",
        )], usage=SimpleNamespace(total_tokens=1))

    session_db = SessionDB(db_path=home / "state.db")
    session_db.create_session("prior-planning", source="cli")
    session_db.append_message("prior-planning", "user", "Decision for project.ALPHA: offline fixtures only, not live inference.", timestamp=1_700_000_000)
    session_db.append_message("prior-planning", "assistant", "Keep project-ALPHA evaluation offline.", timestamp=1_700_000_001)
    session_db.end_session("prior-planning", "completed")
    session_db.create_session(session_id="conversation", source="cli")
    session_db.set_session_title("conversation", "project.ALPHA fixture evaluation")
    agent = AIAgent(
        api_key="fixture-main", base_url="https://main.invalid/v1", provider="openai-compat",
        model="fixture-main", max_iterations=2, quiet_mode=True, skip_context_files=True,
        enabled_toolsets=["memory", "skills", "hermes-skill-resolver"], session_id="conversation",
        platform="cli", session_db=session_db,
    )
    main_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(agent, "_create_request_openai_client", lambda **_kwargs: main_client)
    monkeypatch.setattr(agent, "_close_request_openai_client", lambda *_args, **_kwargs: None)
    agent._disable_streaming = True
    agent._gateway_turn_context_notes = "[gateway note] deliver once"
    # Turns serve the snapshot hermes-skill-resolver's background worker publishes and never build one
    # themselves; make sure it is published before the first turn. The worker's own startup
    # refresh may run concurrently and supersede a tick ("obsolete"), so tick until current.
    [skills_worker] = [
        worker for module in list(sys.modules.values())
        if isinstance(workers := getattr(module, "_REFRESHERS", None), list)
        for worker in workers
        if Path(worker.home) == home and not worker.stop.is_set()
    ]
    for _attempt in range(20):
        if skills_worker.tick() in {"refreshed", "ready"}:
            break
    else:
        raise AssertionError("hermes-skill-resolver never published a snapshot")
    try:
        first = "construct project-ALPHA build fixture"
        second = "use that project-ALPHA fixture followup"
        notification = "project-ALPHA internal notification"
        before_voyage = len(voyage_requests)
        before_honcho = len(honcho_queries)
        result1 = agent.run_conversation(first, conversation_history=[], task_id="turn-1")
        turn1_voyage = voyage_requests[before_voyage:]
        turn1_honcho = honcho_queries[before_honcho:]
        turn1_request = deepcopy(requests[-1])
        turn1_assistant = {
            "role": result1["messages"][-1]["role"],
            "content": result1["messages"][-1]["content"],
        }
        before_voyage, before_honcho = len(voyage_requests), len(honcho_queries)
        result2 = agent.run_conversation(second, conversation_history=result1["messages"], task_id="turn-2")
        turn2_voyage = voyage_requests[before_voyage:]
        turn2_honcho = honcho_queries[before_honcho:]
        turn2_request = deepcopy(requests[-1])
        assert requests[0] == turn1_request
        assert {key: turn2_request["messages"][2][key] for key in turn1_assistant} == turn1_assistant
        before_voyage, before_honcho = len(voyage_requests), len(honcho_queries)
        result3 = agent.run_conversation("ok", conversation_history=result2["messages"], task_id="turn-3")
        turn3_voyage = voyage_requests[before_voyage:]
        turn3_honcho = honcho_queries[before_honcho:]
        turn3_request = deepcopy(requests[-1])
        assert requests[0] == turn1_request
        assert {key: turn3_request["messages"][2][key] for key in turn1_assistant} == turn1_assistant
        before_voyage, before_honcho = len(voyage_requests), len(honcho_queries)
        result4 = agent.run_conversation(notification, conversation_history=result3["messages"], task_id="turn-4", persist_user_display_kind="notification")
        turn4_voyage = voyage_requests[before_voyage:]
        turn4_honcho = honcho_queries[before_honcho:]
        turn4_request = deepcopy(requests[-1])
        assert requests[0] == turn1_request
        assert {key: turn4_request["messages"][2][key] for key in turn1_assistant} == turn1_assistant
    finally:
        if agent._memory_manager is not None:
            agent._memory_manager.shutdown_all()
        session_db.close()
        reset_secret_scope(token)

    assert len(expansion_payloads) == 2
    assert expansion_payloads[0]["current_intent"] == first
    assert expansion_payloads[0]["completed_history"] == []
    planning = expansion_payloads[0]["planning_evidence"]
    assert planning["status"] == "ready"
    assert "offline fixtures only, not live inference" in json.dumps(planning)
    assert any(hit["session_id"] == "prior-planning" for hit in planning["hits"])
    assert expansion_payloads[1]["current_intent"] == second
    assert expansion_payloads[1]["completed_history"] == [{"user": first, "assistant": "acknowledged"}]
    assert all("<memory-context>" not in json.dumps(payload) for payload in expansion_payloads)
    assert all("relevant_skills" not in json.dumps(payload) for payload in expansion_payloads)

    expanded = ["project-ALPHA resolved " + first, "project-ALPHA resolved " + second]
    assert [body.get("input_type") for body in voyage_requests] == [None] * len(voyage_requests)
    assert [body["input"] for body in turn1_voyage if body["input"] == [expanded[0]]] == [[expanded[0]]]
    assert [body["input"] for body in turn2_voyage] == [[expanded[1]]]
    # Approval context belongs to skill retrieval, not the shared expansion or Honcho.
    assert [body["input"] for body in turn3_voyage] == [["acknowledged\nok"]]
    assert turn4_voyage == []
    assert sorted(turn1_honcho) == [("peer", expanded[0]), ("project", expanded[0])]
    assert sorted(turn2_honcho) == [("peer", expanded[1]), ("project", expanded[1])]
    assert turn3_honcho == []
    assert sorted(turn4_honcho) == [("peer", notification), ("project", notification)]
    assert len(requests) == 4
    systems = [[row for row in request["messages"] if row["role"] in {"system", "developer"}] for request in requests]
    assert systems == [systems[0]] * 4
    assert all("[gateway note] deliver once" not in json.dumps(rows) for rows in systems)
    sent = [[row for row in request["messages"] if row["role"] == "user"] for request in requests]
    assert "[gateway note] deliver once" in sent[0][-1]["content"]
    assert all("[gateway note] deliver once" not in rows[-1]["content"] for rows in sent[1:])
    for rows, original, query in zip(sent[:2], (first, second), expanded):
        assert original in rows[-1]["content"]
        assert "project memory for " + query in rows[-1]["content"]
        assert "peer memory for " + query in rows[-1]["content"]
        assert "synthesis for " + query not in rows[-1]["content"]
        assert "<memory-context>" in rows[-1]["content"] and "<relevant_skills>" in rows[-1]["content"]
        assert "BUILD BODY" not in rows[-1]["content"] and "REFERENCE_BODY_SENTINEL" not in rows[-1]["content"]
    assert sent[1][0] == sent[0][0]
    assert "<memory-context>" not in sent[2][-1]["content"]
    assert "<relevant_skills>" in sent[2][-1]["content"]
    assert "fixture" in sent[2][-1]["content"]
    assert "BUILD BODY" not in sent[2][-1]["content"]
    assert "REFERENCE_BODY_SENTINEL" not in sent[2][-1]["content"]
    assert "<relevant_skills>" not in sent[3][-1]["content"] and "expansion_absent" in sent[3][-1]["content"]
    assert result4["messages"][-2]["display_kind"] == "notification"
    assert turn2_request["messages"][1] == turn1_request["messages"][1]
    assert {key: turn2_request["messages"][2][key] for key in turn1_assistant} == turn1_assistant
    (fork_inputs["receipts"] / "real-conversation-events.json").write_text(
        json.dumps({"events": events, "voyage_requests": voyage_requests, "main_requests": requests}, indent=2, sort_keys=True)
    )
