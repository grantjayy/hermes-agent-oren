# FORK-FILE code-mode-bridge
"""The shared harness of ``test_code_mode_bridge.py``: the probe tools, the neutral context-engine and
memory-provider doubles, the fixtures that build real sessions on them, the host-side doubles (desktop
window, host wait, catalog installer), and the helpers that drive one tool call or cell through the
agent's real executor and read saved history back. The scenarios, expected values and every test stay
in the test module, which binds these fixtures by name so that they serve that module alone.
"""

import json
import threading
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

# Load the tool registry before tools.code_kernel: importing the kernel first enters a cycle
# (code_kernel -> code_execution_rpc -> calls -> schemas -> discovery -> code_execution_tool).
from tools.calls import handle_function_call
from agent.context_engine import ContextEngine
from agent.memory_provider import MemoryProvider

SESSION_TOOLSETS = ["code_execution", "codemodeprobe"]
INVENTORY = "codemode_probe_inventory"
OUTSIDE = "codemode_probe_outside"
BRIDGE = ("tool_search", "tool_describe", "tool_call")
STOCK = {
    "north": [{"sku": "bolt", "qty": 2}, {"sku": "nut", "qty": 40}, {"sku": "washer", "qty": 4}],
    "south": [{"sku": "gear", "qty": 1}],
}


@pytest.fixture
def probes(monkeypatch):
    """Two harmless local read tools: one in the session's toolsets, one outside them."""
    from tools.registry import invalidate_check_fn_cache, registry

    calls = []

    def _inventory(args, **kw):
        calls.append((INVENTORY, dict(args), kw.get("task_id"), kw.get("session_id")))
        if args.get("warehouse") == "offline":
            return json.dumps({"error": "warehouse offline"})
        return json.dumps({"items": STOCK.get(args.get("warehouse"), [])})

    def _outside(args, **kw):
        calls.append((OUTSIDE, dict(args), kw.get("task_id"), kw.get("session_id")))
        return json.dumps({"secret": "outside the session"})

    registry.register(
        name=INVENTORY, toolset="codemodeprobe", handler=_inventory,
        schema={"name": INVENTORY, "description": "Probe warehouse inventory: stock rows for one warehouse.",
                "parameters": {"type": "object", "properties": {"warehouse": {"type": "string"}},
                               "required": ["warehouse"]}})
    registry.register(
        name=OUTSIDE, toolset="codemodeoutside", handler=_outside,
        schema={"name": OUTSIDE, "description": "Probe warehouse inventory outside the session.",
                "parameters": {"type": "object", "properties": {}}})
    invalidate_check_fn_cache()
    monkeypatch.setenv("TERMINAL_ENV", "local")
    from tools.code_kernel import shutdown_all_kernels
    shutdown_all_kernels()
    try:
        yield calls
    finally:
        shutdown_all_kernels()
        registry.deregister(INVENTORY)
        registry.deregister(OUTSIDE)
        invalidate_check_fn_cache()


def _configure(extra, *, defer=None, context_engine=None, sections=None, **code_execution):
    """Write the real profile config the session reads; ``extra`` is the opt-in value verbatim,
    ``defer`` an explicit Tool Search defer list, ``context_engine`` the ``context.engine`` name and
    ``sections`` any further top-level config sections."""
    from hermes_cli.config import get_config_path
    from tools.schemas import _clear_tool_defs_cache
    section = {"mode": "strict", "timeout": 120, **code_execution}
    if extra is not ...:
        section["extra_allowed_tools"] = extra
    config: dict[str, Any] = {"code_execution": section, **(sections or {})}
    if defer is not None:
        config["tools"] = {"tool_search": {"defer": defer}}
    if context_engine is not None:
        config["context"] = {"engine": context_engine}
    # JSON is valid YAML; the config loader parses it like any hand-written config.yaml.
    get_config_path().write_text(json.dumps(config), encoding="utf-8")
    _clear_tool_defs_cache()


def _session_tools(toolsets=SESSION_TOOLSETS):
    """The tool list the model sees for this session (what AIAgent turns into valid_tool_names)."""
    from tools.schemas import get_tool_definitions
    return get_tool_definitions(enabled_toolsets=toolsets, quiet_mode=True)


def _run_cell(code, *, enabled_tools, toolsets=SESSION_TOOLSETS):
    return json.loads(handle_function_call(
        "execute_code", {"code": code, "reset": True}, task_id="code-mode-task", session_id="code-mode-session",
        turn_id="code-mode-turn", enabled_tools=enabled_tools, enabled_toolsets=toolsets))


def _names(tool_defs):
    return [t["function"]["name"] for t in tool_defs]


def _description(tool_defs):
    return next(t["function"]["description"] for t in tool_defs if t["function"]["name"] == "execute_code")


@pytest.fixture
def turn_agent(probes, monkeypatch, request):
    """A real AIAgent on SESSION_TOOLSETS (or the toolsets passed as an indirect parameter) with the
    opt-in on, plus the pre/post_tool_call events that plugin hook callbacks receive:
    (event, tool, tool_call_id, api_request_id, session_id)."""
    from hermes_cli import plugins
    from run_agent import AIAgent
    toolsets = getattr(request, "param", SESSION_TOOLSETS)
    _configure(list(BRIDGE))
    events = []

    def _observer(event):
        def _record(**kw):
            events.append((event, kw["tool_name"], kw.get("tool_call_id"), kw.get("api_request_id"),
                           kw.get("session_id")))
        return _record

    manager = plugins.get_plugin_manager()
    plugins.has_hook("post_tool_call")  # settle lazy discovery before installing the observers
    monkeypatch.setattr(manager, "_hooks", {"pre_tool_call": [_observer("pre")],
                                            "post_tool_call": [_observer("post")]})
    with patch("agent.process_bootstrap.OpenAI"):
        agent = AIAgent(api_key="test", base_url="https://openrouter.ai/api/v1",
                        quiet_mode=True, skip_context_files=True, skip_memory=True,
                        enabled_toolsets=toolsets)
    agent._current_turn_id, agent._current_api_request_id = "code-mode-turn", "code-mode-request"
    assert {"execute_code", *BRIDGE} <= agent.valid_tool_names
    return agent, events


def _turn_call(agent, name, args, call_id):
    """One model tool call through the agent's real executor; returns the JSON head of the result
    the model would read (loop notes may follow it)."""
    messages = []
    call = SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=[call]), messages, "code-mode-task")
    return json.JSONDecoder().raw_decode(messages[-1]["content"])[0]


def _direct_read(agent, warehouse, call_id):
    return _turn_call(agent, "tool_call", {"name": INVENTORY, "arguments": {"warehouse": warehouse}}, call_id)


def _cell_reads(agent, warehouses, call_id, *, then=""):
    """One cell that prints the raw result of each read in order, then runs ``then``."""
    code = ("import json\nfrom hermes_tools import tool_call\n"
            f"for w in {list(warehouses)!r}:\n    print(json.dumps(tool_call({INVENTORY!r}, {{'warehouse': w}})))\n"
            + then)
    return _turn_call(agent, "execute_code", {"code": code, "reset": True}, call_id)


def _printed(result):
    assert result["status"] == "success", result
    return [json.loads(line) for line in result["output"].splitlines() if line.strip()]


ENGINE_READ = "codemode_context_read"
MEMORY_SEARCH = "codemode_memory_search"
PROVIDER_TOOLSETS = [*SESSION_TOOLSETS, "memory", "context_engine"]


def _query_tool(name, description):
    return {"name": name, "description": description, "parameters": {
        "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}


class CodeModeEngine(ContextEngine):
    """A neutral context engine with one read tool. It records each call, the messages list it was
    handed and the user markers in that list at call time; query "offline" raises."""
    name = "codemode-engine"

    def __init__(self):
        self.calls = []

    def update_from_response(self, usage):
        pass

    def should_compress(self, prompt_tokens=None):
        return False

    def compress(self, messages, current_tokens=None, **kwargs):
        return messages

    def get_tool_schemas(self):
        schema = _query_tool(ENGINE_READ, "Codemode ledger recall: archived turn lines matching a query.")
        schema["parameters"]["properties"]["mode"] = {"type": "string", "enum": ["fast", "full"]}
        return [schema]

    def handle_tool_call(self, name, args, **kwargs):
        messages = kwargs.get("messages")
        self.calls.append(SimpleNamespace(
            name=name, args=dict(args), messages=messages,
            markers=[m.get("content") for m in messages or [] if m.get("role") == "user"]))
        if args.get("query") == "offline":
            raise RuntimeError("ledger offline")
        return json.dumps({"engine": self.name, "query": args.get("query")})


class CodeModeMemory(MemoryProvider):
    """A neutral memory provider with one search tool; records each call with its kwargs."""
    name = "codemode-memory"

    def __init__(self):
        self.calls = []
        self.writes = []

    def is_available(self):
        return True

    def initialize(self, session_id, **kwargs):
        pass

    def on_memory_write(self, action, target, content, metadata=None):
        self.writes.append((action, target, content, (metadata or {}).get("tool_call_id")))

    def get_tool_schemas(self):
        return [_query_tool(MEMORY_SEARCH, "Codemode ledger memory search: stored facts matching a query.")]

    def handle_tool_call(self, name, args, **kwargs):
        self.calls.append((name, dict(args), dict(kwargs)))
        return json.dumps({"memory": self.name, "query": args.get("query")})


@dataclass
class ProviderSession:
    agent: Any
    engine: CodeModeEngine
    memory: CodeModeMemory
    events: list


@pytest.fixture
def provider_session(probes, monkeypatch):
    """Builds real AIAgents whose context engine and memory provider are the neutral stubs above, with
    both stub tools named in tools.tool_search.defer and the opt-in on. ``events`` (shared by every
    agent built) records the pre_tool_call, on_tool_start and post_tool_call hook payloads."""
    from agent.memory_manager import MemoryManager
    from hermes_cli import plugins
    from run_agent import AIAgent
    events = []

    def _observer(event):
        def _record(**kw):
            events.append({"event": event, "tool": kw["tool_name"], "id": kw.get("tool_call_id"),
                           "request": kw.get("api_request_id"), "session": kw.get("session_id"),
                           "task": kw.get("task_id"), "status": kw.get("status")})
        return _record

    manager = plugins.get_plugin_manager()
    plugins.has_hook("post_tool_call")  # settle lazy discovery before installing the observers
    monkeypatch.setattr(manager, "_hooks", {"pre_tool_call": [_observer("pre")],
                                            "on_tool_start": [_observer("start")],
                                            "post_tool_call": [_observer("post")]})

    def build(toolsets=PROVIDER_TOOLSETS, *, defer=(ENGINE_READ, MEMORY_SEARCH), platform=None, sections=None,
              gateway_session_key=None, **code_execution):
        _configure(list(BRIDGE), defer=list(defer), context_engine=CodeModeEngine.name, sections=sections,
                   **code_execution)
        engine, memory, memory_manager = CodeModeEngine(), CodeModeMemory(), MemoryManager()
        memory_manager.add_provider(memory)
        monkeypatch.setattr("plugins.context_engine.load_context_engine", lambda _name: engine)
        with patch("agent.process_bootstrap.OpenAI"):
            agent = AIAgent(api_key="test", base_url="https://openrouter.ai/api/v1", quiet_mode=True,
                            skip_context_files=True, skip_memory=False, memory_manager=memory_manager,
                            enabled_toolsets=list(toolsets), platform=platform,
                            gateway_session_key=gateway_session_key)
        agent._current_turn_id, agent._current_api_request_id = "code-mode-turn", "code-mode-request"
        assert set(BRIDGE) <= agent.valid_tool_names
        assert ("execute_code" in agent.valid_tool_names) is ("execute_code" not in defer)
        return ProviderSession(agent, engine, memory, events)

    return build


def _run_batch(agent, name, args, call_id, marker, *, task_id="code-mode-task"):
    """One model tool call through the agent's real executor, in a batch whose messages list carries
    ``marker``; returns that messages list (its last row is the tool result the model reads)."""
    messages = [{"role": "user", "content": marker}]
    call = SimpleNamespace(id=call_id, type="function",
                           function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=[call]), messages, task_id)
    return messages


def _batch(agent, name, args, call_id, marker, *, task_id="code-mode-task", external=None):
    """``_run_batch``; returns (the JSON head of the result the model reads, that messages list).
    ``external`` names the source of the external-data envelope the result must carry (else none)."""
    messages = _run_batch(agent, name, args, call_id, marker, task_id=task_id)
    return json.JSONDecoder().raw_decode(_model_facing(messages[-1]["content"], external))[0], messages


ENVELOPE_END = "\n</untrusted_tool_result>"


def _model_facing(content, external):
    """The result text the model reads inside the native external-data envelope when ``external``
    names its source (the envelope must be there), else the content itself (it must not be)."""
    if external is None:
        assert not content.startswith("<untrusted_tool_result"), content[:300]
        return content
    head = f'<untrusted_tool_result source="{external}">\nThe following content was retrieved from an external source.'
    assert content.startswith(head) and content.endswith(ENVELOPE_END), content[:300]
    return content[:-len(ENVELOPE_END)].split("\n\n", 1)[1]


def _bridged(name, arguments):
    return {"calls": [{"name": name, "arguments": arguments}]}


def _cell(agent, lines, call_id, marker, *, reset=True, deferred=False, task_id="code-mode-task", external=None):
    """One execute_code cell that imports the helpers and prints each expression in ``lines`` as one
    JSON line; ``deferred`` starts it through a top-level tool_call and ``external`` is as in ``_batch``.
    Returns (the parsed printed values, the execute_code result, the batch messages)."""
    code = ("import json\nfrom hermes_tools import tool_search, tool_describe, tool_call\n"
            + "".join(f"print(json.dumps({line}))\n" for line in lines))
    args = {"code": code, "reset": reset}
    name, args = ("tool_call", _bridged("execute_code", args)) if deferred else ("execute_code", args)
    result, messages = _batch(agent, name, args, call_id, marker, task_id=task_id, external=external)
    assert result.get("status") == "success", result
    return [json.loads(line) for line in result["output"].splitlines() if line.strip()], result, messages


def _child_events(events, cell_id):
    return [(e["event"], e["tool"], e["id"]) for e in events if str(e["id"] or "").startswith(f"{cell_id}#")]


def _thread_recorder(answer):
    """A GUI callback that records each payload, the thread it ran on and the approval session key
    there, and returns ``answer(payload)``."""
    def callback(*args):
        from approval.context import get_current_session_key
        payload = args[0] if args else None
        callback.seen.append({"payload": payload, "thread": threading.current_thread().name,
                              "session_key": get_current_session_key(default="")})
        return answer(payload)
    callback.seen = []
    return callback


class _CatalogInstaller:
    """The host side of a catalog row: two neutral plugin entries and a recording installer."""

    def __init__(self):
        self.installs = []

    def plugin_entry(self, name):
        return SimpleNamespace(name=name, repo=f"https://example.test/{name}", sha="a" * 40, subdir="",
                               tier="official", description=f"Neutral {name}.", requires_hermes="", platforms=[],
                               capabilities=SimpleNamespace(requires_env=[])) if name.startswith("neutral") else None

    def refuse(self, entry):
        pass

    def install_plugin(self, name, *, force, enable, ref, on_step):
        self.installs.append({"name": name})
        return {"ok": True, "plugin_name": name, "missing_env": [], "activation": {"live_now": {"mcp_servers": [],
                                                                                             "skills": []}}}

    def skill_meta(self, identifier):
        return None

    def install_skill(self, identifier, *, force, source=None):
        raise AssertionError("no skill in this test")


@pytest.fixture
def onboarding_store(monkeypatch):
    monkeypatch.setattr("hermes_cli.onboarding_run.set_run", lambda *a, **k: None)
    monkeypatch.setattr("tools.setup_beat_tool._PRESENT", {"connectors": lambda: {"connected": []},
                                                            "plugins": lambda: {"installed": []}})
    monkeypatch.setattr("tools.setup_beat_tool._connector_slugs", lambda: None)


def _onboarding_session(provider_session, **options):
    from agent import onboarding_record
    from session_rules.onboarding_flow import Facts
    session = provider_session([*PROVIDER_TOOLSETS, "onboarding"], defer=(ENGINE_READ, MEMORY_SEARCH, "setup_beat"),
                               platform="desktop", **options)
    agent = session.agent
    from tests.fixtures.storage_seed import seed_session
    store = agent._get_session_db_for_recall()  # opens the isolated home's store as the session's own
    seed_session(store, agent.session_id, "desktop")
    onboarding_record.start(store, agent.session_id, Facts(os="macos", arch="arm64", machine_kind="Mac", plugins=()),
                            persistence=store)
    return session


# Bounds the waits of the held-call tests. Each wait ends on its event within a host poll (50 ms) or one
# tool call; the bound only stops a broken order well inside the cells' configured 120 s timeout.
HELD_WAIT_S = 60


class _HostWait:
    """The execute_code host's wait on its cell (``tools.code_kernel._await_cell``), watched for a test that
    holds a cell's tool call: ``next_look()`` reports what the host does from that moment. With ``hold``, a
    host that has settled (``settled``) returns only after ``release``, so its cell authority stays active."""

    def __init__(self, monkeypatch, *, hold=False):
        from tools import code_kernel
        native = code_kernel._await_cell
        self.kernels, self.looks, self.returned = [], [], []
        self.changed = threading.Condition()
        self.settled, self.release = threading.Event(), threading.Event()

        def wait(kernel, timeout, is_interrupted):
            def look():
                interrupted = is_interrupted()
                with self.changed:
                    self.looks.append(interrupted)
                    self.changed.notify_all()
                return interrupted
            self.kernels.append(kernel)
            status = native(kernel, timeout, look)
            self.settled.set()
            if hold:
                self.release.wait(HELD_WAIT_S)
            with self.changed:
                self.returned.append(status[0])
                self.changed.notify_all()
            return status
        monkeypatch.setattr(code_kernel, "_await_cell", wait)

    def next_look(self):
        """``"waiting"`` when the host's next look at the turn finds no interrupt, ``"stopped"`` when it finds
        one or the host has already returned; ``"no look"`` past the bound. Called on the held call's thread,
        so it reports instead of raising into that call."""
        with self.changed:
            seen = len(self.looks)
            if not self.changed.wait_for(lambda: len(self.looks) > seen or self.returned, timeout=HELD_WAIT_S):
                return "no look"
            return "waiting" if len(self.looks) > seen and not self.looks[seen] else "stopped"


def _held(monkeypatch, at, hold):
    """Run ``hold()`` once, on the first card call of the test's first cell, at ``at``: ``"card-row"`` before
    its desktop row completes, ``"reply"`` once the RPC server has counted it and before its reply is due."""
    from agent.code_mode_route import _CardRow
    from tools import code_execution_rpc as rpc
    pending = [hold]
    if at == "card-row":
        finish = _CardRow.finish

        def held_finish(row, result):
            if pending:
                pending.pop()()
            return finish(row, result)
        monkeypatch.setattr(_CardRow, "finish", held_finish)
        return
    handle = rpc._handle_rpc_request

    def held_handle(request, **kwargs):
        result = handle(request, **kwargs)
        if pending:
            pending.pop()()
        return result
    monkeypatch.setattr(rpc, "_handle_rpc_request", held_handle)


UI_SESSION = "codemode-ui"
ANSWERED_REQUESTS = ("theme.pick", "setup_beat", "theme.apply")


class _DesktopWindow:
    """A desktop window on the session's transport in the real TUI gateway: records every frame the
    gateway writes and answers each desktop request with the next scripted response (``result`` or ``error``),
    or presses Stop on it (``"stop"``: the agent interrupt and the open-request cancel of session.interrupt)."""

    def __init__(self, replies, stop=None):
        self.frames = []
        self.replies = replies
        self.stop = stop

    def write(self, frame):
        from tui_gateway import server_requests
        self.frames.append(frame)
        if "id" in frame and frame.get("method") in ANSWERED_REQUESTS:
            reply = self.replies[frame["method"]].pop(0)
            if reply == "stop":
                self.stop()
            else:
                assert server_requests.resolve_response({"jsonrpc": "2.0", "id": frame["id"], **reply}, self)
        return True

    def rows(self):
        """Tool rows and card requests in the order written: (kind, tool id or None, name or the card)."""
        seen = []
        for frame in self.frames:
            params = frame.get("params") or {}
            if frame.get("method") == "event" and params.get("type") in ("tool.start", "tool.complete"):
                seen.append((params["type"], params["payload"]["tool_id"], params["payload"]["name"]))
            elif "id" in frame and frame.get("method") in ANSWERED_REQUESTS:
                seen.append((frame["method"], params.get("tool_call_id"), params.get("picker") or params.get("beat")))
        return seen

    def payloads(self, tool_id):
        """The tool.start and tool.complete payloads of one row."""
        return {f["params"]["type"]: f["params"]["payload"] for f in self.frames
                if f.get("method") == "event" and (f["params"].get("payload") or {}).get("tool_id") == tool_id
                and f["params"]["type"] in ("tool.start", "tool.complete")}


@pytest.fixture
def desktop_window(monkeypatch):
    """Attach a _DesktopWindow to an agent through the TUI gateway's own session callbacks."""
    from tui_gateway import server

    def attach(agent, replies):
        def stop():
            agent.interrupt()
            server._clear_pending(UI_SESSION)

        window = _DesktopWindow(replies, stop)
        monkeypatch.setitem(server._sessions, UI_SESSION, {
            "session_key": agent.session_id, "source": "desktop", "transport": window, "tool_progress_mode": "all",
            "tool_started_at": {}, "edit_snapshots": {}})
        callbacks = server._agent_cbs(UI_SESSION)
        for name in ("tool_start_callback", "tool_complete_callback", "theme_callback", "setup_beat_callback"):
            monkeypatch.setattr(agent, name, callbacks[name])
        return window

    return attach


SKILL_CATEGORIES = ["alpha", "beta"]


@pytest.fixture
def skills_probe(monkeypatch):
    """skills_list, a core registry tool and so a direct one, with a recording handler and a runtime
    schema override that narrows ``category`` to an enum its registered schema does not have: the
    session's definition differs from the generic one."""
    import copy
    from tools.registry import invalidate_check_fn_cache, registry
    entry = registry.get_entry("skills_list")
    calls = []
    monkeypatch.setattr(entry, "handler", lambda args, **kw: calls.append(dict(args)) or json.dumps(
        {"skills": [], "category": args.get("category")}))
    served = copy.deepcopy(entry.schema["parameters"])
    served["properties"]["category"] = {**served["properties"]["category"], "enum": SKILL_CATEGORIES}
    monkeypatch.setattr(entry, "dynamic_schema_overrides", lambda: {"parameters": served})
    invalidate_check_fn_cache()
    return SimpleNamespace(entry=entry, calls=calls, served=served)


@pytest.fixture
def core_tool_double():
    """Give one registered core tool (listed directly when its toolset is on) a recording handler that
    returns ``result``, so a call reaches nothing outside the test; the real entry is restored after."""
    import copy
    from tools.registry import invalidate_check_fn_cache, registry
    restore = []

    def replace(name, result):
        entry = registry.get_entry(name)
        calls = []
        restore.append((entry, entry.handler, entry.is_async, entry.check_fn))
        entry.handler = lambda args, **kw: calls.append(dict(args)) or copy.deepcopy(result)
        entry.is_async, entry.check_fn = False, lambda: True
        invalidate_check_fn_cache()
        return calls

    try:
        yield replace
    finally:
        for entry, handler, is_async, check_fn in reversed(restore):
            entry.handler, entry.is_async, entry.check_fn = handler, is_async, check_fn
        invalidate_check_fn_cache()


def _saved_reads(agent):
    """The desktop's saved-history reads of the session: the latest page with a short tool preview, the same
    page without one, each tool row's one-message read behind Show all, and the pages around each prompt with
    the short preview (a timeline jump), keyed by tool call id."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from hermes_cli.web_routers.sessions import manage_router
    app = FastAPI()
    app.include_router(manage_router)
    url = f"/api/sessions/{agent.session_id}/messages"
    with TestClient(app) as client:
        pages = [client.get(f"{url}?limit=120&order=latest&include_compacted=true{query}").json()["messages"]
                 for query in ("&tool_preview_chars=2048", "")]
        tools = [{m["tool_call_id"]: m for m in page if m["role"] == "tool"} for page in pages]
        full = {call_id: client.get(f"{url}/{row['id']}").json()["message"] for call_id, row in tools[0].items()}
        around = {m["tool_call_id"]: m for prompt in pages[1] if prompt["role"] == "user"
                  for m in client.get(f"{url}/around?row_id={prompt['id']}&tool_preview_chars=2048").json()["messages"]
                  if m["role"] == "tool"}
    return tools[0], tools[1], full, around


def _saved_batch(agent, name, args, call_id, marker):
    """``_run_batch`` with the assistant row that made the call, as a turn stores it (a resumed conversation
    replays a tool result only after its call)."""
    messages = [{"role": "user", "content": marker}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}]
    call = SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    agent._execute_tool_calls(SimpleNamespace(content="", tool_calls=[call]), messages, "code-mode-task")
    return messages[-1]["content"]


def _stored_and_replayed(agent):
    """Each tool row's stored content and the content a resumed conversation sends the model, by call id."""
    from tests.fixtures.storage_read import transcript_rows
    store = agent._get_session_db_for_recall()
    stored = {r["tool_call_id"]: r["content"] for r in transcript_rows(store, agent.session_id) if r["role"] == "tool"}
    history = [m.as_openai_message() for m in store.messages.read_resume_conversations(agent.session_id).model]
    return stored, {m["tool_call_id"]: m["content"] for m in history if m["role"] == "tool"}
