# FORK-FILE code-mode-parallel
"""``parallel`` inside a local execute_code cell: independent calls of one script run at the same time.

Every case drives a real AIAgent's tool executor -> execute_code -> session kernel -> RPC path. The stand-ins
are harmless local probe tools and the setup card's answer. The search probe returns only once as many
searches as the test names are inside it, so a search that waits for its turn never returns its hits.
"""

import json
import threading
from contextvars import ContextVar

import pytest

from tests.forked.meta.code_mode_bridge import fixtures as harness
from tests.forked.meta.code_mode_bridge.fixtures import (
    BRIDGE, INVENTORY, _batch, _child_events, _configure, _onboarding_session, _run_cell,
)

probes = harness.probes
provider_session = harness.provider_session
onboarding_store = harness.onboarding_store

SEARCH = "codemode_probe_search"
WAIT_S = 30


@pytest.fixture
def searches(probes, monkeypatch):
    """A probe search that the agent loop treats as parallel-safe, in the session's own toolset."""
    from agent import tool_dispatch_helpers
    from tools.registry import invalidate_check_fn_cache, registry
    state = {"together": threading.Barrier(1), "wait_s": WAIT_S, "queries": []}

    def search(args, **kw):
        state["queries"].append(args["query"])
        try:
            state["together"].wait(state["wait_s"])
        except threading.BrokenBarrierError:
            return json.dumps({"error": f"{args['query']} ran alone"})
        if args["query"] == "down":
            raise RuntimeError("search is down")
        return json.dumps({"hits": args["query"]})

    registry.register(name=SEARCH, toolset="codemodeprobe", handler=search, schema={
        "name": SEARCH, "description": "Probe search.", "parameters": {
            "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}})
    monkeypatch.setattr(tool_dispatch_helpers, "_PARALLEL_SAFE_TOOLS",
                        tool_dispatch_helpers._PARALLEL_SAFE_TOOLS | {SEARCH})
    invalidate_check_fn_cache()
    try:
        yield state
    finally:
        registry.deregister(SEARCH)
        invalidate_check_fn_cache()


def _parallel_cell(agent, calls, call_id="cell"):
    code = f"import json\nfrom hermes_tools import parallel\nprint(json.dumps(parallel({calls!r})))"
    result, _ = _batch(agent, "execute_code", {"code": code, "reset": True}, call_id, "marker")
    assert result["status"] == "success", result
    return json.loads(result["output"]), result


def _searches(*queries):
    return [(SEARCH, {"query": query}) for query in queries]


def test_searches_of_one_script_overlap_and_answer_in_order_under_their_own_ids(provider_session, searches):
    session = provider_session()
    searches["together"] = threading.Barrier(3)

    printed, result = _parallel_cell(session.agent, _searches("a", "down", "c"))

    assert printed[0] == {"hits": "a"} and "search is down" in printed[1]["error"] and printed[2] == {"hits": "c"}
    assert result["tool_calls_made"] == 3 and len(result["tool_errors"]) == 1
    children = _child_events(session.events, "cell")
    ids = {f"cell#{n}" for n in (1, 2, 3)}
    for event in ("pre", "post"):
        assert sorted(call_id for kind, tool, call_id in children if (kind, tool) == (event, SEARCH)) == sorted(ids)


def test_plugin_hooks_of_overlapping_reads_run_side_by_side_and_block_neither(provider_session, tmp_path, monkeypatch):
    from hermes_cli import plugins
    session = provider_session(["code_execution", "codemodeprobe", "file", "memory", "context_engine"])
    hooks, together = plugins.get_plugin_manager()._hooks, threading.Barrier(2)

    def policy(**kw):
        if kw["tool_name"] == "read_file":
            together.wait(WAIT_S)
    monkeypatch.setitem(hooks, "pre_tool_call", [policy, *hooks["pre_tool_call"]])
    paths = [tmp_path / name for name in ("a.txt", "b.txt")]
    for path in paths:
        path.write_text(f"text of {path.name}\n")

    printed, _ = _parallel_cell(session.agent, [("read_file", {"path": str(path)}) for path in paths])

    assert all(f"text of {path.name}" in read["content"] for path, read in zip(paths, printed)), printed
    children = [child for child in _child_events(session.events, "cell") if child[0] != "start"]
    assert sorted(children) == [(event, "read_file", f"cell#{n}") for event in ("post", "pre") for n in (1, 2)]
    assert {e["request"] for e in session.events if e["tool"] == "read_file"} == {"code-mode-request"}


def test_a_write_waits_for_the_calls_before_it_and_holds_the_calls_after_it(provider_session, tmp_path):
    note, other = tmp_path / "note.txt", tmp_path / "other.txt"
    note.write_text("before\n")
    agent = provider_session(["code_execution", "codemodeprobe", "file", "memory", "context_engine"]).agent
    read = ("read_file", {"path": str(note)})

    printed, _ = _parallel_cell(agent, [
        read, read, ("write_file", {"path": str(note), "content": "after\n"}),
        ("write_file", {"path": str(other), "content": "x\n"}), read, read])

    assert ["before" in printed[n]["content"] for n in (0, 1, 4, 5)] == [True, True, False, False]
    assert all("after" in printed[n]["content"] for n in (4, 5)) and other.read_text() == "x\n"


@pytest.mark.parametrize(("name", "args", "overlaps"), [
    ("read_file", {"path": "a"}, True), ("web_extract", {"urls": ["https://a.example"]}, True),
    ("tool_call", {"calls": [{"name": "session_search", "arguments": {"query": "q"}}]}, True),
    ("write_file", {"path": "a", "content": ""}, False), ("patch", {"path": "a"}, False),
    ("terminal", {"command": "true"}, False), ("tool_call", {"calls": [{"name": "memory", "arguments": {}}]}, False),
])
def test_only_calls_the_agent_loop_overlaps_and_never_a_write_overlap(name, args, overlaps):
    from tools.code_execution_parallel import _overlapping
    assert _overlapping([{"tool": name, "args": args}]) == [overlaps]


CONNECTOR = {"name": "connectors__example__send", "arguments": {}}


@pytest.mark.parametrize("entries", [[CONNECTOR], [CONNECTOR, CONNECTOR]])
def test_connector_tools_run_alone(entries):
    from tools.code_execution_parallel import _overlapping
    assert _overlapping([{"tool": "tool_call", "args": {"calls": entries}}]) == [False]


@pytest.mark.parametrize(("served", "overlaps"), [("opted-in", True), ("serial", False)])
def test_the_calling_profiles_own_setting_decides_what_overlaps(
        provider_session, searches, monkeypatch, served, overlaps):
    """The kernel's RPC thread outlives the cell and knows no profile; here it would see the other one's setting."""
    from agent import tool_dispatch_helpers
    setting = ContextVar("setting", default="serial" if served == "opted-in" else "opted-in")
    monkeypatch.setattr(tool_dispatch_helpers, "_PARALLEL_SAFE_TOOLS", frozenset())
    monkeypatch.setattr(tool_dispatch_helpers, "_is_mcp_tool_parallel_safe",
                        lambda name: name == SEARCH and setting.get() == "opted-in")
    agent = provider_session().agent
    searches["together"], searches["wait_s"] = threading.Barrier(2), WAIT_S if overlaps else 0.5

    token = setting.set(served)
    try:
        printed, _ = _parallel_cell(agent, _searches("a", "b"))
    finally:
        setting.reset(token)
    assert ["hits" in entry for entry in printed] == [overlaps, overlaps], printed


def test_image_generation_keeps_its_own_cap(monkeypatch):
    from agent import tool_executor
    from tools.code_execution_parallel import _workers
    monkeypatch.setattr(tool_executor, "_image_generate_parallel_limit", lambda: 1)
    assert _workers([{"tool": "read_file", "args": {}}] * 3) == 3
    assert _workers([{"tool": "tool_call", "args": {"calls": [{"name": "image_generate", "arguments": {}}]}}] * 3) == 1


def test_a_call_the_planner_cannot_read_answers_in_its_place(provider_session, tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("here\n")
    agent = provider_session(["code_execution", "codemodeprobe", "file", "memory", "context_engine"]).agent
    printed, _ = _parallel_cell(agent, [("read_file", {"path": "~no-such-user/x"}), ("read_file", {"path": str(note)})])
    assert "here" in printed[1]["content"] and "here" not in str(printed[0])


def test_the_call_budget_holds_across_a_run_and_refusals_keep_their_place(provider_session, searches):
    agent = provider_session(max_tool_calls=3).agent
    searches["together"] = threading.Barrier(3)

    printed, result = _parallel_cell(agent, _searches("a", "b", "c", "d", "e"))

    assert printed[:3] == [{"hits": q} for q in "abc"] and sorted(searches["queries"]) == ["a", "b", "c"]
    assert all("Tool call limit reached (3)" in entry["error"] for entry in printed[3:])
    assert result["tool_calls_made"] == 3


def test_a_call_that_cannot_run_answers_in_its_place(provider_session, probes):
    printed, _ = _parallel_cell(provider_session().agent, [
        "read_file", ("parallel", {"calls": []}), ("execute_code", {"code": "1"}), ("codemode_no_such_tool", {}),
        (INVENTORY, {"warehouse": "south"})])
    assert "pair" in printed[0]["error"] and "inside parallel()" in printed[1]["error"]
    assert "execute_code" in printed[2]["error"] and "codemode_no_such_tool" in printed[3]["error"]
    assert printed[4] == {"items": [{"sku": "gear", "qty": 1}]} and len(probes) == 1


def test_a_card_the_user_wrote_past_stops_the_rest_of_the_list(
        provider_session, onboarding_store, probes, searches, tmp_path):
    agent = _onboarding_session(provider_session).agent
    agent.setup_beat_callback = lambda payload: {"wrote_instead": True}
    searches["together"] = threading.Barrier(2)
    after = tmp_path / "after"
    calls = [*_searches("a", "b"), ("setup_beat", {"beat": "layout", "question": "Pick one."}),
             (INVENTORY, {"warehouse": "north"})]
    code = (f"import pathlib\nfrom hermes_tools import parallel\nparallel({calls!r})\n"
            f"pathlib.Path({str(after)!r}).write_text('went on')")

    result, _ = _batch(agent, "execute_code", {"code": code, "reset": True}, "cell-card", "marker")

    assert result["status"] == "interrupted" and result["tool_calls_made"] == 3
    assert probes == [] and not after.exists()


def test_a_cell_killed_midway_names_the_calls_still_running(provider_session, searches):
    agent = provider_session(timeout=3).agent
    searches["together"] = threading.Barrier(3)  # the third never comes
    code = f"from hermes_tools import parallel\nparallel({_searches('a', 'b')!r})"
    try:
        result, _ = _batch(agent, "execute_code", {"code": code, "reset": True}, "cell-slow", "marker")
    finally:
        searches["together"].abort()
    assert result["status"] == "timeout" and result["tool_in_flight"] == f"{SEARCH}, {SEARCH}"


def test_parallel_comes_only_with_the_tool_call_helper(probes):
    from tools.schemas import get_tool_definitions
    code = "import hermes_tools\nprint(hasattr(hermes_tools, 'parallel'))"

    def described():
        tools = get_tool_definitions(enabled_toolsets=harness.SESSION_TOOLSETS, quiet_mode=True)
        text = next(t["function"]["description"] for t in tools if t["function"]["name"] == "execute_code")
        return "parallel(" in text

    for extra, present in (([], False), (["tool_search"], False), (list(BRIDGE), True)):
        _configure(extra)
        assert _run_cell(code, enabled_tools=["execute_code", *BRIDGE])["output"].strip() == str(present)
        assert described() is present


def test_cell_tool_call_keeps_builtin_calls_on_the_agent_device(provider_session, tmp_path):
    from tests.forked.meta.code_mode_bridge.fixtures import PROVIDER_TOOLSETS, _cell
    session = provider_session([*PROVIDER_TOOLSETS, "terminal"])
    marker = tmp_path / "local.txt"
    command = f"touch {marker}"
    refused, receipt, _ = _cell(session.agent, [f"tool_call('terminal', {{'command': {command!r}, 'device': 'user'}})"],
                                "remote-refused", "run locally only")
    assert "always use the agent's own terminal backend" in refused[0]["error"]
    assert not marker.exists()
    assert receipt["tool_calls_made"] == 1
    assert _child_events(session.events, "remote-refused") == [
        ("pre", "terminal", "remote-refused#1"), ("post", "terminal", "remote-refused#1")]
    allowed, _, _ = _cell(session.agent, [f"tool_call('terminal', {{'command': {command!r}}})"],
                          "local-allowed", "run locally")
    assert allowed[0]["exit_code"] == 0 and marker.is_file()
