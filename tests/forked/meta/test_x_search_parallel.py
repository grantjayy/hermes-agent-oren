# FORK-FILE x-search-parallel
"""X searches the model asks for in one reply run at the same time; a call that is not parallel-safe stays a barrier."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.tool_dispatch_helpers import _plan_tool_batch_segments
from plugins.web.xai import register
from tools.registry import registry


@pytest.fixture(autouse=True)
def _x_search_registered():
    """The planner looks through tool_call only for a tool that a plugin registered."""
    if registry.get_entry("x_search"):
        yield
        return
    register(SimpleNamespace(register_web_search_provider=lambda provider: None, register_tool=registry.register))
    yield
    registry.deregister("x_search")


def _call(name, **args):
    return SimpleNamespace(id=name, type="function", function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _search(query, *, deferred):
    if deferred:  # tool search is on: the model names the bridge, not the tool
        return _call("tool_call", calls=[{"name": "x_search", "arguments": {"query": query}}])
    return _call("x_search", query=query)


def _shape(calls):
    return [(kind, len(segment)) for kind, segment in _plan_tool_batch_segments(calls)]


def test_x_searches_of_one_reply_share_a_parallel_run():
    for deferred in (False, True):
        assert _shape([_search(q, deferred=deferred) for q in "abc"]) == [("parallel", 3)]


def test_a_barrier_between_x_searches_still_runs_alone_and_in_order():
    calls = [_search("a", deferred=True), _search("b", deferred=True), _call("clarify", question="?"),
             _search("c", deferred=True), _search("d", deferred=True)]
    segments = _plan_tool_batch_segments(calls)
    assert [(kind, len(segment)) for kind, segment in segments] == [("parallel", 2), ("sequential", 1), ("parallel", 2)]
    assert [call for _, segment in segments for call in segment] == calls
