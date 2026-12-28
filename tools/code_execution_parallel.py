# FORK-FILE code-mode-parallel
"""``hermes_tools.parallel``: one RPC request that carries a list of calls from a local execute_code cell.

The cell's connection serves one request at a time, so threads in a script still wait for each other.
Here the host runs the calls of one request together. The agent loop's own planner decides which calls may
overlap, and every call goes through the same request handler as a call made alone.
"""

import json
import threading
import time
from collections.abc import Callable
from concurrent.futures import as_completed
from types import SimpleNamespace
from typing import Any, Optional

from agent.daemon_pool import DaemonThreadPoolExecutor
from session_rules.recovery import normalize_tool_call_entries
from tools.registry import tool_error

PARALLEL = "parallel"

RpcHandler = Callable[..., str]

_serving = threading.local()


def in_parallel_call() -> bool:
    """Whether this thread runs a call of a ``parallel`` list. Such a call needs an id of its own: plugin hooks
    tell overlapping calls apart by id, and block a second call that looks like the first still running."""
    return getattr(_serving, "active", False)


def with_parallel(helpers: frozenset) -> frozenset:
    """``parallel`` comes with ``tool_call``, the helper that makes the session's other tools callable."""
    return helpers | {PARALLEL} if "tool_call" in helpers else helpers


def serve_rpc_request(handle: RpcHandler, request: dict, *, ended_cell: Optional[Callable[[], bool]] = None,
                      **limits: Any) -> Optional[str]:
    """``handle`` for one request, or for each call of a ``parallel`` request. None: a call ended the cell's
    turn, so the cell gets no reply and the calls after it never start."""
    allowed, counter = limits["allowed_tools"], limits["tool_call_counter"]
    if request.get("tool") != PARALLEL or PARALLEL not in allowed:
        return handle(request, **limits)
    args = request.get("args")
    calls = args.get("calls") if isinstance(args, dict) else None
    if not isinstance(calls, list):
        return tool_error('parallel() takes a list of (tool name, arguments dict) pairs, '
                          'for example [("read_file", {"path": "a.py"})].')
    planned = [_planned(call, allowed) for call in calls]
    results: list[Any] = [None] * len(calls)
    start = 0
    while start < len(calls):
        end = start
        while end < len(calls) and _overlaps(planned[end]):
            end += 1
        # A refused call is free, so only the calls the budget still covers join the run.
        run = range(start, min(end, start + max(0, limits["max_tool_calls"] - counter[0])))
        if len(run) > 1:
            _run_together(handle, planned, run, results, limits)
            start = run.stop
            continue
        call = planned[start]
        results[start] = call if isinstance(call, str) else _serve(handle, call, limits)
        if ended_cell is not None and ended_cell():
            return None
        start += 1
    return json.dumps([_decoded(result) for result in results])


def _planned(call: Any, allowed: frozenset) -> dict | str:
    """The request one pair stands for, or its error. A tool without a stub of its own goes through ``tool_call``."""
    if not (isinstance(call, list) and len(call) == 2 and isinstance(call[0], str) and isinstance(call[1], dict)):
        return tool_error("Each parallel() call is a (tool name, arguments dict) pair.")
    name, args = call
    if name == PARALLEL:
        return tool_error("parallel() cannot run inside parallel(); put all calls in one list.")
    if name not in allowed:
        name, args = "tool_call", {"calls": [{"name": name, "arguments": args}]}
    return {"tool": name, "args": args}


def _serve(handle: RpcHandler, call: dict, limits: dict[str, Any]) -> str:
    _serving.active = True
    try:
        return handle(call, **{**limits, "call_start": time.monotonic()})
    finally:
        _serving.active = False


def _target(call: dict) -> tuple[str, dict]:
    """The tool a request runs and its arguments, looking through ``tool_call``."""
    entries, error = normalize_tool_call_entries(call["args"]) if call["tool"] == "tool_call" else ([], None)
    if error or len(entries) != 1:
        return call["tool"], call["args"]
    return entries[0]["name"], entries[0]["arguments"]


def _overlaps(call: dict | str) -> bool:
    """Whether the agent loop runs this tool beside others. A file write always runs alone here."""
    if isinstance(call, str):
        return False
    name, args = _target(call)
    from agent.tool_dispatch_helpers import _classify_batch_admission  # health: allow PLC0415 -- cycle: it reaches tools.results during tool discovery
    admission = _classify_batch_admission(
        SimpleNamespace(function=SimpleNamespace(name=name, arguments=json.dumps(args))), None)
    return admission.barrier is None and not admission.is_writer


def _run_together(handle: RpcHandler, planned: list, run: range, results: list, limits: dict[str, Any]) -> None:
    """Run ``planned[i]`` for each i of *run* at the same time. Workers count and log into their own lists; only
    this thread touches the cell's, as each call finishes, so a cell killed midway reports what it had."""
    from agent.tool_executor import _MAX_TOOL_WORKERS  # health: allow PLC0415 -- cycle: tool_executor imports code_execution_rpc
    log, counter = limits["tool_call_log"], limits["tool_call_counter"]

    def one(index: int) -> tuple[int, str, list]:
        own: list = []
        return index, _serve(handle, planned[index], {**limits, "tool_call_log": own, "tool_call_counter": [0]}), own

    waiting = {index: _target(planned[index])[0] for index in run}
    log.in_flight = ", ".join(waiting.values())
    with DaemonThreadPoolExecutor(max_workers=min(len(run), _MAX_TOOL_WORKERS)) as pool:
        for future in as_completed([pool.submit(one, index) for index in run]):
            index, results[index], own = future.result()
            counter[0] += 1
            log.extend(own)
            del waiting[index]
            log.in_flight = ", ".join(waiting.values()) or None


def _decoded(result: str) -> Any:
    try:
        return json.loads(result)
    except ValueError:
        return result
