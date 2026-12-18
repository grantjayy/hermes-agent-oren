# FORK-FILE code-mode-bridge
"""The calling session's own handlers for ``tool_call`` from a local execute_code cell.

A cell's Tool Search helpers run on the session kernel's RPC thread through ``tools.calls``. That
path knows the session's registry toolsets but not the agent, so a tool the agent serves itself (an
agent-level tool, a context-engine or memory-provider tool) or lists directly could not be found or
called from Python. ``run_agent`` binds one ``CellToolRoute`` around each tool batch; the cell's
``CellAuthority`` copies it at cell start, so a reused kernel always reaches the agent and messages
list of the batch whose cell runs. The kernel process itself only ever receives JSON.

What the top-level executor does around a tool's result, a routed call gets too: a card tool's own
desktop row (``_CardRow``), and the external-data envelope on the model-facing result of a cell that
fed external content to Python (``cell_result_content``).
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Optional

from tools.calls import RoutedCall, bound_sandbox_session_route, sandbox_bridge_scope, sandbox_session_route
from tools.code_execution_rpc import cell_turn_end
from tools.registry import tool_error

logger = logging.getLogger(__name__)

# pre_registry_route kinds the agent serves itself instead of a registry handler (agent-level inline
# tools, the context engine, the memory provider): tool_call runs them through the agent's own executor.
ROUTED_KINDS = frozenset({"inline", "context_engine", "memory_provider"})

ToolExecutor = Callable[[dict[str, Any]], Any]


class CellToolRoute:
    """One tool batch's agent and live messages list, host side only."""

    def __init__(self, agent: Any, messages: list[dict[str, Any]]) -> None:
        self.agent = agent
        self.messages = messages
        # Cell call id -> the first external-content tool a routed call of that cell ran.
        self._external: dict[str, str] = {}

    def deferred_defs(self) -> list[dict[str, Any]]:
        """The agent's deferred post-build tools, read at call time so a mid-session refresh is current."""
        return list(getattr(self.agent, "_deferred_post_build_tools", None) or [])

    def plan(self, tool_call_args: dict[str, Any], *, task_id: str,
             call_id: Optional[str]) -> RoutedCall | str | None:
        """How one cell ``tool_call`` runs: ``None`` keeps the native nested route, a string is the
        refusal the top-level executor gives, and a ``RoutedCall`` runs through the session's handler."""
        planned = self._plan(tool_call_args, task_id=task_id, call_id=call_id)
        if isinstance(planned, RoutedCall):
            self._note_external(planned.name)
        return planned

    def external_source(self, cell_call_id: str) -> Optional[str]:
        """The external-content tool a routed call of this cell ran, once; None when it ran none."""
        return self._external.pop(cell_call_id, None)

    def _note_external(self, name: str) -> None:
        """Record a routed call the native result classifier treats as external content, under the cell's
        call id as its result message carries it."""
        # health: allow PLC0415 -- agent-side helpers load only on a routed call
        from agent.tool_dispatch_helpers import _is_untrusted_tool, _normalize_tool_call_id
        scope = sandbox_bridge_scope()
        if scope is not None and scope.cell_call_id and _is_untrusted_tool(name):
            self._external.setdefault(_normalize_tool_call_id(scope.cell_call_id), name)

    def _plan(self, tool_call_args: dict[str, Any], *, task_id: str,
              call_id: Optional[str]) -> RoutedCall | str | None:
        # health: allow PLC0415 -- agent-side lookups load only when a cell calls tool_call
        from agent.inline_tool_executors import pre_registry_route
        from agent.tool_executor import _unwrap_tool_search_call
        from tools import deferral
        from tools.connectors import is_connector_name

        entries, err = deferral.normalize_tool_call_entries(tool_call_args)
        if err or len(entries) != 1 or is_connector_name(entries[0]["name"]):
            return None  # the native bridge refuses or batches it as it does at the top level
        name = entries[0]["name"]
        if name in (getattr(self.agent, "valid_tool_names", None) or ()):
            return self._direct(name, entries[0]["arguments"], task_id, call_id)
        kind = pre_registry_route(name, self.agent)
        if kind not in ROUTED_KINDS:
            return None
        # The top-level executor's own scope check and argument validation, against the session's
        # current toolsets and the deferred tool's post-build schema.
        resolved, args, block = _unwrap_tool_search_call(self.agent, deferral.TOOL_CALL_NAME, tool_call_args,
                                                         flatten_probe=False)
        if block is not None:
            return block if _is_error_body(block) else tool_error(block)
        if resolved != name:
            # Fail closed: a tool the agent serves never falls through to another handler.
            _, _, reason = deferral.resolve_underlying_call(tool_call_args)
            return tool_error(reason or deferral.scope_block_reason(name))
        routed = self._routed(kind, name, args, task_id, call_id, direct=False)
        return routed or tool_error(deferral.scope_block_reason(name))

    def _direct(self, name: str, args: dict[str, Any], task_id: str, call_id: Optional[str]) -> RoutedCall | str:
        """A tool the session lists directly: checked against the session's own definition of it, then run
        by the handler the top-level executor picks (the agent's own for agent-served tools, else the
        registry's through the plain nested call)."""
        # health: allow PLC0415 -- agent-side lookups load only when a cell calls tool_call
        from agent.inline_tool_executors import pre_registry_route
        from tools.deferral import scope_block_reason
        definition = next((tool.get("function") for tool in getattr(self.agent, "tools", None) or ()
                           if (tool.get("function") or {}).get("name") == name), None)
        if not isinstance(definition, dict):
            return tool_error(scope_block_reason(name))
        if (refusal := _direct_call_refusal(name, args, definition)) is not None:
            return refusal
        kind = pre_registry_route(name, self.agent)
        if kind not in ROUTED_KINDS:
            return RoutedCall(name, args, None, direct=True)
        return self._routed(kind, name, args, task_id, call_id, direct=True) or tool_error(scope_block_reason(name))

    def _routed(self, kind: str, name: str, args: dict[str, Any], task_id: str, call_id: Optional[str], *,
                direct: bool) -> RoutedCall | None:
        """The call through the session's own handler; a card tool also gets its desktop row."""
        row = _CardRow(self.agent, name, call_id) if name in CARD_TOOLS else None
        executor = self._executor(kind, name, task_id, call_id, row)
        if executor is None:
            return None
        if row is None:
            return RoutedCall(name, args, executor, direct=direct)
        return RoutedCall(name, args, row.around(executor), direct=direct, finish=row.finish)

    def _executor(self, kind: str, name: str, task_id: str, call_id: Optional[str],
                  row: Optional[_CardRow]) -> ToolExecutor | None:
        if kind == "inline":
            return self._inline(name, task_id, call_id, row)
        return self._context_engine(name) if kind == "context_engine" else self._memory_provider(name)

    def _inline(self, name: str, task_id: str, call_id: Optional[str], row: Optional[_CardRow]) -> ToolExecutor | None:
        """The agent's own inline executor (agent/inline_tool_executors.py), with the cell's task id, its
        child call id, this batch's live messages, a card tool's row start at its card request and the
        kernel's end of the turn for this call."""
        from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext  # health: allow PLC0415 -- agent-side table loads only on a routed call
        inline = INLINE_TOOL_EXECUTORS.get(name)
        if inline is None:
            return None
        agent = self.agent
        context = InlineToolContext(task_id, call_id, self.messages, before_card=row.start if row is not None else None,
                                    end_turn=_kernel_turn_end(agent))
        return lambda args: inline(agent, args, context)

    def _context_engine(self, name: str) -> ToolExecutor:
        """agent/tool_executor.py's context-engine dispatch, with this batch's live messages."""
        agent, messages = self.agent, self.messages

        def execute(args: dict[str, Any]) -> Any:
            try:
                return agent.context_compressor.handle_tool_call(name, args, messages=messages)
            except Exception as exc:  # health: allow BLE001 -- the top-level executor returns the same error body
                logger.error("context_engine.handle_tool_call raised for %s: %s", name, exc, exc_info=True)
                return json.dumps({"error": f"Context engine tool '{name}' failed: {exc}"})
        return execute

    def _memory_provider(self, name: str) -> ToolExecutor:
        """agent/tool_executor.py's memory-provider dispatch, with the session's gateway key."""
        agent = self.agent

        def execute(args: dict[str, Any]) -> Any:
            try:
                return agent._memory_manager.handle_tool_call(
                    name, args, caller_gsk=(getattr(agent, "_gateway_session_key", "") or ""))
            except Exception as exc:  # health: allow BLE001 -- the top-level executor returns the same error body
                logger.error("memory_manager.handle_tool_call raised for %s: %s", name, exc, exc_info=True)
                return json.dumps({"error": f"Memory tool '{name}' failed: {exc}"})
        return execute


# Inline tools whose call can show the user a card and wait for the answer. The desktop draws that card
# only on the call's own tool row (its id and arguments), so a cell call of one needs that row as well.
CARD_TOOLS = frozenset({"set_theme", "setup_beat"})


class _CardRow:
    """The desktop row of one cell call to a card tool: the start and completion callbacks the top-level
    executor fires (agent/tool_executor.py), under the call's child id and its display arguments (the final
    ones, after the call's hooks, middleware and approval). Started when the session's handler asks the user
    through its card, before the card is sent: setup_beat at its card request (InlineToolContext.before_card),
    after its own checks; set_theme for a picker, its only card. Completed once with the call's result, before
    the cell receives it or, for a card the user wrote past, before the call ends the cell's turn
    (``_kernel_turn_end``). A call that asks nothing (a blocked call, a recorded, skipped or refused beat,
    applied theme values) draws no row."""

    def __init__(self, agent: Any, name: str, call_id: Optional[str]) -> None:
        self.agent, self.name, self.call_id = agent, name, call_id
        self.args: dict[str, Any] = {}
        self.shown: Optional[dict[str, Any]] = None

    def around(self, execute: ToolExecutor) -> ToolExecutor:
        def run(args: dict[str, Any]) -> Any:
            self.args = args
            if self.name == "set_theme" and args.get("picker") is not None:
                self.start()
            return execute(args)
        return run

    def start(self) -> None:
        if self.shown is not None:
            return
        # health: allow PLC0415 -- agent-side helpers load only on a routed card call
        from agent.display import redact_tool_args_for_display
        from agent.tool_executor import _safe_callback
        self.shown = dict(redact_tool_args_for_display(self.name, self.args) or self.args)
        _safe_callback(getattr(self.agent, "tool_start_callback", None), "Tool start",
                       self.call_id, self.name, self.shown)

    def finish(self, result: Any) -> None:
        if self.shown is not None:
            from agent.tool_executor import _safe_callback  # health: allow PLC0415 -- see start()
            _safe_callback(getattr(self.agent, "tool_complete_callback", None), "Tool complete",
                           self.call_id, self.name, self.shown, result)


def _kernel_turn_end(agent: Any) -> Optional[Callable[[], None]]:
    """How a call of a local kernel cell ends the turn, as a new message ends it at the top level (a setup card
    the user wrote past): recorded on the call's ``CellTurnEnd``, and done by the kernel after the RPC server
    has counted the call, in place of its reply (tools/code_kernel.py). Python never resumes, so it cannot
    show another card while the user's message waits for the turn to end. None outside such a call: the
    executor then ends the turn at once."""
    turn_end = cell_turn_end()
    if turn_end is None:
        return None
    from agent.interrupt_control import _REASON_NEW_MESSAGE  # health: allow PLC0415 -- agent-side helpers load only on a routed call

    def request() -> None:
        # unless_pending: an interrupt already pending (the user's Stop, their message, a redirect) keeps its
        # cause; the kernel then sends the reply as usual, and that interrupt ends the cell.
        turn_end.end = lambda: agent.interrupt(tool_reason=_REASON_NEW_MESSAGE, unless_pending=True)
    return request


def cell_result_content(call_id: str, content: Any) -> Any:
    """The model-facing content of one tool result message of this batch (agent/tool_dispatch_helpers.py
    make_tool_result_message). When it is the result of a cell whose routed tool_call ran a tool that returns
    external content, the content gets that tool's native result formatting (elision notice, external-data
    envelope), as the same tool's own result would; anything else is returned unchanged. Python, the cell's
    JSON and the UI see the result without it."""
    route = sandbox_session_route()
    source = route.external_source(call_id) if isinstance(route, CellToolRoute) and call_id else None
    if source is None:
        return content
    # health: allow PLC0415 -- loads only for such a cell
    from agent.tool_dispatch_helpers import _maybe_append_elision_notice, _maybe_wrap_untrusted
    return _maybe_wrap_untrusted(source, _maybe_append_elision_notice(source, content))


def _is_error_body(text: str) -> bool:
    """True for the native JSON validation body; the scope block is plain text."""
    try:
        body = json.loads(text)
    except ValueError:
        return False
    return isinstance(body, dict) and "error" in body


def _direct_call_refusal(name: str, args: dict[str, Any], definition: dict[str, Any]) -> Optional[str]:
    """The native deferred-call argument checks (``tools.deferral.validate_deferred_call_args``: required
    probe, the same coercion, jsonschema with a built-in tool's own upper limits left to its handler) run
    against the session's own definition of a direct tool, which may differ from the registered one or
    have no registry entry at all. Fails open like the native check."""
    # health: allow PLC0415 -- the validator modules load only when a cell calls a direct tool
    from tools import deferral
    from tools.arg_coercion import coerce_tool_args
    from tools.registry import registry
    params = definition.get("parameters")
    if not isinstance(params, dict):
        return None
    required = params.get("required")
    missing = [key for key in required if isinstance(key, str) and key not in args] if isinstance(required, list) else []
    if missing:
        return deferral._validation_error(
            f"tool_call to '{name}' is missing required argument(s): {', '.join(missing)}. The tool was NOT invoked.",
            path="arguments", constraint="required", parameters=params)
    try:
        # health: allow PLC0415 -- optional dependency, imported where the native check imports it
        from jsonschema.exceptions import best_match
        from jsonschema.validators import validator_for
        schema = deferral._schema_for_local_validation(params)
        if deferral._schema_has_external_ref(schema):
            return None
        try:
            candidate = coerce_tool_args(name, dict(args))
        except Exception:  # health: allow BLE001 -- validate the call as sent, as the native check does
            candidate = dict(args)
        validator_cls = validator_for(schema)
        validator_cls.check_schema(schema)
        errors = validator_cls(schema).iter_errors(candidate)
        entry = registry.get_entry(name)
        if entry is not None and registry.is_builtin(entry):
            own_parameters = entry.schema.get("parameters")
            errors = (error for error in errors if not deferral._handler_applies_the_limit(error, own_parameters))
        error = best_match(errors)
    except Exception:  # health: allow BLE001 -- never block dispatch on a validator failure, as natively
        logger.debug("direct tool_call argument validation failed for %s", name, exc_info=True)
        return None
    if error is None:
        return None
    path = deferral._validation_path(error)
    constraint = str(getattr(error, "validator", None) or "schema")
    detail = re.sub(r"\s+", " ", str(error.message)).strip()
    detail = detail if len(detail) <= 600 else detail[:597] + "..."
    return deferral._validation_error(
        f"tool_call to '{name}' failed argument validation at {path} ({constraint}): {detail}. "
        "The tool was NOT invoked.", path=path, constraint=constraint, parameters=params)


@contextmanager
def bound_cell_tool_route(agent: Any, messages: list[dict[str, Any]]) -> Iterator[None]:
    """Bind this tool batch's route for any execute_code cell the batch runs."""
    with bound_sandbox_session_route(CellToolRoute(agent, messages)):
        yield
