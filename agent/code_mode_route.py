# FORK-FILE code-mode-bridge
"""The calling session's own handlers for ``tool_call`` from a local execute_code cell.

A cell's Tool Search helpers run on the session kernel's RPC thread through ``tools.calls``. That
path knows the session's registry toolsets but not the agent, so a tool the agent serves itself (an
agent-level tool, a context-engine or memory-provider tool) or lists directly could not be found or
called from Python. ``run_agent`` binds one ``CellToolRoute`` around each tool batch; the cell's
``CellAuthority`` copies it at cell start, so a reused kernel always reaches the agent and messages
list of the batch whose cell runs. The kernel process itself only ever receives JSON.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any, Optional

from tools.calls import RoutedCall, bound_sandbox_session_route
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

    def deferred_defs(self) -> list[dict[str, Any]]:
        """The agent's deferred post-build tools, read at call time so a mid-session refresh is current."""
        return list(getattr(self.agent, "_deferred_post_build_tools", None) or [])

    def plan(self, tool_call_args: dict[str, Any], *, task_id: str,
             call_id: Optional[str]) -> RoutedCall | str | None:
        """How one cell ``tool_call`` runs: ``None`` keeps the native nested route, a string is the
        refusal the top-level executor gives, and a ``RoutedCall`` runs through the session's handler."""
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
        executor = self._executor(kind, name, task_id, call_id)
        return RoutedCall(name, args, executor) if executor else tool_error(deferral.scope_block_reason(name))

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
            return RoutedCall(name, args, None)
        executor = self._executor(kind, name, task_id, call_id)
        return RoutedCall(name, args, executor) if executor else tool_error(scope_block_reason(name))

    def _executor(self, kind: str, name: str, task_id: str, call_id: Optional[str]) -> ToolExecutor | None:
        if kind == "inline":
            return self._inline(name, task_id, call_id)
        return self._context_engine(name) if kind == "context_engine" else self._memory_provider(name)

    def _inline(self, name: str, task_id: str, call_id: Optional[str]) -> ToolExecutor | None:
        """The agent's own inline executor (agent/inline_tool_executors.py), with the cell's task id, its
        child call id and this batch's live messages."""
        from agent.inline_tool_executors import INLINE_TOOL_EXECUTORS, InlineToolContext  # health: allow PLC0415 -- agent-side table loads only on a routed call
        inline = INLINE_TOOL_EXECUTORS.get(name)
        if inline is None:
            return None
        agent, context = self.agent, InlineToolContext(task_id, call_id, self.messages)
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
