# FORK-FILE retrieval
"""Turn-local retrieval expansion contracts shared by external plugins."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import logging
from typing import Any

from agent.memory_provider import is_trivial_prompt, spawn_context_thread

logger = logging.getLogger(__name__)

AUTHORED_EXCHANGE_LIMIT = 4


@dataclass(frozen=True)
class RetrievalQuery:
    session_id: str
    turn_id: str
    turn: int
    original: str
    query: str
    diagnostic: str


def human_view(row: Any) -> dict[str, Any] | None:
    from agent.context_compressor import user_originated_turn_view
    from agent.conversation_compression import _is_real_user_message

    view = user_originated_turn_view(row)
    if view is None or not _is_real_user_message(view):
        return None
    return view


def is_human_turn(row: Any) -> bool:
    return human_view(row) is not None


def eligible_consumers(agent: Any) -> frozenset[str]:
    from hermes_cli.lifecycle import has_hook

    consumers: set[str] = set()
    manager = getattr(agent, "_memory_manager", None)
    if manager is not None and any(
        getattr(provider, "name", "builtin") != "builtin"
        for provider in getattr(manager, "providers", ())
    ):
        consumers.add("memory")
    if has_hook("pre_llm_call") and "skill_view" in getattr(agent, "valid_tool_names", ()):
        consumers.add("hook")
    return frozenset(consumers)


def _hooks_beside_recall() -> frozenset[str]:
    """Plugin ids from the active profile's own config; a host-wide default must not grant this."""
    from hermes_cli.config import read_raw_config_readonly

    memory = read_raw_config_readonly().get("memory")
    names = memory.get("prefetch_alongside_hooks") if isinstance(memory, dict) else None
    return frozenset(name for name in names if isinstance(name, str)) if isinstance(names, list) else frozenset()


class ConcurrentRecall:
    """One turn's ordinary memory recall, run beside the ``pre_llm_call`` hooks that end the hook list.

    Recall sends the message to a memory service, so it starts only after every earlier hook has returned
    without a veto. An earlier hook can also register secrets that the recall scrub needs. The plugins that may
    run beside it are named in ``memory.prefetch_alongside_hooks``, because only the operator knows that a
    plugin never vetoes.
    """

    def __init__(self, recall: Callable[[], str]) -> None:
        self._recall = recall
        self._thread: Any = None
        self._text: str | None = None

    def invoke_hook(self, hook_name: str, **payload: Any) -> list[Any]:
        """``lifecycle.invoke_hook`` that starts recall before the named hooks at the end of the list."""
        from agent.safe_worker_policy import safe_worker_enabled
        from hermes_cli import lifecycle, plugins
        from hermes_cli.plugin_sdk.delivery import Delivery
        from hermes_cli.plugins_dispatch import OBSERVER_SCHEMA_VERSION

        beside = _hooks_beside_recall()
        manager = plugins._delivery_manager() if beside and not safe_worker_enabled() else None
        callbacks = tuple(manager._hooks.get(hook_name, ())) if manager is not None else ()
        split = len(callbacks)
        while split and manager._tracked_hook_owner(hook_name, callbacks[split - 1]) in beside:
            split -= 1
        if split == len(callbacks):
            return lifecycle.invoke_hook(hook_name, **payload)
        lifecycle._observe(hook_name, **payload)
        payload.setdefault("telemetry_schema_version", OBSERVER_SCHEMA_VERSION)
        results = manager._run_hook_callbacks(Delivery(hook_name, callbacks[:split], payload))
        if not any(isinstance(result, dict) and result.get("action") == "block" for result in results):
            self._start()
        return results + manager._run_hook_callbacks(Delivery(hook_name, callbacks[split:], payload))

    def _start(self) -> None:
        def run() -> None:
            self._text = self._recall()

        thread = spawn_context_thread(run, name="turn-memory-recall")
        try:
            thread.start()
        except RuntimeError as error:
            logger.warning("memory recall runs after the hooks: %s", error)
            return
        self._thread = thread

    def result(self) -> str | None:
        """Wait for a started recall; ``None`` when none ran and the caller must do it."""
        if self._thread is not None:
            self._thread.join()
        return self._text


def authored_exchanges(
    messages: list[Any], current_turn_user_idx: int, *, limit: int = AUTHORED_EXCHANGE_LIMIT,
) -> tuple[list[dict[str, str]], str]:
    from agent.context_compressor import is_compaction_summary_message
    from session_rules.turns import flatten_message_text

    prefix = messages[:current_turn_user_idx]
    spans: list[list[Any]] = []
    current: list[Any] | None = None
    for row in prefix:
        if isinstance(row, dict) and row.get("role") == "user":
            if current is not None:
                spans.append(current)
            current = [row]
        elif current is not None:
            current.append(row)
    if current is not None:
        spans.append(current)
    exchanges: list[dict[str, str]] = []
    for span in spans:
        view = human_view(span[0])
        if view is None:
            continue
        user_text = flatten_message_text(view.get("content"))
        if not user_text:
            continue
        final = next((row for row in reversed(span[1:]) if isinstance(row, dict) and row.get("role") != "user"), None)
        if not isinstance(final, dict) or final.get("role") != "assistant" or final.get("tool_calls"):
            continue
        assistant_text = flatten_message_text(final.get("content"))
        if not assistant_text:
            continue
        exchanges.append({"user": user_text, "assistant": assistant_text})
    status = "complete"
    if not exchanges and prefix:
        status = "unavailable"
    if any(is_compaction_summary_message(row) for row in prefix):
        status = "after_compaction" if exchanges else "unavailable"
    return exchanges[-limit:], status


def expand_for_turn(
    agent: Any, *, current_row: Any, original: Any, turn_id: str, messages: list[Any],
    current_turn_user_idx: int, sidecar_possible: bool, consumers: frozenset[str],
) -> RetrievalQuery | None:
    from hermes_cli.lifecycle import invoke_hook

    if (
        not consumers or not isinstance(original, str) or is_trivial_prompt(original)
        or not sidecar_possible or not is_human_turn(current_row)
    ):
        return None
    history, history_status = authored_exchanges(messages, current_turn_user_idx)
    payload = {
        "session_id": agent.session_id, "turn_id": turn_id, "turn": agent._user_turn_count,
        "user_message": original, "authored_history": history, "history_status": history_status,
        "is_first_turn": not bool(messages[:current_turn_user_idx]), "model": agent.model,
        "platform": getattr(agent, "platform", None) or "",
        "parent_session_id": getattr(agent, "_parent_session_id", None) or "",
    }
    for result in invoke_hook("expand_retrieval_query", **payload):
        if not isinstance(result, dict):
            logger.warning("invalid retrieval expansion result")
            continue
        query, diagnostic = result.get("query"), result.get("diagnostic")
        if result.get("session_id") != payload["session_id"] or result.get("turn_id") != turn_id:
            logger.warning("foreign retrieval expansion result")
            continue
        if not isinstance(query, str) or not query.strip() or not isinstance(diagnostic, str) or not diagnostic:
            logger.warning("invalid retrieval expansion result")
            continue
        return RetrievalQuery(agent.session_id, turn_id, agent._user_turn_count, original, query, diagnostic)
    return None
