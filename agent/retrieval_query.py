# FORK-FILE retrieval
"""Turn-local retrieval expansion contracts shared by external plugins."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

from agent.memory_provider import is_trivial_prompt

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


def begin_shared_recall(agent: Any, query: RetrievalQuery | None) -> None:
    """Let external memory start this turn's recall while the ``pre_llm_call`` hooks run.

    Optional for a provider (``begin_recall``). ``MemoryManager.prefetch_all`` still collects the result
    in its usual place, so this applies the gates of that call and starts nothing it would refuse.
    """
    from agent.memory_manager import _redact_for_provider

    manager = getattr(agent, "_memory_manager", None)
    if query is None or manager is None:
        return
    starts = [begin for provider in manager.providers if callable(begin := getattr(provider, "begin_recall", None))]
    if not starts or manager._fork_turn_hooks_suppressed() or not manager._owner_allows("prefetch"):
        return
    # prefetch_all sends a cleaned message, and a provider then refuses the shared query.
    if _redact_for_provider(manager._strip_skill_scaffolding(query.original)) != query.original:
        return
    for begin in starts:
        try:
            begin(query)
        except Exception as error:
            logger.warning("early memory recall failed to start: %s", type(error).__name__)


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
