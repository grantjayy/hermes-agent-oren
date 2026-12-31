"""Display-only Codex commentary projection shared by REST and gateway history.

Provider items and the stored reasoning string remain untouched for model replay.
Only the projected fields may be used for public transcript text.
"""

import json
from contextlib import contextmanager
from typing import Any

from agent.redact import redact_sensitive_text
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from utils import is_truthy_value


@contextmanager
def _owning_home(home):
    token = set_hermes_home_override(str(home)) if home is not None else None
    try:
        yield
    finally:
        if token is not None:
            reset_hermes_home_override(token)


# display_metadata flag on a ``hold_stream`` turn's published reply: its commentary items stay for
# model replay, but the transform never saw them, so no history projection shows them.
COMMENTARY_WITHHELD = "commentary_withheld"


def visible_commentary(text: str, *, strip_thinking=None) -> str:
    """Use the same think stripping, memory-context fence and secret redaction as live delivery."""
    from agent.memory_context import fence_recalled_context

    if strip_thinking is None:
        from agent.agent_runtime_helpers import strip_think_blocks

        strip_thinking = lambda value: strip_think_blocks(None, value)

    visible = fence_recalled_context(strip_thinking(text).strip())
    return redact_sensitive_text(visible) if visible else visible


def _phase_message_items(message: dict, phases: frozenset[str | None]) -> list[str]:
    items = message.get("codex_message_items")
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except (TypeError, ValueError):
            return []
    if not isinstance(items, list):
        return []
    result = []
    for item in items:
        if (
            not isinstance(item, dict)
            or item.get("type") != "message"
            or item.get("role") != "assistant"
        ):
            continue
        phase, content = item.get("phase"), item.get("content")
        if phase is not None and not isinstance(phase, str):
            continue
        normalized_phase = phase.strip().lower() if isinstance(phase, str) else None
        if normalized_phase not in phases or not isinstance(content, list):
            continue
        # Keep whitespace-only parts, as live delivery does: a newline can make the next tag a block.
        text = "".join(
            part["text"]
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "output_text"
            and isinstance(part.get("text"), str)
        ).strip()
        if text:
            result.append(text)
    return result


def commentary_items(message: dict) -> list[str]:
    return _phase_message_items(message, frozenset({"commentary"}))


def _final_items(message: dict) -> list[str]:
    # Unphased assistant messages are normalized as final content too.
    return _phase_message_items(message, frozenset({"final", "final_answer", None}))


def _without_flattened_commentary(reasoning: str, commentary: list[str]) -> str:
    """Omit exact whole-line public segments from a display copy, not source data.

    Current normalization separates parts with two newlines; older rows may
    have one. If a private segment happens to be identical, origin is ambiguous:
    omit both occurrences rather than leaking the public text or choosing the
    wrong one. Surrounding reasoning is retained in its original line style.
    """
    remaining = reasoning
# FORK-BEGIN joined-background-turn-masked-commentary
    # The stored reasoning is masked and the provider's items are not, so words with a secret differ in the two.
    from agent.reasoning_summaries import _redact_reasoning_text
    segments = {text if text in reasoning else _redact_reasoning_text(text) for text in commentary}
    for text in sorted(segments, key=len, reverse=True):
# FORK-END joined-background-turn-masked-commentary
        search_from = 0
        while (at := remaining.find(text, search_from)) >= 0:
            end = at + len(text)
            if (at == 0 or remaining[at - 1] == "\n") and (
                end == len(remaining) or remaining[end] == "\n"
            ):
                before, after = remaining[:at], remaining[end:]
                prefix, suffix = before.rstrip("\n"), after.lstrip("\n")
                separator = (
                    "\n\n"
                    if before.endswith("\n\n") or after.startswith("\n\n")
                    else "\n"
                )
                remaining = prefix + (separator if prefix and suffix else "") + suffix
                search_from = 0
            else:
                search_from = end
    return remaining


# FORK-BEGIN joined-background-turn
# display_metadata flag on a row that showed at once because a person had joined its background turn.
SHOWN_IN_JOINED_TURN = "shown_in_joined_turn"
_AUTOMATION_TURN_KEYS = (SHOWN_IN_JOINED_TURN, "pending_silence_turn", "settled_silence_turn")


def _without_marker(message: dict, text: str) -> str:
    """``text`` of ``message`` as live delivery sends it: no silence marker line in an automation turn, and none that
    closes any other reply. A bare marker stays there, because a person may have asked for it."""
    from agent.reply_delivery import without_marker_lines
    from gateway.response_filters import strip_trailing_silence_marker

    metadata = message.get("display_metadata") or {}
    automation = any(metadata.get(key) for key in _AUTOMATION_TURN_KEYS)
    return (without_marker_lines if automation else strip_trailing_silence_marker)(text)


def private_reasoning(message: dict, reasoning: Any) -> Any:
    """``reasoning`` of ``message`` without the public words that Codex repeats in it."""
    return _without_flattened_commentary(reasoning, commentary_items(message)) if isinstance(reasoning, str) else reasoning


def _without_silence_marker(message: Any) -> Any:
    """Display copy of an assistant row without the marker its stored text keeps for the model."""
    if (not isinstance(message, dict) or message.get("role") != "assistant"
            or message.get("display_kind") == "hidden"):
        return message
    text = message.get("display_content", message.get("content", message.get("text")))
    if "display_content" not in message and (text is None or isinstance(text, str) and not text.strip()):
        text = "\n".join(_final_items(message))  # Desktop draws these where the row has no text
    if not isinstance(text, str) or (shown := _without_marker(message, text)) == text:
        return message
    return {**message, "display_content": shown, **({} if "content" in message else {"text": shown})}


# FORK-END joined-background-turn
def _project_one(message: dict, *, enabled: bool) -> dict:
# FORK-BEGIN joined-background-turn-hidden-reasoning
    if message.get("role") != "assistant":
        return message
    if message.get("display_kind") == "hidden":
        # Desktop draws the stored reasoning of a hidden row too, and Codex repeats the row's public words there.
        reasoning = message.get("reasoning") or message.get("reasoning_content") or message.get("reasoning_details")
        private = private_reasoning(message, reasoning)
        return message if private == reasoning else {**message, "display_reasoning": private}
# FORK-END joined-background-turn-hidden-reasoning
    raw = commentary_items(message)
    if not raw:
        return message
    projected = dict(message)
    # A disabled profile must not recover raw sidecar text on the frontend.
    projected["display_commentary"] = []
    if enabled and not (message.get("display_metadata") or {}).get(COMMENTARY_WITHHELD):
        projected["display_commentary"] = [
# FORK-BEGIN joined-background-turn-commentary-marker
            part for text in raw if (part := _without_marker(message, visible_commentary(text)))
# FORK-END joined-background-turn-commentary-marker
        ]
    reasoning = (
        message.get("reasoning")
        or message.get("reasoning_content")
        or message.get("reasoning_details")
        or ""
    )
    if isinstance(reasoning, str):
        projected["display_reasoning"] = _without_flattened_commentary(reasoning, raw)

    # A nonempty canonical answer can also be filled by stream recovery after
    # the provider sidecar was captured. Without a matching final item there
    # is no way to distinguish "commentary + final" from a real final that
    # merely starts with the same words. Never delete canonical answer bytes.
    # Sanitize the display copy when it contains raw commentary and avoid
    # duplicating a leading commentary item in a separate Desktop bubble.
    content = message.get(
        "display_content", message.get("content", message.get("text"))
    )
    if isinstance(content, str) and any(text in content for text in raw):
        finals = _final_items(message)
        if not (finals and content.strip() == "\n".join(finals)):
            projected["display_content"] = visible_commentary(content)
            if any(content.startswith(text) for text in raw):
                projected["display_commentary"] = []
    return projected


def project_history_commentary(messages: list[dict], *, home: Any = None) -> list[dict]:
    """Project a batch inside the owning profile's config and redaction scope."""
# FORK-BEGIN joined-background-turn-history-marker
    messages = [_without_silence_marker(message) for message in messages]
    joined = False
# FORK-END joined-background-turn-history-marker
    if not any(
        isinstance(message, dict) and message.get("codex_message_items")
        for message in messages
    ):
        return messages
    with _owning_home(home):
        from hermes_cli.config import load_config

        try:
            display = load_config().get("display") or {}
            enabled = is_truthy_value(
                display.get("show_commentary"), default=True
            ) and is_truthy_value(
                display.get("interim_assistant_messages"), default=True
            )
# FORK-BEGIN joined-background-turn-history-policy
            # What a joined turn has shown stays shown where interim messages are off, like its live text.
            joined = is_truthy_value(display.get("show_commentary"), default=True)
# FORK-END joined-background-turn-history-policy
        except Exception:
            enabled = False  # unreadable policy must not publish raw provider items
        return [
# FORK-BEGIN joined-background-turn-history-row
            _project_one(message, enabled=enabled or (
                joined and bool((message.get("display_metadata") or {}).get(SHOWN_IN_JOINED_TURN))))
# FORK-END joined-background-turn-history-row
            if isinstance(message, dict)
            else message
            for message in messages
        ]
