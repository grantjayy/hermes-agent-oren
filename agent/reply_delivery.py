"""Per-turn reply-text ownership, separate from a profile's security hold."""
from contextvars import ContextVar
from typing import Any

# Bound by the admitted execution, not inferred from prompt text or user-row boundaries.
reply_admission: ContextVar[str | None] = ContextVar('reply_admission', default=None)


# FORK-BEGIN joined-background-turn
def lift_silence_hold(agent: Any) -> None:
    """The model has a person's message now, so what it writes next in this turn answers them.

    Called where a steer or redirect enters the turn's messages; a background result that joins the turn does not
    come this way. The mark names the turn, so the next one is held again."""
    agent._silence_lifted_turn = getattr(agent, '_current_turn_id', '')


def awaits_verdict(agent: Any, *texts: Any, working: bool) -> bool:
    """Whether the verdict of an automation turn that may end in silence, still to come, decides if a message shows.

    Always, until a person joins the turn (``lift_silence_hold``). Then a message written while ``working``, beside
    tool calls, shows at once, unless a line of its ``texts`` is a silence marker. The closing reply still waits,
    and nothing streams: a marker is only known once the message is complete."""
    if getattr(agent, '_hold_silence_reply', False) is not True:
        return False
    if not working or getattr(agent, '_silence_lifted_turn', None) != getattr(agent, '_current_turn_id', ''):
        return True
    from gateway.response_filters import is_intentional_silence_response
    from session_rules.turns import flatten_message_text
    words = [agent._strip_think_blocks(flatten_message_text(text)) for text in texts]
    return any(is_intentional_silence_response(part) for text in words for part in (text, *text.splitlines()))


def without_marker_lines(text: str) -> str:
    """``text`` without its lines that are only a silence marker."""
    from gateway.response_filters import is_intentional_silence_response
    lines = text.splitlines()
    kept = [line for line in lines if not is_intentional_silence_response(line)]
    return text if len(kept) == len(lines) else "\n".join(kept).strip()


def show_joined_message(agent: Any, text: str, *, working: bool) -> None:
    """Send a whole message of a joined turn on the reply stream, where an ordinary turn has already streamed it.

    ``awaits_verdict`` lets it show only now that it is complete. The interim callback alone would not do: it is
    unset where ``display.interim_assistant_messages`` is off."""
    if (getattr(agent, '_hold_silence_reply', False) is not True or getattr(agent, '_hold_stream', False)
            or awaits_verdict(agent, text, working=working)):
        return
    if any([agent._call_quietly(callback, text) for callback in (agent.stream_delta_callback, agent._stream_callback)]):
        agent._record_streamed_assistant_text(text)
        agent._record_delivered_interim_text(text)


# FORK-END joined-background-turn
def reply_held(agent: Any) -> bool:
    """Neither a security hold nor a pending silence decision has previewed the reply."""
    return getattr(agent, '_hold_stream', False) is True or getattr(agent, '_hold_silence_reply', False) is True


def export_pending_reply(agent: Any, result: Any) -> None:
    """Export the hold's turn identity even when resume rewrote the user boundary."""
    if getattr(agent, '_hold_silence_reply', False) is True and isinstance(result, dict):
        result['silence_turn_id'] = agent._current_turn_id
# FORK-BEGIN joined-background-turn-result
        # A viewer gets the reply from here. Only marker lines: one stays, so that the verdict is still silence.
        for key in ('final_response', 'pre_transform_response'):
            if isinstance(text := result.get(key), str) and (shown := without_marker_lines(text)) != text:
                result[key] = shown or text.strip().splitlines()[0]
# FORK-END joined-background-turn-result
        result.setdefault('session_id', agent.session_id)
