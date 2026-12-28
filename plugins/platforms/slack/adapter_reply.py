# FORK-FILE slack-outside-channel-reply
"""Slack literal redirects and message formatting, split to keep the adapter bounded."""

from __future__ import annotations

import logging
import re
import time
from typing import TYPE_CHECKING

from gateway.platforms._shared import extra_or_secret as _extra_or_secret
from gateway.platforms.helpers import MD_LINK_LABEL, unescape_md_link_label

if TYPE_CHECKING:
    from .adapter import SlackAdapter

logger = logging.getLogger(__name__)


async def _reply_outside_channel(
    self: "SlackAdapter",
    *,
    channel_id: str,
    team_id: str,
    thread_ts: str,
    routing_text: str,
    bot_uid: str,
    user_id: str,
    event: dict,
    is_dm: bool,
) -> None:
    reply = _extra_or_secret(
        self.config.extra,
        "outside_channel_reply",
        "SLACK_OUTSIDE_CHANNEL_REPLY",
        "",
        blank_is_unset=False,
    )
    if not isinstance(reply, str):
        logger.warning(
            "[Slack] outside_channel_reply must be a string; redirect disabled"
        )
        return
    allowed = self._slack_allowed_channels()
    if (
        not reply
        or is_dm
        or not allowed
        or channel_id in allowed
        or (channel_id.startswith("G") and not event.get("channel_type"))
        or not thread_ts
        or not self._slack_message_mentions_self(routing_text, {bot_uid})
        or not user_id
        or self._event_declares_bot_sender(event)
    ):
        return
    if await self._resolve_user_is_bot(user_id, chat_id=channel_id, team_id=team_id):
        return
    now = time.monotonic()
    cooldowns = self._outside_channel_replies
    for key, deadline in list(cooldowns.items()):
        if deadline <= now:
            del cooldowns[key]
    key = (team_id, channel_id, thread_ts)
    if key in cooldowns:
        logger.debug("[Slack] Outside-channel redirect cooldown active")
        return
    # Reuse the adapter's thread-cache cap, but never evict a live cooldown:
    # saturation must suppress new replies, not let an old thread spam again.
    if len(cooldowns) >= self._MENTIONED_THREADS_MAX:
        logger.warning("[Slack] Outside-channel redirect cache full; reply suppressed")
        return
    # Reserve before the send await to prevent concurrent mentions duplicating a reply.
    # Keep the reservation on failure: delivery may have succeeded before a timeout.
    cooldowns[key] = now + 600.0
    result = await self.send(
        channel_id,
        reply,
        metadata={"team_id": team_id, "thread_id": thread_ts, "slack_verbatim": True},
    )
    if not result.success:
        raise RuntimeError(f"Slack outside-channel redirect failed: {result.error}")
    logger.info("[Slack] Outside-channel redirect sent")


def format_message(content: str) -> str:
    """Convert standard markdown to Slack mrkdwn.
    Tables are fenced first; code is protected from later passes; broadcast mentions are escaped
    before entity protection so output can't ping @channel."""
    from .adapter import (
        _wrap_markdown_tables,
        _SLACK_SPECIAL_MENTION_RE,
        _SLACK_HTML_ENTITY_RE,
        _SLACK_HTML_ENTITIES,
    )

    if not content:
        return content
    content = _wrap_markdown_tables(content)
    placeholders: dict = {}
    counter = [0]

    def _ph(value: str) -> str:
        """Stash value behind a placeholder immune to later passes."""
        key = f"\x00SL{counter[0]}\x00"
        counter[0] += 1
        placeholders[key] = value
        return key

    # <!everyone>/<!channel>/<!here> broadcast even from bots; escape the leading `<`.
    text = _SLACK_SPECIAL_MENTION_RE.sub(
        lambda m: m.group(0).replace("<", "&lt;", 1), content
    )

    def _protect_fence(m):
        # Slack renders the language tag literally, so drop it — only for a line-start
        # fence; a mid-line ``` is real content.
        block = m.group(0)
        if m.start() == 0 or m.string[m.start() - 1] == "\n":
            block = re.sub(r"\A```[^\s`]+[ \t]*(\r?\n)", r"```\1", block)
        return _ph(block)

    def _convert_markdown_link(m):
        url = m.group(2).strip()
        if url.startswith("<") and url.endswith(">"):
            url = url[1:-1].strip()
        return _ph(f"<{url}|{unescape_md_link_label(m.group(1))}>")

    def _convert_header(m):
        inner = re.sub(r"\*\*(.+?)\*\*", r"\1", m.group(1).strip())
        return _ph(f"*{inner}*")

    def _convert_bold(m):
        # Slack misses a closing * after a non-word char and silently truncates the
        # message; insert U+200B before it.
        inner = m.group(1)
        zw = "\u200b" if inner and not (inner[-1].isalnum() or inner[-1] == "_") else ""
        return _ph(f"*{inner}{zw}*")

    # Ordered passes: protect code/links/entities/quotes, escape, then convert emphasis.
    # Escaping unescapes first in ONE regex pass (sequential replaces would decode
    # "&amp;lt;" twice). ``None`` marks the escape step.
    passes = (
        (r"(```(?:[^\n]*\n)?[\s\S]*?```)", _protect_fence, 0),
        (r"(`[^`]+`)", lambda m: _ph(m.group(0)), 0),
        (
            r"(?<!!)\[(" + MD_LINK_LABEL + r")\]\(([^()]*(?:\([^()]*\)[^()]*)*)\)",
            _convert_markdown_link,
            0,
        ),
        (r"(<(?:[@#!]|(?:https?|mailto|tel):)[^>\n]+>)", lambda m: _ph(m.group(1)), 0),
        (r"^(>+\s)", lambda m: _ph(m.group(0)), re.MULTILINE),
        None,
        (r"^#{1,6}\s+(.+)$", _convert_header, re.MULTILINE),
        (r"\*\*\*(.+?)\*\*\*", lambda m: _ph(f"*_{m.group(1)}_*"), 0),
        (r"\*\*(.+?)\*\*", _convert_bold, 0),
        # *text* → _text_ only when non-whitespace touches both delimiters ("a * b * c" stays).
        (r"(?<!\*)\*(\S(?:[^*\n]*?\S)?)\*(?!\*)", lambda m: _ph(f"_{m.group(1)}_"), 0),
        (r"~~(.+?)~~", lambda m: _ph(f"~{m.group(1)}~"), 0),
    )
    for step in passes:
        if step is None:
            text = _SLACK_HTML_ENTITY_RE.sub(
                lambda m: _SLACK_HTML_ENTITIES[m.group(1)], text
            )
            text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        else:
            pattern, fn, flags = step
            text = re.sub(pattern, fn, text, flags=flags)
    for key in reversed(placeholders):
        text = text.replace(key, placeholders[key])
    return text
