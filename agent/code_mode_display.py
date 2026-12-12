# FORK-FILE code-mode-bridge
"""The saved-history view of a local execute_code cell whose result the model reads in the external-data envelope.

``agent/code_mode_route.py`` ``cell_result_content`` stores such a cell's result as the model reads it: the cell's
JSON inside the envelope of the external-content tool its tool_call ran, so every replay keeps the warning. The
desktop draws an execute_code row from that JSON (status, output, exit code, Copy), as it drew the live row. A
saved-history read (``hermes_cli/web_routers/sessions.py``) shows the stored content without the envelope; the
bounded preview slices the same JSON in SQL (``persistence/sqlite/conversation/_store/tool_preview.py``). Stored
and replayed content never change.
"""

from __future__ import annotations

from typing import Any

# The envelope's own delimiters (agent/tool_dispatch_helpers.py _maybe_wrap_untrusted).
_HEAD = '<untrusted_tool_result source="'
_TAIL = "\n</untrusted_tool_result>"


def cell_result_for_display(message: dict[str, Any]) -> dict[str, Any]:
    """``message`` with its content as the desktop shows it: for an execute_code row that starts with an
    envelope the native formatting wrote, the content inside it, without the model-only elision notice, plus
    whatever follows the envelope. Any other row, or an envelope that re-wrapping does not reproduce byte for
    byte, is returned unchanged."""
    content = message.get("content")
    if (message.get("role") != "tool" or message.get("tool_name") != "execute_code"
            or not isinstance(content, str) or not content.startswith(_HEAD)):
        return message
    header_end = content.find('">\n', len(_HEAD))
    body_start = content.find("\n\n", header_end) if header_end > 0 else -1
    body_end = content.find(_TAIL, body_start) if body_start > 0 else -1
    if body_end < 0:
        return message
    # health: allow PLC0415 -- the formatting helpers load only for such a row
    from agent.tool_dispatch_helpers import _UPSTREAM_ELISION_NOTICE, _is_untrusted_tool, _maybe_wrap_untrusted
    source, body, after = content[len(_HEAD):header_end], content[body_start + 2:body_end], body_end + len(_TAIL)
    if not _is_untrusted_tool(source) or _maybe_wrap_untrusted(source, body) != content[:after]:
        return message
    return {**message, "content": body.removesuffix(_UPSTREAM_ELISION_NOTICE) + content[after:]}
