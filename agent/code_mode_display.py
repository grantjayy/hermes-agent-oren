# FORK-FILE code-mode-bridge
"""The saved-history view of a local execute_code cell whose result the model reads in the external-data envelope.

``agent/code_mode_route.py`` ``cell_result_content`` stores such a cell's result as the model reads it: the cell's
JSON inside the envelope of the external-content tool its tool_call ran, so every replay keeps the warning. The
cell's JSON is the first line of the envelope body. Native notices for the model follow it: the elision notice or a
tool-loop warning inside the envelope, a plugin or editor note after it. The desktop draws an execute_code row from
one whole JSON value (status, output, exit code, Copy), as it drew the live row, so a saved-history read
(``hermes_cli/web_routers/sessions.py``) shows that JSON alone. The bounded preview slices the same JSON in SQL
(``persistence/sqlite/conversation/_store/tool_preview.py``) for exactly the rows recognized here, so Show all is
the whole of what the preview cut. Stored and replayed content never change.
"""

from __future__ import annotations

import json
from typing import Any, NoReturn

# The envelope's own delimiters (agent/tool_dispatch_helpers.py _maybe_wrap_untrusted).
_HEAD = '<untrusted_tool_result source="'
_TAIL = "\n</untrusted_tool_result>"


def _not_json(constant: str) -> NoReturn:
    # SQLite json_valid and the desktop's JSON.parse reject NaN and Infinity, which Python's json accepts.
    raise ValueError(constant)


def cell_result_for_display(message: dict[str, Any]) -> dict[str, Any]:
    """``message`` with its content as the desktop shows it: for an execute_code row that starts with an
    envelope the native formatting wrote, the cell JSON on the first line of the envelope body. Any other row,
    an envelope that re-wrapping does not reproduce byte for byte, or a body that does not open with a JSON line,
    is returned unchanged."""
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
    from agent.tool_dispatch_helpers import _is_untrusted_tool, _maybe_wrap_untrusted
    source, body, after = content[len(_HEAD):header_end], content[body_start + 2:body_end], body_end + len(_TAIL)
    if not _is_untrusted_tool(source) or _maybe_wrap_untrusted(source, body) != content[:after]:
        return message
    # JSON text has no raw newline, so the first line is the whole cell JSON; printed notice-like text stays inside.
    cell = body.partition("\n")[0]
    try:
        json.loads(cell, parse_constant=_not_json)
    except ValueError:
        return message
    return {**message, "content": cell}
