# FORK-FILE mask-spaced-passwords
"""Masking for an environment that a program prints as a mapping: ``print(os.environ)`` and its relatives.

The output of a command can be source code, whose dictionaries stay as they are. So this looks for what only
a printed environment has: the ``environ({...})`` wrapper, a line that is one mapping with variable names, or
the names every environment holds (``PATH`` with ``HOME`` and the like) as its keys.
"""

import re
from collections.abc import Callable, Iterator

from agent.redaction.env_values import is_password_name, is_secret_name, mask_phrase
from agent.redaction.shell_syntax import quote_close

_WRAPPER_RE = re.compile(r"\benvironb?\(\{")
_KEY = r"[A-Za-z_][A-Za-z0-9_]*"
# ``'NAME': ``, ``"NAME": ``, the escaped form of a JSON string, and Node's ``NAME: ``; ``environ['NAME'] = ``; or a
# ``('NAME', `` pair.
_FIELD_RE = re.compile(
    rf"(?:(?<![\w\\])b?(?P<quote>\\*[\"'])(?P<key>{_KEY})(?P=quote)\s*(?::|=>)|(?<![\w\"'\-.\\$])(?P<bare>[A-Z_][A-Z0-9_]*):"
    rf"|\[\s*(?P<item_quote>\\*[\"'])(?P<item>{_KEY})(?P=item_quote)\s*\]\s*=(?!=)"
    rf"|[(\[]\s*b?(?P<pair_quote>\\*[\"'])(?P<pair>{_KEY})(?P=pair_quote)\s*,)\s*(?=\(?b?\\*[\"'])")
_STRING_RE = re.compile(r"\(?\s*b?(\\*[\"'])")
_NEXT_STRING_RE = re.compile(r"[ \t]*\r?\n[ \t]*(?=b?(?P<next>[\"'])(?!\w+(?P=next)\s*:))")
_NEXT_ITEM_RE = re.compile(r"\s*,\s*[^\s)\]]")
_MAPPING_LINE_RE = re.compile(r"^[ \t]*(?:dict_items\(|ItemsView\()?[\[{(].*[\]})]\)?[ \t]*$", re.MULTILINE)
_ENTRY_LINE_RE = re.compile(rf"[ \t]*[\[{{(]*[ \t]*(?:b?[\"']?{_KEY}[\"']?[ \t]*[:,]|b?[\"']|[\]}})]|$)")
_KNOWN = r"(?:HOME|USER|PWD|SHELL|LANG|TERM|LOGNAME|HOSTNAME|TMPDIR|USERPROFILE|SystemRoot|SYSTEMROOT|COMSPEC|APPDATA)"
_PATH_FIELD_RE = re.compile(r"(?<!\w)[\"']?(?:PATH|Path)[\"']?[ \t]*[:,][ \t]*b?\\*[\"']")
_KNOWN_FIELD_RE = re.compile(rf"(?<!\w)[\"']?{_KNOWN}[\"']?[ \t]*[:,][ \t]*b?\\*[\"']")
# ``for name, value in os.environ.items(): print(name, value)``
_PLAIN_RE = re.compile(
    r"^(?P<key>[ \t]*\[?[A-Z_][A-Z0-9_]*\]?)(?P<sep>:[ \t]*|[ \t]+(?:=>|->)?[ \t]*|=>[ \t]*)(?P<value>\S.*)$", re.MULTILINE)
_PLAIN_PATH_RE = re.compile(r"^[ \t]*\[?PATH\]?(?:[ \t:]|[ \t]*[=-]>)[ \t]*/", re.MULTILINE)
_PLAIN_KNOWN_RE = re.compile(rf"^[ \t]*\[?{_KNOWN}\]?(?:[ \t:]|[ \t]*[=-]>)[ \t]*\S", re.MULTILINE)
# ``password: first second`` and ``[DB_PASSWORD] => first second``: a config or dump line in text.
_PHRASE_LINE_RE = re.compile(
    r"^(?P<head>[ \t]*(?:[0-9]+[|:\-\t][ \t]*)?\[?(?P<key>[\w.\-]*(?:passw(?:or)?d|passphrase)[\w.\-]*)\]?(?::[ \t]+|[ \t]*=>[ \t]*))"
    r"(?P<value>\S[^\r\n]*)", re.IGNORECASE | re.MULTILINE)
_SPACED_NAME_RE = re.compile(r"^(?P<key>[A-Z_][A-Z0-9_]*)[ \t]+(?![=:]\s)\S", re.MULTILINE)
_PARAGRAPH_END_RE = re.compile(r"\n[ \t]*(?:\n|```)")


def mask_environment(text: str, *, source: bool, mask: Callable[[str, str, bool], str | None]) -> str:
    """Mask the secret-named variables of a printed environment.

    ``source``: the text may be source code, so only a recognised environment is read. ``mask(name, value,
    recognised)`` returns the masked value, or None to leave the field."""
    if not source:
        text = _mask_phrase_lines(text, mask)
    if not any(sign in text for sign in ("'", '"', "PATH")):
        return text
    regions = list(_environments(text))
    out: list[str] = []
    pos = 0
    for m in _FIELD_RE.finditer(text):
        if m.start() < pos:
            continue
        name = m["key"] or m["bare"] or m["item"] or m["pair"]
        inside = [certain for lo, hi, certain in regions if lo <= m.start() < hi]
        if (source or m["bare"]) and not inside:
            continue
        if source and not any(inside) and not (name.isupper() and is_password_name(name)):
            continue  # ``{"password": "..."}`` alone on a line can be a fixture
        if m["pair"] == "onepassword" and not any(inside):
            continue  # the product, not a password
        own_pattern = m["key"] and m.group().rstrip()[-1] == ":"  # agent/redact.py reads and masks this form itself
        if not source and (own_pattern or m["item"] or m["pair"]) and not any(inside) and not is_password_name(name):
            continue  # ``setenv("OPENAI_API_KEY", "openai")`` in a reply is code
        opened = _STRING_RE.match(text, m.end())
        if opened is None:
            continue
        end, closed = _value_end(text, opened)
        if m["pair"] and closed and _NEXT_ITEM_RE.match(text, end + len(opened.group(1))):
            continue  # ``["A_KEY", "B_KEY", "C_KEY"]`` is a list of names, not a pair
        value = text[opened.end():end]
        masked = mask(name, value, any(inside)) if value else None
        if masked is None:
            continue
        out += [text[pos:opened.end()], masked]
        pos = end if closed else max(end, opened.end())
    text = "".join(out) + text[pos:] if out else text
    return _mask_plain_lines(text, mask)


def _environments(text: str) -> Iterator[tuple[int, int, bool]]:
    """``(start, end, certain)`` of each printed environment; a mapping on its own line only may be one."""
    for m in _WRAPPER_RE.finditer(text):
        yield m.start(), _mapping_end(text, m.end()), True
    for m in _MAPPING_LINE_RE.finditer(text):
        yield m.start(), m.end(), False
    pos = 0
    while m := _PATH_FIELD_RE.search(text, pos):
        lo, hi = _entry_block(text, m.start())
        if _KNOWN_FIELD_RE.search(text, lo, hi):
            yield lo, hi, True
        pos = max(hi, m.end())


def _mapping_end(text: str, i: int) -> int:
    """End of the mapping whose first field is at ``i``; the end of the text when it was cut."""
    while i < len(text) and text[i] != "}":
        if text[i] in "\"'":
            close = quote_close(text, i + 1, len(text), text[i], escapes=True)
            if close < 0:
                return len(text)
            i = close
        i += 1
    return i


def _entry_block(text: str, at: int) -> tuple[int, int]:
    """The run of lines around ``at`` that each hold an entry of a mapping or a part of one."""
    lo = text.rfind("\n", 0, at) + 1
    while lo and _ENTRY_LINE_RE.match(text, previous := text.rfind("\n", 0, lo - 1) + 1, lo - 1):
        lo = previous
    hi = text.find("\n", at)
    while hi >= 0:
        following = text.find("\n", hi + 1)
        if not _ENTRY_LINE_RE.match(text, hi + 1, following if following >= 0 else len(text)):
            return lo, hi
        hi = following
    return lo, len(text)


def _value_end(text: str, opened: "re.Match[str]") -> tuple[int, bool]:
    """Where the last string of the value ends (``pprint`` splits a long one over lines), and whether it closes."""
    opener, start = opened.group(1), opened.end()
    while True:
        eol = text.find("\n", start)
        eol = eol if eol >= 0 else len(text)
        close = quote_close(text, start, eol, opener, escapes=True)
        if close < 0:
            return eol, False  # cut in the middle of the value
        following = _NEXT_STRING_RE.match(text, close + len(opener))
        if following is None:
            return close, True
        opened_next = _STRING_RE.match(text, following.end())
        if opened_next is None:
            return close, True
        opener, start = opened_next.group(1), opened_next.end()


def _mask_plain_lines(text: str, mask: Callable[[str, str, bool], str | None]) -> str:
    if not _PLAIN_PATH_RE.search(text) or not _PLAIN_KNOWN_RE.search(text):
        return text

    def line(m: "re.Match[str]") -> str:
        masked = mask(m["key"].strip(" \t[]"), m["value"], True)
        return m.group() if masked is None else f"{m['key']}{m['sep']}{masked}"

    return _PLAIN_RE.sub(line, text)


def _mask_phrase_lines(text: str, mask: Callable[[str, str, bool], str | None]) -> str:
    def line(m: "re.Match[str]") -> str:
        name = m["key"].replace("-", "_").rsplit(".", 1)[-1]
        masked = mask_phrase(name, m["value"], lambda value: mask(name, value, False))
        return m.group() if masked is None else m["head"] + masked

    return _PHRASE_LINE_RE.sub(line, text)


def open_environment_start(text: str) -> int:
    """For a reply that still arrives: start of the first ``NAME value`` line with a secret name whose paragraph
    is not complete, else -1. Only the other lines of the paragraph tell a printed environment from prose."""
    for m in _SPACED_NAME_RE.finditer(text, paragraph_start(text, len(text))):
        if is_secret_name(m["key"]):
            return m.start()
    return -1


def paragraph_start(text: str, upto: int) -> int:
    """Start of the paragraph that holds ``upto``."""
    start = 0
    for m in _PARAGRAPH_END_RE.finditer(text, 0, upto):
        start = m.end()
    return start


def holds_environment(text: str, lo: int, hi: int) -> bool:
    """True when ``text[lo:hi]`` has a ``NAME value`` line with a secret name."""
    return any(is_secret_name(m["key"]) for m in _SPACED_NAME_RE.finditer(text, lo, hi))
