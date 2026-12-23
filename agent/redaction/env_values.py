# FORK-FILE mask-spaced-passwords
"""``NAME=value`` masking for values that hold spaces.

``env`` prints ``DB_PASSWORD=first second third`` without quotes, and the assignment patterns in
agent/redact.py read a value as one word, so the rest of a passphrase stayed readable. This pass
runs before them and decides how far a value reaches:

- the first assignment of a line, of a quoted string or of an escaped line: to the end of it. Quotes
  or a space at the start of the value change nothing, because ``env`` prints those raw too;
- a later assignment on a line that starts with one: to the next ``NAME=``;
- anywhere else (prose, a command's arguments): one word or one quoted string, so the text after it stays;
- in all of these, one shell word when a command follows it: ``DB_PASSWORD=x psql -h db``.

A password-class value becomes ``***`` with no first or last characters. Other secret names are
only taken over here when the value has several words; agent/redact.py keeps their short form.
A command on an approval card has its own reader, agent/redaction/command_values.py.
"""

import re
from collections.abc import Callable
from enum import Enum

from agent.redaction.shell_syntax import quote_close, reads_as_command, substitution_at, substitution_end, word_end


class Surface(Enum):
    """What the text is. It decides how an unquoted value ends and what counts as code."""

    TEXT = "text"  # chat replies, logs, stored text
    ENV_DUMP = "env-dump"  # output of env / printenv / set / export: every line is raw NAME=value
    PROGRAM_OUTPUT = "program-output"  # output of any other command, which may be source code
    SHELL_SOURCE = "shell-source"  # the text of a shell script: an unquoted value is one shell word


_SOURCE_SURFACES = frozenset({Surface.PROGRAM_OUTPUT, Surface.SHELL_SOURCE})

_KEYWORD_RE = re.compile(r"key|token|secret|pass|pw|credential|auth", re.IGNORECASE)
# The name starts a word. ``?``/``&`` before it is a URL or form parameter, ``--`` a flag, ``.`` a config
# path; the literal ``\n`` of a JSON-encoded dump and the ``-`` of a diff or ``grep -A`` line are starts.
_NAME_RE = re.compile(
    r"(?:(?<![\w.?&/%\\$\-])|(?<=\\[nrt0])|(?m:(?<=^-))|(?<=[0-9]-))"
    r"([A-Za-z_][A-Za-z0-9_]{0,127})([ \t]{1,8}=(?![=~>])[ \t]{0,8}|=(?![=~>][ \t]))")
_EOL_RE = re.compile(r"[\n\r\0]|\Z")
# What may stand before the first assignment of a dump line: a label or gutter (``app.env:12:``, ``12|``,
# ``INFO env:``), list, comment and diff marks, and the shell's own declaration words.
_HEAD_RE = re.compile(
    r"(?:[^=]*(?:[:|>\]]|[0-9][\t\-]))?[ \t#$+*\-]*+"
    r"(?:(?:export|ENV|(?:declare|typeset|local|readonly)(?:[ \t]+-\w+)?)[ \t]+)?(?=[A-Za-z_]\w*[ \t]*=)")
_PLAIN_HEAD_RE = re.compile(r"[ \t]*+(?:[0-9]+[|:\-\t][ \t]*+)?(?:export[ \t]+)?")
_NEXT_NAME_RE = re.compile(r"[ \t]+(?=[A-Za-z_][A-Za-z0-9_]*=)")
_COMMENT_RE = re.compile(r"[ \t]+#")
_WORD_RE = re.compile(r"(?:\\.|[^\s\\])+|\\")
_CONCATENATION_RE = re.compile(r"[ \t]*[+%][ \t]*[A-Za-z_(\"']")
_PAIRED_SLASHES = r"(?<!\\)(?:\\\\)*"  # a value may end in an escaped backslash
_OPENER_RE = re.compile(r"\\*[\"']")
# ``"command": "NAME=x tool"`` and ``sh -c "NAME=x tool"``: the string is a command, not a dump line.
_COMMAND_STRING_RE = re.compile(r"(?:(?:command|cmd|script|code)\\*\"\s*:\s*|\s-\w*c\s+)\\*[\"']\Z")
_FORM_BODY_RE = re.compile(r"\s*[A-Za-z_][\w.\-]*=[^&\s]*(?:&[A-Za-z_][\w.\-]*=[^&\s]*)+\s*")

# An earlier pass decided this value's extent. The words after it are other text: a command on an approval
# card, the next line of a log record.
_MASKED_RE = re.compile(r"\\*[\"']?(?:\*{3}|\S{6}\.\.\.\S{4})(?=[\s\"'\\,;)\]}&|<>($`{+]|\Z)|«redacted|\[REDACTED")
# A shell reference names the secret; ``$lower`` alone could be a literal, so it must be the whole value.
_REFERENCE_RE = re.compile(
    r"([\"']?)(?:\$[A-Z_][A-Z0-9_]*(?!\w)|\$[0-9]|\$[@*#?](?![^\s\"'/.:])|\$\{[^}\n]*\}|\$\w+(?=[\"']?\Z))[^\s\"']*\1")
_PLACEHOLDER_RE = re.compile(r"[\"']?(?:<[^<>\s]{1,64}>|<[^<>]*\b(?:your|password|passphrase|secret|here|value)\b[^<>]*>|\{[^{}\s]*\}|\{\{.*\}\}|%\(\w+\)s|%s|\.{3})[\"']?[,;)]*")
_LOOKUP_RE = re.compile(r"(?:os\.(?:getenv|environ)|process\.env)\b")
_ATTRIBUTE_RE = re.compile(r"(?:[A-Za-z_]\w*\.)+\w*(?:pass|pw|secret|token|key)\w*[,;)\]]*", re.IGNORECASE)
_CALLED_RE = re.compile(r"(?:await |new )?[A-Za-z_][\w.]*(?=[(\[])")
_STRING_RE = re.compile(r"\"[^\"]*\"|'[^']*'")
_TWO_WORDS_RE = re.compile(r"[^\s,=:(\[]\s+[^\s=)\]]")
_AFTER_CALL_RE = re.compile(r"[ \t]*[,;)]*(?:[ \t]+(?:#|//).*)?")
_OPEN_CALL_RE = re.compile(r"[A-Za-z_][\w.]*\((?:[^()]*,)?[ \t]*")
# What may follow a quoted value that is syntax and not the raw text of a dump: punctuation or a next name.
_AFTER_QUOTED_RE = re.compile(
    r"[ \t]*(?:[,;)\]}\\]*[ \t]*\Z|[,;)\]}]+[ \t]*[A-Za-z_\"'][\w\"']*[ \t]*[=:]|[A-Z_][A-Z0-9_]*=)")
_CODE_SIGN_RE = re.compile(r"[(){}\[\];&]|,\s*\Z|://|\w=| [/+|] | if | or | and ")
_ONE_WORD_RE = re.compile(r"\S+(?:[ \t]+#.*)?")
# Several plain words. ``PASSWORD = load(x)`` and ``PASSWORD = other`` are code, no code reads like this.
_WORDS_RE = re.compile(r"(?!new |await |not )(?!.* (?:if|or|and|in|is) )[^\s()\[\]{}\"'`+|,;=]+(?:[ \t]+[^\s()\[\]{}\"'`+|,;=]+)+[ \t]*")
_PASSWORD_NAME_RE = re.compile(r"(?:passw(?:or)?d|passphrase|pass|pw)\d*\Z", re.IGNORECASE)
# A key or token is one word, so what follows it is a command: ``API_KEY=x tool``. Another secret can be a
# phrase, unless what follows its first word looks like a command.
_TOKEN_NAME_RE = re.compile(r"KEY|TOKEN")
_COMMAND_TAIL_RE = re.compile(r"\s-|[/=\"'`(){}|;&<>]")
# ``PASS=12 FAIL=0``: a test summary. ``PASSWORD_FILE=/run/x``: about a password, not one.
_COUNT_RE = re.compile(r"(?:TESTS?_)?PASS=[0-9]+(?:[ \t]+\w+[=:][ \t]*\S+)*\s*")
_METADATA_NAME_RE = re.compile(
    r"_(?:FILE|PATH|DIR|URL|LEN|LENGTH|MIN|MAX|POLICY|PROMPT|COMMAND|CMD|TTL|TIMEOUT|EXPIRY|EXPIRES|COUNT|ENABLED"
    r"|REQUIRED|FIELD|ID|NAME)\Z", re.IGNORECASE)

_HEREDOC_RE = re.compile(r"^[^|;&\n]*\b(?:cat|tee)\b[^|;&\n]*<<-?[ \t]*(['\"]?)(\w+)\1[^|;&\n]*\n", re.MULTILINE)


def _file_bodies(command: str) -> list[tuple[int, int]]:
    """Heredoc bodies that ``cat``/``tee`` only write to a file. Their lines are data, so an unquoted
    value runs to the end of its line there, while in a command the shell runs what follows it."""
    bodies, pos = [], 0
    while m := _HEREDOC_RE.search(command, pos):
        end = re.compile(rf"^\t*{m.group(2)}$", re.MULTILINE).search(command, m.end())
        if end is None:
            break
        bodies.append((m.end(), end.start()))
        pos = end.end()
    return bodies


def _bracket_end(text: str, i: int) -> int:
    """Index after the bracket group at ``i``; -1 when it stays open or closes in the wrong order."""
    expected: list[str] = []
    for at in range(i, len(text)):
        if text[at] in "([":
            expected.append(")" if text[at] == "(" else "]")
        elif text[at] in ")]":
            if text[at] != expected.pop():
                return -1
            if not expected:
                return at + 1
    return -1


def _is_call(value: str) -> bool:
    """``load(path)["db"]``, with at most punctuation and a comment after it."""
    m = _CALLED_RE.match(value)
    if m is None:
        return False
    end = m.end()
    while end < len(value) and value[end] in "([":
        start, end = end, _bracket_end(value, end)
        # Arguments are separated by commas; ``word(first second)`` is a phrase.
        if end < 0 or _TWO_WORDS_RE.search(_STRING_RE.sub("", value[start:end])):
            return False
        if tail := re.compile(r"\.[A-Za-z_][\w.]*(?=[(\[])").match(value, end):
            end = tail.end()
    return _AFTER_CALL_RE.fullmatch(value, end) is not None


def _is_substitution(value: str) -> bool:
    """The whole value is one ``$(...)``, or backticks around what reads as a command."""
    inner = value[1:-1] if len(value) > 1 and value[0] == value[-1] == '"' else value
    if not inner or not substitution_at(inner, 0) or substitution_end(inner, 0, len(inner)) != len(inner):
        return False
    return inner[-1] == ")" if inner[0] == "$" else len(inner) > 1 and inner[-1] == "`" and reads_as_command(inner[1:-1])


class _Line:
    """The line being read, with its repeated searches cached so a long line stays linear."""

    def __init__(self, text: str, at: int) -> None:
        self.text = text
        self.start = max(text.rfind(c, 0, at) for c in "\n\r\0") + 1
        eol = _EOL_RE.search(text, at)
        self.end = eol.start() if eol else len(text)
        head = _HEAD_RE.match(text, self.start, self.end)
        self.head = head.end() if head else -1
        plain = _PLAIN_HEAD_RE.match(text, self.start, self.end)
        self.plain_head = plain.end() if plain else self.start
        self.form_body = _FORM_BODY_RE.fullmatch(text, self.start, self.end) is not None
        self._found: dict[str, int] = {}

    def next(self, pattern: str, at: int) -> int:
        """Start of the next match at or after ``at``, else the end of the line."""
        if self._found.get(pattern, -1) < at:
            m = re.compile(pattern).search(self.text, at, self.end)
            self._found[pattern] = m.start() if m else self.end
        return self._found[pattern]


def _enclosing_limit(text: str, line: _Line, start: int, value: int) -> int | None:
    """End of the quoted string or escaped line that ``NAME=`` at ``start`` opens, else None."""
    before = text[start - 1] if start else ""
    first_slash = start - 1
    while first_slash > 0 and text[first_slash - 1] == "\\":
        first_slash -= 1
    slashes = start - 1 - first_slash
    if before in ("\"", "'", "`"):
        depth, quotes = slashes, before
    elif slashes and before in "nrt0":
        depth, quotes = slashes - 1, "\""
    else:
        return None
    # An apostrophe inside a single-quoted string does not end it.
    after = r"(?!\w)" if quotes == "'" else ""
    slash = r"(?<!\\)" + r"\\" * depth
    return min(line.next(rf"{slash}{quotes}{after}", value), line.next(rf"{slash if depth else _PAIRED_SLASHES}\\[nr]", value))


def _quoted_end(text: str, opener: str, start: int, limit: int, *, whole_line: bool) -> int:
    """End of the quoted value whose text starts at ``start``, closing quote included; -1 when open."""
    closer = re.compile(rf"(?<!\\){re.escape(opener)}(?=[\s;,)&|\]}}<>\"'`]|\\+[nr\"']|\Z)")
    first = closer.search(text, start, limit)
    # ``'it'\''s'`` splices an apostrophe into a single-quoted shell word.
    while first and opener == "'" and text.startswith("'\\''", first.start()):
        first = closer.search(text, first.start() + 4, limit)
    if first is None:
        return -1
    if whole_line:
        # An odd quote left on the line means the first one was an apostrophe: ``'the boys' house'``.
        later = [m.end() for m in closer.finditer(text, first.end(), limit)]
        if len(later) % 2:
            return later[-1]
    return first.end()


def mask_assignments(text: str, surface: Surface, *, is_password: Callable[[str], bool],
                     should_redact: Callable[[str, str], bool], password_mask: Callable[[str], str]) -> str:
    """Mask the secret-named assignments of ``text`` whole. The policy callables are agent.redact's own."""
    if "=" not in text or not _KEYWORD_RE.search(text):
        return text
    bodies = _file_bodies(text) if surface is Surface.SHELL_SOURCE else []
    out: list[str] = []
    pos, line = 0, None
    for m in _NAME_RE.finditer(text):
        name, value_start = m.group(1), m.end()
        if m.start() < pos or not is_secret_name(name):
            continue
        password = is_password(name)
        if not password and (surface in _SOURCE_SURFACES or not name.isupper()):
            continue
        if line is None or m.start() >= line.end:
            line = _Line(text, m.start())
        in_file = any(lo <= m.start() < hi for lo, hi in bodies)
        reads_as = Surface.TEXT if in_file else surface
        span = _value_span(text, line, m, reads_as)
        if span is None:
            continue
        end, quote = span
        value = text[value_start:end]
        inner = value[len(quote):len(value) - len(quote)] if quote else value
        if not password and not quote:  # ``API_KEY=x  # note``: only a password is taken to hold a `` #``
            inner = value = _COMMENT_RE.split(value, maxsplit=1)[0]
            end = value_start + len(value)
        if not password and not any(c.isspace() for c in inner.strip()):
            continue
        if not inner.strip(" \t+") or not _is_literal(name, value, reads_as) or not should_redact(name, inner.strip()):
            continue
        if not password and reads_as is not Surface.ENV_DUMP and (
                _TOKEN_NAME_RE.search(name) or _COMMAND_TAIL_RE.search(inner, word_end(inner, 0, len(inner)))
                or not should_redact(name, inner.split()[0])):
            continue
        out += [text[pos:value_start], quote, password_mask(inner), quote]
        pos = end
    return "".join(out) + text[pos:] if out else text


def is_secret_name(name: str) -> bool:
    """A name that can hold a secret. ``PASSWORD_FILE`` and the like are about one."""
    return _KEYWORD_RE.search(name) is not None and _METADATA_NAME_RE.search(name) is None


def is_password_name(name: str) -> bool:
    return _PASSWORD_NAME_RE.search(name) is not None


def mask_phrase(name: str, value: str, mask: Callable[[str], str | None]) -> str | None:
    """The masked value of a ``name: value`` line; None when it is one word, a call or a sample. A `` #`` after
    unquoted words can be part of a password, so it is masked with them."""
    quote = value[0] if value[0] in "\"'" else ""
    if quote and (close := quote_close(value, 1, len(value), quote, escapes=True)) >= 0 and (
            close + 1 == len(value) or _AFTER_QUOTED_RE.match(value, close + 1) or _COMMENT_RE.match(value, close + 1)):
        inner = value[1:close]
        masked = mask(inner) if any(c.isspace() for c in inner) and _is_literal(name, inner, Surface.TEXT) else None
        return None if masked is None else f"{quote}{masked}{quote}{value[close + 1:]}"
    if not any(c.isspace() for c in value.rstrip()) or not _is_literal(name, value.rstrip(), Surface.TEXT):
        return None
    return mask(value)


def _value_span(text: str, line: _Line, m: "re.Match[str]", surface: Surface) -> tuple[int, str] | None:
    """``(end, quote)`` of the value after ``m``; None leaves it to the patterns that run later."""
    start, value = m.start(), m.end()
    first = start == line.head
    enclosed = _enclosing_limit(text, line, start, value)
    limit = line.end if enclosed is None else enclosed
    if value >= limit or _MASKED_RE.match(text, value, limit):
        return None
    if text[value] == "=" and surface is not Surface.ENV_DUMP and not first and enclosed is None:  # ``if NAME==\"x\"``
        return None
    if line.form_body and surface is not Surface.ENV_DUMP and not (first and surface in _SOURCE_SURFACES and m.group(1).isupper()):
        return None
    opener = _OPENER_RE.match(text, value, limit)
    if _reads_as_code(text, line, m, limit, surface, quoted=opener is not None):
        return None
    before = text[max(line.start, start - 40):start]
    is_command = enclosed is not None and _COMMAND_STRING_RE.search(before) is not None \
        or enclosed is None and surface is Surface.SHELL_SOURCE
    whole = first or enclosed is not None or 0 <= line.head < start
    if text[value] in " \t" and (is_command or not whole):
        return None
    if surface is not Surface.ENV_DUMP and (is_command or whole):
        stop = limit if is_command or first or enclosed is not None else min(limit, line.next(_NEXT_NAME_RE.pattern, value))
        if is_command and enclosed is None and opener:  # the quoted value of a script may span lines
            stop = len(text)
        word = word_end(text, value, stop, nested=enclosed is not None)
        if is_command or word > value and reads_as_command(text[word:stop]):
            return _shell_value(text, value, word, opener) if word == value or not opener \
                or quote_close(text, opener.end(), stop, opener.group()) >= 0 else (limit, "")
    if opener:
        end = _quoted_end(text, opener.group(), opener.end(), limit, whole_line=first)
        if not m.group(1).isupper() and surface is Surface.TEXT and _CONCATENATION_RE.match(text, max(end, 0), limit):
            return None  # ``password = "prefix-" + suffix``
        # ``env`` prints the quotes a value holds as they are, so what follows them can be the password too.
        if end >= 0 and (not whole or end == limit or surface is not Surface.ENV_DUMP and _AFTER_QUOTED_RE.match(text, end, limit)
                         or not first and enclosed is None and _NEXT_NAME_RE.match(text, end, limit)):
            return end, opener.group()
    if first or enclosed is not None:
        return limit, ""
    if whole:
        return min(limit, line.next(_NEXT_NAME_RE.pattern, value)), ""
    if opener:
        return limit, ""
    plain = _WORD_RE.match(text, value, limit)
    if plain is None:
        return None
    end = plain.end()
    if surface in _SOURCE_SURFACES:  # keep the syntax of printed source
        end = value + len(text[value:end].rstrip(",;)]}\"'`"))
    return (end, "") if end > value else None


def _shell_value(text: str, value: int, end: int, opener: "re.Match[str] | None") -> tuple[int, str] | None:
    """The shell word ``text[value:end]``, without its quotes when one pair holds all of it."""
    if end == value:
        return None  # ``NAME= tool``: an empty value
    quote = opener.group() if opener else ""
    if quote and _quoted_end(text, quote, value + len(quote), end, whole_line=False) != end:
        quote = ""
    return end, quote


def _reads_as_code(text: str, line: _Line, m: "re.Match[str]", limit: int, surface: Surface, *, quoted: bool) -> bool:
    """True for an assignment of printed source, or a lowercase name whose value is not clearly a password."""
    name, value = m.group(1), m.end()
    if m.group(2) != "=":
        if surface in _SOURCE_SURFACES and (quoted or not _WORDS_RE.fullmatch(text, value, limit)):
            return True  # a dump prints no spaces around the sign
        if surface is Surface.TEXT and not quoted and _CODE_SIGN_RE.search(text, value, limit):
            return True
    if name.isupper() or surface is Surface.ENV_DUMP:
        return False
    if surface in _SOURCE_SURFACES or not _PASSWORD_NAME_RE.search(name):
        return True
    if m.start() != line.plain_head and not (quoted and "_" in name):
        return True
    # One word is left to agent/redact.py, which masks it when the name is a setting.
    return surface is Surface.TEXT and not quoted and (
        _CODE_SIGN_RE.search(text, value, limit) or _ONE_WORD_RE.fullmatch(text, value, limit)) is not None


def _is_literal(name: str, value: str, surface: Surface) -> bool:
    """False when the value is code, a reference or a sample instead of the secret itself."""
    if surface is Surface.ENV_DUMP:
        return True
    if _COUNT_RE.fullmatch(f"{name}={value}"):
        return False
    if surface in _SOURCE_SURFACES and _OPEN_CALL_RE.fullmatch(value):
        return False
    if _LOOKUP_RE.match(value) or _is_call(value) or _is_substitution(value):
        return False
    if surface in _SOURCE_SURFACES and _REFERENCE_RE.fullmatch(value):
        return False  # in text agent/redact.py masks it anyway, and may read past its end
    return not (_PLACEHOLDER_RE.fullmatch(value) or _ATTRIBUTE_RE.fullmatch(value))
