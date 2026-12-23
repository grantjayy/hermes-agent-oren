# FORK-FILE mask-spaced-passwords
"""``NAME=value`` masking for values that hold spaces.

``env`` prints ``DB_PASSWORD=first second third`` without quotes, and the assignment patterns in
agent/redact.py read a value as one word, so the rest of a passphrase stayed readable. This pass
runs before them and decides how far a value reaches:

- quoted: to its closing quote;
- the first assignment of a line, of a quoted string or of an escaped line: to the end of it;
- a later assignment on a line that starts with one: to the next ``NAME=``;
- anywhere else (prose, a command's arguments): one word, so the text after it stays.

A password-class value becomes ``***`` with no first or last characters. Other secret names are
only taken over here when the value has several words; agent/redact.py keeps their short form.
"""

import re
from collections.abc import Callable
from enum import Enum


class Surface(Enum):
    """What the text is. It decides how an unquoted value ends and what counts as code."""

    TEXT = "text"  # chat replies, logs, stored text
    ENV_DUMP = "env-dump"  # output of env / printenv / set / export: every line is raw NAME=value
    PROGRAM_OUTPUT = "program-output"  # output of any other command, which may be source code
    COMMAND = "command"  # a command a human approves: only the shell word is the value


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
_OPENER_RE = re.compile(r"\\*[\"']")
# ``"command": "NAME=x tool"`` and ``sh -c "NAME=x tool"``: the string is a command, not a dump line.
_COMMAND_STRING_RE = re.compile(r"(?:(?:command|cmd|script|code)\\*\"\s*:\s*|\s-\w*c\s+)\\*[\"']\Z")
# ``docker run -e "NAME=a b"``: the string is one variable, not a command.
_ENV_ARGUMENT_RE = re.compile(r"(?:^|\s)(?:-e|--env|--build-arg|env|export)[ \t=]+[\"']\Z")
_FORM_BODY_RE = re.compile(r"\s*[A-Za-z_][\w.\-]*=[^&\s]*(?:&[A-Za-z_][\w.\-]*=[^&\s]*)+\s*")

# An earlier pass decided this value's extent. The words after it are other text: a command on an approval
# card, the next line of a log record.
_MASKED_RE = re.compile(r"\\*[\"']?(?:\*{3}|\S{6}\.\.\.\S{4})(?=[\s\"'\\,;)\]}&|<>($`{]|\Z)|«redacted|\[REDACTED")
# A shell reference names the secret; ``$lower`` alone could be a literal, so it must be the whole value.
_REFERENCE_RE = re.compile(
    r"([\"']?)(?:\$[A-Z_][A-Z0-9_]*(?!\w)|\$[0-9@*#?]|\$\{[^}]*\}|\$\(.*\)|`[^`]*`|\$\w+(?=[\"']?\Z)).*", re.DOTALL)
_FORMATTED_RE = re.compile(r"(?<![A-Za-z0-9_])(?:f|t|rf|fr|rt|tr)\Z", re.IGNORECASE)
_SUBSTITUTION_RE = re.compile(r"\$\(|`[^`]+`")
_PLACEHOLDER_RE = re.compile(r"[\"']?(?:<[^<>]{1,64}>|\{[^{}]*\}|\{\{.*\}\}|%\(\w+\)s|%s|\.{3})[\"']?(?:(?:[,;)]|[ \t]{2,}|[ \t]+#).*)?", re.DOTALL)
_CODE_RE = re.compile(
    r"(?:os\.(?:getenv|environ)|process\.env)\b.*"
    r"|(?:await |new )?[A-Za-z_][\w.]*[(\[].*[)\]][ \t]*[,;]?(?:[ \t]*(?:#|//).*)?"
    r"|(?:[A-Za-z_]\w*\.)+\w*(?:pass|pw|secret|token|key)\w*[,;)\]]*", re.IGNORECASE | re.DOTALL)
_OPEN_CALL_RE = re.compile(r"[A-Za-z_][\w.]*\([^)]*")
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


def _shell_word_end(text: str, i: int, limit: int) -> int:
    start = i
    while i < limit:
        c = text[i]
        if c == "\\":
            i += 2
        elif c in "\"'":
            i += 1
            while i < limit and text[i] != c:
                i += 2 if c == '"' and text[i] == "\\" else 1
            if i >= limit:  # an open quote: a value of one word, so what follows it stays readable
                word = _WORD_RE.match(text, start, limit)
                return word.end() if word else limit
            i += 1
        elif c in " \t\n\r;|&<>)":
            break
        else:
            i += 1
    return min(i, limit)


def _code_start(value: str) -> int | None:
    """Where a value starts to run code: a substitution, a call or an f-string field. None for a literal."""
    starts = [i for escapes in (False, True) if (i := _scan_code(value, escapes)) is not None]
    return min(starts, default=None)


def _scan_code(value: str, escapes: bool) -> int | None:
    """``escapes``: a backslash works inside single quotes, as in Python and unlike in a shell."""
    formatted, quote, i = False, "", 0
    while i < len(value):
        c = value[i]
        if c == "\\" and (quote != "'" or escapes):
            i += 2
            continue
        if formatted and c == "{" or quote != "'" and (c == "`" or value.startswith("$(", i)):
            return i
        if not quote and c == "(" and i and (value[i - 1].isalnum() or value[i - 1] in "_)]"):
            return i
        if c == quote:
            formatted, quote = False, ""
        elif not quote and c in "\"'":
            formatted, quote = _FORMATTED_RE.search(value, 0, i) is not None, c
        i += 1
    return None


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
    return min(line.next(rf"{slash}{quotes}{after}", value), line.next(rf"{slash}\\[nr]", value))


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
    bodies = _file_bodies(text) if surface is Surface.COMMAND else []
    out: list[str] = []
    pos, line = 0, None
    for m in _NAME_RE.finditer(text):
        name, value_start = m.group(1), m.end()
        if m.start() < pos or not _KEYWORD_RE.search(name) or _METADATA_NAME_RE.search(name):
            continue
        password = is_password(name)
        if not password and (surface is Surface.PROGRAM_OUTPUT or not name.isupper()):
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
        if not password and not any(c.isspace() for c in inner):
            continue
        if password and reads_as is Surface.COMMAND:
            # Every value gets its mask, ``true`` or an empty one too: the card is redacted again as chat text,
            # where an unmasked value reaches to the end of the line and would hide what runs. Code inside the
            # value stays readable, because it runs.
            code = _code_start(value)
            if code is not None:
                end, quote, inner = value_start + code, "", value[:code]
        elif not inner.strip(" \t+") or not _is_literal(name, value, reads_as) or not should_redact(name, inner):
            continue
        if not password and reads_as is not Surface.ENV_DUMP and (
                _TOKEN_NAME_RE.search(name) or _COMMAND_TAIL_RE.search(inner)
                or not should_redact(name, inner.split()[0])):
            continue
        hidden = len(inner.split()) - 1 if in_file else 0
        note = f" ⟨+{hidden} words masked⟩" if hidden else ""
        out += [text[pos:value_start], quote, password_mask(inner), quote, note]
        pos = end
    return "".join(out) + text[pos:] if out else text


def _value_span(text: str, line: _Line, m: "re.Match[str]", surface: Surface) -> tuple[int, str] | None:
    """``(end, quote)`` of the value after ``m``; None leaves it to the patterns that run later."""
    start, value = m.start(), m.end()
    first = start == line.head
    enclosed = _enclosing_limit(text, line, start, value)
    limit = line.end if enclosed is None else enclosed
    if value >= limit or _MASKED_RE.match(text, value, limit):
        return None
    if text[value] == "=" and surface is not Surface.ENV_DUMP and not first:  # ``if NAME=="x"``
        return None
    if line.form_body and surface is not Surface.ENV_DUMP:
        return None
    opener = _OPENER_RE.match(text, value, limit)
    if _reads_as_code(text, line, m, limit, surface, quoted=opener is not None):
        return None
    before = text[max(line.start, start - 40):start]
    if surface is Surface.COMMAND and enclosed is not None and _ENV_ARGUMENT_RE.search(before):
        return limit, ""
    is_command = surface is Surface.COMMAND or enclosed is not None and _COMMAND_STRING_RE.search(before) is not None
    if text[value] in " \t" and surface is Surface.COMMAND:
        return value, ""  # ``NAME= tool``: an empty value
    if text[value] in " \t" and (is_command or surface is Surface.TEXT or not first and enclosed is None):
        return None
    if is_command and not (opener and "\\" in opener.group()):
        # The quoted value of a command may span lines; a string around the command still bounds it.
        end = _shell_word_end(text, value, len(text) if enclosed is None and opener else limit)
        quote = opener.group() if opener and _quoted_end(text, opener.group(), opener.end(), end, whole_line=False) == end \
            else ""
        return end, quote
    if opener:
        end = _quoted_end(text, opener.group(), opener.end(), limit, whole_line=first)
        if not m.group(1).isupper() and surface is Surface.TEXT and _CONCATENATION_RE.match(text, max(end, 0), limit):
            return None  # ``password = "prefix-" + suffix``
        if end >= 0 and (surface is not Surface.ENV_DUMP or end == limit or not first):
            return end, opener.group()
        return limit, ""
    if first or enclosed is not None:
        return limit, ""
    if 0 <= line.head < start:
        return min(limit, line.next(_NEXT_NAME_RE.pattern, value)), ""
    word = _WORD_RE.match(text, value, limit)
    if word is None:
        return None
    end = word.end()
    if surface is Surface.PROGRAM_OUTPUT:  # keep the syntax of printed source
        end = value + len(text[value:end].rstrip(",;)]}\"'`"))
    return (end, "") if end > value else None


def _reads_as_code(text: str, line: _Line, m: "re.Match[str]", limit: int, surface: Surface, *, quoted: bool) -> bool:
    """True for an assignment of printed source, or a lowercase name whose value is not clearly a password."""
    name, value = m.group(1), m.end()
    if m.group(2) != "=":
        if surface is Surface.PROGRAM_OUTPUT and (quoted or not _WORDS_RE.fullmatch(text, value, limit)):
            return True  # a dump prints no spaces around the sign
        if surface is Surface.TEXT and not quoted and _CODE_SIGN_RE.search(text, value, limit):
            return True
    if name.isupper() or surface is Surface.ENV_DUMP:
        return False
    if surface is Surface.PROGRAM_OUTPUT or not _PASSWORD_NAME_RE.search(name):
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
    if surface is Surface.TEXT and not value.startswith("'") and _SUBSTITUTION_RE.search(value):
        return False  # an approval card that is redacted again as chat text must keep showing what it runs
    if _COUNT_RE.fullmatch(f"{name}={value}"):
        return False
    if surface is Surface.PROGRAM_OUTPUT and _OPEN_CALL_RE.fullmatch(value):
        return False
    return not any(p.fullmatch(value) for p in (_REFERENCE_RE, _PLACEHOLDER_RE, _CODE_RE))
