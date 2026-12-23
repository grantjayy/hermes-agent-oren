# FORK-FILE mask-spaced-passwords
"""Password masking for a command that a human is about to approve.

The card has to do two things at once: show no part of a password, and show everything that runs. So this
reads the command as the shell does. The value of ``DB_PASSWORD=...`` is one shell word; its literal parts
become ``***`` and the code inside it (``$(...)``, backticks, a call) stays. Text that is only handed to a
program as data, a quoted ``"DB_PASSWORD=first second"`` or a heredoc written to a file, is masked to its end
instead, with a note when that may hide more than the value.

A masked value always starts with ``***``: the card is redacted again as chat text, and that marks a value
whose extent is settled (agent/redaction/env_values.py).
"""

import re
from collections.abc import Callable
from dataclasses import dataclass, replace

from agent.redaction.shell_syntax import (
    opener_at, quote_close, reads_as_command, substitution_at, substitution_end, word_end)

# ``(name, literal) -> mask``; None leaves the value to the patterns that run later.
MaskValue = Callable[[str, str], str | None]

_CANDIDATE_RE = re.compile(r"key|token|secret|pass|pw|credential|auth", re.IGNORECASE)
_KEY = r"[A-Za-z_][\w.\-]*(?:\[[^\]\s]*\])?"
_ASSIGN_RE = re.compile(rf"(?P<dash>--?)?(?P<key>{_KEY})\+?=(?![=~])")
_SPACED_ASSIGN_RE = re.compile(r"(?P<key>[A-Za-z_][\w.]*)(?:[ \t]*:[ \t]*[\w.\[\] |]+?)?[ \t]*=(?![=~>])[ \t]*")
# In data a name may follow anything but the middle of a word, a URL query, a path or a flag.
_DATA_NAME_RE = re.compile(r"(?<![\w.?%$\-])(?:-[eD])?(?P<key>[A-Za-z_][\w.\-]*)[ \t]*=(?![=~>])")
_NEXT_DATA_NAME_RE = re.compile(r"[,;&/\s]\s*(?=[A-Za-z_][\w.\-]*=)")
_DATA_HEAD_RE = re.compile(r"[\s#+\-]*(?:export\s+|ENV\s+|set\s+)?")
_VARIABLE_SIGIL_RE = re.compile(r"\$?(?:\w+:)?")  # PowerShell's ``$env:NAME = ...``
_LINE_BREAK_RE = re.compile(r"\n|\\+[nr](?![a-z]*=)|\\+[nr]")
_ESCAPED_SPACE_RE = re.compile(r"\\+[nrt]")
_STATEMENT_END_RE = re.compile(r"[&|\n;]")
_FORM_BREAK_RE = re.compile(r"[&\s]")
_FORM_BODY_RE = re.compile(r"\s*[A-Za-z_][\w.\-]*=[^&\s]*(?:&[A-Za-z_][\w.\-]*=[^&\s]*)+\s*")
_HEREDOC_RE = re.compile(r"<<-?[ \t]*(?P<quote>\\|[\"']?)(?P<tag>[\w.\-]+)[\"']?")
_HEREDOC_NOTE = " ⟨+{} words masked⟩"

_SHELLS = frozenset("sh bash zsh dash ksh fish su script busybox wsl cmd powershell pwsh".split())
# Programs that run the text they are given, on this host or another.
_RUNNERS = _SHELLS | frozenset(
    "ssh mosh eval watch trap parallel hyperfine concurrently tmux screen at batch xargs entr nodemon source".split())
_INTERPRETERS = re.compile(r"(?:python|pypy|node|deno|bun|ruby|perl|php|ipython)[\d.]*|execute_code|code_mode")
_PROGRAM_FLAG_RE = re.compile(r"-\w*[cepr]|--(?:eval|print)=?")
_COMMAND_FLAG_RE = re.compile(r"-\w*c|/c|-Command|--?(?:[\w\-]+-)?(?:command|cmd|exec|run|script|entrypoint)=?")
_COMMAND_FIELD_RE = re.compile(
    r"(?:[\"'](?:command|cmd|script|code|shell|run)\\*[\"']\s*:\s*|"
    r"(?:system|popen|Popen|run|call|check_call|check_output|getoutput|exec|execSync|spawn|execute|terminal|bash|shell)"
    r"\(\s*(?:command\s*=\s*|cmd\s*=\s*)?)\Z")
# Places that take a variable, so the string is one whatever its words look like.
_VARIABLE_FLAG_RE = re.compile(
    r"(?:-e|-D|--env|--env-add|--build-arg|--set|--set-string|--set-env-vars|--update-env-vars|--from-literal|--setenv"
    r"|--variable|--var|-var|--arg|--secret)=?")
_FLAG_RE = re.compile(r"--?(?P<name>[A-Za-z][\w\-]*)")
_VARIABLE_PROGRAMS = frozenset("env export declare typeset readonly local setx make".split())
_SET_ENV_RE = re.compile(r"\b(?:set[ \-]env(?:ironment)?|config:set|secrets? set|env (?:set|add)|config set)\b")
_WRAPPERS = frozenset("sudo doas exec command time nohup nice timeout then do else if while until !".split())

_PROGRAM_SOURCE_RE = re.compile(r"^(?:import [\w.]+|from [\w.]+ import |def \w+\(|class \w+|const \w+ = |let \w+ = )", re.MULTILINE)
# ``os.environ["NAME"] = value`` and ``setenv("NAME", value)``
_ITEM_RE = re.compile(
    r"\[\s*(?P<quote>\\*[\"'])(?P<key>[A-Za-z_]\w*)(?P=quote)\s*\]\s*=(?!=)\s*"
    r"|(?<=env|get)\(\s*(?P<call_quote>\\*[\"'])(?P<called>[A-Za-z_]\w*)(?P=call_quote)\s*,\s*")
_LOOKUP_RE = re.compile(r"(?:os\.(?:getenv|environ)|process\.env)\b")
_IDENTIFIER_RE = re.compile(r"[^\W\d]\w*(?:\.[^\W\d]\w*)*")
_NUMBER_RE = re.compile(r"\d[\w.]*")
_STRING_PREFIX_RE = re.compile(r"(?:[rbfut]{1,2})(?=[\"'])", re.IGNORECASE)
_TRIPLE = ('"""', "\'\'\'")
_FSTRING_RE = re.compile(r"(?<![\w])(?:f|t|rf|fr|rt|tr)[\"'][^\n]*\{", re.IGNORECASE)
_CODE_SIGN_RE = re.compile(r"[(){}\[\]\"'`+|%$]|\.\w| if | or | and ")
_SETTLED_NEXT = frozenset("\"'\\,;)]}`&|<>({$+ \t\n\r")
# Each level is a few Python frames, so the depth stays far below the interpreter's recursion limit.
_MAX_DEPTH = 40


@dataclass(frozen=True)
class _Context:
    nested: bool = False  # inside a quoted string, where the inner quotes are escaped
    expands: bool = False  # an outer double quote: substitutions run even between single quotes
    program: bool = False  # Python or similar source instead of shell
    depth: int = 0

    def inner(self, **changes: bool) -> "_Context":
        return replace(self, depth=self.depth + 1, **changes)


def mask_command(text: str, mask: MaskValue) -> str:
    """``text`` with the secret-named values masked and every part that runs left readable."""
    if not _CANDIDATE_RE.search(text):
        return text
    program = _PROGRAM_SOURCE_RE.search(text) is not None and not _HEREDOC_RE.search(text)
    return _Card(text, mask).script(0, len(text), _Context(program=program))


def _join(pieces: list[tuple[bool, str]]) -> str:
    """``(is_code, text)`` pieces as one value that starts with ``***``."""
    out = "".join(piece for at, (code, piece) in enumerate(pieces) if code or not at or pieces[at - 1][0])
    if out.startswith("***"):
        return out if out[3:4] in _SETTLED_NEXT or len(out) == 3 else f"*** {out[3:]}"
    return f"***{out}" if out[:1] in ("$", "`", "{") else f"*** {out}"


class _Card:
    def __init__(self, text: str, mask: MaskValue) -> None:
        self.text = text
        self.mask = mask

    def script(self, i: int, end: int, ctx: _Context) -> str:
        """Walk ``text[i:end]`` word by word as commands (or as program source)."""
        text = self.text
        if ctx.depth > _MAX_DEPTH or not _CANDIDATE_RE.search(text, i, end):
            return text[i:end]
        out: list[str] = []
        argv: list[str] = []
        line: list[str] = []
        heredocs: list[re.Match[str]] = []
        breaks = " \t\r\n;|&<>()" + (",[]{}:" if ctx.program else "")
        while i < end:
            c = text[i]
            if c == "\n" and heredocs:
                body, i = self._heredocs(heredocs, line, i, end, ctx)
                out.append(body)
                argv, line, heredocs = [], [], []
            elif c == "#":
                stop = _line_end(text, i, end, ctx)
                out.append(self.data(i, stop, ctx.inner(expands=False), note=True))
                i = stop
            elif c == "<" and not ctx.program and not text.startswith("<<<", i) and (m := _HEREDOC_RE.match(text, i, end)):
                heredocs.append(m)
                out.append(m.group())
                i = m.end()
            elif ctx.program and c in "[(" and (item := self._item(i, end, ctx)):
                out.append(item[0])
                i = item[1]
            elif c in breaks or ctx.nested and _ESCAPED_SPACE_RE.match(text, i, end):
                width = len(m.group()) if c == "\\" and (m := _ESCAPED_SPACE_RE.match(text, i, end)) else 1
                out.append(text[i:i + width])
                i += width
                if c in "\n;|&(" or width > 1 and out[-1][-1] != "t":
                    argv = []
                    line = [] if c in "\n\\" else line
            else:
                piece, stop = self._word(i, end, ctx, argv)
                out.append(piece)
                argv.append(text[i:stop])
                line.append(text[i:stop])
                i = stop
        return "".join(out)

    def _word(self, i: int, end: int, ctx: _Context, argv: list[str]) -> tuple[str, int]:
        """One word at ``i``: its text with the values in it masked, and where it ends."""
        text, start, out = self.text, i, []
        flag = _FLAG_RE.fullmatch(argv[-1]) if argv and not ctx.program else None
        if flag:
            name = "password" if flag["name"] == "p" and "login" in argv else flag["name"]  # ``docker login -p``
            if found := self._flag_value(name, i, end, ctx):
                return found
        stops = " \t\r\n;|&<>()" + (",[]{}:" if ctx.program else "")
        while i < end:
            c = text[i]
            if i > start and c in stops:
                break
            if (c.isalpha() or c in "_-") and (i == start or text[i - 1] in ",=:{[/\"'") and (
                    found := self._assignment(i, end, ctx, argv, first=not argv and _VARIABLE_SIGIL_RE.fullmatch(text, start, i) is not None)):
                piece, i = found
                out.append(piece)
                continue
            opener = self._opener(i, ctx, start)
            if opener:
                piece, i = self._string(i, opener, end, ctx, argv, start)
                out.append(piece)
            elif c == "\\":
                if ctx.nested and i > start and _ESCAPED_SPACE_RE.match(text, i, end):
                    break
                out.append(text[i:min(i + 2, end)])
                i = min(i + 2, end)
            elif substitution_at(text, i) and not ctx.program:
                stop = substitution_end(text, i, end)
                out.append(self._substitution(i, stop, ctx))
                i = stop
            else:
                m = _IDENTIFIER_RE.match(text, i, end)
                stop = m.end() if m else i + 1
                out.append(text[i:stop])
                i = stop
        return "".join(out), i

    def _opener(self, i: int, ctx: _Context, start: int) -> str:
        if ctx.program and self.text.startswith(_TRIPLE, i):
            return self.text[i:i + 3]
        opener = opener_at(self.text, i, nested=ctx.nested) if self.text[i] in "\"'\\" else ""
        # ``don't``: an apostrophe in the text of a description opens nothing.
        if opener == "'" and i > start and self.text[i - 1].isalpha() and self.text[start:i].isalpha() \
                and not (ctx.program and i - start <= 2):
            return ""
        return opener

    def _close(self, i: int, end: int, opener: str, ctx: _Context) -> int:
        escapes = ctx.program or opener == "'" and i > 1 and self.text[i - 2] == "$"
        if opener in _TRIPLE:
            return self.text.find(opener, i, end)
        return quote_close(self.text, i, end, opener, escapes=escapes)

    def _substitution(self, i: int, stop: int, ctx: _Context) -> str:
        """``$(...)`` or backticks, which run: shown, with the values of the commands inside masked."""
        lead = 1 if self.text[i] == "`" else 2
        return self.text[i:i + lead] + self.script(min(i + lead, stop), stop, ctx.inner(program=False))

    # Assignments

    def _assignment(self, i: int, end: int, ctx: _Context, argv: list[str], *, first: bool) -> tuple[str, int] | None:
        """The masked ``NAME=value`` at ``i`` and its end; None when no secret-named assignment starts there."""
        text = self.text
        spaced = _SPACED_ASSIGN_RE.match(text, i, end) if ctx.program or first else None
        m = _ASSIGN_RE.match(text, i, end)
        if spaced and (m is None or ctx.program or spaced.end() > m.end()) and (ctx.program or " =" in spaced.group()):
            name = _last_name(spaced["key"])
            if self.mask(name, "") is None:
                return None
            piece, stop = self._expression(spaced.end(), end, ctx, name)
            return text[i:spaced.end()] + piece, stop
        if m is None:
            return None
        name = _last_name(m["key"])
        if m["dash"]:
            if m["dash"] == "-" and name == m["key"] and name[1:].isupper() and name[0] in "eD":
                name = name[1:]
            elif m["dash"] == "--" or name == m["key"]:
                return self._flag(m, end, ctx)
        if self.mask(name, "") is None:
            return None
        if argv[:1] == ["set"]:  # ``cmd /c "set NAME=first second&& tool"``
            stop = _STATEMENT_END_RE.search(text, m.end(), end)
            return text[i:m.end()] + "***", stop.start() if stop else end
        piece, stop = self._value(m.end(), end, ctx, name)
        return text[i:m.end()] + piece, stop

    def _item(self, i: int, end: int, ctx: _Context) -> tuple[str, int] | None:
        m = _ITEM_RE.match(self.text, i, end)
        name = m and (m["key"] or m["called"])
        if not m or not name or self.mask(name, "") is None:
            return None
        piece, stop = self._expression(m.end(), end, ctx, name)
        return m.group() + piece, stop

    def _flag(self, m: "re.Match[str]", end: int, ctx: _Context) -> tuple[str, int] | None:
        found = self._flag_value(m["key"], m.end(), end, ctx)
        return found and (m.group() + found[0], found[1])

    def _flag_value(self, flag: str, i: int, end: int, ctx: _Context) -> tuple[str, int] | None:
        """``--password=ab$(tool)cd``: agent/redact.py masks a flag's value whole and would hide the tool.
        A value without code in it, and one that is only ``$(...)``, are left to it."""
        if self.mask(flag.replace("-", "_").upper(), "") is None:
            return None
        stop = word_end(self.text, i, end, nested=ctx.nested)
        pieces = self._pieces(i, stop, ctx)
        if not _has_code(pieces) or len(pieces) == 1 and pieces[0][1].startswith("$("):
            return None
        return _join(pieces), stop

    def _value(self, i: int, end: int, ctx: _Context, name: str) -> tuple[str, int]:
        """The masked value at ``i`` and its end: a shell word, or an expression of program source."""
        text = self.text
        if text.startswith("(", i) and not ctx.program:  # ``NAME=(first second)``
            stop = min(substitution_end(text, i - 1, end), end)
            return _join([p for p in self._pieces(i + 1, stop - 1, ctx) if p[0]] or [(False, "***")]), stop
        stop = word_end(text, i, end, nested=ctx.nested)
        opener = opener_at(text, i, nested=ctx.nested) if i < end else ""
        if ctx.program or text.startswith("(", stop) and stop > i and (text[stop - 1].isalnum() or text[stop - 1] == "_") \
                or _FSTRING_RE.search(text, i, stop):
            return self._expression(i, end, ctx, name)
        if opener:
            close = quote_close(text, i + len(opener), end, opener, escapes=text[i - 1] == "$")
            if close < 0:
                return self._open_quote(i, stop, end, ctx, name)
            after = close + len(opener)
            if after == stop or text[after:stop] in (",", ";"):  # one quoted value: keep its quotes
                pieces = self._pieces(i, after, ctx)
                if not _has_code(pieces):
                    literal = text[i + len(opener):close]
                    masked = self.mask(name, literal)
                    return opener + (literal if masked is None else masked) + opener, after
                return _join(pieces), after
        pieces = self._pieces(i, stop, ctx)
        if not _has_code(pieces):
            masked = self.mask(name, text[i:stop])
            return text[i:stop] if masked is None else masked, stop
        return _join(pieces), stop

    def _open_quote(self, i: int, stop: int, end: int, ctx: _Context, name: str) -> tuple[str, int]:
        """A quote that never closes: the value is the line, unless a command clearly follows its first word."""
        line = _line_end(self.text, i, end, ctx)
        if reads_as_command(self.text[stop:line]):
            return "***", stop
        pieces = self._pieces(i, line, ctx.inner(expands=True))
        return _join(pieces) + ("" if _has_code(pieces) else _note(self.text[i:line])), line

    def _pieces(self, i: int, end: int, ctx: _Context) -> list[tuple[bool, str]]:
        """The value ``text[i:end]`` as literal pieces, each masked, and the code between them."""
        text, pieces, literal, quote = self.text, [], [], ""

        def flush() -> None:
            if "".join(literal).strip():
                pieces.append((False, "***"))
            literal.clear()

        while i < end:
            opener = opener_at(text, i, nested=ctx.nested) if text[i] in "\"'\\" else ""
            if opener and (not quote or opener == quote):
                quote = "" if quote else opener
                i += len(opener)
            elif text[i] == "\\" and (quote != "'" or ctx.expands):
                literal.append(text[i:i + 2])
                i += 2
            elif substitution_at(text, i) and (quote != "'" or ctx.expands):
                flush()
                stop = substitution_end(text, i, end)
                pieces.append((True, self._substitution(i, stop, ctx)))
                i = stop
            else:
                literal.append(text[i])
                i += 1
        flush()
        return pieces

    def _expression(self, i: int, end: int, ctx: _Context, name: str) -> tuple[str, int]:
        """``NAME = <expression>`` in program source: string and number literals are the value, names and
        calls are what runs. Outside of source it can be a config line, whose plain words are the value."""
        text = self.text
        line = _line_end(text, i, end, ctx)
        if _LOOKUP_RE.match(text, i, line):
            return "", i
        rest = text[i:line]
        if not ctx.program and not _CODE_SIGN_RE.search(rest):
            return ("***" if rest.strip() else rest), line
        pieces, stop = self._operands(i, end, ctx)
        if ctx.program and not any(piece == "***" or "***" in piece for _, piece in pieces):
            return text[i:stop] if name.islower() else _join(pieces), stop
        return _join(pieces), stop

    def _operands(self, i: int, end: int, ctx: _Context, closer: str = "") -> tuple[list[tuple[bool, str]], int]:
        text, pieces, called = self.text, [], False
        program = ctx.inner(program=True)
        while i < end:
            c = text[i]
            if c == closer or not closer and c in ",;)]}\n#" or ctx.depth > _MAX_DEPTH:
                break
            prefix = _STRING_PREFIX_RE.match(text, i, end)
            at = prefix.end() if prefix else i
            opener = self._opener(at, program, at)
            if opener:
                close = self._close(at + len(opener), end, opener, program)
                stop = close + len(opener) if close >= 0 else _line_end(text, at, end, ctx)
                fields = _fields(text[at:stop]) if prefix and set(prefix.group().lower()) & {"f", "t"} else []
                pieces += [(False, "***"), *((True, field) for field in fields)]
                i, called = stop, True
            elif c in "([{":
                close = {"(": ")", "[": "]", "{": "}"}[c]
                if called:
                    stop = _bracket_end(text, i, end)
                    pieces.append((True, self.script(i, stop, program)))
                else:
                    inner, stop = self._operands(i + 1, end, program, close)
                    pieces += [(True, c), *inner, (True, text[stop:stop + 1])]
                    stop = min(stop + 1, end)
                i, called = stop, True
            elif m := _IDENTIFIER_RE.match(text, i, end):
                pieces.append((True, m.group()))
                i, called = m.end(), m.group() not in ("if", "else", "or", "and", "not", "in", "is", "await", "new")
            elif m := _NUMBER_RE.match(text, i, end):
                pieces.append((False, "***"))
                i, called = m.end(), False
            else:
                pieces.append((True, c))
                i, called = i + 1, called and c in " \t"
        while pieces and pieces[-1][1].isspace() and not closer:
            pieces.pop()
            i -= 1
        return pieces, i

    # Strings and other data

    def _string(self, i: int, opener: str, end: int, ctx: _Context, argv: list[str], start: int) -> tuple[str, int]:
        lo = i + len(opener)
        close = self._close(lo, end, opener, ctx)
        if close < 0:
            return opener, lo
        if not _CANDIDATE_RE.search(self.text, lo, close):
            return self.text[i:close + len(opener)], close + len(opener)
        expands = ctx.expands or not ctx.program and opener.endswith('"')
        inner = ctx.inner(nested=True, expands=expands, program=False)
        role = self._role(i, lo, close, argv, start)
        if role == "command":
            body = self.script(lo, close, inner)
        elif role == "program":
            body = self.script(lo, close, replace(inner, program=True))
        else:
            body = self.data(lo, close, inner, note=role == "data")
        return opener + body + opener, close + len(opener)

    def _role(self, i: int, lo: int, close: int, argv: list[str], start: int) -> str:
        """What a quoted string is to the program that gets it: ``command``, ``program`` source, a ``variable``
        assignment, or ``data`` when nothing says so."""
        text = self.text
        words = [w.strip("\"'").rsplit("/", 1)[-1] for w in argv]
        flag = text[start:i] or (argv[-1] if argv else "")
        if _COMMAND_FIELD_RE.search(text, max(0, i - 80), i):
            return "command"
        if _PROGRAM_FLAG_RE.fullmatch(flag) and any(_INTERPRETERS.fullmatch(w) for w in words):
            return "program"
        if _COMMAND_FLAG_RE.fullmatch(flag):
            if len(flag) > 3 or not _SHELLS.isdisjoint(words):
                return "command"
        if text[start:i].startswith("-") and _VARIABLE_FLAG_RE.fullmatch(text[start:i]) or _VARIABLE_FLAG_RE.fullmatch(flag):
            return "variable"
        program = next((w for w in words if w not in _WRAPPERS and "=" not in w and w[:1] not in "-0123456789"), "")
        if program in _RUNNERS:
            return "command"
        if program in _VARIABLE_PROGRAMS or _SET_ENV_RE.search(" ".join(argv)):
            return "variable"
        return "command" if self._holds_command(lo, close) else "data"

    def _holds_command(self, lo: int, end: int) -> bool:
        text = self.text
        if reads_as_command(text[lo:end]):
            return True
        return any(reads_as_command(text[word_end(text, m.end(), end, nested=True):end])
                   for m in _DATA_NAME_RE.finditer(text, lo, end) if self.mask(_last_name(m["key"]), "") is not None)

    def data(self, i: int, end: int, ctx: _Context, *, note: bool) -> str:
        """``text[i:end]`` is not run, so a value in it reaches to the end of its line or to the next name.
        ``note`` says how many words went, where the mask may cover more than the value."""
        text, out, pos = self.text, [], i
        form = _FORM_BODY_RE.fullmatch(text, i, end) is not None  # ``password=x&user=y``
        for m in _DATA_NAME_RE.finditer(text, i, end):
            name, value = _last_name(m["key"]), m.end()
            if m.start() < pos or self.mask(name, "") is None:
                continue
            line = (_FORM_BREAK_RE if form else _LINE_BREAK_RE).search(text, value, end)
            stop = line.start() if line else end
            head = max(text.rfind("\n", i, m.start()) + 1, i)
            if not _DATA_HEAD_RE.fullmatch(text, head, m.start()) and (following := _NEXT_DATA_NAME_RE.search(text, value, stop)):
                stop = following.start()
            opener = opener_at(text, value, nested=ctx.nested) if value < stop else ""
            if opener and (close := quote_close(text, value + len(opener), stop, opener)) >= 0 and (
                    not text[close + len(opener):stop].strip(" \t,;)]}") or text[close + len(opener)] in ",;" or _NEXT_DATA_NAME_RE.match(text, close + len(opener), stop)):
                stop = close + len(opener)
                pieces = self._pieces(value, stop, ctx)
                masked = self.mask(name, text[value + len(opener):close])
                plain = opener + ("***" if masked is None else masked) + opener
                out += [text[pos:value], plain if not _has_code(pieces) else _join(pieces)]
            else:
                pieces = self._pieces(value, stop, ctx) if ctx.expands else [(False, "***")]
                masked = self.mask(name, text[value:stop].strip()) if not _has_code(pieces) else _join(pieces)
                if masked is None:
                    continue
                out += [text[pos:value], masked, _note(text[value:stop]) if note else ""]
            pos = stop
        return "".join(out) + text[pos:end]

    def _heredocs(self, found: list["re.Match[str]"], line: list[str], i: int, end: int, ctx: _Context) -> tuple[str, int]:
        """The bodies that start after the line break at ``i``, in order, each with its closing line."""
        text, out = self.text, []
        words = [w.strip("\"'").rsplit("/", 1)[-1] for w in line]
        for m in found:
            closing = re.compile(rf"^[ \t]*{re.escape(m['tag'])}$", re.MULTILINE).search(text, i, end)
            stop = closing.start() if closing else end
            inner = ctx.inner(expands=not m["quote"], nested=False)
            if any(_INTERPRETERS.fullmatch(w) for w in words):
                body = self.script(i, stop, replace(inner, program=True))
            elif not _RUNNERS.isdisjoint(words):
                body = self.script(i, stop, replace(inner, program=False))
            else:
                body = "".join(self.data(row.start(), row.end(), inner, note=True)
                               for row in re.compile(r"[^\n]*\n|[^\n]+").finditer(text, i, stop))
            tail = closing.end() if closing else stop
            out.append(body + text[stop:tail])
            i = tail
        return "".join(out), i


def _last_name(key: str) -> str:
    return key.partition("[")[0].rsplit(".", 1)[-1]


def _line_end(text: str, i: int, end: int, ctx: _Context) -> int:
    if ctx.nested and (m := re.compile(r"\n|\\+[nr]").search(text, i, end)):
        return m.start()
    stop = text.find("\n", i, end)
    return stop if stop >= 0 else end


def _note(value: str) -> str:
    hidden = len(value.split()) - 1
    return _HEREDOC_NOTE.format(hidden) if hidden > 0 else ""


def _has_code(pieces: list[tuple[bool, str]]) -> bool:
    return any(code for code, _ in pieces)


def _bracket_end(text: str, i: int, end: int) -> int:
    """Index after the bracket that closes the one at ``i``, strings skipped."""
    depth = 0
    while i < end:
        c = text[i]
        if c in "\"'":
            close = quote_close(text, i + 1, end, c, escapes=True)
            i = close if close >= 0 else i
        elif c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            if not depth:
                return i + 1
        i += 1
    return end


def _fields(string: str) -> list[str]:
    """The ``{...}`` fields of an f-string, which run."""
    fields, i = [], 0
    while (i := string.find("{", i)) >= 0:
        if string.startswith("{{", i):
            i += 2
            continue
        stop = _bracket_end(string, i, len(string))
        fields.append(string[i:stop])
        i = stop
    return fields
