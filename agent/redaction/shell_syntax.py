# FORK-FILE mask-spaced-passwords
"""Shell syntax the password masks share: where a quote, a substitution or a word ends, and whether the
text after a value reads as a command rather than as the rest of a passphrase."""

import re

_NESTING = {"(": 1, ")": -1}
_BREAKS = frozenset(" \t\n\r;|&<>()")
_ESCAPED_BREAK_RE = re.compile(r"\\+[nrt]")
_ESCAPED_SPACE_RE = re.compile(r"\\+[ \t]")  # ``\\ `` in a string is the ``\ `` of the command in it
_OPENER_RE = re.compile(r"[\"']")
# Inside a quoted string a quote of the inner command is escaped (``\"``) or spliced in (``'\''``).
_NESTED_OPENER_RE = re.compile(r"'\\''|\\*[\"']")

_WRAPPER = r"(?:sudo|doas|env|exec|command|time|nohup|nice)(?:[ \t]+-\w+)*[ \t]+"
_LEAD_RE = re.compile(rf"[ \t]*(?P<operator>&&|\|\||[;|&])?[ \t]*(?:{_WRAPPER}|[A-Za-z_]\w*=(?:\"[^\"\n]*\"|'[^'\n]*'|[^\s\"']*)[ \t]+)*")
_COMMAND_WORD_RE = re.compile(r"[^\s;|&<>()\"'`$=]+")
_PATH_RE = re.compile(
    r"(?:\.{1,2}|~|/(?:usr|bin|sbin|opt|home|root|etc|var|srv|app|tmp|Users))(?:/[\w.@+\-]+)*/[\w.@+\-]{2,}")
_SCRIPT_RE = re.compile(r"[~\w.\-]*(?:/[\w.\-]+)*\w\.(?:sh|bash|py|js|mjs|ts|rb|pl|php|bat|ps1|exe)")
# Programs no passphrase has as its second word.
_PROGRAMS = frozenset(
    "psql pg_dump pg_restore pg_dumpall createdb dropdb mysql mysqldump mysqladmin mariadb mongosh mongodump sqlcmd "
    "redis-cli kubectl npx pnpm uvx pytest ansible-playbook systemctl journalctl docker-compose rsync sshpass openssl "
    "ldapsearch smbclient curl wget xargs keepassxc-cli".split())
# Programs with a name that is no word, but short enough for chance: they need an argument that fits a command.
_TOOLS = frozenset(
    "npm deno python3 pip pip3 uv php mvn gradle cmake docker podman terraform ansible git gh ssh scp sftp rm mv cp ln ls "
    "grep sed awk mkdir chmod chown sh zsh cd unset tar unzip systemd-run crontab aws gcloud az heroku vercel sqlite3".split())
# Programs named like an ordinary word: a sign or an everyday word after them proves nothing.
_WORDS = frozenset(
    "yarn bun node python ruby rails rake bundle gem perl java go cargo make just helm fly tee echo printf cat find head "
    "tail sort touch kill bash dash source test zip service hermes restic borg vault watch timeout".split())
_SUBCOMMANDS = frozenset(
    "install uninstall build test tests deploy migrate lint publish rollout compose login logout init ci dev".split())
_EVERYDAY_SUBCOMMANDS = frozenset(
    "run start stop restart exec push pull clone commit fetch checkout apply delete get describe up down release clean all "
    "check format sync add upgrade update plan destroy status logs serve backup restore set".split())
_ARGUMENT_RE = re.compile(
    r"(?:^|\s)(?:--[a-z][\w\-]*(?=[\s=]|$)|-[A-Za-z]{1,4}(?=\s|$)|(?:\.{0,2}|~|[\w.\-]+)/[\w.\-]|[\w\-]+\.[a-z]{1,5}(?=\s|$)"
    r"|[A-Za-z_]\w*=|\d*>)")
_QUOTED_ARGUMENT_RE = re.compile(r"\s[\"'$]")
_COMMAND_END_RE = re.compile(r"[;|&\n]")

_SHELL_FILE_RE = re.compile(r"\.(?:sh|bash|zsh|ksh|dash|command)[\"']?\Z", re.IGNORECASE)
_SHEBANG_RE = re.compile(r"\s*(?:\d+[|:\t])?#![^\n]*\b(?:ba|z|da|k)?sh\b")


def opener_at(text: str, i: int, *, nested: bool = False) -> str:
    """The quote that opens at ``i``, with the escapes in front of it when ``nested``; empty for none."""
    m = (_NESTED_OPENER_RE if nested else _OPENER_RE).match(text, i)
    return m.group() if m else ""


def substitution_at(text: str, i: int) -> bool:
    return text.startswith(("$(", "`"), i)


def substitution_end(text: str, i: int, end: int) -> int:
    """Index after the ``$(...)`` or backtick substitution that starts at ``i``; ``end`` when it stays open."""
    if text[i] == "`":
        i += 1
        while i < end and text[i] != "`":
            i += 2 if text[i] == "\\" else 1
        return min(i + 1, end)
    depth, i = 1, i + 2
    while i < end:
        c = text[i]
        if c in "\"'":
            close = _plain_close(text, i + 1, end, c)
            i = close if close >= 0 else i
        depth += _NESTING.get(c, 0)
        if not depth:
            return i + 1
        i += 2 if c == "\\" else 1
    return end


def _plain_close(text: str, i: int, end: int, quote: str) -> int:
    if quote == "'":
        return text.find("'", i, end)
    while i < end:
        if text[i] == "\\":
            i += 1
        elif text[i] == quote:
            return i
        i += 1
    return -1


def quote_close(text: str, i: int, end: int, opener: str, *, escapes: bool = False) -> int:
    """Start of the quote that closes the string whose content starts at ``i``; -1 when it stays open.

    ``escapes``: a backslash works inside single quotes, as in Python and unlike in a shell."""
    if opener == "'" and not escapes:
        close = text.find("'", i, end)
        while close >= 0 and text.startswith("'\\''", close) and text.find("'", close + 4, end) >= 0:
            close = text.find("'", close + 4, end)  # ``'it'\''s'`` splices an apostrophe into the word
        return close
    if len(opener) > 1:
        m = re.compile(rf"(?<!\\){re.escape(opener)}").search(text, i, end)
        return m.start() if m else -1
    while i < end:
        if text[i] == "\\":
            i += 2
        elif text[i] == opener:
            return i
        elif opener == '"' and not escapes and substitution_at(text, i):
            closed = substitution_end(text, i, end)
            i = closed if closed < end else i + 1
        else:
            i += 1
    return -1


def word_end(text: str, i: int, end: int, *, nested: bool = False) -> int:
    """End of the shell word at ``i``. An open quote ends with the plain word that holds it."""
    while i < end:
        c = text[i]
        opener = opener_at(text, i, nested=nested) if c in "\"'\\" else ""
        if opener:
            escapes = opener == "'" and i > 0 and text[i - 1] == "$"
            close = quote_close(text, i + len(opener), end, opener, escapes=escapes)
            i = close + len(opener) if close >= 0 else i + len(opener)
        elif c == "\\":
            if nested and _ESCAPED_BREAK_RE.match(text, i):
                break
            space = _ESCAPED_SPACE_RE.match(text, i) if nested else None
            i = space.end() if space else i + 2
        elif substitution_at(text, i):
            i = substitution_end(text, i, end)
        elif text.startswith("${", i):  # ``${NAME:-first second}`` is one word
            close = text.find("}", i, end)
            i = close + 1 if close >= 0 else i + 2
        elif c in _BREAKS:
            break
        else:
            i += 1
    return min(i, end)


def reads_as_command(tail: str) -> bool:
    """True when ``tail``, the text after a value, is clearly a command. A passphrase can hold any word, sign or
    flag, so this takes a known program together with an argument that fits one, or the path of a program."""
    m = _LEAD_RE.match(tail)
    word = _COMMAND_WORD_RE.match(tail, m.end() if m else 0)
    if word is None:
        return False
    if word.group() in ("export", "set"):  # after an operator a statement, else the head of a variable line
        return m is not None and m["operator"] is not None and "=" in tail[word.end():]
    if word.group() in _PROGRAMS or _SCRIPT_RE.fullmatch(word.group()):
        return True
    stop = _COMMAND_END_RE.search(tail, word.end())
    arguments = tail[word.end():stop.start() if stop else None]
    if _PATH_RE.fullmatch(word.group()):
        return _ARGUMENT_RE.search(arguments) is not None
    tool = word.group() in _TOOLS
    if not tool and word.group() not in _WORDS:
        return False
    first = (arguments.split(maxsplit=1) or [""])[0]
    if first in _SUBCOMMANDS or _ARGUMENT_RE.search(arguments):
        return True
    return tool and (first in _EVERYDAY_SUBCOMMANDS or _QUOTED_ARGUMENT_RE.search(arguments) is not None)


def is_shell_source(output: str, segments: list[str], readers: frozenset[str],
                    pattern_first: frozenset[str]) -> bool:
    """True when ``output`` is the text of a shell script: every part of the command only reads, and the files it
    names are scripts by their suffix, or it is one file that starts with a shell's ``#!`` line."""
    files: list[str] = []
    for segment in segments:
        program, *arguments = segment.split()
        program = program.rsplit("/", 1)[-1].lower()
        if program == "cd":
            continue
        if program not in readers:
            return False
        named = [a for a in arguments if a[0] not in "-+" and ">" not in a and not a.isdigit()]
        files += named[1:] if program in pattern_first else named
    if len(files) == 1 and _SHEBANG_RE.match(output):
        return True
    return bool(files) and all(_SHELL_FILE_RE.search(f) for f in files)
