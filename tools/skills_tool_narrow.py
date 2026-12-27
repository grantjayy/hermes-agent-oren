# FORK-FILE skill-lookup-one-scan
"""One ripgrep pass that narrows a skill lookup to the files that can hold the wanted name.

``skill_view`` compares the name with every skill in the library on every call. Walking and reading
the library from Python takes thousands of small file calls. Each one releases the interpreter lock,
so in a busy gateway a lookup of a few milliseconds waited seconds to get the lock back. A child
process does the same reads without the lock.

The result is only a superset. ``tools.skills_tool`` still decides each file with its own checks, so
nothing is cached and an edit is visible to the next lookup.
"""
import functools
import logging
import os
import re
import shutil
import subprocess
from pathlib import Path

from agent.skill_utils import EXCLUDED_SKILL_DIRS, SKILL_SUPPORT_DIRS
from hermes_cli._subprocess_compat import windows_hide_flags

logger = logging.getLogger(__name__)

# Names that mean the same to a ripgrep glob, a ripgrep regex and a file system. Others take the walk.
_PLAIN_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*")
_FENCE = rb"---"
_TIMEOUT_SECONDS = 30
_BASE_ARGS = ("--no-config", "--color=never", "-uu", "--follow", "--null")


@functools.cache
def _ripgrep() -> str | None:
    from tools.builtin.files.search import _bundled_rg  # health: allow PLC0415 -- only a lookup needs the file tools
    return _bundled_rg() or shutil.which("rg")


def _run(binary: str, root: Path, *args: str) -> list[bytes] | None:
    """Output lines (or NUL-terminated paths with ``--files``) of one pass over *root*, None on failure."""
    done = subprocess.run(
        [binary, *_BASE_ARGS, *args, "./"], cwd=root, capture_output=True, stdin=subprocess.DEVNULL,
        timeout=_TIMEOUT_SECONDS, check=False, creationflags=windows_hide_flags())
    # 1 = no match. 2 = some path failed; a path that vanished during the pass holds no skill.
    if done.returncode not in (0, 1) and not (done.returncode == 2 and done.stderr and all(
            line.endswith(b"(os error 2)") for line in done.stderr.splitlines())):
        logger.warning("Skill lookup walks %s: ripgrep exit %s: %s", root, done.returncode,
                       done.stderr[:300].decode("utf-8", "replace"))
        return None
    return done.stdout.split(b"\0" if "--files" in args else b"\n")[:-1]


def _may_declare(binary: str, root: Path, name: str) -> set[str] | None:
    """Relative ``SKILL.md`` paths whose header can declare *name* (see ``may_declare_name``).

    The first two matching lines decide: the opening fence, then either the closing fence (the
    header cannot hold the name) or a line with the name or a YAML escape.
    """
    wanted = name.replace(".", r"\.")
    lines = _run(binary, root, "--text", "--line-number", "--no-heading", "--only-matching", "--max-count=2",
                 "--glob=SKILL.md", rf"^---\s*$|{wanted}|\\|''")
    if lines is None:
        return None
    decided: set[bytes] = set()
    found: set[str] = set()
    for line in lines:
        path, nul, match = line.partition(b"\0")
        number, colon, text = match.partition(b":")
        if not (nul and colon):  # a newline in a path
            return None
        fence = text.strip() == _FENCE
        if path in decided or (fence and number == b"1"):
            continue
        decided.add(path)
        if not fence:
            found.add(os.fsdecode(path))
    return found


def _holds_skill_file(folder: str) -> bool:
    """Whether the walk sees a ``SKILL.md`` here: the exact name, also where the file system ignores case,
    and also a dead link."""
    return "SKILL.md" in os.listdir(folder) and not os.path.isdir(os.path.join(folder, "SKILL.md"))


def _is_scanned(root: str, relative: str) -> bool:
    """Whether ``iter_skill_index_files`` descends to this ``SKILL.md``."""
    parts = relative.split("/")[:-1]
    if any(part in EXCLUDED_SKILL_DIRS for part in parts):
        return False
    return not any(part in SKILL_SUPPORT_DIRS and _holds_skill_file(os.path.join(root, *parts[:depth]))
                   for depth, part in enumerate(parts))


def _flat_file(root: str, relative: str, name: str) -> str | None:
    """The flat ``<name>.md`` beside *relative*, spelled as asked (the file system decides whether case
    matters), or None where the flat walk does not go: it enters no directory link."""
    folders = relative.split("/")[:-1 - name.count("/")]
    if any(os.path.islink(os.path.join(root, *folders[:depth])) for depth in range(1, len(folders) + 1)):
        return None
    flat = os.path.join(root, *folders, f"{name}.md")
    return flat if os.path.lexists(flat) else None


def narrowed_skill_files(root: Path, name: str) -> tuple[list[Path], list[Path]] | None:
    """``(SKILL.md files, flat <name>.md files)`` under *root* that can match *name*, each sorted.

    None when ripgrep is missing or fails, or the name is not plain: the caller walks instead.
    """
    # A SKILL.md directly in a root of that name matches by a folder that is not in the listing.
    if not _PLAIN_NAME.fullmatch(name) or root.name == name or not root.is_dir() or not (binary := _ripgrep()):
        return None
    try:
        listed = _run(binary, root, "--files", f"--glob=**/{name}/SKILL.md", f"--iglob=**/{name}.md")
        declaring = _may_declare(binary, root, name) if listed is not None else None
        if listed is None or declaring is None:
            return None
        base = str(root)
        paths = {os.fsdecode(path).replace(os.sep, "/").removeprefix("./") for path in listed}
        skills = {path for path in paths if path.endswith("/SKILL.md")}
        skills |= {path.replace(os.sep, "/").removeprefix("./") for path in declaring}
        flat = {found for path in paths - skills if (found := _flat_file(base, path, name)) is not None}
        scanned = sorted(os.path.join(base, path) for path in skills if _is_scanned(base, path))
    except (OSError, subprocess.TimeoutExpired) as error:
        logger.warning("Skill lookup walks %s: %s", root, error)
        return None
    return [Path(path) for path in scanned], [Path(path) for path in sorted(flat)]
