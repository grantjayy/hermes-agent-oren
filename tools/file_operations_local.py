# FORK-FILE local-file-speed
"""Bounded argv ripgrep execution for the real local terminal environment."""

from __future__ import annotations

import base64
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import StrEnum
import fnmatch
import os
import re
import posixpath
import shutil
import select
import stat
import subprocess
import sys
import time
from typing import Callable, Optional, Sequence

from agent.redaction.cut import CONTEXT_CHARS
from agent.search_policy import SEARCH_PRUNE_DIR_NAMES
from terminal_backends.local import _kill_process_group_posix, _make_run_env
from tools import context as tool_interrupt
from tools.builtin.files.operations import ShellFileOperations
from tools.builtin.files.models import ExecuteResult, SearchResult, ZeroMatchHint
from tools.builtin.files.search import (
    Searcher,
    _missing_session_cwd_error,
    _FILE_ROW_MARK,
    _FRAMED_ROW_RE,
    _MATCH_LINE_RE,
    _MATCH_WINDOW_ROWS,
    _PREVIEW_CHARS,
    _RG_PLAIN,
    _PERMISSION_SEARCH_HINT,
    _OUTPUT_MODE_FLAGS,
    PreviewMatch,
    _is_permission_only_error,
    _match_window,
    _parse_search_context_line,
    _parse_search_output,
    _pattern_has_regex_newline,
    _rg_name_filter_words,
    _prepend_skipped_paths_warning,
    _skipped_fields,
    _split_tool_diagnostics,
)
from tools.results import get_max_bytes


class _StopReason(StrEnum):
    EOF = "eof"
    ROW_LIMIT = "row_limit"
    BYTE_LIMIT = "byte_limit"
    TIMEOUT = "timeout"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class _LocalRgOutcome:
    result: ExecuteResult
    reason: _StopReason
    # Records dropped before retention began, so a page can start at a nonzero
    # offset without spending the output budget on rows it will not deliver.
    skipped: int = 0
    positions: dict[tuple[str, int], int] = field(default_factory=dict)


@dataclass
class _LocalSearchPage(SearchResult):
    """A bounded local page.  ``next_offset`` continues after the rows actually
    delivered, which the upstream ``offset + limit`` hint cannot know once the
    output budget clips a page short; ``None`` means no continuation can make
    progress and the ``warning`` field already says how to narrow the search."""

    next_offset: Optional[int] = None


# The inherited multi-path recovery rebuilds a plain merged result from the
# per-root pages and drops their continuation.  While the local override runs
# that inherited recovery, every per-root result is appended here so the merged
# page can be given a truthful continuation.  A context variable is scoped to
# the calling context, so concurrent searches on the same owner never share it.
_multi_path_children: ContextVar[Optional[list[SearchResult]]] = ContextVar(
    "local_file_speed_multi_path_children", default=None
)

# Upstream bounds its ``find`` directory supplement with this timeout (tools/builtin/files/search.py,
# ``_search_directories_with_find``); the native walk that replaces it keeps the same bound.
_DIRECTORY_WALK_TIMEOUT = 30
# Upstream's ``git check-ignore`` timeout for the same supplement (``_filter_gitignored_paths``).
_GIT_IGNORE_TIMEOUT = 10


def continuation_hint(result: SearchResult, offset: int, limit: int) -> str:
    """The ``_hint`` value for a truncated ``search_files`` result.  Local pages
    advertise their own continuation; every other owner keeps the upstream text
    byte for byte.  Empty means no offset can make progress, so the caller omits
    ``_hint`` rather than advertise one that would skip unseen matches."""
    if isinstance(result, _LocalSearchPage):
        if result.next_offset is None:
            return ""
        next_offset = result.next_offset
    else:
        next_offset = offset + limit
    # The hint is serialized INSIDE the JSON body (#90322: text appended after the
    # JSON breaks every json.loads consumer).  The value is therefore the bare
    # sentence: the "[Hint: ...]" wrapper belonged to the retired trailing-text
    # presentation and would leak markup into a structured field.
    return (
        f"Results truncated. Use offset={next_offset} to see more, "
        "or narrow with a more specific pattern or file_glob."
    )


def _payload_line(line: str) -> str:
    """The parser's own diagnostics split applied to one output line."""
    return _split_tool_diagnostics(line)[1]


def _content_entry(line: str, context: int) -> bool:
    """True for the lines ``_parse_search_output`` turns into matches: match
    lines, plus context lines when context was requested; never ``--``."""
    payload = _payload_line(line)
    if not payload or payload == "--":
        return False
    if _FRAMED_ROW_RE.match(payload) or _MATCH_LINE_RE.match(payload):
        return True
    return context > 0 and _parse_search_context_line(payload) is not None


# rg prints at most two unsigned byte-position integers. Keep room for their
# separators while assembling a record, then charge only the normalized row.
_POSITION_PREFIX_BYTES = 2 * (len(str(2**64 - 1)) + 1)
_POSITION_ROW = re.compile(rb"^([^\0]+)\0([0-9]+)(?::([0-9]+):([0-9]+):|-[0-9]+-)")


def _normalize_position_row(record: bytes) -> tuple[bytes, tuple[tuple[str, int], int] | None]:
    if not (row := _POSITION_ROW.match(record)):
        return record, None
    sep = row.end(2)
    normalized = record[:sep + 1] + record[row.end():]
    if row[3] is None:
        return normalized, None
    column = int(row[3])
    # Preserve a head preview that already shows the match with room to spare.
    if column <= (_PREVIEW_CHARS - 6) // 2:
        return normalized, None
    path = row[1].decode("utf-8", errors="replace")
    return normalized, ((path, int(row[2])), int(row[4]) + column - 1)


def _local_match_window(path: str, position: int, cwd: str) -> str:
    """Read only the redaction window, never the whole matching line or a special file."""
    try:
        fd = os.open(os.path.join(cwd, path), os.O_RDONLY | os.O_NONBLOCK)
        try:
            if not stat.S_ISREG(os.fstat(fd).st_mode):
                return ""
            # rg's automatic BOM decoding reports offsets in the decoded stream, not raw bytes.
            bom = os.pread(fd, 3, 0)
            if bom.startswith((b"\xff\xfe", b"\xfe\xff")):
                return ""
            if bom == b"\xef\xbb\xbf":
                position += len(bom)
            start = max(0, position - CONTEXT_CHARS)
            raw = os.pread(fd, 2 * CONTEXT_CHARS, start)
        finally:
            os.close(fd)
    except OSError:
        return ""  # The original result still describes the match if its file went away.
    return f"{position - start}\n{base64.b64encode(raw).decode('ascii')}"


def _window_local_matches(
    result: SearchResult, positions: dict[tuple[str, int], int], cwd: str,
) -> None:
    rows = [row for row in result.matches if isinstance(row, PreviewMatch) and not row.is_context
            and len(row.content) >= _PREVIEW_CHARS][:_MATCH_WINDOW_ROWS]
    for row in rows:
        if tool_interrupt.is_interrupted():
            break
        position = positions.get((row.path, row.line_number))
        if position is not None:
            if window := _match_window(_local_match_window(row.path, position, cwd),
                                       (_PREVIEW_CHARS - 6) // 2, CONTEXT_CHARS):
                row.content, row.dots, row.before, row.after = window


def _listing_entry(line: str) -> bool:
    return bool(line)


def _narrowing_guidance(reason: _StopReason, offset: int, delivered: int) -> str:
    cause = (
        "the search timed out"
        if reason is _StopReason.TIMEOUT
        else "the output budget was exhausted"
    )
    if delivered:
        # Only count mode reaches here with results: its offset widens the fetched
        # window instead of slicing it, so no offset can page past the budget.
        return (
            f"Results truncated: {cause}; offset cannot page count output. "
            "Narrow with a more specific pattern, file_glob or path."
        )
    return (
        f"Results truncated: {cause} before any complete result beyond offset "
        f"{offset} could be returned. Narrow with a more specific pattern, "
        "file_glob or path instead of paging."
    )


def _multi_root_guidance(roots: int) -> str:
    return (
        f"Results truncated across {roots} search roots and no single offset "
        "continues every root without skipping or repeating rows. Search one "
        "root at a time, or narrow with a more specific pattern or file_glob."
    )


def _with_guidance(warning: Optional[str], guidance: str) -> str:
    return guidance if not warning else f"{warning} {guidance}"


def _bounded_page(
    parsed: SearchResult,
    outcome: _LocalRgOutcome,
    *,
    offset: int,
    limit: int,
    delivered: int,
    paged: bool,
) -> _LocalSearchPage:
    """Attach the truthful continuation to a parsed page. Count mode retains the
    prefix to preserve upstream's cumulative total, so no offset can page past
    a byte limit there. A BYTE_LIMIT stop only proves that raw bytes exceeded the
    budget: the refused fragment can be a diagnostic, a separator or a partial
    record, so it marks truncation but never counts as a result."""
    budget_stop = outcome.reason is _StopReason.BYTE_LIMIT
    truncated = parsed.truncated or budget_stop
    if paged:
        progress = delivered
    elif budget_stop:
        progress = 0
    else:
        progress = limit
    warning = parsed.warning
    if truncated and not progress:
        warning = _with_guidance(
            warning,
            _narrowing_guidance(outcome.reason, offset, len(parsed.counts)),
        )
    return _LocalSearchPage(
        matches=parsed.matches,
        files=parsed.files,
        counts=parsed.counts,
        total_count=outcome.skipped + parsed.total_count,
        truncated=truncated,
        limit_reason=parsed.limit_reason,
        warning=warning,
        error=parsed.error,
        skipped_paths=parsed.skipped_paths,
        skipped_omitted=parsed.skipped_omitted,
        next_offset=offset + progress if progress else None,
    )


def _merged_continuation(
    pages: Sequence[_LocalSearchPage], *, offset: int, limit: int, paged: bool
) -> Optional[int]:
    """The one offset that continues every recovered root exactly after the rows
    the merged page showed, or None when the inherited merge (the same offset
    applied to every root, concatenation sliced to ``limit``) cannot express one
    without skipping or repeating rows."""
    if not paged:
        ends = {page.next_offset for page in pages}
        return ends.pop() if len(ends) == 1 else None
    room = limit
    required: set[int] = set()
    complete: list[int] = []
    for page in pages:
        rows = len(page.matches) + len(page.files)
        shown = min(rows, room)
        room -= shown
        end = offset + shown
        if page.truncated or shown < rows:
            required.add(end)
        else:
            complete.append(end)
    if len(required) != 1:
        return None
    end = required.pop()
    if end <= offset or any(shown_end > end for shown_end in complete):
        return None
    return end


@dataclass(frozen=True)
class _ProcessGroupOwner:
    """Typed adapter preserving the process-group captured at spawn."""

    process: subprocess.Popen[bytes]
    _hermes_pgid: int

    @property
    def pid(self) -> int:
        return self.process.pid

    def poll(self) -> Optional[int]:
        return self.process.poll()

    def wait(self, timeout: float | None = None) -> int:
        return self.process.wait(timeout=timeout)

    def kill(self) -> None:
        # _kill_process_group_posix no longer lets a killpg EPERM escape: it falls
        # back to _kill_known_pids, which calls .kill() on this adapter under
        # contextlib.suppress(Exception).  Without this delegation the teardown is a
        # silent no-op and the child outlives the run.
        self.process.kill()


def _reap_local_rg(proc: subprocess.Popen[bytes], owner: _ProcessGroupOwner, reason: _StopReason) -> None:
    try:
        # A normally completed child can close its pipe just before
        # waitpid makes the exit status observable.  Give that narrow
        # hand-off a bounded chance before group teardown, so normal
        # 0/1/2 diagnostics retain their native status.
        if reason is _StopReason.EOF:
            try:
                proc.wait(timeout=0.1)
            except subprocess.TimeoutExpired:
                pass
        # EOF only describes this pipe.  A group leader may have exited
        # while a descendant still owns stdout, or a live child may close
        # stdout before it exits; neither is safe to leave running.
        _kill_process_group_posix(owner)
    except (OSError, PermissionError):
        try:
            proc.kill()
        except OSError as exc:
            raise RuntimeError(
                f"ripgrep child {proc.pid} could not be stopped"
            ) from exc
    try:
        proc.wait(timeout=2.0)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"ripgrep child {proc.pid} could not be stopped"
        ) from exc



class LocalFileOperations(ShellFileOperations):
    """Keep upstream file operations and install the bounded local searcher."""

    def __init__(self, terminal_env, cwd: str | None = None):
        super().__init__(terminal_env, cwd)
        self.searcher = LocalSearcher(self.shell)


class LocalSearcher(Searcher):
    """Keep upstream search policy while bounding the local ripgrep transport."""

    def _native_search_enabled(self) -> bool:
        return sys.platform != "win32" and self.shell.host_fs

    def _path_exists_probe(self, path: str) -> ExecuteResult:
        if not self._native_search_enabled():
            return super()._path_exists_probe(path)
        if os.path.isabs(path):
            return ExecuteResult(stdout="exists" if os.path.exists(path) else "not_found")
        cwd, usable = self.shell.session_cwd_usable()
        if not usable:
            return ExecuteResult(exit_code=126, cwd_error=_missing_session_cwd_error(cwd, path))
        return ExecuteResult(
            stdout="exists" if os.path.exists(os.path.join(cwd, path)) else "not_found"
        )

    def _run_local_rg(
        self,
        argv: Sequence[str],
        *,
        cwd: str,
        timeout: float = 60,
        max_lines: int,
        merge_stderr: bool,
        skip_records: int = 0,
        is_record: Callable[[str], bool] = _listing_entry,
        row_mark: str = "",
        budget: Optional[int] = None,
        positioned: bool = False,
    ) -> _LocalRgOutcome:
        stderr_mode = (subprocess.PIPE if row_mark else subprocess.STDOUT) if merge_stderr else subprocess.DEVNULL
        proc = subprocess.Popen(
            list(argv),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=stderr_mode,
            start_new_session=True,
            cwd=cwd,
            # The same sanitized terminal environment _run_bash gives every shell
            # child: Hermes-managed secrets stripped, session overlay applied.
            env=_make_run_env(self.shell.env.env),
        )
        if proc.stdout is None:
            raise RuntimeError("ripgrep stdout pipe was not created")
        # start_new_session makes the child PID its process-group ID.  Retain it
        # before reading so native teardown can still address descendants after
        # the leader exits and is reaped.
        owner = _ProcessGroupOwner(proc, proc.pid)
        output = bytearray()
        # Retained output and diagnostics stay within the budget. One record in flight
        # can also hold rg's fixed-width position fields, stripped before admission.
        # A row wider than the remaining budget is never turned into a fictitious row.
        pending = bytearray()
        # A filename page that already holds directory rows passes the budget those rows left.
        budget = get_max_bytes() if budget is None else budget
        reason = _StopReason.EOF
        skipped = 0
        deadline = time.monotonic() + timeout
        stdout = proc.stdout
        stderr = proc.stderr
        pipes = [stdout] if stderr is None else [stdout, stderr]
        streams = pipes.copy()
        diagnostics = bytearray()
        prefix_room = _POSITION_PREFIX_BYTES if positioned else 0
        positions: dict[tuple[str, int], int] = {}

        def skips(record: bytes) -> bool:
            # Records ahead of the requested offset are classified exactly as the
            # parser would and dropped unretained; anything else flows through.
            if skipped >= skip_records:
                return False
            return is_record(
                record.decode("utf-8", errors="replace").removesuffix("\n")
            )

        def admit(record: bytes) -> Optional[_StopReason]:
            nonlocal skipped, max_lines
            record, position = _normalize_position_row(record) if positioned else (record, None)
            if len(diagnostics) + len(output) + len(record) > budget:
                return _StopReason.BYTE_LIMIT
            if skips(record):
                skipped += 1
                return None
            if max_lines <= 0:
                return _StopReason.ROW_LIMIT
            if position is not None:
                key, match_at = position
                positions.setdefault(key, match_at)
            output.extend(record)
            max_lines -= 1
            return None

        try:
            while streams:
                if tool_interrupt.is_interrupted():
                    reason = _StopReason.INTERRUPTED
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    reason = _StopReason.TIMEOUT
                    break
                ready, _, _ = select.select(streams, [], [], min(0.05, remaining))
                if not ready:
                    continue
                # Fixed-size scratch read; records are admitted from it one at a
                # time so the chunk is never copied wholesale into ``pending``.
                pipe = ready[-1]
                chunk = os.read(pipe.fileno(), 65536)
                if pipe is stderr:
                    # The shared parser marks stdout rows, never diagnostics.
                    if not chunk:
                        streams.remove(pipe)
                    elif len(diagnostics) + len(output) + len(pending) + len(chunk) > budget:
                        reason = _StopReason.BYTE_LIMIT
                        break
                    else:
                        diagnostics.extend(chunk)
                    continue
                if not chunk:
                    streams.remove(pipe)
                    if pending:
                        # A genuinely unterminated final record is one record.
                        record = bytes(pending)
                        pending.clear()
                        stop = admit(record)
                        if stop is not None:
                            reason = stop
                            break
                    continue
                position = 0
                while position < len(chunk):
                    newline = chunk.find(b"\n", position)
                    end = len(chunk) if newline < 0 else newline + 1
                    if len(diagnostics) + len(output) + len(pending) + (end - position) > budget + prefix_room:
                        reason = _StopReason.BYTE_LIMIT
                        break
                    pending.extend(chunk[position:end])
                    position = end
                    if newline < 0:
                        break
                    # Hand the complete record over before admitting it, so the
                    # bytes are never counted in both buffers at once.
                    record = bytes(pending)
                    pending.clear()
                    stop = admit(record)
                    if stop is not None:
                        reason = stop
                        break
                if reason is not _StopReason.EOF:
                    break
        finally:
            # A timeout keeps the partial record the way ``head`` would: only
            # when it is past the offset and inside the requested row window.
            # Hand it out of ``pending`` first, as admission does, so the bytes
            # are never retained in both buffers at once.
            partial = bytes(pending)
            pending.clear()
            if (
                reason is _StopReason.TIMEOUT
                and partial
                and not row_mark  # a partial file name is not a valid path
                # A timed-out NUL-framed match may end partway through a byte position or text.
                and (not positioned or b"\0" not in partial)
                and skipped >= skip_records
                and max_lines > 0
            ):
                output.extend(partial)
            try:
                _reap_local_rg(proc, owner, reason)
            finally:
                for stream in pipes:
                    stream.close()
        exit_code = 124 if reason is _StopReason.TIMEOUT else proc.returncode
        text = output.decode("utf-8", errors="replace")
        if row_mark:
            rows = "\n".join(row_mark + row for row in text.split("\n") if row)
            diagnostic_text = diagnostics.decode("utf-8", errors="replace").rstrip("\n")
            text = "\n".join(filter(None, (diagnostic_text, rows)))
        return _LocalRgOutcome(
            ExecuteResult(text, exit_code),
            reason,
            skipped,
            positions,
        )

    def _search_content(
        self,
        pattern: str,
        path: str,
        file_glob: Optional[str],
        limit: int,
        offset: int,
        output_mode: str,
        context: int,
    ) -> SearchResult:
        if not self._native_search_enabled() or not self.shell.has_command("rg"):
            result = super()._search_content(
                pattern, path, file_glob, limit, offset, output_mode, context
            )
        else:
            # Same rg branch as the inherited wrapper, except that the zero-match
            # steering probes need a COMPLETE empty page: a page the budget or
            # clock cut short before any result is not evidence of zero matches,
            # so it keeps its narrowing guidance instead of a misleading hint.
            result = self._search_with_rg(
                pattern,
                path,
                file_glob,
                limit,
                offset,
                output_mode,
                context,
                rg_executable=self.shell.resolve_command("rg") or "rg",
            )
            if (
                not result.error
                and not result.truncated
                and result.total_count == 0
                and not result.matches
                and not result.files
                and not result.counts
            ):
                try:
                    hint = self._zero_match_probe(pattern, path, file_glob)
                except Exception:
                    # Inherited wrapper behaviour: a failed steering probe never
                    # turns a completed zero-match search into an error.
                    hint = None
                if hint:
                    result.zero_match_hints.append(hint)
                    result.warning = _with_guidance(result.warning, hint.text())
        children = _multi_path_children.get()
        if children is not None:
            children.append(result)
        return result

    def _try_multi_path_search(
        self,
        pattern: str,
        path: str,
        target: str,
        file_glob: Optional[str],
        limit: int,
        offset: int,
        output_mode: str,
        context: int,
        order: str = "discovery",
    ) -> Optional[SearchResult]:
        if not self._native_search_enabled() or target == "files":
            # Filename recovery is one global traversal whose page already
            # carries its continuation; the shell path keeps the upstream hint.
            return super()._try_multi_path_search(
                pattern, path, target, file_glob, limit, offset, output_mode, context, order
            )
        children: list[SearchResult] = []
        token = _multi_path_children.set(children)
        try:
            merged = super()._try_multi_path_search(
                pattern, path, target, file_glob, limit, offset, output_mode, context, order
            )
        finally:
            _multi_path_children.reset(token)
        if merged is None or merged.error or not merged.truncated:
            return merged
        pages = [child for child in children if isinstance(child, _LocalSearchPage)]
        if len(pages) != len(children):
            # The grep fallback produced plain results: upstream continuation.
            return merged
        next_offset = _merged_continuation(
            pages, offset=offset, limit=limit, paged=output_mode != "count"
        )
        warning = merged.warning
        if next_offset is None:
            warning = _with_guidance(warning, _multi_root_guidance(len(pages)))
        return _LocalSearchPage(
            matches=merged.matches,
            files=merged.files,
            counts=merged.counts,
            total_count=merged.total_count,
            truncated=True,
            limit_reason=merged.limit_reason,
            warning=warning,
            zero_match_hints=merged.zero_match_hints,
            next_offset=next_offset,
        )

    def _search_with_rg(
        self,
        pattern: str,
        path: str,
        file_glob: Optional[str],
        limit: int,
        offset: int,
        output_mode: str,
        context: int,
        rg_executable: Optional[str] = None,
    ) -> SearchResult:
        if not self._native_search_enabled():
            return super()._search_with_rg(
                pattern,
                path,
                file_glob,
                limit,
                offset,
                output_mode,
                context,
                rg_executable,
            )
        executable = rg_executable or self.shell.resolve_command("rg")
        if not executable:
            return SearchResult(error="Content search requires ripgrep (rg).")
        argv = [executable, *_RG_PLAIN.split(), "--line-number", "--no-heading", "--with-filename"]
        content = output_mode not in _OUTPUT_MODE_FLAGS
        multiline = _pattern_has_regex_newline(pattern)
        if content:
            argv.extend(("--null", "--max-columns", "2000", "--max-columns-preview"))
            if not multiline:
                argv.extend(("--byte-offset", "--column"))
        if multiline:
            argv.append("--multiline")
        if context > 0:
            argv.extend(("-C", str(context)))
        for item in self._macos_search_exclusions(path):
            argv.extend(("--glob", f"!{item}/**"))
        if file_glob:
            argv.extend(_rg_name_filter_words(file_glob, str))
        if output_mode in _OUTPUT_MODE_FLAGS:
            argv.append(_OUTPUT_MODE_FLAGS[output_mode])
        argv.extend(("-e", pattern, "--", path))
        # The parser needs one extra row to tell an exact-size page from a partial page.
        paged = output_mode != "count"
        files_only = output_mode == "files_only"
        cwd, refusal = self._rg_spawn_cwd(argv)
        if refusal:
            return SearchResult(error=refusal)
        outcome = self._run_local_rg(
            argv,
            cwd=cwd,
            max_lines=limit + (0 if paged else offset) + 1 + (200 if context > 0 else 0),
            merge_stderr=True,
            skip_records=offset if paged else 0,
            is_record=_listing_entry if files_only else lambda line: _content_entry(line, context),
            row_mark=_FILE_ROW_MARK if files_only else "",
            positioned=content and not multiline,
        )
        if outcome.reason is _StopReason.INTERRUPTED:
            return SearchResult(
                error="Search interrupted before completion.", total_count=0
            )
        note = (
            "Pattern contains \\n — multiline mode (-U) was enabled automatically so the regex can match across line boundaries."
            if multiline
            else None
        )
        parsed = _parse_search_output(
            outcome.result,
            output_mode,
            limit,
            0 if paged else offset,
            context,
            warning=note,
        )
        if parsed.error:
            return parsed
        _window_local_matches(parsed, outcome.positions, cwd)
        return _bounded_page(
            parsed,
            outcome,
            offset=offset,
            limit=limit,
            delivered=len(parsed.matches) + len(parsed.files),
            paged=paged,
        )

    def _search_files_rg(
        self,
        pattern: str,
        path: str | list[str],
        limit: int,
        offset: int,
        order: str = "discovery",
        rg_executable: Optional[str] = None,
    ) -> SearchResult:
        if not self._native_search_enabled():
            return super()._search_files_rg(
                pattern, path, limit, offset, order, rg_executable
            )
        roots = [path] if isinstance(path, str) else path
        executable = rg_executable or self.shell.resolve_command("rg")
        if not executable:
            return SearchResult(error="File search requires ripgrep (rg).")
        if order == "modified":
            error = self._modified_rg_capability_error(executable)
            if error:
                return SearchResult(error=error)
        glob = (
            f"*{pattern}"
            if "/" not in pattern and not pattern.startswith("*")
            else pattern
        )
        exclusions = self._effective_macos_search_exclusions(roots)
        cwd = self.shell.cwd
        scoped_common: Optional[str] = None
        command_roots = roots
        if (
            len(roots) > 1
            and exclusions
            and all(not root.startswith("\\") and ":" not in root for root in roots)
        ):
            absolute_roots = [
                posixpath.normpath(
                    root if posixpath.isabs(root) else posixpath.join(cwd, root)
                )
                for root in roots
            ]
            scoped_common = posixpath.commonpath(absolute_roots)
            command_roots = [
                posixpath.relpath(root, scoped_common) for root in absolute_roots
            ]
            exclusion_globs = [
                f"!{posixpath.relpath(absolute, scoped_common)}/**"
                for _root, _relative, absolute in exclusions
            ]
        else:
            exclusion_globs = [
                f"!{relative}/**" for _root, relative, _absolute in exclusions
            ]
        argv = [executable, "--files"]
        if order == "modified":
            argv.append("--sortr=modified")
        name_filter = _rg_name_filter_words(glob, str)
        argv.extend(name_filter)
        for exclusion in dict.fromkeys(exclusion_globs):
            argv.extend(("--glob", exclusion))
        argv.append("--")
        spawn_cwd, refusal = self._rg_spawn_cwd([*argv, *roots])
        if refusal:
            return SearchResult(error=refusal)
        argv.extend(command_roots)
        # ``rg --files`` lists files only. Like upstream, a single-root discovery search also lists
        # matching directories (#54347). They come first, in a fixed walk order, so one offset
        # continues across directories and files without skipping or repeating a row. Exact
        # modification-time order keeps ripgrep's file-only listing: merging directories into it
        # would need every earlier file's time, which the bounded page never reads.
        directories: list[str] = []
        if isinstance(path, str) and order != "modified":
            root = os.path.normpath(path if os.path.isabs(path) else os.path.join(spawn_cwd, path))
            pruned = {os.path.normpath(absolute) for _root, _relative, absolute in exclusions}
            directories, walk_reason = self._matching_directories(glob, path, root, pruned)
            if walk_reason is _StopReason.INTERRUPTED:
                return SearchResult(
                    error="Search interrupted before completion.", total_count=0
                )
            directories = self._without_gitignored(directories, path, root, spawn_cwd)
            page, used = self._directory_page(directories, offset, limit)
            remaining = max(0, len(directories) - offset)
            clipped = len(page) < min(limit, remaining)
            if walk_reason is _StopReason.TIMEOUT or clipped or remaining > limit:
                # The page ends inside the directory rows (a walk timeout, the output budget or a
                # full page). Files follow at a later offset.
                if walk_reason is _StopReason.TIMEOUT:
                    stop = _StopReason.TIMEOUT
                elif clipped:
                    stop = _StopReason.BYTE_LIMIT
                else:
                    stop = _StopReason.EOF
                listing = SearchResult(
                    files=page,
                    total_count=len(directories),
                    truncated=True,
                    limit_reason="search_timeout"
                    if stop is _StopReason.TIMEOUT
                    else None,
                )
                return _bounded_page(
                    listing,
                    _LocalRgOutcome(ExecuteResult("", 0), stop),
                    offset=offset,
                    limit=limit,
                    delivered=len(page),
                    paged=True,
                )
        else:
            page, used = [], 0
        outcome = self._run_local_rg(
            argv,
            cwd=scoped_common or spawn_cwd,
            max_lines=limit - len(page) + 1,
            merge_stderr=True,
            skip_records=max(0, offset - len(directories)),
            is_record=_listing_entry,
            row_mark=_FILE_ROW_MARK,
            # Only a page that holds directory rows narrows ripgrep's output budget.
            **({"budget": get_max_bytes() - used} if used else {}),
        )
        if outcome.reason is _StopReason.INTERRUPTED:
            return SearchResult(
                error="Search interrupted before completion.", total_count=0
            )
        if outcome.reason in (_StopReason.ROW_LIMIT, _StopReason.BYTE_LIMIT):
            exit_code = 0
        else:
            exit_code = outcome.result.exit_code
        diagnostics, payload = _split_tool_diagnostics(outcome.result.stdout, row_mark=_FILE_ROW_MARK)
        skip = _skipped_fields(diagnostics) if _is_permission_only_error(diagnostics) else {}
        if exit_code not in (0, 1, 124) and not (exit_code == 2 and skip):
            if order == "modified":
                return SearchResult(
                    error=(
                        "Exact modification-time order failed; ripgrep 14+ is "
                        "required. Upgrade ripgrep or use order='discovery'."
                    )
                )
            return SearchResult(error="File search failed while running ripgrep.")
        files = payload.split("\n") if payload else []
        warning = _prepend_skipped_paths_warning(skip, None) if skip else None
        if exit_code == 2 and warning and not files and not page:
            warning = f"{warning} {_PERMISSION_SEARCH_HINT}"
        if scoped_common:
            files = [
                item
                if posixpath.isabs(item)
                else posixpath.normpath(posixpath.join(scoped_common, item))
                for item in files
            ]
        files = page + files
        if not files and not warning and not offset and outcome.reason is _StopReason.EOF and name_filter[0] == "--type-add":
            warning = "No match among the files searched. A file excluded by .gitignore or another ignore rule may still exist."
        listing = SearchResult(
            files=files[:limit],
            # Rows before the page: every directory, plus the files ripgrep skipped (``_bounded_page``).
            total_count=len(directories) + len(files) - len(page),
            truncated=len(files) > limit or outcome.reason is not _StopReason.EOF,
            limit_reason="search_timeout"
            if outcome.reason is _StopReason.TIMEOUT
            else None,
            warning=warning,
            **skip,
        )
        return _bounded_page(
            listing,
            outcome,
            offset=offset,
            limit=limit,
            delivered=len(listing.files),
            paged=True,
        )

    def _matching_directories(
        self, glob: str, shown_root: str, root: str, pruned: set[str]
    ) -> tuple[list[str], _StopReason]:
        """Descendant directories of *root* whose name matches *glob*, as upstream's
        ``find -H <root> -mindepth 1 <prune dot dirs> -o -type d ! -name '.*' -name <glob>`` lists
        them, walked natively so no shell runs: the root is followed if it is a link, no other link
        is entered, dot-named directories and the protected macOS folders (*pruned*) are neither
        listed nor entered, unreadable ones are skipped. Paths keep the caller's root spelling, as
        ripgrep's do. Names are visited in sorted order, so the list is the same on every page."""
        if "/" in glob:  # ``find -name`` never matches a pattern with a slash
            return [], _StopReason.EOF
        deadline = time.monotonic() + _DIRECTORY_WALK_TIMEOUT
        prefix = shown_root.rstrip("/") or "/"
        found: list[str] = []
        stack = [(root, "")]
        while stack:
            if tool_interrupt.is_interrupted():
                return found, _StopReason.INTERRUPTED
            if time.monotonic() > deadline:
                return found, _StopReason.TIMEOUT
            directory, relative = stack.pop()
            try:
                with os.scandir(directory) as entries:
                    names = sorted(
                        entry.name
                        for entry in entries
                        if not entry.name.startswith(".")
                        and entry.is_dir(follow_symlinks=False)
                    )
            except OSError:
                continue
            children = []
            for name in names:
                child = os.path.join(directory, name)
                if os.path.normpath(child) in pruned:
                    continue
                child_relative = f"{relative}/{name}" if relative else name
                if fnmatch.fnmatchcase(name, glob):
                    found.append(posixpath.join(prefix, child_relative))
                children.append((child, child_relative))
            stack.extend(reversed(children))
        return found, _StopReason.EOF

    def _without_gitignored(
        self, directories: list[str], shown_root: str, root: str, cwd: str
    ) -> list[str]:
        """Drop directories git ignores when *root* is in a git worktree, as upstream's
        ``_filter_gitignored_paths`` does, with ``git check-ignore`` run as argv (no shell).
        ``-c core.fsmonitor=false`` is the same security override: a searched repository's own
        ``core.fsmonitor`` must never run (#137582). Like upstream, a git that cannot answer
        leaves the list unfiltered."""
        if not directories or not any(
            os.path.exists(os.path.join(parent, ".git"))
            for parent in (root, *self._ancestors(root))
        ):
            return directories
        env = _make_run_env(self.shell.env.env)
        git = shutil.which("git", path=env.get("PATH"))
        if not git:
            return directories
        prefix = shown_root.rstrip("/") or "/"
        absolute = {
            shown: os.path.join(root, posixpath.relpath(shown, prefix)) for shown in directories
        }
        try:
            answer = subprocess.run(
                [git, "-c", "core.fsmonitor=false", "-C", root, "check-ignore", "--stdin"],
                input="\n".join(absolute.values()),
                capture_output=True,
                check=False,
                text=True,
                timeout=_GIT_IGNORE_TIMEOUT,
                cwd=cwd,
                env=env,
                start_new_session=True,
            )
        except (OSError, subprocess.SubprocessError):
            return directories
        ignored = set(answer.stdout.splitlines())
        return [shown for shown in directories if absolute[shown] not in ignored]

    @staticmethod
    def _ancestors(path: str) -> list[str]:
        parents = []
        while (parent := os.path.dirname(path)) != path:
            parents.append(parent)
            path = parent
        return parents

    @staticmethod
    def _directory_page(
        directories: list[str], offset: int, limit: int
    ) -> tuple[list[str], int]:
        """The directory rows of the page at *offset*, and the output bytes they use. A row the
        output budget cannot hold ends the page, as a refused ripgrep record does."""
        budget = get_max_bytes()
        page: list[str] = []
        used = 0
        for directory in directories[offset : offset + limit]:
            size = len(directory.encode("utf-8")) + 1
            if used + size > budget:
                break
            page.append(directory)
            used += size
        return page, used

    def _zero_match_probe(
        self, pattern: str, path: str, file_glob: Optional[str]
    ) -> Optional[ZeroMatchHint]:
        if not self._native_search_enabled():
            return super()._zero_match_probe(pattern, path, file_glob)
        executable = self.shell.resolve_command("rg")
        if not executable:
            return super()._zero_match_probe(pattern, path, file_glob)
        for flags, template in self._ZERO_MATCH_PROBES:
            argv = [executable, *flags.split(), "--count-matches"]
            if file_glob:
                argv.extend(_rg_name_filter_words(file_glob, str))
            if flags.startswith("--hidden"):
                for name in sorted(SEARCH_PRUNE_DIR_NAMES):
                    argv.extend(("--glob", f"!{name}/**", "--glob", f"!**/{name}/**"))
            argv.extend(("-e", pattern, "--", path))
            cwd, refusal = self._rg_spawn_cwd(argv)
            if refusal:
                return None
            outcome = self._run_local_rg(
                argv,
                cwd=cwd,
                timeout=30,
                max_lines=50,
                merge_stderr=False,
            )
            hits = []
            for line in outcome.result.stdout.splitlines():
                filename, _, count = line.rpartition(":")
                if count.isdigit():
                    hits.append((filename or path, int(count)))
            if hits:
                return ZeroMatchHint(template, tuple(hits))
        return None
