# FORK-FILE kanban-worker-reaping
"""A dispatcher tick must leave every other child for its own waiter."""

from __future__ import annotations

import json
import signal
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import psutil
import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_dispatch as dispatch
from hermes_cli.kanban_db_connect import connect_closing
from terminal_backends.lifecycle import cleanup_vm
from terminal_backends.local import LocalEnvironment
from tests.waiting import DEFAULT_TIMEOUT, wait_until
from tools.calls import handle_function_call
from tools.code_kernel import shutdown_kernels_for_owner
from tools.terminal_tool import _resolve_container_task_id, _stop_cleanup_thread


@pytest.mark.platforms("posix")
@pytest.mark.parametrize("nested", [False, True], ids=["terminal", "execute_code"])
def test_shell_status_reaches_the_caller_during_reaping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, nested: bool
) -> None:
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    task_id = "shell-owner"
    command = "printf shell-output; exit 1"
    run_bash = LocalEnvironment._run_bash
    shells: list[int] = []
    reaped: list[int] = []

    def overlap(
        env: LocalEnvironment,
        cmd_string: str,
        *,
        login: bool = False,
        timeout: int = 120,
        stdin_data: str | None = None,
    ) -> subprocess.Popen[str]:
        proc = run_bash(
            env, cmd_string, login=login, timeout=timeout, stdin_data=stdin_data
        )
        if "shell-output" in cmd_string:
            # Force the sweep between kernel exit and the terminal's first poll.
            shells.append(proc.pid)
            wait_until(
                lambda: psutil.Process(proc.pid).status() == psutil.STATUS_ZOMBIE
            )
            reaped.extend(dispatch.reap_worker_zombies())
        return proc

    monkeypatch.setattr(LocalEnvironment, "_run_bash", overlap)
    try:
        if nested:
            code = (
                "import json\nfrom hermes_tools import terminal\n"
                f"print(json.dumps(terminal({command!r})))"
            )
            cell = json.loads(
                handle_function_call(
                    "execute_code",
                    {"code": code},
                    task_id=task_id,
                    enabled_tools=["terminal"],
                )
            )
            assert cell["status"] == "success" and cell["tool_calls_made"] == 1, cell
            result = json.loads(cell["output"])
        else:
            result = json.loads(
                handle_function_call("terminal", {"command": command}, task_id=task_id)
            )
        assert len(shells) == 1, result
        assert result["output"].strip() == "shell-output"
        assert result["exit_code"] == 1, (result, shells, reaped)
        assert reaped == []
    finally:
        shutdown_kernels_for_owner(task_id)
        cleanup_vm(_resolve_container_task_id(task_id))
        _stop_cleanup_thread()


@pytest.mark.platforms("posix")
@pytest.mark.parametrize(
    "finish,kind,code",
    [
        ("raise SystemExit(0)", "clean_exit", 0),
        ("raise SystemExit(1)", "nonzero_exit", 1),
        ("raise SystemExit(75)", "rate_limited", 75),
        ("raise SystemExit(78)", "terminal_provider", 78),
        ("os.kill(os.getpid(), signal.SIGTERM)", "signaled", signal.SIGTERM),
    ],
    ids=["clean", "failure", "quota", "provider", "signal"],
)
def test_dispatch_collects_only_its_worker_and_records_the_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, finish: str, kind: str, code: int
) -> None:
    monkeypatch.setenv("HERMES_KANBAN_CRASH_GRACE_SECONDS", "0")
    # Substitute only the external worker program. Stop it across the first sweep.
    script = f"import os, signal; os.kill(os.getpid(), signal.SIGSTOP); {finish}"
    monkeypatch.setattr(
        dispatch, "_worker_argv", lambda *_: [sys.executable, "-c", script]
    )
    kb.init_db()
    with connect_closing() as conn, ExitStack() as stack:
        task_id = kb.create_task(
            conn,
            title="collect",
            assignee="default",
            model_override="fixture",
            workspace_kind="dir",
            workspace_path=str(tmp_path),
        )
        tick = dispatch.dispatch_once(conn)
        task = kb.get_task(conn, task_id)
        assert task and task.worker_pid, tick
        worker = psutil.Process(task.worker_pid)
        try:
            wait_until(lambda: worker.status() == psutil.STATUS_STOPPED)
            assert dispatch.reap_worker_zombies() == []
            others = [
                stack.enter_context(
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-c",
                            f"print('other'); raise SystemExit({rc})",
                        ],
                        stdout=subprocess.PIPE,
                        text=True,
                    )
                )
                for rc in (1, 0, 0)
            ]
            worker.resume()
            wait_until(lambda: worker.status() == psutil.STATUS_ZOMBIE)
            wait_until(
                lambda: all(
                    psutil.Process(p.pid).status() == psutil.STATUS_ZOMBIE
                    for p in others
                )
            )
            reaped = dispatch.reap_worker_zombies()
            assert [
                p.communicate(timeout=DEFAULT_TIMEOUT)[0].strip() for p in others
            ] == ["other"] * 3
            assert [p.returncode for p in others] == [1, 0, 0], reaped
            assert reaped == [worker.pid] and not worker.is_running()
            assert dispatch.reap_worker_zombies() == []
            assert dispatch._classify_worker_exit(worker.pid) == (kind, code)
            dispatch.dispatch_once(conn, max_spawn=0)
            (run,) = kb.list_runs(conn, task_id, include_active=False)
            assert run.metadata and run.metadata["exit_code"] == code
            if kind == "signaled":
                assert run.metadata["exit_kind"] == "signaled"
        finally:
            if worker.is_running():
                worker.kill()
                worker.wait(timeout=DEFAULT_TIMEOUT)
