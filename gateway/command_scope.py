# FORK-FILE agent-command-memory-limit
"""Memory-limited systemd scopes for the commands an agent runs, and the note a stopped one leaves.

Every terminal command and Code Mode kernel of the supervised gateway and of its managed workers runs
in its own ``hermes-cmd-*`` scope. The host opts in and sets the limit with a systemd user drop-in for
that prefix (``hermes-cmd-.scope.d/*.conf`` with ``MemoryMax=``), which outranks what Hermes passes.
Without one nothing changes. Scheduled (cron) sessions keep their own units: nobody is there to retry.

A managed worker is a fresh process that loads the code on disk, so it follows its gateway: it scopes
its commands only when the gateway that launched it said so, by passing its own PID. The units carry
that PID, so they end with the gateway like the worker's other children.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import time
import uuid
from collections.abc import Mapping
from pathlib import Path

from gateway import systemd_scope

logger = logging.getLogger(__name__)

COMMAND_SCOPE_PREFIX = "hermes-cmd"
GATEWAY_PID_ENV = "HERMES_COMMAND_SCOPE_GATEWAY_PID"

# How a process ends when its scope hits the limit: SIGKILL (``OOMPolicy=kill``) or SIGTERM (``stop``),
# raw or as a shell reports it; None and -1 are a job whose recorded exit code died with it.
_STOPPED_EXIT_CODES = frozenset({None, -1, -9, -15, 137, 143})
# Set once this gateway scoped a command or launched a worker that may; gates the exit-time stop.
_issued = False
# systemd records the result just after the last process is gone.
_RESULT_WAIT_SECONDS = 2.0


def _is_cron_session() -> bool:
    from gateway.session_context import get_session_env
    from utils import is_truthy_value

    return (is_truthy_value(get_session_env("HERMES_CRON_SESSION", ""))
            or get_session_env("HERMES_SESSION_PLATFORM", "").strip().lower() == "cron")


def _host_limits_commands() -> bool:
    """Whether this host has a drop-in for command scopes, for this user or for every user."""
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return any(any((root / "systemd/user" / f"{COMMAND_SCOPE_PREFIX}-.scope.d").glob("*.conf"))
               for root in (config, Path("/etc")))


def _is_limiting_gateway() -> bool:
    return bool(systemd_scope._IS_LINUX and os.environ.get("INVOCATION_ID")
                and systemd_scope._is_supervised_gateway_process() and _host_limits_commands())


def owner_pid() -> int | None:
    """PID of the supervised gateway this process runs agent commands for, or None when its commands
    get no scope of this kind."""
    if not systemd_scope._IS_LINUX or _is_cron_session():
        return None
    from agent.runtime_session_store import is_worker_process

    if is_worker_process():
        value = os.environ.get(GATEWAY_PID_ENV, "")
        return int(value) if value.isdecimal() else None
    return os.getpid() if _is_limiting_gateway() else None


def worker_env(env: dict[str, str] | None) -> dict[str, str] | None:
    """*env* for a managed worker (None: inherit), naming this gateway when it scopes commands and
    never a gateway further up."""
    base = dict(os.environ) if env is None else dict(env)
    inherited = base.pop(GATEWAY_PID_ENV, None)
    if _is_limiting_gateway() and systemd_scope._systemd_run_user_scope_available():
        global _issued
        _issued = True
        return {**base, GATEWAY_PID_ENV: str(os.getpid())}
    return env if inherited is None else base


def new_unit(pid: int) -> str:
    """A fresh unit name (without ``.scope``) that ends with gateway *pid*."""
    return f"{COMMAND_SCOPE_PREFIX}-{pid}-{uuid.uuid4().hex[:8]}"


def scope_argv(argv: list[str], unit: str, *, memory_max: bool) -> list[str]:
    """*argv* wrapped in the scope *unit*, or unchanged without ``systemd-run``. The unit is not
    collected on failure: ``memory_stop_note`` reads why it ended, then clears it."""
    scoped = systemd_scope._build_systemd_scope_argv(
        argv, unit_suffix=unit.removeprefix(f"{COMMAND_SCOPE_PREFIX}-"), prefix=COMMAND_SCOPE_PREFIX, memory_max=memory_max)
    if scoped is argv:
        return argv
    scoped.remove("--collect")
    global _issued
    _issued = True
    return scoped


def stop_own() -> None:
    """At gateway exit, stop the scopes that carry its PID, its workers' included (enqueued, not awaited)."""
    from agent.runtime_session_store import is_worker_process

    if _issued and not is_worker_process():
        systemd_scope._stop_systemd_unit(f"{COMMAND_SCOPE_PREFIX}-{os.getpid()}-*.scope", no_block=True)


def sweep_dead() -> int:
    """Stop the scopes of every gateway PID that is gone; returns how many. A gateway's background
    jobs carry no PID and are left alone: the next gateway adopts them."""
    from gateway.status import _pid_exists

    swept = 0
    for unit in systemd_scope.list_systemd_user_scope_units(f"{COMMAND_SCOPE_PREFIX}-*.scope"):
        head = unit.removeprefix(f"{COMMAND_SCOPE_PREFIX}-").split("-", 1)[0]
        if head.isdecimal() and not _pid_exists(int(head)):
            swept += systemd_scope._stop_systemd_unit(unit, no_block=True)
    return swept


def scope_background(argv: list[str], unit_suffix: str) -> tuple[list[str], str] | None:
    """A background job's ``(argv, unit)``, or None when this process does not scope commands."""
    from agent.runtime_session_store import is_worker_process

    pid = owner_pid()
    if pid is None or not systemd_scope._systemd_run_user_scope_available():
        return None
    # A worker's job ends with the gateway; the gateway's own outlives it and is adopted by the next one.
    unit = new_unit(pid) if is_worker_process() else f"{COMMAND_SCOPE_PREFIX}-{unit_suffix}"
    scoped = scope_argv(argv, unit, memory_max=True)
    return None if scoped is argv else (scoped, f"{unit}.scope")


def scope_kernel(argv: list[str], env: Mapping[str, str]) -> tuple[list[str], dict[str, str], str]:
    """A Code Mode kernel's ``(argv, env, unit)``; the unit is "" when it gets no scope."""
    pid = owner_pid()
    if pid is None or not systemd_scope._systemd_run_user_scope_available():
        return argv, dict(env), ""
    bus_env = systemd_scope.systemd_user_bus_env(dict(env))
    if "DBUS_SESSION_BUS_ADDRESS" not in bus_env:
        return argv, dict(env), ""
    unit = new_unit(pid)
    scoped = scope_argv(argv, unit, memory_max=False)
    return (argv, dict(env), "") if scoped is argv else (scoped, bus_env, f"{unit}.scope")


def _systemctl(*args: str) -> str:
    binary = shutil.which("systemctl")
    if binary is None:
        return ""
    try:
        done = subprocess.run([binary, "--user", *args], capture_output=True, timeout=5, check=False,
                              stdin=subprocess.DEVNULL, env=systemd_scope.systemd_user_bus_env())
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("systemctl --user %s failed: %s", args[0], exc)
        return ""
    return done.stdout.decode("utf-8", "replace")


def memory_stop_note(unit: str | None, exit_code: int | None) -> str:
    """What to tell the agent when *unit* was stopped at its memory limit, else ""."""
    if not unit or not unit.startswith(f"{COMMAND_SCOPE_PREFIX}-") or exit_code not in _STOPPED_EXIT_CODES:
        return ""
    deadline = time.monotonic() + _RESULT_WAIT_SECONDS
    while True:
        shown = dict(line.split("=", 1) for line in _systemctl(
            "show", unit, "-p", "ActiveState", "-p", "Result", "-p", "MemoryMax").splitlines() if "=" in line)
        if shown.get("ActiveState") in {None, "failed", "inactive"} or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    if shown.get("ActiveState") == "failed":
        _systemctl("reset-failed", unit)
    if shown.get("Result") != "oom-kill":
        return ""
    limit = shown.get("MemoryMax", "")
    size = f"{int(limit) / 1024 ** 3:.3g} GB" if limit.isdecimal() else "its memory limit"
    logger.warning("Agent command %s was stopped at %s of memory", unit, size)
    hint = (" If this job really needs more, rerun it with `mem 32 <command>` (32 GB)."
            if shutil.which("mem") else "")
    return f"[Stopped at {size}.{hint}]"
