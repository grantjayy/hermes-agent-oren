# FORK-FILE agent-command-memory-limit
"""Memory-limited systemd scopes for the commands an agent runs, and the note a stopped one leaves.

Every terminal command and Code Mode kernel of the supervised gateway and of its managed workers runs
in its own ``hermes-cmd-*`` scope. The host opts in and sets the limit with a systemd user drop-in for
that prefix (``hermes-cmd-.scope.d/*.conf`` with ``MemoryMax=``), which outranks what Hermes passes.
Without one nothing changes. Scheduled (cron) sessions keep their own units: nobody is there to retry.

The gateway decides once, at boot (``activate``): a running gateway can import newer files or see the
drop-in appear, and must not start to limit half of its commands. A managed worker is a fresh process,
so it follows the gateway that launched it, which passes the owner of its scopes: the gateway's PID,
so that they end with it, or ``detached`` for a worker that outlives its gateway.
"""

from __future__ import annotations

import json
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
OWNER_ENV = "HERMES_COMMAND_SCOPE_OWNER"
_DETACHED = "detached"

# How a process ends when its scope hits the limit: SIGKILL (``OOMPolicy=kill``) or SIGTERM (``stop``),
# raw or as a shell reports it; None and -1 are a job whose recorded exit code died with it.
_STOPPED_EXIT_CODES = frozenset({None, -1, -9, -15, 137, 143})
_ACTIVE_STATES = frozenset({"active", "activating", "deactivating"})
_NOTE_START = "[Stopped at "

_active = False  # this gateway limits commands; set at boot only
_issued = False  # it scoped a command or launched a worker that may; gates the exit-time stop


class CommandScopeUnavailable(RuntimeError):
    """The scope a command must run in cannot be created, so the command was not started."""


def activate() -> None:
    """Gateway boot: limit commands for this gateway's life when the host has a drop-in for them."""
    global _active
    config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    _active = systemd_scope._IS_LINUX and any(
        any((root / "systemd/user" / f"{COMMAND_SCOPE_PREFIX}-.scope.d").glob("*.conf"))
        for root in (config, Path("/etc")))
    if _active:
        logger.info("Agent commands run in memory-limited %s scopes", COMMAND_SCOPE_PREFIX)


def _is_limiting_gateway() -> bool:
    return bool(_active and os.environ.get("INVOCATION_ID") and systemd_scope._is_supervised_gateway_process())


def _is_cron_session() -> bool:
    from gateway.session_context import get_session_env
    from utils import is_truthy_value

    return (is_truthy_value(get_session_env("HERMES_CRON_SESSION", ""))
            or get_session_env("HERMES_SESSION_PLATFORM", "").strip().lower() == "cron")


def owner() -> str | None:
    """Owner of the scopes this process runs agent commands in, or None when they get none."""
    if not systemd_scope._IS_LINUX or _is_cron_session():
        return None
    from agent.runtime_session_store import is_worker_process

    if is_worker_process():
        return os.environ.get(OWNER_ENV) or None
    return str(os.getpid()) if _is_limiting_gateway() else None


def worker_env(env: dict[str, str] | None, *, detached: bool = False) -> dict[str, str] | None:
    """*env* for a managed worker (None: inherit), naming its scopes' owner when this gateway limits
    commands and never the owner a gateway further up chose."""
    base = dict(os.environ) if env is None else dict(env)
    inherited = base.pop(OWNER_ENV, None)
    if _is_limiting_gateway():
        global _issued
        _issued = True
        return {**base, OWNER_ENV: _DETACHED if detached else str(os.getpid())}
    return env if inherited is None else base


def new_unit(scope_owner: str) -> str:
    """A fresh unit name (without ``.scope``) for *scope_owner*."""
    return f"{COMMAND_SCOPE_PREFIX}-{scope_owner}-{uuid.uuid4().hex[:8]}"


def _scoped(argv: list[str], env: Mapping[str, str], unit: str, *, memory_max: bool) -> tuple[list[str], dict[str, str]]:
    """*argv* wrapped in the scope *unit*, and *env* with the user bus. Raises rather than run the
    command without its limit, in the cgroup it shares with the gateway."""
    if not systemd_scope._systemd_run_user_scope_available():
        systemd_scope._SYSTEMD_SCOPE_AVAILABLE = None  # a cached failure may be a passing bus outage
    # Re-derive the address: an inherited one would pass for a live bus.
    bus_env = systemd_scope.systemd_user_bus_env({k: v for k, v in env.items() if k != "DBUS_SESSION_BUS_ADDRESS"})
    scoped = argv
    if "DBUS_SESSION_BUS_ADDRESS" in bus_env and systemd_scope._systemd_run_user_scope_available():
        # The command keeps the bus it was given (the Bot Desktop has a private one).
        own_bus = env.get("DBUS_SESSION_BUS_ADDRESS")
        inner = (["env", f"DBUS_SESSION_BUS_ADDRESS={own_bus}", *argv]
                 if own_bus and own_bus != bus_env["DBUS_SESSION_BUS_ADDRESS"] else argv)
        scoped = systemd_scope._build_systemd_scope_argv(
            inner, unit_suffix=unit.removeprefix(f"{COMMAND_SCOPE_PREFIX}-"), prefix=COMMAND_SCOPE_PREFIX,
            memory_max=memory_max)
        if scoped is inner:
            scoped = argv
    if scoped is argv:
        raise CommandScopeUnavailable(
            "Not started: this host limits the memory of agent commands, and systemd could not create the "
            "scope for this one. Try again; if it keeps failing, check `systemctl --user status`.")
    global _issued
    _issued = True
    # systemd's default description is the command line, and the journal would keep it with any secret in it.
    cut = scoped.index("--")
    return [*scoped[:cut], "--description=Hermes agent command", *scoped[cut:]], bus_env


def scope_foreground(argv: list[str], env: dict[str, str]) -> tuple[list[str], str, dict[str, str]] | None:
    """A foreground command's ``(argv, unit, env)``, or None when this process does not limit commands."""
    if (scope_owner := owner()) is None:
        return None
    unit = new_unit(scope_owner)
    scoped, bus_env = _scoped(argv, env, unit, memory_max=False)
    return scoped, f"{unit}.scope", bus_env


def scope_background(argv: list[str], unit_suffix: str) -> tuple[list[str], str] | None:
    """A background job's ``(argv, unit)``, or None when this process does not limit commands."""
    from agent.runtime_session_store import is_worker_process

    if (scope_owner := owner()) is None:
        return None
    # A worker's job ends with its owner; the gateway's own outlives it and is adopted by the next one.
    unit = new_unit(scope_owner) if is_worker_process() else f"{COMMAND_SCOPE_PREFIX}-{unit_suffix}"
    return _scoped(argv, os.environ, unit, memory_max=True)[0], f"{unit}.scope"


def scope_kernel(argv: list[str], env: dict[str, str]) -> tuple[list[str], dict[str, str], str]:
    """A Code Mode kernel's ``(argv, env, unit)``; the unit is "" when this process does not limit commands."""
    if (scope_owner := owner()) is None:
        return argv, env, ""
    unit = new_unit(scope_owner)
    scoped, bus_env = _scoped(argv, env, unit, memory_max=False)
    return scoped, bus_env, f"{unit}.scope"


def stop_own() -> None:
    """At gateway exit, stop the scopes that carry its PID, its workers' included (enqueued, not awaited)."""
    from agent.runtime_session_store import is_worker_process

    if _issued and not is_worker_process():
        systemd_scope._stop_systemd_unit(f"{COMMAND_SCOPE_PREFIX}-{os.getpid()}-*.scope", no_block=True)


def sweep_dead() -> int:
    """Stop the scopes of every gateway PID that is gone; returns how many. Scopes without a PID (a
    gateway's background jobs, a detached worker's commands) outlive the gateway on purpose."""
    from gateway.status import _pid_exists

    swept = 0
    for unit in systemd_scope.list_systemd_user_scope_units(f"{COMMAND_SCOPE_PREFIX}-*.scope"):
        head = unit.removeprefix(f"{COMMAND_SCOPE_PREFIX}-").split("-", 1)[0]
        if head.isdecimal() and not _pid_exists(int(head)):
            swept += systemd_scope._stop_systemd_unit(unit, no_block=True)
    return swept


def _read(program: str, *args: str) -> str:
    binary = shutil.which(program)
    if binary is None:
        return ""
    try:
        done = subprocess.run([binary, "--user", *args], capture_output=True, timeout=5, check=False,
                              stdin=subprocess.DEVNULL, env=systemd_scope.systemd_user_bus_env())
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("%s --user %s failed: %s", program, args[0], exc)
        return ""
    return done.stdout.decode("utf-8", "replace")


def memory_stop_note(unit: str | None, exit_code: int | None, *, wait: float = 2.0) -> str:
    """What to tell the agent when *unit* was stopped at its memory limit, else "".

    Read from the journal, which keeps the reason for every process that asks: the one that started
    the command, and one that adopted it after a restart. *wait* bounds the wait for a unit that
    systemd still has to settle.
    """
    if not unit or not unit.startswith(f"{COMMAND_SCOPE_PREFIX}-") or exit_code not in _STOPPED_EXIT_CODES:
        return ""
    deadline = time.monotonic() + wait
    while True:
        # Asked before the journal: systemd logs the reason before the unit stops being active.
        settled = _read("systemctl", "is-active", unit).strip() not in _ACTIVE_STATES
        fields: dict[str, object] = {}
        for line in _read("journalctl", "-b", "-q", "--no-pager", "-o", "json",
                          "--output-fields=UNIT_RESULT,MEMORY_PEAK", f"USER_UNIT={unit}").splitlines():
            fields.update(json.loads(line))
        if settled or time.monotonic() >= deadline:
            break
        time.sleep(0.05)
    if fields.get("UNIT_RESULT") != "oom-kill":
        return ""
    peak = str(fields.get("MEMORY_PEAK", ""))  # a scope stopped at its limit peaked there
    size = f"{int(peak) / 1024 ** 3:.3g} GB" if peak.isdecimal() else "its memory limit"
    logger.warning("Agent command %s was stopped at %s of memory", unit, size)
    hint = (" If this job really needs more, rerun it with `mem 32 <command>` (32 GB)."
            if shutil.which("mem") else "")
    return f"{_NOTE_START}{size}.{hint}]"


def is_memory_stop_note(text: str) -> bool:
    return text.startswith(_NOTE_START)
