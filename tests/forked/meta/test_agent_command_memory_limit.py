# FORK-FILE agent-command-memory-limit
"""Agent commands run in memory-limited scopes of their own on a host that opts in, and nowhere else."""

from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

from agent import runtime_session_store
from gateway import command_scope, session_managed_worker, systemd_scope
from terminal_backends import local as local_env
from terminal_backends import process_registry

pytestmark = pytest.mark.platforms("linux")

HOG = """
import sys
block = bytearray(int(sys.argv[1]) << 20)
for i in range(0, len(block), 4096):
    block[i] = 1
print("allocated")
"""


@pytest.fixture
def host(monkeypatch, tmp_path):
    """A supervised gateway; ``opt_in()`` adds the drop-in to a private systemd config directory."""
    monkeypatch.setenv("INVOCATION_ID", "unit")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv(command_scope.GATEWAY_PID_ENV, raising=False)
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(command_scope, "_issued", False)

    def opt_in():
        folder = tmp_path / "config/systemd/user/hermes-cmd-.scope.d"
        folder.mkdir(parents=True)
        (folder / "memory.conf").write_text("[Scope]\nMemoryMax=8G\n", encoding="utf-8")

    return opt_in


def test_only_a_host_with_the_drop_in_scopes_commands(host, monkeypatch):
    if command_scope._host_limits_commands():
        pytest.skip("this host has a system-wide drop-in")
    assert command_scope.owner_pid() is None
    host()
    assert command_scope.owner_pid() == os.getpid()
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    assert command_scope.owner_pid() is None  # a scheduled job keeps its own limit


def test_a_worker_follows_the_gateway_that_launched_it(host, monkeypatch):
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(session_managed_worker, "_worker_env",
                        lambda authority: {"A": "b", command_scope.GATEWAY_PID_ENV: "1"})

    def launched_env():
        return session_managed_worker._worker_launch(None, {"admission_id": "a" * 32}, None)[1]

    if not command_scope._host_limits_commands():
        assert launched_env() == {"A": "b"}  # an outer gateway's PID never leaks through
    host()
    env = launched_env()
    assert env == {"A": "b", command_scope.GATEWAY_PID_ENV: str(os.getpid())}

    monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: False)
    assert command_scope.owner_pid() is None  # launched by a gateway that does not scope commands
    monkeypatch.setenv(command_scope.GATEWAY_PID_ENV, env[command_scope.GATEWAY_PID_ENV])
    assert command_scope.owner_pid() == os.getpid()


def test_scopes_end_with_their_gateway_but_adoptable_jobs_do_not(monkeypatch):
    stopped = []
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda unit, **kw: stopped.append(unit) or True)
    monkeypatch.setattr(systemd_scope, "list_systemd_user_scope_units", lambda pattern: [
        "hermes-cmd-999999999-0a.scope", f"hermes-cmd-{os.getpid()}-0b.scope", "hermes-cmd-proc_12ab.scope"])
    assert command_scope.sweep_dead() == 1
    assert stopped == ["hermes-cmd-999999999-0a.scope"]


@pytest.fixture
def worker(monkeypatch, tmp_path, request):
    """A managed worker whose real scopes are limited to 200 MB for this test."""
    if not shutil.which("systemctl") or not systemd_scope._systemd_run_user_scope_available():
        pytest.skip("no reachable user systemd scope manager on this host")
    monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    monkeypatch.setenv(command_scope.GATEWAY_PID_ENV, str(os.getpid()))
    owned = request.node.live_system_guard_owned_units = set()
    new_unit = command_scope.new_unit

    def owned_unit(pid):
        unit = new_unit(pid)
        owned.add(f"{unit}.scope")
        return unit

    monkeypatch.setattr(command_scope, "new_unit", owned_unit)
    real = systemd_scope._systemd_scope_argv

    def limited(*args, **kwargs):
        argv = real(*args, **{**kwargs, "memory_max": False})
        cut = argv.index("--")
        return [*argv[:cut], "-p", "MemoryMax=200M", "-p", "MemorySwapMax=0", "-p", "OOMPolicy=kill", *argv[cut:]]

    monkeypatch.setattr(systemd_scope, "_systemd_scope_argv", limited)
    hog = tmp_path / "hog.py"
    hog.write_text(HOG, encoding="utf-8")
    yield f"{sys.executable} -I {hog}"
    for unit in owned:
        systemd_scope._stop_systemd_unit(unit)


def test_a_foreground_command_over_the_limit_is_stopped_and_says_so(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(local_env.LocalEnvironment, "init_session", lambda self: None)
    env = local_env.LocalEnvironment(cwd=str(tmp_path))
    env._prefer_nonlogin = True

    over = env.execute(f"{worker} 400; echo survived", timeout=30)
    assert "Stopped at 0.195 GB." in over["output"], over
    assert over["returncode"] != 0 and "survived" not in over["output"]

    under = env.execute(f"{worker} 20; cat /proc/self/cgroup", timeout=30)
    assert "allocated" in under["output"] and f"hermes-cmd-{os.getpid()}-" in under["output"], under
    killed = env.execute("kill -9 $$", timeout=30)
    assert "Stopped at" not in killed["output"]  # any other kill is not a memory stop


def test_a_background_job_over_the_limit_is_stopped_and_says_so(worker, tmp_path):
    job = process_registry.process_registry.spawn_local(f"{worker} 400; echo survived", cwd=str(tmp_path))
    assert job._completion_event.wait(30)
    assert "Stopped at 0.195 GB." in job.output_buffer and "survived" not in job.output_buffer
    assert job.exit_code != 0


def test_a_code_cell_over_the_limit_is_stopped_and_the_next_one_works(worker, tmp_path):
    from tools.code_kernel import execute_in_session_kernel

    def cell(code):
        return json.loads(execute_in_session_kernel(
            code, task_id="t", mode="strict", child_python=sys.executable, child_cwd=str(tmp_path),
            sandbox_tools=frozenset({"terminal"}), timeout=30, max_tool_calls=1, reset=False,
            is_interrupted=lambda: False, session_id="memory-limit"))

    over = cell("b = bytearray(400 << 20)\nfor i in range(0, len(b), 4096): b[i] = 1\nprint('survived')")
    assert over["status"] == "error" and "Stopped at 0.195 GB." in over["error"], over
    assert cell("print('back')")["output"].strip() == "back"
