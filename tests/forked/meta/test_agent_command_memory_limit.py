# FORK-FILE agent-command-memory-limit
"""Agent commands run in memory-limited scopes of their own on a host that opts in, and nowhere else."""

from __future__ import annotations

import fnmatch
import json
import os
import shutil
import subprocess
import sys
import uuid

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
    monkeypatch.delenv(command_scope.OWNER_ENV, raising=False)
    monkeypatch.setattr(systemd_scope, "_is_supervised_gateway_process", lambda: True)
    monkeypatch.setattr(command_scope, "_active", False)
    monkeypatch.setattr(command_scope, "_issued", False)

    def opt_in():
        folder = tmp_path / "config/systemd/user/hermes-cmd-.scope.d"
        folder.mkdir(parents=True)
        (folder / "memory.conf").write_text("[Scope]\nMemoryMax=8G\n", encoding="utf-8")

    return opt_in


def test_the_gateway_decides_at_boot_and_only_with_the_drop_in(host, monkeypatch):
    command_scope.activate()
    if command_scope.owner() is not None:
        pytest.skip("this host has a system-wide drop-in")
    host()
    assert command_scope.owner() is None  # a running gateway does not start to limit commands
    command_scope.activate()
    assert command_scope.owner() == str(os.getpid())
    monkeypatch.setenv("HERMES_CRON_SESSION", "1")
    assert command_scope.owner() is None  # a scheduled job keeps its own limit


def test_a_worker_follows_the_gateway_that_launched_it(host, monkeypatch):
    # A bus outage at launch must not decide for the worker's whole life.
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: False)
    monkeypatch.setattr(session_managed_worker, "_worker_env",
                        lambda authority: {"A": "b", command_scope.OWNER_ENV: "1"})

    def launched_env():
        return session_managed_worker._worker_launch(None, {"admission_id": "a" * 32}, None)[1]

    assert launched_env() == {"A": "b"}  # an outer gateway's choice never leaks through
    host()
    command_scope.activate()
    env = launched_env()
    assert env == {"A": "b", command_scope.OWNER_ENV: str(os.getpid())}

    monkeypatch.setattr(runtime_session_store, "_worker_process", True)
    assert command_scope.owner() is None  # launched by a gateway that does not limit commands
    monkeypatch.setenv(command_scope.OWNER_ENV, env[command_scope.OWNER_ENV])
    assert command_scope.owner() == str(os.getpid())


def test_a_detached_workers_scopes_outlive_the_gateway(host, monkeypatch):
    from gateway import session_detached_workers

    host()
    command_scope.activate()
    monkeypatch.setattr(session_detached_workers, "detach_enabled", lambda policy: True)
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: True)
    monkeypatch.setattr(session_managed_worker, "_worker_env", lambda authority: {"A": "b"})
    _, env, detachable = session_managed_worker._worker_launch(None, {"admission_id": "a" * 32}, object())
    assert detachable
    unit = command_scope.new_unit(env[command_scope.OWNER_ENV]) + ".scope"

    stopped = []
    monkeypatch.setattr(systemd_scope, "_stop_systemd_unit", lambda pattern, **kw: stopped.append(pattern) or True)
    monkeypatch.setattr(systemd_scope, "list_systemd_user_scope_units", lambda pattern: [unit])
    command_scope.stop_own()
    assert command_scope.sweep_dead() == 0
    assert [fnmatch.fnmatchcase(unit, pattern) for pattern in stopped] == [False]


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
    monkeypatch.setenv(command_scope.OWNER_ENV, str(os.getpid()))
    owned = request.node.live_system_guard_owned_units = set()
    new_unit = command_scope.new_unit

    def owned_unit(scope_owner):
        unit = new_unit(scope_owner)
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


def test_a_command_is_refused_when_its_scope_cannot_be_created(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(local_env.LocalEnvironment, "init_session", lambda self: None)
    monkeypatch.setattr(systemd_scope, "_systemd_run_user_scope_available", lambda: False)
    ran = tmp_path / "ran"
    env = local_env.LocalEnvironment(cwd=str(tmp_path))
    with pytest.raises(command_scope.CommandScopeUnavailable):
        env.execute(f"touch {ran}", timeout=30)
    with pytest.raises(command_scope.CommandScopeUnavailable):
        process_registry.process_registry.spawn_local(f"touch {ran}", cwd=str(tmp_path))
    assert not ran.exists()


def test_the_journal_does_not_get_the_command_line(worker, tmp_path):
    marker = f"marker{uuid.uuid4().hex}"
    job = process_registry.process_registry.spawn_local(f": {marker}", cwd=str(tmp_path))
    assert job._completion_event.wait(30)
    logged = subprocess.run(["journalctl", "--user", "-b", "-q", "-o", "cat", f"USER_UNIT={job.systemd_unit}"],
                            capture_output=True, text=True, check=True).stdout
    assert "Hermes agent command" in logged and marker not in logged


def test_a_background_job_over_the_limit_is_stopped_and_says_so(worker, tmp_path):
    job = process_registry.process_registry.spawn_local(f"{worker} 400; echo survived", cwd=str(tmp_path))
    assert job._completion_event.wait(30)
    assert "Stopped at 0.195 GB." in job.output_buffer and "survived" not in job.output_buffer
    assert job.exit_code != 0


def test_every_owner_of_a_stopped_job_learns_why(worker, monkeypatch, tmp_path):
    """The starter is gone (a gateway crash): its successor has no exit code, only the unit's name."""
    monkeypatch.setattr(process_registry, "_checkpoint_path", lambda: tmp_path / "processes.json")
    monkeypatch.setattr(runtime_session_store, "_worker_process", False)
    monkeypatch.setattr(command_scope, "owner", lambda: str(os.getpid()))
    go = tmp_path / "go"
    starter = process_registry.ProcessRegistry()
    job = starter.spawn_local(f"while [ ! -e {go} ]; do sleep 0.05; done; {worker} 400", cwd=str(tmp_path))
    successor = process_registry.ProcessRegistry()
    assert successor.recover_from_checkpoint() == 1
    go.touch()
    assert job._completion_event.wait(30)
    assert "Stopped at 0.195 GB." in job.output_buffer
    seen = successor.poll(job.id)
    assert seen["status"] == "exited" and seen["exit_code"] == 137, seen
    assert "Stopped at 0.195 GB." in seen["output_preview"]


def test_a_job_stopped_while_no_gateway_ran_is_still_reported(worker, monkeypatch, tmp_path):
    checkpoint = tmp_path / "processes.json"
    monkeypatch.setattr(process_registry, "_checkpoint_path", lambda: checkpoint)
    monkeypatch.setattr(runtime_session_store, "_worker_process", False)
    monkeypatch.setattr(command_scope, "owner", lambda: str(os.getpid()))

    def successor_of(command):
        go = tmp_path / uuid.uuid4().hex
        job = process_registry.ProcessRegistry().spawn_local(
            f"while [ ! -e {go} ]; do sleep 0.05; done; {command}", cwd=str(tmp_path))
        left_behind = checkpoint.read_text(encoding="utf-8")
        go.touch()
        assert job._completion_event.wait(30)
        checkpoint.write_text(left_behind, encoding="utf-8")  # as a gateway that died before the job leaves it
        successor = process_registry.ProcessRegistry()
        return successor.recover_from_checkpoint(), successor.poll(job.id)

    recovered, seen = successor_of(f"{worker} 400")
    assert recovered == 1 and seen["exit_code"] == 137, seen
    assert "Stopped at 0.195 GB." in seen["output_preview"]
    assert successor_of("kill -9 $$")[0] == 0  # any other lost exit is not invented


def test_a_stopped_workers_job_stays_in_the_checkpoint_for_the_next_worker(worker, monkeypatch, tmp_path):
    monkeypatch.setattr(process_registry, "_checkpoint_path", lambda: tmp_path / "processes.json")
    job = process_registry.ProcessRegistry().spawn_local(f"{worker} 400", cwd=str(tmp_path))
    entry = json.loads((tmp_path / "processes.json").read_text(encoding="utf-8"))
    assert job._completion_event.wait(30)
    (tmp_path / "processes.json").write_text(json.dumps(entry), encoding="utf-8")  # the starter died before it said so
    process_registry.ProcessRegistry()._write_checkpoint()  # a sibling worker
    successor = process_registry.ProcessRegistry()
    assert successor.recover_from_checkpoint() == 1
    adopted = successor.get(job.id)
    assert adopted._completion_event.wait(30) and "Stopped at 0.195 GB." in adopted.output_buffer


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

    late = cell("import threading\nthreading.Timer(0.3, lambda: bytearray(b'x' * (400 << 20))).start()")
    assert late["status"] == "success", late
    from tools import code_kernel
    kernel = next(k for k in code_kernel._KERNELS.values() if k.scope_unit)
    kernel.proc.wait(30)
    after = cell("print(42)")
    assert after["output"].strip() == "42" and "Stopped at 0.195 GB." in after["kernel"]["note"], after
