# FORK-FILE active-kernel-scratch
"""A project kernel reads its helpers and connects to RPC without touching scratch."""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

import hermes_constants
from tools.calls import handle_function_call
from tools import code_kernel


def _cell(code: str) -> dict[str, object]:
    result = json.loads(
        handle_function_call(
            "execute_code",
            {"code": code},
            task_id="scratch-test",
            enabled_tools=["execute_code", "read_file"],
        )
    )
    assert result["status"] == "success", result
    return result


@pytest.mark.parametrize(
    "cleanup",
    ["scratch", pytest.param("socket", marks=pytest.mark.platforms("posix")), "weekly"],
)
def test_project_kernel_survives_cleanup_until_idle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cleanup: str
) -> None:
    scratch = hermes_constants.get_scratch_dir(tmp_path, prune=False)
    monkeypatch.setattr(tempfile, "tempdir", str(scratch))
    monkeypatch.setenv("TERMINAL_ENV", "local")
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    # Real AF_UNIX calls need a short name even under a deeply nested test home.
    # The host and project kernel share this cwd; exercise both socket placements.
    monkeypatch.chdir(tmp_path)
    socket_root = tmp_path if cleanup == "weekly" else scratch
    monkeypatch.setattr(
        hermes_constants, "socket_safe_tmpdir", lambda: os.path.relpath(socket_root)
    )
    payload = tmp_path / "number.txt"
    payload.write_text("2", encoding="utf-8")
    abandoned = scratch / "hermes_kernel_abandoned"
    abandoned.mkdir()
    (abandoned / "hermes_tools.py").touch()
    # A crash leaves the lease file behind but drops the OS lock.
    (abandoned / ".kernel-lease").touch()
    if os.name == "posix":
        with socket.socket(socket.AF_UNIX) as stale:
            stale.bind(os.path.relpath(abandoned / "rpc.sock"))
    try:
        _cell("saved = 40")
        (kernel,) = code_kernel._KERNELS.values()
        staging = Path(kernel.tmpdir)
        assert staging.parent == scratch
        endpoint = Path(kernel.sock_path) if kernel.sock_path else None
        if endpoint is not None:
            assert endpoint.is_socket()
            assert endpoint.resolve().is_relative_to(scratch) == (cleanup != "weekly")

        threshold = (
            code_kernel._STALE_STAGING_DIR_AGE
            if cleanup == "weekly"
            else hermes_constants.SCRATCH_MAX_IDLE_HOURS * 3600
        )
        old = time.time() - threshold - 1
        for path in scratch.rglob("*"):
            if (
                cleanup != "socket"
                or path.is_socket()
                or path.is_relative_to(abandoned)
            ):
                os.utime(path, (old, old))
        if cleanup == "weekly":
            code_kernel._sweep_stale_staging_dirs()
        else:
            # The real prune runs outside the kernel owner's process and registry.
            subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import sys; from pathlib import Path; from hermes_constants import prune_scratch_dir; "
                    "prune_scratch_dir(Path(sys.argv[1]))",
                    str(scratch),
                ],
                cwd=Path(__file__).resolve().parents[3],
                check=True,
                timeout=30,
            )
        assert not abandoned.exists()
        # First import and connection AFTER cleanup: neither a cached module nor
        # an open connection can hide an unlinked helper or socket.
        result = _cell(
            "from hermes_tools import read_file\n"
            f"print(saved + int(read_file({str(payload)!r})['text']))"
        )
        assert result["output"] == "42\n"
        assert result["tool_calls_made"] == 1

        kernel.last_used -= code_kernel.DEFAULT_KERNEL_IDLE_TIMEOUT + 1
        code_kernel._reap_once()
        assert not kernel.alive()
        assert not staging.exists()
        assert endpoint is None or not endpoint.exists()
    finally:
        code_kernel.shutdown_all_kernels()
