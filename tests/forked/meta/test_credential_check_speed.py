# FORK-FILE credential-check-speed
"""The credential check of the file tools follows every link it did before, without resolving each
store of each profile from the filesystem root, and once per search rather than once per hit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

import agent.file_safety as fs
import tools.builtin.files.tool as files

pytestmark = pytest.mark.platforms("linux", "macos")  # symlinks need no privilege there


@pytest.fixture()
def root(tmp_path, monkeypatch):
    """Session runs in profile ``active`` of a Hermes root that has a sibling profile ``other``."""
    root = tmp_path / "hermes_root"
    for name in ("active", "other"):
        (root / "profiles" / name).mkdir(parents=True)
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: root / "profiles" / "active")
    monkeypatch.setattr(fs, "_hermes_root_path", lambda: root)
    return root


def _file(path: Path, text: str = "x\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_linked_stores_and_profiles_stay_denied(root, tmp_path):
    outside = tmp_path / "outside"
    env = _file(outside / "plain-name.txt")
    oauth = _file(outside / "folder" / "google_oauth.json")
    vault_key = _file(outside / "box" / "vault.key")
    profile_env = _file(outside / "moved-profile" / ".env")
    other = root / "profiles" / "other"
    (other / ".env").symlink_to(env)
    (other / "auth").symlink_to(oauth.parent)
    (other / "vault").symlink_to(os.path.relpath(vault_key.parent, other))
    (root / "profiles" / "moved").symlink_to(profile_env.parent)

    index = fs.read_deny_index()
    for path in (env, other / ".env", oauth, other / "auth" / "google_oauth.json", vault_key,
                 other / "vault" / "vault.key", profile_env, root / "profiles" / "moved" / ".env"):
        assert fs.get_read_block_error(str(path)), path
        assert fs.get_read_block_error(str(path), index=index), path
        assert fs.is_write_denied(str(path)), path
    neighbour = _file(outside / "neighbour.txt")
    assert fs.get_read_block_error(str(neighbour)) is None
    assert fs.is_write_denied(str(neighbour)) is False


def test_the_denylist_equals_a_full_resolution_of_every_store(root, tmp_path, monkeypatch):
    outside, other = tmp_path / "outside", root / "profiles" / "other"
    outside.mkdir()
    (other / ".env").symlink_to(outside / "missing.txt")
    (other / "auth").symlink_to(outside)
    (other / "auth.lock").symlink_to("auth.lock")
    (root / "profiles" / "moved").symlink_to(outside)
    # An unusable home, but the one kind whose resolved path still holds a link.
    looping = root / "profiles" / "looping"
    looping.symlink_to(looping / "auth" / ".." / "x")
    monkeypatch.setattr(fs, "_hermes_home_path", lambda: looping)

    homes = fs._credential_store_dirs()
    assert any(os.path.realpath(home) != str(home) for home in homes)
    index = fs.read_deny_index()
    assert index.credential_files == {os.path.realpath(h / name) for h in homes for name in fs._CREDENTIAL_FILE_NAMES}
    assert {entry[0] for entry in index.denied_dirs} == {
        os.path.realpath(h / entry[0]) for h in homes for entry in fs._READ_DENIED_DIRS}


def test_a_store_that_becomes_a_link_is_followed_on_the_next_check(root, tmp_path):
    target = _file(tmp_path / "outside" / "plain-name.txt")
    assert fs.get_read_block_error(str(target)) is None
    assert fs.is_write_denied(str(target)) is False
    (root / "profiles" / "other" / ".env").symlink_to(target)
    assert fs.get_read_block_error(str(target))
    assert fs.is_write_denied(str(target))


# A child process, because the suite's own file guard resolves paths inside the calls counted here.
_COUNT_RESOLUTIONS = """
import os, sys
from pathlib import Path
import agent.file_safety as fs
root, plain = Path(sys.argv[1]), sys.argv[2]
check = getattr(fs, sys.argv[3])
real, resolutions = os.path.realpath, [0]
def counted(*args, **kwargs):
    resolutions[0] += 1
    return real(*args, **kwargs)
def cost():
    resolutions[0] = 0
    assert not check(plain)
    return resolutions[0]
cost()  # a first call also imports modules
os.path.realpath = counted
before = cost()
(root / "profiles" / "third").mkdir()
print(cost() - before, len(fs._CREDENTIAL_FILE_NAMES))
"""


@pytest.mark.parametrize("check", ["get_read_block_error", "is_write_denied"])
def test_another_profile_does_not_add_one_path_resolution_per_store(root, tmp_path, check):
    plain = _file(tmp_path / "project" / "main.py")
    child = subprocess.run(
        [sys.executable, "-c", _COUNT_RESOLUTIONS, str(root), str(plain), check],
        env={**os.environ, "HERMES_HOME": str(root), "HOME": str(tmp_path)},
        cwd=Path(fs.__file__).parents[1], capture_output=True, text=True, check=False)
    assert child.returncode == 0, child.stderr
    added, stores = map(int, child.stdout.split())
    assert 0 < added < stores


@pytest.mark.parametrize("query", [
    {"target": "files", "pattern": "*.py"},
    {"target": "content", "pattern": "needle"},
])
def test_a_search_resolves_the_denylist_as_often_for_many_hits_as_for_few(root, tmp_path, monkeypatch, query):
    real, builds = fs._credential_store_dirs, [0]

    def counted():
        builds[0] += 1
        return real()

    monkeypatch.setattr(fs, "_credential_store_dirs", counted)
    per_size = []
    for size in (2, 40):
        project = tmp_path / f"project{size}"
        for i in range(size):
            _file(project / f"f{i}.py", "needle\nneedle\n")
            _file(project / ".hidden" / f"h{i}.py", "needle\n")
        builds[0] = 0
        out = json.loads(files.search_tool(path=str(project), task_id=f"denylist-{size}", limit=500, **query))
        assert out["total_count"] >= size, out
        per_size.append(builds[0])
    assert per_size[0] == per_size[1]


def test_a_store_created_while_the_search_runs_is_withheld(root, tmp_path, monkeypatch):
    project = tmp_path / "project"
    plain, secret = _file(project / "main.txt", "needle\n"), _file(project / "other.txt", "needle SECRET\n")
    ops = files._get_file_ops("late-store")
    real = ops.search

    def search_then_link(*args, **kwargs):
        result = real(*args, **kwargs)
        (root / "profiles" / "other" / ".env").symlink_to(secret)
        return result

    monkeypatch.setattr(ops, "search", search_then_link)
    out = files.search_tool("needle", path=str(project), task_id="late-store")
    assert plain.name in out
    assert secret.name not in out and "SECRET" not in out
    assert "1 result(s) omitted" in out
