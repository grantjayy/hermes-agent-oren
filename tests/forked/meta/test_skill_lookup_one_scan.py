# FORK-FILE skill-lookup-one-scan
"""A skill lookup reads the library in one child pass and still finds what the walk in Python finds."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from agent.skill_utils import TIER_EXTERNAL, TIER_LOCAL
from tools import skills_tool, skills_tool_narrow, skills_tool_plugin

pytestmark = pytest.mark.skipif(shutil.which("rg") is None, reason="needs ripgrep")


def _skill(folder: Path, header: str, body: str = "Body.\n") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "SKILL.md"
    path.write_text(f"---\n{header}\n---\n{body}", encoding="utf-8")
    return path


@pytest.fixture(params=["one scan", "walk"])
def library(request, tmp_path, monkeypatch):
    """A local and an external root. Every test runs with the scan and with the walk."""
    # A machine's own ripgrep store is not part of the test.
    monkeypatch.setattr(skills_tool_narrow, "_ripgrep", lambda: shutil.which("rg"))
    if request.param == "walk":
        monkeypatch.setattr(skills_tool_narrow, "_ripgrep", lambda: None)
    root = tmp_path / "library"
    root.mkdir()
    return root


def _find(library: Path, name: str, external: Path | None = None) -> str | list[str] | None:
    """The found file, or the names an ambiguous lookup offers, or None."""
    roots = [(TIER_LOCAL, library)] + ([(TIER_EXTERNAL, external)] if external else [])
    error, _folder, path = skills_tool.locate_skill(name, None, roots)
    if error:
        return json.loads(error).get("load_names")
    return path.relative_to(library.parent).as_posix()


@pytest.mark.parametrize("header", [
    "name: wanted", "name: 'wanted'", '"name": wanted', "name: wanted  # note", "{name: wanted}",
    "description: a\nname: >-\n  wanted", '# escaped\nname: "\\x77anted"', "description: '---'\nname: wanted"])
def test_a_declared_name_is_found_in_every_yaml_spelling(library, header):
    _skill(library / "other", "name: other", "name: wanted\n")
    _skill(library / "group" / "folder", header)
    assert _find(library, "wanted") == "library/group/folder/SKILL.md"


def test_the_name_in_the_body_or_in_another_field_does_not_match(library):
    _skill(library / "one", "name: one", "---\nname: wanted\n---\n")
    _skill(library / "two", "name: two\nrelated: wanted")
    (library / "three").mkdir()
    (library / "three" / "SKILL.md").write_text("name: wanted\n", encoding="utf-8")
    assert _find(library, "wanted") is None


def test_folder_name_path_and_flat_file_are_found(library):
    _skill(library / "group" / "by-folder", "description: no name")
    (library / "notes").mkdir()
    (library / "notes" / "flat.v2.md").write_text("Flat.\n", encoding="utf-8")
    assert _find(library, "by-folder") == "library/group/by-folder/SKILL.md"
    assert _find(library, "group/by-folder") == "library/group/by-folder/SKILL.md"
    assert _find(library, "flat.v2") == "library/notes/flat.v2.md"
    assert _find(library, "flatXv2") is None


def test_files_of_a_skill_and_excluded_folders_stay_out(library):
    _skill(library / "owner", "name: owner")
    _skill(library / "owner" / "references" / "wanted", "name: wanted")
    (library / "owner" / "wanted.md").write_text("Owned.\n", encoding="utf-8")
    _skill(library / ".archive" / "wanted", "name: wanted")
    assert _find(library, "wanted") is None


def test_only_the_exact_skill_file_name_hides_a_references_folder(library):
    """On a file system that ignores case, ``skill.md`` also answers to ``SKILL.md``."""
    _skill(library / "notes" / "references" / "wanted", "name: wanted")
    (library / "notes" / "skill.md").write_text("Not a skill.\n", encoding="utf-8")
    assert _find(library, "wanted") == "library/notes/references/wanted/SKILL.md"


@pytest.mark.skipif(sys.platform == "win32", reason="needs symlinks")
def test_a_dead_skill_file_link_still_hides_its_references_folder(library, tmp_path):
    _skill(library / "owner" / "references" / "wanted", "name: wanted")
    (library / "owner" / "SKILL.md").symlink_to(tmp_path / "nowhere")
    assert _find(library, "wanted") is None


def test_two_different_skills_of_one_name_are_refused_and_a_local_one_wins(library, tmp_path):
    _skill(library / "a" / "first", "name: wanted")
    external = tmp_path / "external"
    _skill(external / "wanted", "name: wanted")
    assert _find(library, "wanted", external) == "library/a/first/SKILL.md"
    _skill(library / "b" / "wanted", "description: other")
    assert _find(library, "wanted", external) == ["a/first", "b/wanted"]


def test_every_change_counts_at_the_next_lookup(library):
    path = _skill(library / "folder", "name: before")
    assert _find(library, "wanted") is None
    _skill(library / "folder", "name: wanted")
    assert _find(library, "wanted") == "library/folder/SKILL.md"
    (library / "folder").rename(library / "moved")
    assert _find(library, "wanted") == "library/moved/SKILL.md"
    shutil.rmtree(library / "moved")
    assert not path.exists() and _find(library, "wanted") is None


@pytest.mark.skipif(sys.platform == "win32", reason="needs symlinks")
def test_links_are_followed_a_loop_ends_and_a_dead_link_does_no_harm(library, tmp_path):
    _skill(tmp_path / "outside" / "real", "name: wanted")
    (library / "linked").symlink_to(tmp_path / "outside", target_is_directory=True)
    (library / "dead").symlink_to(tmp_path / "nowhere")
    assert _find(library, "wanted") == "library/linked/real/SKILL.md"
    (library / "loop").symlink_to(library, target_is_directory=True)
    assert _find(library, "wanted") == "library/linked/real/SKILL.md"


def test_a_lookup_opens_only_files_that_can_match(tmp_path, monkeypatch):
    monkeypatch.setattr(skills_tool_narrow, "_ripgrep", lambda: shutil.which("rg"))
    library = tmp_path / "library"
    for number in range(40):
        _skill(library / f"skill-{number}", f"name: other-{number}", "Mentions wanted and C:\\\\x.\n")
    _skill(library / "folder", "name: wanted")
    opened = []
    real = skills_tool_plugin._read_skill_text
    monkeypatch.setattr(skills_tool_plugin, "_read_skill_text", lambda path: opened.append(path.parent.name) or real(path))
    assert _find(library, "wanted") == "library/folder/SKILL.md"
    assert opened == ["folder"]


def test_a_failing_ripgrep_leaves_the_lookup_to_the_walk(tmp_path, monkeypatch):
    monkeypatch.setattr(skills_tool_narrow, "_ripgrep", lambda: str(tmp_path / "gone"))
    library = tmp_path / "library"
    _skill(library / "folder", "name: wanted")
    assert _find(library, "wanted") == "library/folder/SKILL.md"
