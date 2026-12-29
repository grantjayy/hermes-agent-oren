# FORK-FILE skill-interface
"""Native loading owns bodies, slash/preload and post-compression dedup."""

import json
from pathlib import Path

from hermes_constants import get_hermes_home


def test_native_loading_preload_slash_and_compression() -> None:
    import tools.skills_tool
    from tools.registry import registry
    from agent.skill_commands import (
        build_preloaded_skills_prompt,
        build_skill_invocation_message,
    )
    from agent.tool_guardrails import _reset_read_dedup_caches
    from agent.prompt_builder import build_skills_system_prompt

    directory = get_hermes_home() / "skills/complete"
    directory.mkdir(parents=True)
    body = (
        "---\nname: complete\ndescription: Complete loading\n---\nSTART\n"
        + "MIDDLE instructions\n" * 2000
        + "END\n"
    )
    (directory / "SKILL.md").write_text(body)
    (directory / "references").mkdir()
    reference = "REFERENCE START\n" + "REFERENCE MIDDLE\n" * 2000 + "REFERENCE END\n"
    (directory / "references/details.md").write_text(reference)

    def load(**args):
        return json.loads(
            registry.dispatch(
                "skill_view", {"name": "complete", **args}, task_id="native-load"
            )
        )

    assert load()["content"] == body
    from tools.results import (
        BudgetConfig,
        PERSISTED_OUTPUT_TAG,
        enforce_turn_budget,
        maybe_persist_tool_result,
    )
    from agent.tool_dispatch_helpers import make_tool_result_message

    # skill_view delivery is pinned upstream behaviour: upstream loads a viewed skill whole on
    # every surface, like `hermes -s`, so a preview never stands in for missing rules. No private
    # exemption is involved. Even under a one-character budget the whole body reaches the model.
    budget = BudgetConfig(default_result_size=1, turn_budget=1)
    serialized = json.dumps({"success": True, "content": body})
    assert maybe_persist_tool_result(
        serialized, "skill_view", "oversized-body", config=budget
    ) == serialized

    # Layer 3: skill_view sits outside the turn budget; a sibling result is still budgeted.
    other = "x" * 64
    results = [
        make_tool_result_message("skill_view", serialized, "oversized-turn"),
        make_tool_result_message("terminal", other, "sibling-turn"),
    ]
    assert enforce_turn_budget(results, config=budget) is results
    assert results[0]["content"] == serialized
    assert PERSISTED_OUTPUT_TAG in results[1]["content"]

    # An ordinary small skill stays inline through both native layers.
    small = json.dumps({"success": True, "content": "SHORT SKILL"})
    roomy = BudgetConfig()
    assert (
        maybe_persist_tool_result(small, "skill_view", "small-body", config=roomy) == small
    )
    small_results = [make_tool_result_message("skill_view", small, "small-turn")]
    assert enforce_turn_budget(small_results, config=roomy) is small_results
    assert small_results[0]["content"] == small
    assert load().get("dedup") is True
    assert load(file_path="references/details.md")["content"] == reference
    assert load(file_path="../SKILL.md")["success"] is False
    _reset_read_dedup_caches("native-load")
    assert load()["content"] == body
    edited = body + "EDITED END\n"
    (directory / "SKILL.md").write_text(edited)
    assert load()["content"] == edited
    prompt, loaded, missing = build_preloaded_skills_prompt(
        ["complete"], task_id="preload"
    )
    assert loaded == ["complete"] and missing == [] and edited.strip() in prompt
    slash = build_skill_invocation_message(
        "/complete", "Keep explicit request", task_id="slash"
    )
    assert (
        slash is not None
        and edited.strip() in slash
        and "Keep explicit request" in slash
    )
    compact = build_skills_system_prompt(
        available_tools={"skill_query", "skill_view", "skill_manage"}
    )
    assert "skill_query" in compact and "skill_view" in compact
    assert "complete" not in compact and "<available_skills>" not in compact
    native = build_skills_system_prompt(
        available_tools={"skills_list", "skill_view", "skill_manage"}
    )
    assert "complete" in native


def test_native_compactor_preserves_reload_instruction() -> None:
    from agent.compaction.context_compressor import ContextCompressor, SKILL_PRUNED_MARKER_PREFIX

    compressor = ContextCompressor(
        model="fixture-model", quiet_mode=True, protect_first_n=1, protect_last_n=2
    )
    messages = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": "filler " * 80}
        for i in range(10)
    ]
    messages.extend([
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "loaded",
                    "type": "function",
                    "function": {
                        "name": "skill_view",
                        "arguments": '{"name":"complete"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": "loaded",
            "content": "Complete instructions " * 400,
        },
    ])
    messages.extend(
        {"role": "user" if i % 2 == 0 else "assistant", "content": "filler " * 80}
        for i in range(18)
    )
    pruned, count = compressor._prune_old_tool_results(messages, protect_tail_count=4)
    assert count > 0 and SKILL_PRUNED_MARKER_PREFIX in pruned[11]["content"]
    assert "reload with skill_view(name='complete')" in pruned[11]["content"]


def test_fresh_listing_is_one_pass_and_keeps_native_resolution(monkeypatch) -> None:
    """``skills_list(fresh=True)`` must not rescan the library once per skill (that made every
    recommendation turn take minutes), yet every skill it returns must be the one native
    ``locate_skill`` would pick, and ambiguous names must still be refused natively."""
    import hermes_yaml as yaml
    import tools.skills_tool as st

    home = get_hermes_home()
    local = home / "skills"
    external = home.parent / "external-skills"
    for index in range(40):
        (local / f"cat{index % 4}/plain-{index}").mkdir(parents=True)
        (local / f"cat{index % 4}/plain-{index}/SKILL.md").write_text(
            f"---\nname: plain-{index}\ndescription: Plain {index}\n---\nBody {index}\n")
    renamed = local / "misc/dir-name"
    renamed.mkdir(parents=True)
    (renamed / "SKILL.md").write_text("---\nname: front-name\ndescription: Renamed\n---\nR\n")
    for root in (local / "a", external / "b"):  # two different skills sharing one name
        (root / "twin").mkdir(parents=True)
        (root / "twin/SKILL.md").write_text(f"---\nname: twin\ndescription: {root.name}\n---\n{root}\n")
    (external / "legacy").mkdir(parents=True)
    (external / "legacy/flat.md").write_text("legacy flat markdown\n")
    (local / "misc/flat").mkdir(parents=True)
    (local / "misc/flat/SKILL.md").write_text("---\nname: flat\ndescription: Shadowed?\n---\nF\n")
    (home / "config.yaml").write_text(yaml.safe_dump({"skills": {"external_dirs": [str(external)]}}))

    calls: list[str] = []
    native = st.locate_skill

    def spy(name, *args, **kwargs):
        calls.append(name)
        return native(name, *args, **kwargs)

    monkeypatch.setattr(st, "locate_skill", spy)
    listing = json.loads(st.skills_list(fresh=True))
    assert listing["success"] is True
    names = {row["name"] for row in listing["skills"]}
    assert {f"plain-{i}" for i in range(40)} | {"front-name"} <= names
    assert "twin" in names  # native local-tier precedence beats the external copy
    # Only names the one-pass index cannot prove unambiguous reach native resolution.
    assert set(calls) == {"twin", "flat"}

    roots, _ = st.skill_search_dirs()
    for row in listing["skills"]:
        error, _skill_dir, skill_md = native(row["name"], None, roots)
        assert error is None and skill_md is not None
        native_body = st._parse_frontmatter(skill_md.read_text())[1]
        body_doc = next(doc["text"] for doc in row["documents"] if doc["path"] == "")
        assert body_doc.endswith(native_body), row["name"]
