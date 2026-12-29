# FORK-FILE one-shot-session-reviews
"""A one-shot session (``hermes chat -q``) stays open for what its own work reports later. Only its first turn is
finite, so the turns that a finished job wakes started automatic skill reviews there that no person had asked for."""

from types import SimpleNamespace

import pytest

from persistence_assembly import close_stores_under
from tests.gateway.test_session_end_delegations import _local
from tests.gateway.test_unviewed_completion_notes import _process_event, _target


@pytest.mark.asyncio
@pytest.mark.parametrize("source, automatic_reviews", [
    ("oneshot", ["memory"]),
    ("cli", ["memory+skills", "skills"]),
    ("gui", ["memory+skills", "skills"]),
])
async def test_a_woken_turn_reviews_skills_only_where_a_person_started_the_session(
        tmp_path, monkeypatch, source, automatic_reviews):
    from gateway.session_finite import finite_turn_required
    from gateway.session_local import create_local_session
    from gateway.session_policy import policy_for_source, policy_scope
    from run_agent import AIAgent

    runner, authority, _, actor = await _local(tmp_path, monkeypatch)
    ref = create_local_session(authority, actor, dict(request_id=source, source=source, model="fixture", toolsets=[]))
    automatic, asked_for = [], []

    def spawn(*, explicit, review_memory, review_skills, **_):
        kinds = "+".join(name for name, due in (("memory", review_memory), ("skills", review_skills)) if due)
        (asked_for if explicit else automatic).append(kinds)

    agent = SimpleNamespace(session_id="s", _delegate_depth=0, _spawn_background_review_now=spawn)

    async def turn(event):
        """The end of a turn, inside the scopes that the gateway runs it in."""
        assert finite_turn_required() is False, "the turn that the finished job woke is not finite"
        with policy_scope(policy_for_source(runner, event.source), authority=authority):
            AIAgent._spawn_background_review(agent, [], review_memory=True, review_skills=True)
            AIAgent._spawn_background_review(agent, [], review_skills=True)
            AIAgent._spawn_background_review(agent, [], review_skills=True, explicit=True)
        return "ok"

    monkeypatch.setattr(runner, "_handle_message", turn)
    monkeypatch.setattr("run_agent._review_should_defer", lambda *_: False)
    try:
        event = _process_event(authority, ref, _target(runner, authority, ref), "proc_done")
        assert await runner._deliver_completion_notification("[finished] RESULT_proc_done", event) is True
        await authority._drain(ref)
    finally:
        close_stores_under(authority.persistence.scope.profile_dir)

    assert automatic == automatic_reviews
    assert asked_for == ["skills"], "/refine works in every session"
