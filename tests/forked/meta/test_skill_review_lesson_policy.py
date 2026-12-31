# FORK-FILE skill-review-lesson-policy
"""Background skill review writes a lesson only when the run taught something new.

The upstream review prompts tell the reviewer to update at least one skill per session
("Be ACTIVE"), so reviews append incident text after most sessions and the most-loaded skills
grow to the 100,000-character cap. These checks fail on the upstream prompt text.
"""

from types import SimpleNamespace

import pytest

from agent import background_review as review

PROMPTS = {
    "skill": review._SKILL_REVIEW_PROMPT,
    "combined": review._COMBINED_REVIEW_PROMPT,
}


def test_no_review_prompt_demands_an_update_every_session():
    for name, prompt in PROMPTS.items():
        assert "Be ACTIVE" not in prompt, name
        assert "missed learning opportunity" not in prompt, name
        assert "should NOT be the default" not in prompt, name
        assert "only when the session taught something that changes how the next run goes" in prompt, name
        assert "without a correction, a deviation, or a new technique" in prompt, name


def _automatic_review_prompt(review_memory: bool, review_skills: bool = True, *, short_chat: bool = False) -> str:
    agent = SimpleNamespace(_user_turn_count=1, _memory_nudge_interval=2 if short_chat else 1)
    _target, prompt = review.spawn_background_review_thread(
        agent, [], review_memory=review_memory, review_skills=review_skills, task_cfg={})
    return prompt


@pytest.mark.parametrize("review_memory", [False, True], ids=["skill", "combined"])
def test_automatic_review_writes_only_conditional_lessons(review_memory):
    prompt = _automatic_review_prompt(review_memory)

    # A single local correction or complaint is not an order to write.
    for forced in ("warrants action", "any one is enough", "do pick one when a signal above fired",
                   "FIRST-CLASS skill signal", "Otherwise, act.", "as a default"):
        assert forced not in prompt
    # A lesson is scoped by its trigger, and a rule that needs a prerequisite says so.
    assert "Before saving, try the opposite request." in prompt
    assert "put the exact trigger in the same sentence as the check" in prompt
    assert "Correct an existing rule that gives an example where it needs a prerequisite." in prompt
    assert "Add only the missing check, not a rewrite." in prompt
    assert prompt.count("Before saving, try the opposite request.") == 1
    # Routine and transient events are skipped; standing protections and verified safeguards stay.
    assert "Skip routine compliance, one-off requests and temporary conditions." in prompt
    assert "A correct response to missing information is not itself a new procedure." in prompt
    assert "Preserve standing instructions, approvals and protections." in prompt
    assert "Save a verified safeguard even once if omitting it could change the answer." in prompt
    assert "standing task preferences in the governing SKILL.md." in prompt
    assert "For qualifying lessons, prefer the first option that fits:" in prompt
    assert "Never write a log of the steps a run took" in prompt
    assert prompt.endswith("say 'Nothing to save.' and stop.")


@pytest.mark.parametrize("review_memory", [False, True], ids=["skill", "combined"])
def test_automatic_review_does_not_save_process_the_session_invented(review_memory):
    prompt = _automatic_review_prompt(review_memory)
    do_not_capture = prompt[prompt.index("Do NOT capture"):]

    assert do_not_capture.count("Process rules the session invented for itself") == 1
    # A rule somebody asked for, or one that caught a real mistake, is still a lesson.
    assert "Save one only if the user or the project asked for it" in do_not_capture
    assert "or it caught a real mistake in the work." in do_not_capture
    assert "not another check around it." in do_not_capture


def test_each_automatic_review_names_its_own_no_op():
    assert _automatic_review_prompt(False).endswith("If no new lesson qualifies, say 'Nothing to save.' and stop.")
    combined = _automatic_review_prompt(True)
    assert combined.endswith(
        "Act only on qualifying lessons or grounded memory. If neither qualifies, say 'Nothing to save.' and stop.")
    assert "Use USER.md only for standing cross-cutting preferences no skill owns; never both." in combined


def test_short_chat_review_keeps_skill_policy_and_only_adds_plain_facts():
    prompt = _automatic_review_prompt(True, short_chat=True)
    assert "A correction about one item is not itself a standing rule." in prompt
    assert "Before saving, try the opposite request." in prompt
    assert "Never write a log of the steps a run took" in prompt
    assert "a plain fact that is not about how work is done" in prompt
    assert "formats and conventions for doing work always go in a skill, never in memory." in prompt
    assert prompt.endswith("If no new lesson qualifies, say 'Nothing to save.' and stop.")


def test_memory_only_review_keeps_the_memory_prompt():
    prompt = _automatic_review_prompt(True, review_skills=False)
    assert prompt == review._MEMORY_REVIEW_PROMPT
    assert "Before saving, try the opposite request." not in prompt


def test_the_lesson_block_says_where_a_lesson_goes_and_never_saves_a_step_log():
    block = review._LESSON_LAYER_BLOCK
    assert "Where a lesson goes. SKILL.md holds the rules that apply to every run of the task" in block
    assert "references/<topic>.md" in block
    assert "A run that followed its skill and went as expected writes nothing." in block
    assert "Never write a log of the steps a run took" in block
    assert "would the next run do something differently because of this text?" in block
    for prompt in PROMPTS.values():
        assert block in prompt
