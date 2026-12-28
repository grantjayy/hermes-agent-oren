# FORK-FILE session-title-prompt
"""``auxiliary.title_generation.prompt`` replaces the built-in session title prompt and keeps its language rule.

Every case runs the real ``generate_title`` -> ``call_llm`` path with a synthetic config and reads the
system message the loopback provider actually received. No real inference runs.
"""

import pytest

from agent.title_generator import generate_title
from tests.fakes.fake_llm_provider import Text

OPENER = "Plan the synthetic widget migration"
MATCH_USER_RULE = "- Write the title in the same language as the user's message."
BUILTIN_START = "You name chat sessions."
BUILTIN_END = 'Reply with JSON only: {"title": "...", "needs_context": false}'


def _sent_request(fake_llm, hermes_home, title_config: dict) -> dict:
    hermes_home.write_config({"auxiliary": {"title_generation": title_config}})
    fake_llm.push_aux(Text('{"title": "Widget migration plan"}'))

    assert generate_title(OPENER) == "Widget migration plan"

    (request,) = fake_llm.aux_requests()
    assert request["messages"][1] == {"role": "user", "content": OPENER}
    assert request["response_format"]["json_schema"]["name"] == "session_title"
    return request


def _system(request: dict) -> str:
    message = request["messages"][0]
    assert message["role"] == "system"
    return message["content"]


def test_configured_prompt_takes_the_forced_language_at_its_token(fake_llm, hermes_home):
    prompt = 'Label this chat in two words.\n__LANGUAGE_RULE__\nReply with JSON only: {"title": "..."}'

    request = _sent_request(fake_llm, hermes_home, {"language": "French", "prompt": prompt})

    assert _system(request) == (
        'Label this chat in two words.\n- Write the title in French.\nReply with JSON only: {"title": "..."}'
    )


@pytest.mark.parametrize(
    ("language", "rule"),
    [("", MATCH_USER_RULE), ("German", "- Write the title in German.")],
)
def test_configured_prompt_without_token_gets_the_effective_language_rule(fake_llm, hermes_home, language, rule):
    request = _sent_request(
        fake_llm, hermes_home, {"language": language, "prompt": 'Name this chat. Reply {"title": "..."}'},
    )

    assert _system(request) == 'Name this chat. Reply {"title": "..."}\n' + rule


def test_default_config_keeps_the_builtin_prompt(fake_llm, hermes_home):
    system = _system(_sent_request(fake_llm, hermes_home, {}))

    assert system.startswith(BUILTIN_START)
    assert system.endswith(BUILTIN_END)
    assert MATCH_USER_RULE in system
    assert "__LANGUAGE_RULE__" not in system


@pytest.mark.parametrize("prompt", ["", "   \n", None, 42, ["Name this chat."], {"text": "Name this chat."}])
def test_blank_or_invalid_prompt_keeps_the_builtin_prompt_and_language(fake_llm, hermes_home, prompt):
    system = _system(_sent_request(fake_llm, hermes_home, {"language": "Spanish", "prompt": prompt}))

    assert system.startswith(BUILTIN_START)
    assert system.endswith(BUILTIN_END)
    assert "- Write the title in Spanish." in system
    assert "Name this chat." not in system


def test_unreadable_title_config_keeps_the_builtin_prompt(fake_llm, hermes_home, monkeypatch):
    hermes_home.write_config({"auxiliary": {"title_generation": {"prompt": "Name this chat."}}})

    def unreadable() -> dict:
        raise OSError("synthetic config read failure")

    monkeypatch.setattr("agent.title_generator._title_config", unreadable)
    fake_llm.push_aux(Text('{"title": "Widget migration plan"}'))

    assert generate_title(OPENER) == "Widget migration plan"
    system = _system(fake_llm.aux_requests()[0])
    assert system.startswith(BUILTIN_START)
    assert MATCH_USER_RULE in system
    assert "Name this chat." not in system
