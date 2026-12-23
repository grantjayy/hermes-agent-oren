# FORK-FILE mask-spaced-passwords
"""A printed secret variable leaves no part of a password readable, however many words it has.

``env`` prints ``NAME=first second`` without quotes, so a value that stops at the first space
leaves the rest of a passphrase in the clear. Every value here is invented.
"""

import json
import logging

import pytest

from agent.redact import (
    RedactingFormatter,
    redact_approval_display,
    redact_code_output,
    redact_for_egress,
    redact_sensitive_text,
    redact_terminal_output,
)

PATHS = {
    "terminal-env": lambda text: redact_terminal_output(text, "env", force=True),
    "terminal-other": lambda text: redact_terminal_output(text, "python show.py", force=True),
    "code-output": lambda text: redact_code_output(text, force=True),
    "sensitive-text": lambda text: redact_sensitive_text(text, force=True),
    "egress": redact_for_egress,
}
every_path = pytest.mark.parametrize("path", PATHS.values(), ids=PATHS)


@every_path
@pytest.mark.parametrize("name", ["DEMO_PASSWORD", "DEMO_PASSWD", "DEMO_PASS", "DEMO_PASSPHRASE", "PASSWORD"])
@pytest.mark.parametrize("value", [
    "Marigold",
    "MarigoldLanternHarborSeventeen",
    "Violet Harbor Lantern Seventeen 42!",
    "violet harbor lantern seventeen",
    "it's a violet harbor",
    "violet --harbor lantern",
    "violet KEY=harbor lantern",
    "violet; harbor & lantern | seventeen",
    "<violet> harbor lantern",
    "~violet harbor lantern",
    "$ecret violet harbor",
    "12 violet harbor",
    "=violet harbor lantern",
    "%violet",
])
def test_unquoted_value_is_masked_to_the_end_of_its_line(path, name, value):
    assert path(f"FIRST=1\n{name}={value}\nLAST=kept text\n") == f"FIRST=1\n{name}=***\nLAST=kept text\n"


@every_path
@pytest.mark.parametrize("line, expected", [
    ('DEMO_PASSWORD="Marigold"', 'DEMO_PASSWORD="***"'),
    ('DEMO_PASSWORD="violet harbor lantern"', 'DEMO_PASSWORD="***"'),
    ("DEMO_PASSWORD='violet harbor lantern'", "DEMO_PASSWORD='***'"),
    ("export DEMO_PASSWORD='violet harbor lantern'", "export DEMO_PASSWORD='***'"),
    ('declare -x DEMO_PASSWORD="violet \\"harbor\\" lantern"', 'declare -x DEMO_PASSWORD="***"'),
    ('DEMO_PASSWORD="it\'s a violet harbor"', 'DEMO_PASSWORD="***"'),
    ("DEMO_PASSWORD='it's a violet harbor'", "DEMO_PASSWORD='***'"),
    ("DEMO_PASSWORD='the boys' violet harbor'", "DEMO_PASSWORD='***'"),
    ("DEMO_PASSWORD='tis the violet harbor", "DEMO_PASSWORD=***"),
])
def test_quoted_value_is_masked_to_its_closing_quote(path, line, expected):
    assert path(f"{line}\nLAST=kept text\n") == f"{expected}\nLAST=kept text\n"


@every_path
def test_several_variables_on_one_line(path):
    out = path("DEMO_USER=app DEMO_PASSWORD=violet harbor lantern DEMO_HOST=db.example DEMO_PASS=marigold two\n")
    assert out == "DEMO_USER=app DEMO_PASSWORD=*** DEMO_HOST=db.example DEMO_PASS=***\n"


@every_path
def test_command_line_keeps_its_other_arguments(path):
    out = path("tool DEMO_PASSWORD=marigold OTHER=b input.txt --flag\n")
    assert out == "tool DEMO_PASSWORD=*** OTHER=b input.txt --flag\n"


@every_path
@pytest.mark.parametrize("line, expected", [
    ("config/app.env:12:DEMO_PASSWORD=violet harbor", "config/app.env:12:DEMO_PASSWORD=***"),
    ("    12\tDEMO_PASSWORD=violet harbor", "    12\tDEMO_PASSWORD=***"),
    ("+DEMO_PASSWORD=violet harbor", "+DEMO_PASSWORD=***"),
    ("# DEMO_PASSWORD=violet harbor", "# DEMO_PASSWORD=***"),
    ("2026-01-02 INFO child env: DEMO_PASSWORD=violet harbor", "2026-01-02 INFO child env: DEMO_PASSWORD=***"),
    ('"Env": ["DEMO_PASSWORD=violet harbor", "LAST=kept text"]', '"Env": ["DEMO_PASSWORD=***", "LAST=kept text"]'),
    (json.dumps({"output": "A=1\nDEMO_PASSWORD=violet harbor\nLAST=kept text"}),
     json.dumps({"output": "A=1\nDEMO_PASSWORD=***\nLAST=kept text"})),
])
def test_dump_shapes_around_the_assignment(path, line, expected):
    assert path(line + "\n") == expected + "\n"


def test_nul_separated_dump_keeps_the_next_variable():
    out = redact_terminal_output("DEMO_PASSWORD=violet harbor\0LAST=kept text\0", "cat /proc/self/environ", force=True)
    assert out == "DEMO_PASSWORD=***\0LAST=kept text\0"


@every_path
@pytest.mark.parametrize("text", [
    "The passphrase has several words, and DEMO_PASSWORD is the variable that holds it.",
    "https://example.com/login?next=/home&PASSWORD_HINT=none",
    "COMPASS=north by east",
    "GUARD_BYPASS=1 make all",
    "PASSAGE=one two three",
])
def test_ordinary_text_is_untouched(path, text):
    assert path(text) == text


def test_test_summary_keeps_its_other_counts():
    summary = "PASS=12 FAIL=0 SKIP=3"
    assert redact_terminal_output(summary, "make test", force=True) == summary
    assert redact_for_egress(summary).endswith(" FAIL=0 SKIP=3")


@pytest.mark.parametrize("path", [PATHS["terminal-other"], PATHS["code-output"]], ids=["terminal-other", "code-output"])
@pytest.mark.parametrize("source", [
    'DB_PASSWORD=os.getenv("DB_PASSWORD", "")',
    "    client = connect(user=name, DB_PASSWORD=settings.DB_PASSWORD, retries=3)",
    "DB_PASSWORD = load_password(path)  # comment stays",
    "print(f'DB_PASSWORD={value}')",
    "password = form.password if form else None",
    "MAX_PASSWORD_BYTES = 1024",
    "const PASSWORD_STORES = new Set(['basic', 'keyring'])",
    'PASSWORD_ENV = "DEMO_BASIC_AUTH_PASSWORD"',
    "DEFAULT_PASS = HEADER + dedent(text)",
    "text = 'DB_PASSWORD=' + 'x'",
])
def test_printed_source_is_untouched(path, source):
    assert path(source + "\n") == source + "\n"


@pytest.mark.parametrize("source", ['DB_PASSWORD="$1"', "export DB_PASSWORD=$(secret-tool lookup app db)",
                                    "DB_PASSWORD=${DB_PASSWORD:-}", "docker run -e DB_PASSWORD=$DB_PASSWORD image:1"])
def test_printed_shell_references_are_untouched(source):
    assert redact_terminal_output(source, "cat deploy.sh", force=True) == source


@pytest.mark.parametrize("text", ["password=marigold&username=bob&token=opaqueValue",
                                  "PASSWORD=marigold&USERNAME=bob"])
def test_form_body_keeps_todays_result(text):
    out = redact_sensitive_text(text, force=True)
    assert "marigold" not in out and "opaqueValue" not in out
    if text.islower() or "username" in text:
        assert "username=bob" in out


def test_prose_after_an_inline_assignment_stays():
    assert redact_for_egress("I set DEMO_PASSWORD=marigold and restarted the worker.") == (
        "I set DEMO_PASSWORD=*** and restarted the worker.")


def test_lowercase_names_are_masked_whole():
    assert redact_sensitive_text("demo_password=violet harbor lantern\nnext line", force=True) == (
        "demo_password=***\nnext line")
    assert redact_terminal_output("demo_password=violet harbor", "env", force=True) == "demo_password=***"


@pytest.mark.parametrize("text", [
    'DEMO_PASSWORD = "MarigoldLanternHarborSeventeen"',
    "app.db.password=MarigoldLanternHarborSeventeen",
    '{"DEMO_PASSWORD": "MarigoldLanternHarborSeventeen"}',
    '{"password": "Marigold Lantern Harbor Seventeen"}',
    "password: MarigoldLanternHarborSeventeen",
    "tool --password MarigoldLanternHarborSeventeen",
])
def test_password_fields_show_no_first_or_last_characters(text):
    out = redact_sensitive_text(text, force=True)
    assert "***" in out and "Marig" not in out and "teen" not in out


def test_api_key_keeps_its_short_form():
    assert redact_code_output("DEMO_API_KEY=demo-demo-demo-demo-demo", force=True) == "DEMO_API_KEY=demo-d...demo"


def test_secret_with_spaces_is_masked_to_the_end_of_its_line():
    for path in (PATHS["terminal-env"], PATHS["sensitive-text"], PATHS["egress"]):
        out = path("DEMO_SECRET=violet harbor lantern seventeen\nLAST=kept text")
        assert "harbor" not in out and "lantern" not in out and out.endswith("\nLAST=kept text")


@pytest.mark.parametrize("command, shown", [
    ("PGPASSWORD=marigold psql -h db -c 'drop table users'", "PGPASSWORD=*** psql -h db -c 'drop table users'"),
    ("PGPASSWORD='violet harbor' psql -h db", "PGPASSWORD='***' psql -h db"),
    ('PGPASSWORD="violet harbor"\'s end\' psql -h db', "PGPASSWORD=*** psql -h db"),
    ("PGPASSWORD=violet\\ harbor psql -h db", "PGPASSWORD=*** psql -h db"),
    ("DEMO_PASSWORD=marigold; rm -r build", "DEMO_PASSWORD=***; rm -r build"),
    ("cat >> app.env <<'EOF'\nDEMO_PASSWORD=violet harbor lantern\nLAST=1\nEOF\nmake",
     "cat >> app.env <<'EOF'\nDEMO_PASSWORD=*** ⟨+2 words masked⟩\nLAST=1\nEOF\nmake"),
    ("bash <<'EOF'\nDEMO_PASSWORD=marigold rm -r build\nEOF", "bash <<'EOF'\nDEMO_PASSWORD=*** rm -r build\nEOF"),
])
def test_approval_card_masks_the_value_and_shows_what_runs(command, shown):
    card = redact_approval_display(command, force=True)
    assert card == shown
    # The card text is redacted again on its way to a chat platform.
    assert redact_for_egress(card) == shown


def test_approval_card_does_not_hide_the_rest_of_a_command_substitution():
    card = redact_approval_display('DEMO_PASSWORD="$(tool; rm -r build)" make', force=True)
    assert card.endswith('rm -r build)" make')


def test_log_record_masks_the_value_and_keeps_the_next_line():
    record = logging.LogRecord("demo", logging.INFO, "f.py", 1, "%s",
                               ("DEMO_PASSWORD=violet harbor lantern\nDEMO_SECRET=violet harbor lantern x\nnext line",), None)
    out = RedactingFormatter("%(levelname)s %(message)s").format(record)
    assert "harbor" not in out and "lantern" not in out and out.endswith("next line")


@every_path
def test_second_pass_changes_nothing(path):
    once = path("DEMO_PASSWORD=violet harbor\nDEMO_PASS='a b'\nA=1 DEMO_PASSWD=c d B=2\n\"DEMO_PASSWORD=e f\", x\n")
    assert path(once) == once


@every_path
@pytest.mark.parametrize("text", [
    "A_PASSWORD=x " * 8000, "A_PASSWORD='" * 8000, "x A_PASSWORD='b " * 8000, '\\"A_PASSWORD=' * 8000,
    "A" * 100_000 + "=", ": " * 50_000 + "A_PASSWORD=x", "A_PASSWORD=" + "'a" * 40_000, " " * 100_000,
])
def test_long_lines_scan_in_linear_time(path, text):
    import time
    start = time.process_time()  # CPU time: a busy host must not fail this
    path(text)
    assert time.process_time() - start < 2.0


def _streamed_frames(reply: str) -> list[str]:
    """What a chat shows after each character of ``reply``: the settled, redacted part."""
    from gateway.stream_consumer_redact import redact_settled

    text, settled, frames = "", 0, []
    for i, char in enumerate(reply):
        text, settled = redact_settled(text + char, text[:settled], done=i == len(reply) - 1)
        frames.append(text[:settled])
    return frames


@pytest.mark.parametrize("line", ["DEMO_PASSWORD=violet harbor lantern", "export DEMO_PASS='violet harbor lantern'",
                                  "DEMO_PASSPHRASE=" + "violet harbor " * 60 + "lantern"])
def test_streamed_reply_never_shows_a_word_and_keeps_flowing(line):
    frames = _streamed_frames(f"Found it:\n{line}\nNow restart the worker.\nThen check the log again.")
    assert not any(word in frame for frame in frames for word in ("violet", "harbor", "lantern"))
    assert any(frame.endswith("Now restart the") for frame in frames)
    assert frames[-1].endswith("\nNow restart the worker.\nThen check the log again.")


def test_command_inside_a_json_record_keeps_its_arguments():
    record = json.dumps({"command": "PGPASSWORD=marigold psql -h db"})
    assert redact_sensitive_text(record, force=True) == json.dumps({"command": "PGPASSWORD=*** psql -h db"})


def test_crlf_lines_keep_their_ending():
    for path in PATHS.values():
        assert path("DEMO_PASSWORD=violet harbor\r\nLAST=1\r\n") == "DEMO_PASSWORD=***\r\nLAST=1\r\n"


def test_smart_approval_observers_see_the_whole_command(monkeypatch):
    from approval import smart

    seen = []
    monkeypatch.setattr(smart._ctx, "_fire_approval_hook", lambda name, **payload: seen.append(payload["command"]))
    monkeypatch.setattr(smart, "_smart_approve", lambda command, description: "escalate")
    smart._smart_verdict("PGPASSWORD=marigold psql -c 'drop table users'", "demo", "k", ["k"], "s")
    assert seen == ["PGPASSWORD=*** psql -c 'drop table users'"]


def test_structured_payload_masks_a_spaced_value_and_keeps_its_siblings():
    from agent.redact_structured import redact_structured

    payload = {"env": ["DEMO_PASSWORD=violet harbor", "A=1"], "note": "DEMO_PASS=violet harbor\nnext", "safe": "keep"}
    assert redact_structured(payload) == {"env": ["***", "A=1"], "note": "DEMO_PASS=***\nnext", "safe": "keep"}


@pytest.mark.parametrize("path", [PATHS["sensitive-text"], PATHS["egress"]], ids=["sensitive-text", "egress"])
@pytest.mark.parametrize("text", [
    'pw_exe = roots / "browser" / "bin"',
    "passText = replyText",
    "_warned_foreign_pass = False  # one warning per provider",
    'length(0, pass_outcome="timed_out")',
])
def test_names_that_only_contain_pass_are_not_passwords(path, text):
    assert path(text) == text


@pytest.mark.parametrize("line, kept", [
    ("DEMO_API_KEY=marigold uv run --with demo python show.py", " uv run --with demo python show.py"),
    ("DEMO_CLIENT_SECRET=marigold npm run start -- --port 80", " npm run start -- --port 80"),
    ("DEMO_API_KEY=marigold DEMO_URL=https://example.com tool", " DEMO_URL=https://example.com tool"),
])
def test_command_after_a_key_in_a_reply_stays(line, kept):
    out = redact_for_egress(line)
    assert out.endswith(kept) and "marigold" not in out


def test_printed_pairs_with_spaces_around_the_sign_are_masked():
    for path in PATHS.values():
        assert path("DEMO_PASSWORD = violet harbor lantern\nLAST = kept\n") == "DEMO_PASSWORD = ***\nLAST = kept\n"


@pytest.mark.parametrize("command", [
    "DEMO_PASSWORD=true rm -r build",
    "DEMO_PASSWORD=changeme rm -r build",
    "DEMO_PASSWORD=x&&rm -r build",
    "DEMO_PASSWORD=x|rm -r build",
    "DEMO_PASSWORD=x;rm -r build",
    "DEMO_PASSWORD=$OTHER rm -r build",
    "DEMO_PASSWORD='' rm -r build",
    "DEMO_PASSWORD='a b' rm -r build",
    "DEMO_PASSWORD='a\nb' rm -r build",
    "DEMO_SECRET=x rm -r build",
    "env DEMO_PASSWORD=true rm -r build",
    "DEMO_PASSWORD= rm -r build",
    "DEMO_PASSWORD=<file rm -r build",
    "PASS=12 rm -r build",
    "DEMO_PASSWORD=os.getenv rm -r build",
])
def test_approval_card_in_chat_never_hides_the_command_that_runs(command):
    card = redact_approval_display(command, force=True)
    assert "rm -r build" in card
    assert redact_for_egress(card) == card


@pytest.mark.parametrize("command, shown", [
    ("DEMO_PASSWORD=ab$(rm -r build) make", "DEMO_PASSWORD=***$(rm -r build) make"),
    ('DEMO_PASSWORD="$(rm -r build)" make', 'DEMO_PASSWORD=***$(rm -r build)" make'),
    ("DEMO_PASSWORD='ab'`rm -r build` make", "DEMO_PASSWORD=***`rm -r build` make"),
    ('demo_password="a b"|$(rm -r build)', 'demo_password="***"|$(rm -r build)'),
    ("DEMO_PASSWORD='$(ab)' make", "DEMO_PASSWORD='***' make"),
    ('DEMO_PASSWORD = run("rm -r build")', 'DEMO_PASSWORD = ***("rm -r build")'),
    ("DEMO_PASSWORD='ab'f\"{run('rm -r build')}\"", "DEMO_PASSWORD=***{run('rm -r build')}\""),
    ("DEMO_PASSWORD=' `rm -r build`", "DEMO_PASSWORD=*** `rm -r build`"),
    ("DEMO_PASSWORD='ab'+run('rm -r build')", "DEMO_PASSWORD=***('rm -r build')"),
    ("DEMO_PASSWORD=f\"{run('rm -r build')}\"", "DEMO_PASSWORD=***{run('rm -r build')}\""),
])
def test_approval_card_shows_code_inside_a_value(command, shown):
    card = redact_approval_display(command, force=True)
    assert card == shown
    assert redact_for_egress(card) == card


@pytest.mark.parametrize("command, shown", [
    ('docker run -e "DEMO_PASSWORD=violet harbor" image tool', 'docker run -e "DEMO_PASSWORD=***" image tool'),
    ("env 'DEMO_PASSWORD=violet harbor' tool", "env 'DEMO_PASSWORD=***' tool"),
    ('sh -c "DEMO_PASSWORD=marigold rm -r build"', 'sh -c "DEMO_PASSWORD=*** rm -r build"'),
    ('ssh host "DEMO_PASSWORD=marigold rm -r build"', 'ssh host "DEMO_PASSWORD=*** rm -r build"'),
])
def test_approval_card_tells_a_quoted_variable_from_a_quoted_command(command, shown):
    assert redact_approval_display(command, force=True) == shown


def test_approval_card_follows_the_redaction_switch(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    command = "DEMO_PASSWORD='violet harbor' tool"
    assert redact_approval_display(command) == command
