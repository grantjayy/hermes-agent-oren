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
    assert card == "DEMO_PASSWORD=***$(tool; rm -r build) make"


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
], ids=["words", "open-quotes", "prose-quotes", "escaped-quotes", "long-name", "labels", "value-quotes", "spaces"])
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
    "DEMO_SECRET=x make; rm -r build",
    "DEMO_SECRET=true rm -r build",
    "DEMO_SECRET= rm -r build",
    "DEMO_API_KEY=x rm -r build",
    "DEMO_API_KEY=demo-demo-demo-demo-demo;rm -r build",
    "DEMO_AUTH='a b' rm -r build",
    "export DEMO_SECRET=x && rm -r build",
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
    ('DEMO_PASSWORD="$(rm -r build)" make', "DEMO_PASSWORD=***$(rm -r build) make"),
    ("DEMO_PASSWORD='ab'`rm -r build` make", "DEMO_PASSWORD=***`rm -r build` make"),
    ('demo_password="a b"|$(rm -r build)', 'demo_password="***"|$(rm -r build)'),
    ("DEMO_PASSWORD='$(ab)' make", "DEMO_PASSWORD='***' make"),
    ('DEMO_PASSWORD = run("rm -r build")', 'DEMO_PASSWORD = *** run("rm -r build")'),
    ("DEMO_PASSWORD='ab'f\"{run('rm -r build')}\"", "DEMO_PASSWORD=***{run('rm -r build')}"),
    ("DEMO_PASSWORD=' `rm -r build`", "DEMO_PASSWORD=***`rm -r build`"),
    ("DEMO_PASSWORD='ab'+run('rm -r build')", "DEMO_PASSWORD=***+run('rm -r build')"),
    ("DEMO_PASSWORD=f\"{run('rm -r build')}\"", "DEMO_PASSWORD=***{run('rm -r build')}"),
    # The words after the code are part of the password too.
    ("DEMO_PASSWORD=violet$(hostname)harbor make", "DEMO_PASSWORD=***$(hostname)*** make"),
    ('DEMO_PASSWORD="$(hostname) violet harbor" make', "DEMO_PASSWORD=***$(hostname)*** make"),
    ('DEMO_PASSWORD="a $(hostname) violet `id -u` harbor" make', "DEMO_PASSWORD=***$(hostname)***`id -u`*** make"),
    ('DEMO_PASSWORD="$(echo "$(hostname) b")violet harbor" make', 'DEMO_PASSWORD=***$(echo "$(hostname) b")*** make'),
    ('DEMO_PASSWORD="${X:-$(rm -r build)}harbor" make', "DEMO_PASSWORD=***$(rm -r build)*** make"),
    ("DEMO_PASSWORD=${X:-violet harbor} make", "DEMO_PASSWORD=*** make"),
    ("DEMO_PASSWORD=(violet harbor $(rm -r build)) make", "DEMO_PASSWORD=***$(rm -r build) make"),
    ("DEMO_PASSWORD=<(rm -r build) make", "DEMO_PASSWORD=***<(rm -r build) make"),
    ("A_PASSWORD=\"$(B_PASSWORD='violet harbor' tool)\" make", "A_PASSWORD=***$(B_PASSWORD='***' tool) make"),
    ("DEMO_SECRET=violet$(hostname)harbor make", "DEMO_SECRET=***$(hostname)*** make"),
    ('tool --password="violet$(rm -r build)harbor" go', "tool --password=***$(rm -r build)*** go"),
    ('tool --password "violet $(rm -r build) harbor" go', "tool --password ***$(rm -r build)*** go"),
    ('tool --password "$(rm -r build)" go', 'tool --password "$(rm -r build)" go'),
    ('$env:DEMO_PASSWORD = "violet harbor"; rm -r build', "$env:DEMO_PASSWORD = ***; rm -r build"),
])
def test_approval_card_shows_code_inside_a_value(command, shown):
    card = redact_approval_display(command, force=True)
    assert card == shown
    assert redact_for_egress(card) == card


@pytest.mark.parametrize("command, shown", [
    ('docker run -e "DEMO_PASSWORD=violet harbor" image tool', 'docker run -e "DEMO_PASSWORD=***" image tool'),
    ("env 'DEMO_PASSWORD=violet harbor' tool", "env 'DEMO_PASSWORD=***' tool"),
    ('kubectl set env deployment/demo "DEMO_PASSWORD=violet harbor"', 'kubectl set env deployment/demo "DEMO_PASSWORD=***"'),
    ("heroku config:set 'DEMO_PASSWORD=violet harbor' -a demo", "heroku config:set 'DEMO_PASSWORD=***' -a demo"),
    ('gcloud run deploy demo --set-env-vars "A=1,DEMO_PASSWORD=violet harbor,B=2"',
     'gcloud run deploy demo --set-env-vars "A=1,DEMO_PASSWORD=***,B=2"'),
    ('helm upgrade demo chart --set "db.password=violet harbor" --wait',
     'helm upgrade demo chart --set "db.password=***" --wait'),
    ('docker run -e"DEMO_PASSWORD=violet harbor" image tool', 'docker run -e"DEMO_PASSWORD=***" image tool'),
    ('make "DEMO_PASSWORD=violet harbor" deploy', 'make "DEMO_PASSWORD=***" deploy'),
    # Nothing says what an unknown program does with its string, so the card says that text is hidden.
    ('mytool "DEMO_PASSWORD=violet harbor" prod', 'mytool "DEMO_PASSWORD=*** ⟨+1 words masked⟩" prod'),
    ('echo "export DEMO_PASSWORD=violet harbor" >> ~/.profile',
     'echo "export DEMO_PASSWORD=*** ⟨+1 words masked⟩" >> ~/.profile'),
    ('mytool "DEMO_PASSWORD=marigold make install"', 'mytool "DEMO_PASSWORD=*** make install"'),
    ('sh -c "DEMO_PASSWORD=marigold rm -r build"', 'sh -c "DEMO_PASSWORD=*** rm -r build"'),
    ('ssh host "DEMO_PASSWORD=marigold rm -r build"', 'ssh host "DEMO_PASSWORD=*** rm -r build"'),
    ('ssh host "DEMO_PASSWORD=marigold mytool go"', 'ssh host "DEMO_PASSWORD=*** mytool go"'),
    ("docker exec demo bash -lc 'cd x && DEMO_PASSWORD=\"violet harbor\" mytool go'",
     "docker exec demo bash -lc 'cd x && DEMO_PASSWORD=\"***\" mytool go'"),
    ('sh -c "DEMO_PASSWORD=\\"violet harbor\\" mytool go"', 'sh -c "DEMO_PASSWORD=\\"***\\" mytool go"'),
    ('{"command": "DEMO_PASSWORD=\\"violet harbor\\" mytool go\\nmake"}',
     '{"command": "DEMO_PASSWORD=\\"***\\" mytool go\\nmake"}'),
])
def test_approval_card_tells_a_quoted_variable_from_a_quoted_command(command, shown):
    assert redact_approval_display(command, force=True) == shown


def test_approval_card_follows_the_redaction_switch(monkeypatch):
    monkeypatch.setattr("agent.redact._REDACT_ENABLED", False)
    command = "DEMO_PASSWORD='violet harbor' tool"
    assert redact_approval_display(command) == command


@pytest.mark.parametrize("name", ["DEMO_PASSWORD", "DEMO_SECRET", "DEMO_CREDENTIAL", "DEMO_AUTH", "DEMO_API_KEY"])
@pytest.mark.parametrize("operation", ["make install", "python manage.py migrate", "mytool go now", "deploytool prod"])
def test_approval_card_keeps_operations_apart(name, operation):
    card = redact_approval_display(f"{name}=marigold {operation}", force=True)
    assert card == f"{name}=*** {operation}"
    assert redact_for_egress(card) == card


def test_approval_card_reaches_every_surface_with_the_operation(monkeypatch):
    from approval.gate import _gateway_command_prompt
    from approval.prompt import _ask_human

    command, shown = 'DEMO_SECRET=marigold make install', []

    def deny(text, _description, **_kwargs):
        shown.append(text)
        return "deny"

    assert _ask_human(command, "review", 1, False, deny, False, False) == "deny"
    prompt = _gateway_command_prompt(redact_approval_display(command), "review", "sample", ["sample"], one_shot=True,
                                     allow_permanent=False, runs_on=None, smart_denied=False, boundary=None,
                                     why="review", effect=None)
    assert shown == [prompt["command"]] == ["DEMO_SECRET=*** make install"]


def test_approval_card_reads_program_source():
    script = """execute_code <<'PY'
import os
DEMO_PASSWORD = "violet harbor"
connect(password='violet harbor', host=host)
os.environ["DEMO_PASSWORD"] = "violet harbor"
run("DEMO_PASSWORD=violet rm -r build", shell=True)
password = getpass()
DEMO_PASSWORD = os.environ["DEMO_PASSWORD"]
PY"""
    assert redact_approval_display(script, force=True) == """execute_code <<'PY'
import os
DEMO_PASSWORD = ***
connect(password=***, host=host)
os.environ["DEMO_PASSWORD"] = ***
run("DEMO_PASSWORD=*** rm -r build", shell=True)
password = getpass()
DEMO_PASSWORD = os.environ["DEMO_PASSWORD"]
PY"""


@pytest.mark.parametrize("command, shown", [
    ("ssh host <<EOF\nDEMO_PASSWORD=marigold mytool go\nEOF", "ssh host <<EOF\nDEMO_PASSWORD=*** mytool go\nEOF"),
    ("cat <<EOF | bash\nDEMO_PASSWORD=marigold mytool go\nEOF", "cat <<EOF | bash\nDEMO_PASSWORD=*** mytool go\nEOF"),
    ("cat <<EOF | kubectl apply -f -\nDEMO_PASSWORD=violet harbor\nEOF",
     "cat <<EOF | kubectl apply -f -\nDEMO_PASSWORD=*** ⟨+1 words masked⟩\nEOF"),
])
def test_approval_card_tells_a_heredoc_that_runs_from_one_that_is_data(command, shown):
    assert redact_approval_display(command, force=True) == shown


def test_approval_card_survives_deep_nesting():
    command = "DEMO_PASSWORD=" + "$(" * 3000 + "rm -r build" + ")" * 3000 + " make"
    card = redact_approval_display(command, force=True)
    assert "rm -r build" in card and card.endswith(" make")


@pytest.mark.parametrize("command", [
    "A_PASSWORD=x " * 4000, "A_PASSWORD='" * 4001, 'sh -c "A_PASSWORD=x y" ' * 2000, "A_PASSWORD=$( " * 4000, "'a" * 20_001 + " A_PASSWORD=x",
], ids=["words", "open-quotes", "nested-strings", "open-substitutions", "quotes-before"])
def test_approval_card_of_a_long_command_is_quick(command):
    import time
    start = time.process_time()  # CPU time: a busy host must not fail this
    redact_approval_display(command, force=True)
    assert time.process_time() - start < 5.0


@every_path
@pytest.mark.parametrize("value", [
    '"violet" harbor',
    "'violet' harbor lantern",
    '"violet", harbor',
    '"violet"; harbor',
    '"violet" # harbor',
    '"violet"harbor lantern',
    "`violet` harbor",
    "$(violet) harbor",
    "${violet} harbor",
    "$VIOLET harbor lantern",
    "<violet>  harbor",
    "violet(1) harbor (2)",
    "violet[& harbor]",
    "violet(harbor lantern",
    " violet harbor lantern",
    "\tviolet harbor",
    ' "violet" harbor',
    " ./violet harbor",
    "violet ./harbor lantern",
    "violet make harbor",
    "violet && harbor",
])
def test_raw_value_that_looks_like_syntax_is_masked_to_the_end_of_its_line(path, value):
    """``env`` prints a value as it is, so quotes, spaces and brackets in it are the password."""
    assert path(f"FIRST=1\nDEMO_PASSWORD={value}\nLAST=kept text\n") == "FIRST=1\nDEMO_PASSWORD=***\nLAST=kept text\n"
    encoded = json.dumps({"output": f"A=1\nDEMO_PASSWORD={value}\nLAST=kept text"})
    assert path(encoded) == json.dumps({"output": "A=1\nDEMO_PASSWORD=***\nLAST=kept text"})


@pytest.mark.parametrize("value", ['"violet" harbor', " violet harbor lantern", "'violet' harbor lantern", "violet && harbor"])
def test_raw_value_that_looks_like_syntax_never_shows_in_a_stream_a_log_or_code_results(value):
    from tools.code_execution_tool import _finish_remote_kernel_result

    text = f"DEMO_PASSWORD={value}\nLAST=kept text\n"
    frames = _streamed_frames(text)
    record = logging.LogRecord("demo", logging.INFO, "f.py", 1, "%s", (text,), None)
    result = _finish_remote_kernel_result({"stdout": text, "status": "success"}, timeout=3, exec_start=0.0)
    for shown in (*frames, RedactingFormatter("%(message)s").format(record), result):
        assert not any(word in shown for word in ("violet", "harbor", "lantern"))
    assert frames[-1].endswith("LAST=kept text\n")


@pytest.mark.parametrize("name", ["DEMO_SECRET", "DEMO_CREDENTIAL"])
@pytest.mark.parametrize("value", ['"violet" harbor lantern', " violet harbor lantern"])
def test_other_secret_phrases_are_masked_whole_too(name, value):
    for path in (PATHS["terminal-env"], PATHS["code-output"], PATHS["sensitive-text"], PATHS["egress"]):
        assert path(f"{name}={value}\nLAST=1\n") == f"{name}=***\nLAST=1\n"


SHELL_LINES = pytest.mark.parametrize("line, shown", [
    ("export DEMO_PASSWORD=marigold && make install", "export DEMO_PASSWORD=*** && make install"),
    ("DEMO_PASSWORD=marigold make install", "DEMO_PASSWORD=*** make install"),
    ('PGPASSWORD=marigold psql -h db -c "select 1"', 'PGPASSWORD=*** psql -h db -c "select 1"'),
    ("PGPASSWORD='violet harbor' psql -h db", "PGPASSWORD='***' psql -h db"),
    ("DEMO_PASSWORD=marigold ./run-tests --quick", "DEMO_PASSWORD=*** ./run-tests --quick"),
    ("DEMO_PASSWORD=marigold DEMO_HOST=db python manage.py migrate", "DEMO_PASSWORD=*** DEMO_HOST=db python manage.py migrate"),
    ("DEMO_HOST=db DEMO_PASSWORD=marigold docker compose up -d", "DEMO_HOST=db DEMO_PASSWORD=*** docker compose up -d"),
])


@SHELL_LINES
@pytest.mark.parametrize("path", [
    lambda text: redact_terminal_output(text, "cat deploy.sh", force=True), PATHS["terminal-other"], PATHS["code-output"],
    PATHS["sensitive-text"], PATHS["egress"],
], ids=["script", "terminal-other", "code-output", "sensitive-text", "egress"])
def test_a_command_after_the_value_stays(path, line, shown):
    assert path(f"set -e\n{line}\necho done\n") == f"set -e\n{shown}\necho done\n"
    assert path(f"Run `{line}` first.") == f"Run `{shown}` first."


@SHELL_LINES
def test_a_command_after_the_value_stays_in_a_streamed_reply(line, shown):
    frames = _streamed_frames(f"```bash\n{line}\n```\nThen restart.")
    assert frames[-1] == f"```bash\n{shown}\n```\nThen restart."
    assert not any(word in frame for frame in frames for word in ("marigold", "violet", "harbor"))


@pytest.mark.parametrize("command", ["cat deploy.sh", "cd app && head -n 20 ./bin/deploy.sh", "cat deploy.sh | grep -n DEMO"])
def test_a_script_keeps_a_command_that_only_its_grammar_shows(command):
    source = "DEMO_PASSWORD=marigold mytool go now\n"
    assert redact_terminal_output(source, command, force=True) == "DEMO_PASSWORD=*** mytool go now\n"


def test_a_script_is_known_by_its_first_line():
    source = "#!/usr/bin/env bash\nDEMO_PASSWORD=marigold mytool go now\n"
    assert redact_terminal_output(source, "cat deploy", force=True).endswith("DEMO_PASSWORD=*** mytool go now\n")


@pytest.mark.parametrize("command", ["cat deploy.sh; env", "bash deploy.sh", "cat deploy.sh | bash", "cat deploy.sh values.txt",
                                     "python show.py deploy.sh"])
def test_output_that_is_not_only_a_script_is_read_as_a_dump(command):
    assert redact_terminal_output("DEMO_PASSWORD=violet harbor\n", command, force=True) == "DEMO_PASSWORD=***\n"


@every_path
@pytest.mark.parametrize("printed, shown", [
    ("environ({'DEMO_PASSWORD': 'violet harbor', 'OTHER': 'keep it'})", "environ({'DEMO_PASSWORD': '***', 'OTHER': 'keep it'})"),
    ("environ({b'DEMO_PASSWORD': b'violet harbor'})", "environ({b'DEMO_PASSWORD': b'***'})"),
    ("environ({'DEMO_PASS': \"it's violet\", 'OTHER': 'keep'})", "environ({'DEMO_PASS': \"***\", 'OTHER': 'keep'})"),
    ("environ({'DEMO_PASS': 'it\\'s \"violet\" harbor'})", "environ({'DEMO_PASS': '***'})"),
    ("ItemsView(environ({'DEMO_PASSPHRASE': 'violet harbor'}))", "ItemsView(environ({'DEMO_PASSPHRASE': '***'}))"),
    ("environ({'demo_password': 'violet harbor'})", "environ({'demo_password': '***'})"),
    ("env is environ({'A': '1', 'DEMO_PASSWORD': 'violet harbor'}) now", "env is environ({'A': '1', 'DEMO_PASSWORD': '***'}) now"),
    ("environ({'DEMO_PASSWORD': 'violet har", "environ({'DEMO_PASSWORD': '***"),
    ("{'DEMO_PASSWORD': 'violet harbor', 'OTHER': 'keep'}", "{'DEMO_PASSWORD': '***', 'OTHER': 'keep'}"),
    ('{"DEMO_PASSPHRASE": "violet harbor", "OTHER": "keep"}', '{"DEMO_PASSPHRASE": "***", "OTHER": "keep"}'),
    ("dict_items([('DEMO_PASSWORD', 'violet harbor'), ('A', '1')])", "dict_items([('DEMO_PASSWORD', '***'), ('A', '1')])"),
    ("{'A': '1',\n 'DEMO_PASSWORD': 'violet harbor '\n                  'lantern',\n 'HOME': '/h',\n 'PATH': '/bin'}",
     "{'A': '1',\n 'DEMO_PASSWORD': '***',\n 'HOME': '/h',\n 'PATH': '/bin'}"),
    ("{\n  HOME: '/h',\n  PATH: '/bin',\n  DEMO_PASSWORD: 'violet harbor'\n}", "{\n  HOME: '/h',\n  PATH: '/bin',\n  DEMO_PASSWORD: '***'\n}"),
    ("PATH /bin:/x\nDEMO_PASSWORD violet harbor\nHOME /h\nA keep", "PATH /bin:/x\nDEMO_PASSWORD ***\nHOME /h\nA keep"),
])
def test_an_environment_printed_by_a_program_is_masked(path, printed, shown):
    assert path(printed + "\nnext line\n") == shown + "\nnext line\n"


def test_a_real_environment_print_is_masked_in_tool_results_and_streams():
    import subprocess
    import sys

    from tools.code_execution_tool import _finish_remote_kernel_result

    printed = subprocess.run(
        [sys.executable, "-c", "import os; print(os.environ)"], capture_output=True, text=True, timeout=60, check=True,
        env={"DEMO_PASSWORD": "violet harbor lantern", "OTHER": "keep it", "PYTHONUTF8": "1"}).stdout
    assert "violet harbor lantern" in printed
    code_result = _finish_remote_kernel_result({"stdout": printed, "status": "success"}, timeout=3, exec_start=0.0)
    frames = _streamed_frames(printed)
    for shown in (code_result, redact_terminal_output(printed, "python show.py", force=True), *frames):
        assert not any(word in shown for word in ("violet", "harbor", "lantern"))
    assert "keep it" in code_result and "keep it" in frames[-1]


@pytest.mark.parametrize("path", [PATHS["terminal-other"], PATHS["code-output"]], ids=["terminal-other", "code-output"])
@pytest.mark.parametrize("source", [
    "config = {'DEMO_PASSWORD': 'example value'}",
    "    'DEMO_PASSWORD': 'example value',",
    "FIELDS = {\n    'PATH': 'path',\n    'DEMO_PASSWORD': 'password field',\n}",
    "os.environ['DEMO_PASSWORD'] = value",
    '{"password": "example value"}',
])
def test_dictionaries_of_printed_source_are_untouched(path, source):
    assert path(source + "\n") == source + "\n"


PRINTED_ENVIRONMENTS = {
    "pprint": ("{'A': '1',\n 'DEMO_PASSWORD': 'violet harbor '\n                  'lantern',\n 'LAST': 'keep'}",
               "{'A': '1',\n 'DEMO_PASSWORD': '***',\n 'LAST': 'keep'}"),
    "pprint-mixed-quotes": ("{'DEMO_PASSWORD': 'violet '\n                  \"harbor's: \"\n                  'lantern'}", "{'DEMO_PASSWORD': '***'}"),
    "items": ("[('A', '1'), ('DEMO_PASSWORD', 'violet harbor'), ('LAST', 'keep')]", "[('A', '1'), ('DEMO_PASSWORD', '***'), ('LAST', 'keep')]"),
    "bytes": ("environ({b'DEMO_PASSWORD': b'violet harbor'})", "environ({b'DEMO_PASSWORD': b'***'})"),
    "escaped-quote": ("environ({'DEMO_PASSWORD': 'it\\'s \"violet\" harbor'})", "environ({'DEMO_PASSWORD': '***'})"),
    "ruby": ('{"DEMO_PASSWORD" => "violet harbor", "LAST" => "keep"}', '{"DEMO_PASSWORD" => "***", "LAST" => "keep"}'),
    "node": ("{\n  DEMO_PASSPHRASE: 'violet harbor',\n  LAST: 'keep'\n}", "{\n  DEMO_PASSPHRASE: '***',\n  LAST: 'keep'\n}"),
    "php": ("Array\n(\n    [DEMO_PASSWORD] => violet harbor\n    [LAST] => keep\n)", "Array\n(\n    [DEMO_PASSWORD] => ***\n    [LAST] => keep\n)"),
    "loop-known-names-first": ("PATH /bin\nHOME /h\nDEMO_PASSWORD violet harbor\nLAST keep", "PATH /bin\nHOME /h\nDEMO_PASSWORD ***\nLAST keep"),
    "loop-known-names-last": ("LAST keep\nDEMO_PASSWORD violet harbor\nHOME /h\nPATH /bin", "LAST keep\nDEMO_PASSWORD ***\nHOME /h\nPATH /bin"),
    "config": ("db:\n  password: violet harbor lantern\n  user: keep", "db:\n  password: ***\n  user: keep"),
    "config-hash": ("password: violet  #harbor lantern\nuser: keep", "password: ***\nuser: keep"),
    "config-raw-quotes": ('password: "violet" harbor\nuser: keep', "password: ***\nuser: keep"),
}


@pytest.mark.parametrize("step", [1, 7, 10_000])
@pytest.mark.parametrize("printed, shown", PRINTED_ENVIRONMENTS.values(), ids=PRINTED_ENVIRONMENTS)
def test_a_streamed_environment_never_shows_a_part_of_a_password(printed, shown, step):
    from gateway.stream_consumer_redact import redact_settled

    reply, text, settled = f"Here it is:\n\n{printed}\n\nDone.\n", "", 0
    for at in range(0, len(reply), step):
        text, settled = redact_settled(text + reply[at:at + step], text[:settled], done=at + step >= len(reply))
        assert not any(word in text[:settled] for word in ("violet", "harbor", "lantern"))
    assert text == redact_for_egress(reply) == f"Here it is:\n\n{shown}\n\nDone.\n"


def test_a_key_field_in_text_keeps_the_form_it_had():
    assert redact_sensitive_text('{"secret": "abcdefghijklmnopqrstuvwxyz"}', force=True) == '{"secret": "abcdef...wxyz"}'


@pytest.mark.parametrize("code", [
    'NAMES = ("OPENROUTER_API_KEY", "OPENAI_API_KEY")', 'resolve("DEEPINFRA_API_KEY", "deepinfra")',
    'posted.get("refresh_token", "")', 'report("onepassword", "Disabled. References are not resolved.")', 'os.environ.get("DEMO_PASSWORD", "")',
])
def test_a_name_beside_another_string_in_a_reply_is_code(code):
    assert redact_for_egress(code) == code


def test_a_masked_key_before_shell_syntax_keeps_what_runs():
    card = redact_approval_display("(DEMO_API_KEY=abcdefghijklmnopqrstuvwxyz)&&rm -r build", force=True)
    assert card == redact_for_egress(card) == "(DEMO_API_KEY=abcdef...wxyz)&&rm -r build"


@pytest.mark.parametrize("prose", [
    "DEMO_PASSWORD is not set.\nSet it before you start.\n\nThen run it.\n",
    "password: ${DEMO_PASSWORD}\n",
    "The password must have twelve characters.\n",
])
def test_streamed_prose_about_a_password_arrives_unchanged(prose):
    frames = _streamed_frames(prose)
    assert frames[-1] == prose


def test_a_line_about_a_password_is_held_for_its_own_paragraph_only():
    from gateway.stream_consumer_redact import redact_settled

    first = "DEMO_PASSWORD is not set.\nSet it first.\n\n"
    text, settled = redact_settled(first + "Then run it ", "", done=False)
    assert text[:settled].startswith(first)
