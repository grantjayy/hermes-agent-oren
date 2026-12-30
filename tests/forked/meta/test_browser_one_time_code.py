# FORK-FILE browser-one-time-code
from typing import Any

import pytest

from tools.browser_use_cli import BROWSER_EXEC_SCHEMA
from tools.browser_vault_tool import BROWSER_VAULT_SCHEMA
from tools.drive_preview_tool import ACT_PREVIEW_SCHEMA
from tools.schemas import _apply_dynamic_schemas


@pytest.fixture
def descriptions() -> dict[str, str]:
    """What the model reads when the vault and both browser input tools are in the session."""
    schemas: list[dict[str, Any]] = [
        BROWSER_EXEC_SCHEMA, ACT_PREVIEW_SCHEMA, BROWSER_VAULT_SCHEMA, {"name": "terminal", "description": ""},
    ]
    sent = _apply_dynamic_schemas([{"type": "function", "function": schema} for schema in schemas])
    return {tool["function"]["name"]: tool["function"]["description"] for tool in sent}


@pytest.mark.parametrize("tool", ["browser_exec", "drive_preview", "browser_vault"])
def test_ban_covers_passwords_and_cards_but_not_codes(descriptions: dict[str, str], tool: str) -> None:
    bans = [sentence for sentence in descriptions[tool].split(". ") if sentence.startswith("Never type")]
    assert len(bans) == 1
    for secret in ("password", "card number", "CVC"):
        assert secret in bans[0]
    assert "code" not in bans[0]
