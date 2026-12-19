# FORK-FILE completion-batch-steering
"""A user row of background results that joined a running turn (``gateway.completion_steering``).

The row carries a machine display kind (the card the queued turn would have shown), so a reader that takes the newest
machine-typed user row for the turn's own input (a notification turn's quiet empty exit, the compaction in-flight
scan and anchor, a crash-left reply) would mistake it for the turn's task. This mark names it, and those readers skip
it: the row the turn answers is the one before it. It rides ``display_metadata``, so it is stored with the row, comes
back on replay and never reaches a provider. Standard library only.
"""

from __future__ import annotations

from typing import Any

JOINED_RUNNING_TURN = "joined_running_turn"


def joined_running_turn(message: Any) -> bool:
    """*message* is a results row a running turn took at a tool boundary, not the input of a turn."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return False
    metadata = message.get("display_metadata")
    return isinstance(metadata, dict) and metadata.get(JOINED_RUNNING_TURN) is True
