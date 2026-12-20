# FORK-FILE foundation
"""Run one exact share of a test file, and record both the file's tests and the share.

The fork verifier may start one long test file as several pytest processes. Each
process collects the whole file, keeps the tests at positions I-1, I-1+N, ... of
the collected order and deselects the rest. Before any test runs it writes every
collected node ID and its own share to a receipt, and tags each kept test with its
node ID so the JUnit result names it. The verifier accepts the chunks of a file only
when all of them collected the same list and their results cover it exactly once.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from scripts.fork_verify import CHUNK_NODE_PROPERTY


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("fork verifier chunks")
    group.addoption(
        "--fork-chunk",
        default=None,
        help="I/N: keep every Nth collected test from the Ith",
    )
    group.addoption(
        "--fork-chunk-nodes",
        default=None,
        help="receipt path for the collected and kept node IDs",
    )


def share(value: str) -> tuple[int, int]:
    """Parse I/N with 1 <= I <= N and N >= 2."""
    index, separator, count = value.partition("/")
    if not (separator and index.isdigit() and count.isdigit()):
        raise pytest.UsageError(f"--fork-chunk expects I/N, got {value!r}")
    if not 1 <= int(index) <= int(count) or int(count) < 2:
        raise pytest.UsageError(
            f"--fork-chunk expects 1 <= I <= N and N >= 2, got {value!r}"
        )
    return int(index), int(count)


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(
    config: pytest.Config, items: list[pytest.Item]
) -> None:
    value: object = config.getoption("--fork-chunk")
    receipt: object = config.getoption("--fork-chunk-nodes")
    if value is None and receipt is None:
        return
    if not isinstance(value, str) or not isinstance(receipt, str):
        raise pytest.UsageError("--fork-chunk and --fork-chunk-nodes are used together")
    index, count = share(value)
    collected = [item.nodeid for item in items]
    kept = items[index - 1 :: count]
    deselected = [
        item for position, item in enumerate(items) if position % count != index - 1
    ]
    items[:] = kept
    if deselected:
        config.hook.pytest_deselected(items=deselected)
    for item in kept:
        item.user_properties.append((CHUNK_NODE_PROPERTY, item.nodeid))
    Path(receipt).write_text(
        json.dumps(
            {
                "chunk": [index, count],
                "collected": collected,
                "selected": [item.nodeid for item in kept],
            }
        ),
        encoding="utf-8",
    )
