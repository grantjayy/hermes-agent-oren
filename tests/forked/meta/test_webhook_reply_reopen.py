# FORK-FILE webhook-reply-reopen
"""A person's reply to a completed webhook session continues that session."""
import asyncio
import hashlib
import hmac
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

SECRET = "owned-hook-secret"


@pytest.mark.parametrize("scenario", ["live", "late_close", "restart", "other_end"])
def test_reply_to_a_completed_webhook(tmp_path, scenario):
    result = subprocess.run(
        [sys.executable, __file__, scenario], env=dict(os.environ, HERMES_HOME=str(tmp_path)),
        capture_output=True, text=True, timeout=120, check=False)
    assert result.returncode == 0, result.stdout + result.stderr


async def start(instance):
    from gateway.config import Platform, PlatformConfig
    from gateway.platforms.webhook import WebhookAdapter
    from gateway.run import GatewayRunner
    from gateway.session_authority import initialize_session_authority
    runner = GatewayRunner()
    authority = await initialize_session_authority(runner, profile_id="default", instance_id=instance)
    adapter = WebhookAdapter(PlatformConfig(enabled=True, extra={
        "host": "127.0.0.1", "port": 0, "secret": SECRET,
        "routes": {"fixture": {"prompt": "{text}", "deliver": "log"}}}))
    adapter.gateway_runner = runner
    runner.adapters[Platform.WEBHOOK] = adapter
    runner._wire_adapter_handlers(adapter)
    assert await adapter.connect()
    return authority, adapter


async def deliver(adapter, text):
    import aiohttp
    port = next(iter(adapter._runner.sites))._server.sockets[0].getsockname()[1]
    body = json.dumps({"text": text}).encode()
    signature = "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()
    async with aiohttp.ClientSession() as client:
        response = await client.post(f"http://127.0.0.1:{port}/webhooks/fixture", data=body, headers={
            "X-GitHub-Event": "push", "X-Hub-Signature-256": signature})
        assert response.status in (200, 202), await response.text()


async def reply(authority, session_id, text):
    from gateway.session_contract import SessionActor, SessionRef, Submission
    actor = SessionActor("person", authority.profile_id, frozenset({"session:submit"}), "viewer")
    await authority.submit(actor, Submission(
        request_id=text, ref=SessionRef(authority.profile_id, session_id), payload={"text": text}, intent="queue"))


async def probe(peer, scenario):
    from tests.fixtures.storage_holder import raw_holder
    from tests.waiting import async_wait_until

    authority, adapter = await start("first")

    def rows(query, *params):
        return [dict(row) for row in raw_holder(authority.persistence)._read_all(query, params)]

    def sessions():
        return {row["id"]: row["end_reason"] for row in rows("SELECT id, end_reason FROM sessions")}

    async def settled(count):
        await async_wait_until(
            lambda: [row["status"] for row in rows("SELECT status FROM session_admissions")] == ["terminal"] * count
            and not adapter._background_tasks, timeout=30, what=f"{count} settled admissions")

    def texts(request):
        return json.dumps([message for message in request["messages"] if message["role"] != "system"])

    try:
        if scenario == "late_close":
            # The reply is already queued when the report's run ends and its close is due.
            await deliver(adapter, "BLOCK_FIFO report one")
            assert await asyncio.to_thread(peer.blocked.wait, 20)
            (report,) = sessions()
            await reply(authority, report, "yes please")
            peer.release.set()
            await settled(2)
        else:
            await deliver(adapter, "report one")
            await settled(1)
            (report,) = sessions()
            assert sessions() == {report: "webhook_complete"}
            if scenario == "other_end":
                authority.persistence.sessions.reopen(report)
                authority.persistence.sessions.end(report, "session_reset")
            if scenario == "restart":
                await adapter.disconnect()
                authority, adapter = await start("second")
            await reply(authority, report, "yes please")
            await settled(2)

        if scenario == "other_end":
            assert sessions()[report] == "session_reset"
            assert "report one" not in texts(peer.requests[-1])
            return
        assert sessions() == {report: None}
        assert "report one" in texts(peer.requests[-1]) and "yes please" in texts(peer.requests[-1])

        # The next report is separate and closes by itself; the answered one keeps its history.
        await deliver(adapter, "report two")
        await settled(3)
        after = sessions()
        assert after.pop(report) is None
        assert list(after.values()) == ["webhook_complete"]
        assert "report one" not in texts(peer.requests[-1])

        # A provider's repeat of a closed delivery neither runs nor reopens it.
        await deliver(adapter, "report two")
        await settled(3)
        assert sessions() == {report: None, **after}
        await reply(authority, report, "and again")
        await settled(4)
        assert sessions() == {report: None, **after}
        assert "yes please" in texts(peer.requests[-1]) and len(peer.requests) == 4
    finally:
        peer.release.set()
        await adapter.disconnect()


def main(scenario):
    from http.server import ThreadingHTTPServer
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root), str(root / "tests/gateway/fixtures")]
    from shared_authority_peer import ModelPeer
    peer = ThreadingHTTPServer(("127.0.0.1", 0), ModelPeer)
    peer.requests, peer.metadata_requests = [], []
    peer.blocked, peer.release = threading.Event(), threading.Event()
    threading.Thread(target=peer.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{peer.server_port}/v1"
    os.environ.update(OPENAI_API_KEY="loopback-only", OPENAI_BASE_URL=url)
    Path(os.environ["HERMES_HOME"], "config.yaml").write_text(json.dumps({
        "model": {"default": "local-wire-stub", "provider": "custom", "base_url": url},
        "streaming": {"enabled": False}, "auxiliary": {"title_generation": {"enabled": False}}}))
    try:
        asyncio.run(probe(peer, scenario))
    finally:
        peer.shutdown()
        peer.server_close()


if __name__ == "__main__":
    import traceback
    status = 0
    try:
        main(sys.argv[1])
    except BaseException:
        traceback.print_exc()
        status = 1
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(status)
