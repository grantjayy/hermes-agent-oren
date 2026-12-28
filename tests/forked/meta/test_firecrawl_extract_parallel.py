# FORK-FILE firecrawl-extract-parallel
"""One web_extract call loads up to four Firecrawl pages at the same time and answers in the order of the URLs."""

import asyncio
import threading

import pytest

from plugins.web.firecrawl import provider as firecrawl
from tools.context import set_interrupt

WAIT_S = 30


@pytest.fixture
def extract(monkeypatch):
    monkeypatch.setattr(firecrawl, "check_website_access", lambda url: None)
    monkeypatch.setattr(firecrawl, "is_safe_url", lambda url: True)
    monkeypatch.setattr(firecrawl, "_use_keyless_ring", lambda kind: False)

    def run(scrape, urls):
        client = type("Client", (), {"scrape": lambda self, *, url, **options: scrape(url)})()
        monkeypatch.setattr(firecrawl, "_get_firecrawl_client", lambda kind=None: client)
        return asyncio.run(firecrawl.FirecrawlWebSearchProvider().extract(urls, format="markdown"))
    return run


def _page(url):
    return {"markdown": f"page {url}", "metadata": {"title": url, "url": url}}


def test_four_pages_load_together_and_keep_the_order_of_the_urls(extract):
    together, lock = threading.Barrier(4), threading.Lock()
    loading, peak = [0], [0]

    def scrape(url):
        with lock:
            loading[0] += 1
            peak[0] = max(peak[0], loading[0])
        together.wait(WAIT_S)
        with lock:
            loading[0] -= 1
        if url.endswith("/2"):
            raise RuntimeError("page 2 is down")
        return _page(url)

    urls = [f"https://site.example/{n}" for n in range(8)]
    results = extract(scrape, urls)
    assert [r["url"] for r in results] == urls and peak == [4]
    assert "page 2 is down" in results[2]["error"]
    assert [r["content"] for r in results if not r.get("error")] == [f"page {u}" for u in urls if not u.endswith("/2")]


def test_a_stop_starts_no_further_page(extract):
    tool_thread, started = threading.get_ident(), []
    together = threading.Barrier(4)

    def scrape(url):
        started.append(url)
        together.wait(WAIT_S)
        set_interrupt(True, tool_thread)
        return _page(url)

    try:
        results = extract(scrape, [f"https://site.example/{n}" for n in range(9)])
    finally:
        set_interrupt(False, tool_thread)
    assert len(started) == 4 and [r.get("error") for r in results[4:]] == ["Interrupted"] * 5
