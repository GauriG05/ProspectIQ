import asyncio

from src.crawler.adaptive_crawler import (
    detect_information_gaps,
    run_adaptive_crawl,
    select_next_url,
)
from src.crawler.browser import PermanentCrawlError


def test_detect_information_gaps():
    thin_pages = [{"content": "Short intro text."}]
    gaps = detect_information_gaps(thin_pages, discovered_emails=[])
    assert set(gaps) == {"overview", "product", "leadership", "contact"}

    complete_pages = [
        {
            "content": (
                "Acme provides enterprise cloud API monitoring and developer automation tools. " * 20
                + "Jane Doe is the CEO and Co-founder. Reach us at hello@acme.com."
            )
        }
    ]
    assert detect_information_gaps(complete_pages, discovered_emails=["hello@acme.com"]) == []


def test_select_next_url_prioritizes_active_gap():
    candidates = [
        ("https://acme.com/product", 1),
        ("https://acme.com/leadership", 1),
        ("https://acme.com/contact", 1),
        ("https://other.com/leadership", 1),
    ]
    # Missing leadership -> picks /leadership over /product and ignores external domain
    pick = select_next_url(
        candidates=candidates,
        gaps=["leadership"],
        base_domain="https://acme.com",
        visited_keys=set(),
    )
    assert pick is not None
    assert pick[0] == "https://acme.com/leadership"
    assert pick[2] == "leadership"

    # Missing contact -> picks /contact
    pick_contact = select_next_url(
        candidates=candidates,
        gaps=["contact"],
        base_domain="https://acme.com",
        visited_keys=set(),
    )
    assert pick_contact is not None
    assert pick_contact[0] == "https://acme.com/contact"
    assert pick_contact[2] == "contact"


def test_adaptive_crawl_stops_early_when_information_complete():
    rich_html = (
        "<html><head><title>Acme</title></head><body><main><p>"
        + ("Acme builds an enterprise API platform for software engineering teams. " * 20)
        + "Jane Doe is CEO and Co-founder of Acme. Contact info@acme.com."
        + "</p></main></body></html>"
    )
    homepage = {
        "final_url": "https://acme.com/",
        "title": "Acme",
        "html": rich_html,
        "status_code": 200,
        "internal_links": ["https://acme.com/team", "https://acme.com/contact"],
    }

    called = []

    async def fake_crawl(url: str):
        called.append(url)
        return homepage

    result = asyncio.run(run_adaptive_crawl(homepage, max_pages=5, crawl_fn=fake_crawl))
    assert called == []
    assert result["total_pages_attempted"] == 1
    assert result["agent_trace"]["stop_reason"] == "required_information_complete"


def test_adaptive_crawl_respects_max_pages_duplicates_and_failures():
    homepage = {
        "final_url": "https://acme.com/",
        "title": "Acme",
        "html": "<html><body><main><p>Welcome to Acme.</p></main></body></html>",
        "status_code": 200,
        "internal_links": [
            "https://acme.com/team",
            "https://acme.com/team/",  # duplicate
            "https://acme.com/contact",
            "https://acme.com/about",
        ],
    }

    crawled: list[str] = []

    async def fake_crawl(url: str):
        crawled.append(url)
        if url.endswith("/team"):
            raise PermanentCrawlError("404", url=url, status_code=404, reason="http_404")
        return {
            "final_url": url,
            "title": "Page",
            "html": "<html><body><main><p>Acme subpage without emails or leaders.</p></main></body></html>",
            "status_code": 200,
            "internal_links": ["https://acme.com/products"],
        }

    result = asyncio.run(
        run_adaptive_crawl(homepage, max_pages=3, max_depth=2, crawl_fn=fake_crawl)
    )
    assert result["total_pages_attempted"] == 3
    assert result["failed_pages"] == 1
    assert len(crawled) == len(set(crawled))
    assert result["agent_trace"]["stop_reason"] == "max_pages_reached"
    assert len(result["agent_trace"]["decisions"]) == 3


def test_adaptive_crawl_respects_time_budget():
    homepage = {
        "final_url": "https://acme.com/",
        "title": "Acme",
        "html": "<html><body><main><p>Short.</p></main></body></html>",
        "status_code": 200,
        "internal_links": ["https://acme.com/team"],
    }

    ticks = iter([0.0, 100.0, 101.0])

    async def fake_crawl(url: str):
        raise AssertionError("Should not crawl once time budget is exhausted")

    result = asyncio.run(
        run_adaptive_crawl(
            homepage,
            max_pages=5,
            time_budget_seconds=10.0,
            crawl_fn=fake_crawl,
            clock_fn=lambda: next(ticks),
        )
    )
    assert result["agent_trace"]["stop_reason"] == "time_budget_exhausted"
    assert result["total_pages_attempted"] == 1
