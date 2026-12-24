import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError

from src.crawler.browser import (
    PermanentCrawlError,
    TransientCrawlError,
    _is_bot_challenge,
    crawl_page,
)


def _make_mock_playwright(
    status: int = 200,
    html: str = "<html><head><title>Acme</title></head><body><main><p>" + ("A" * 200) + "</p><a href='/about'>About</a><a href='https://other.com/x'>Ext</a></main></body></html>",
    url: str = "https://acme.com/",
    goto_side_effect=None,
    launch_side_effect=None,
):
    page = AsyncMock()
    response = MagicMock()
    response.status = status
    page.url = url
    page.content = AsyncMock(return_value=html)
    page.wait_for_load_state = AsyncMock()
    if goto_side_effect is not None:
        page.goto = AsyncMock(side_effect=goto_side_effect)
    else:
        page.goto = AsyncMock(return_value=response)

    context = AsyncMock()
    context.new_page = AsyncMock(return_value=page)

    browser = AsyncMock()
    browser.new_context = AsyncMock(return_value=context)

    chromium = AsyncMock()
    if launch_side_effect is not None:
        chromium.launch = AsyncMock(side_effect=launch_side_effect)
    else:
        chromium.launch = AsyncMock(return_value=browser)

    pw_instance = MagicMock()
    pw_instance.chromium = chromium

    cm = AsyncMock()
    cm.__aenter__ = AsyncMock(return_value=pw_instance)
    cm.__aexit__ = AsyncMock(return_value=False)

    return cm, browser, context, page


def test_crawl_page_invalid_urls():
    for bad_url in ["", "not-a-url", "ftp://acme.com", "https://"]:
        with pytest.raises(ValueError):
            asyncio.run(crawl_page(bad_url))


def test_crawl_page_valid_url_extracts_internal_links_and_closes():
    cm, browser, context, page = _make_mock_playwright()

    with patch("src.crawler.browser.async_playwright", return_value=cm):
        result = asyncio.run(crawl_page("https://acme.com/"))

    assert result["status_code"] == 200
    assert result["title"] == "Acme"
    assert "https://acme.com/about" in result["internal_links"]
    assert all("other.com" not in link for link in result["internal_links"])
    assert result["total_internal_links"] == 1
    page.close.assert_awaited_once()
    context.close.assert_awaited_once()
    browser.close.assert_awaited_once()


def test_crawl_page_http_404_not_retried():
    cm, browser, _, _ = _make_mock_playwright(status=404, html="<html><title>404 Not Found</title><body>missing</body></html>")

    with patch("src.crawler.browser.async_playwright", return_value=cm):
        with pytest.raises(PermanentCrawlError) as exc_info:
            asyncio.run(crawl_page("https://acme.com/missing"))

    assert exc_info.value.status_code == 404
    assert exc_info.value.retryable is False
    # Must only run once — never retry permanent 404
    assert cm.__aenter__.await_count == 1
    browser.close.assert_awaited_once()


def test_crawl_page_http_403_not_retried():
    cm, _, _, _ = _make_mock_playwright(status=403, html="<html><title>Forbidden</title><body>Access denied</body></html>")

    with patch("src.crawler.browser.async_playwright", return_value=cm):
        with pytest.raises(PermanentCrawlError) as exc_info:
            asyncio.run(crawl_page("https://acme.com/private"))

    assert exc_info.value.status_code == 403
    assert exc_info.value.reason == "forbidden"
    assert cm.__aenter__.await_count == 1


def test_crawl_page_retries_transient_503_then_succeeds():
    cm_503, _, _, _ = _make_mock_playwright(status=503, html="<html><body>Service Unavailable</body></html>")
    cm_200, _, _, _ = _make_mock_playwright(status=200)

    with patch("src.crawler.browser.async_playwright", side_effect=[cm_503, cm_200]), \
         patch("tenacity.nap.time.sleep", return_value=None):
        result = asyncio.run(crawl_page("https://acme.com/"))

    assert result["status_code"] == 200
    assert cm_503.__aenter__.await_count == 1
    assert cm_200.__aenter__.await_count == 1


def test_crawl_page_retries_timeout_and_raises_after_limit():
    cm, _, _, _ = _make_mock_playwright(goto_side_effect=PlaywrightTimeoutError("Timed out"))

    with patch("src.crawler.browser.async_playwright", return_value=cm):
        with pytest.raises(TransientCrawlError) as exc_info:
            asyncio.run(crawl_page("https://acme.com/slow", timeout=100))

    assert exc_info.value.reason == "timeout"
    assert exc_info.value.retryable is True
    assert cm.__aenter__.await_count == 3


def test_crawl_page_dns_failure_not_retried():
    cm, _, _, _ = _make_mock_playwright(
        goto_side_effect=PlaywrightError("net::ERR_NAME_NOT_RESOLVED at https://bad.invalid")
    )

    with patch("src.crawler.browser.async_playwright", return_value=cm):
        with pytest.raises(PermanentCrawlError) as exc_info:
            asyncio.run(crawl_page("https://bad.invalid"))

    assert exc_info.value.reason == "dns_failure"
    assert cm.__aenter__.await_count == 1


def test_crawl_page_browser_launch_failure_not_retried():
    cm, _, _, _ = _make_mock_playwright(
        launch_side_effect=RuntimeError("Executable doesn't exist")
    )

    with patch("src.crawler.browser.async_playwright", return_value=cm):
        with pytest.raises(PermanentCrawlError) as exc_info:
            asyncio.run(crawl_page("https://acme.com/"))

    assert exc_info.value.reason == "browser_launch_failure"
    assert cm.__aenter__.await_count == 1


def test_crawl_page_detects_bot_challenge():
    challenge_html = "<html><title>Just a moment...</title><body>Checking your browser before accessing acme.com</body></html>"
    assert _is_bot_challenge("Just a moment...", "Checking your browser before accessing acme.com", 200)

    cm, _, _, _ = _make_mock_playwright(status=200, html=challenge_html)
    with patch("src.crawler.browser.async_playwright", return_value=cm):
        with pytest.raises(PermanentCrawlError) as exc_info:
            asyncio.run(crawl_page("https://acme.com/"))

    assert exc_info.value.reason == "bot_protection_detected"
    assert cm.__aenter__.await_count == 1


def test_crawl_page_js_sparse_content_waits_networkidle():
    sparse_html = "<html><title>App</title><body><div id='root'>Loading</div></body></html>"
    rendered_html = "<html><title>App</title><body><main><p>" + ("Voice AI platform " * 15) + "</p></main></body></html>"

    cm, _, _, page = _make_mock_playwright(status=200, html=sparse_html)
    page.content = AsyncMock(side_effect=[sparse_html, rendered_html])

    with patch("src.crawler.browser.async_playwright", return_value=cm):
        result = asyncio.run(crawl_page("https://acme.com/"))

    page.wait_for_load_state.assert_awaited_once_with("networkidle", timeout=5000)
    assert "Voice AI platform" in result["text"]
