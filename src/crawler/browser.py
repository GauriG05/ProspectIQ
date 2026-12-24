
import logging
import re
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup
from playwright.async_api import Error as PlaywrightError
from playwright.async_api import TimeoutError as PlaywrightTimeoutError
from playwright.async_api import async_playwright
from tenacity import (
    before_sleep_log,
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

logger = logging.getLogger(__name__)

DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/128.0.0.0 Safari/537.36"
)

# Status codes that are genuinely transient and safe to retry.
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Permanent HTTP error statuses that must NOT be retried.
PERMANENT_STATUS_CODES = {400, 401, 403, 404, 405, 410, 451}

# Chromium error strings indicating permanent failures (e.g. DNS / bad URL).
PERMANENT_NETWORK_MARKERS = (
    "err_name_not_resolved",
    "err_invalid_url",
    "err_disallowed_url_scheme",
    "err_blocked_by_client",
    "err_cert_",
    "err_ssl_",
    "executable doesn't exist",
    "failed to launch",
)

# Chromium error strings indicating transient failures worth retrying.
TRANSIENT_NETWORK_MARKERS = (
    "err_connection_reset",
    "err_connection_refused",
    "err_connection_timed_out",
    "err_timed_out",
    "err_network_changed",
    "err_http2_protocol_error",
    "err_internet_disconnected",
    "err_connection_closed",
    "err_empty_response",
    "target closed",
)

# Heuristic patterns indicating anti-bot / JS challenge interstitial pages.
BOT_PROTECTION_PATTERNS = (
    re.compile(r"just a moment\.\.\.", re.IGNORECASE),
    re.compile(r"attention required!\s*\|\s*cloudflare", re.IGNORECASE),
    re.compile(r"checking your browser before accessing", re.IGNORECASE),
    re.compile(r"verify you are human", re.IGNORECASE),
    re.compile(r"enable javascript and cookies to continue", re.IGNORECASE),
    re.compile(r"access denied.*(?:cloudflare|akamai|perimeterx|incapsula)", re.IGNORECASE),
)


class CrawlerError(RuntimeError):
    """Base error raised by the browser crawler with structured metadata."""

    def __init__(
        self,
        message: str,
        url: str,
        status_code: int | None = None,
        reason: str = "crawl_error",
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.url = url
        self.status_code = status_code
        self.reason = reason
        self.retryable = retryable


class TransientCrawlError(CrawlerError):
    """Retryable crawler failure (timeouts, 429/5xx, transient network errors)."""

    def __init__(
        self,
        message: str,
        url: str,
        status_code: int | None = None,
        reason: str = "transient_error",
    ) -> None:
        super().__init__(
            message=message,
            url=url,
            status_code=status_code,
            reason=reason,
            retryable=True,
        )


class PermanentCrawlError(CrawlerError):
    """Non-retryable crawler failure (404, 403, DNS, bot block, launch failure)."""

    def __init__(
        self,
        message: str,
        url: str,
        status_code: int | None = None,
        reason: str = "permanent_error",
    ) -> None:
        super().__init__(
            message=message,
            url=url,
            status_code=status_code,
            reason=reason,
            retryable=False,
        )


def _is_bot_challenge(title: str, text: str, status_code: int | None) -> bool:
    """Detect common anti-bot challenge interstitials."""
    # Legitimate pages can mention "captcha" in docs; require short body or block status.
    if status_code not in (403, 503, 429) and len(text) > 1500:
        return False

    sample = f"{title} {text[:1000]}"
    return any(pattern.search(sample) for pattern in BOT_PROTECTION_PATTERNS)


def _classify_playwright_error(url: str, error: Exception) -> CrawlerError:
    """Classify Playwright/navigation exceptions into retryable or permanent."""
    message = str(error)
    lower = message.lower()

    if any(marker in lower for marker in PERMANENT_NETWORK_MARKERS):
        if "err_name_not_resolved" in lower:
            reason = "dns_failure"
        elif "executable doesn't exist" in lower or "failed to launch" in lower:
            reason = "browser_launch_failure"
        elif "err_cert_" in lower or "err_ssl_" in lower:
            reason = "ssl_error"
        else:
            reason = "permanent_navigation_error"

        return PermanentCrawlError(
            message=f"Permanent failure crawling {url} ({reason}): {message}",
            url=url,
            reason=reason,
        )

    if any(marker in lower for marker in TRANSIENT_NETWORK_MARKERS):
        return TransientCrawlError(
            message=f"Transient failure crawling {url}: {message}",
            url=url,
            reason="transient_network_error",
        )

    return PermanentCrawlError(
        message=f"Failed to crawl {url}: {message}",
        url=url,
        reason="navigation_error",
    )


def _validate_http_status(url: str, status_code: int | None) -> None:
    """Raise PermanentCrawlError or TransientCrawlError on failing HTTP status."""
    if status_code is None:
        return

    if status_code in RETRYABLE_STATUS_CODES:
        raise TransientCrawlError(
            message=f"HTTP {status_code} while crawling {url}",
            url=url,
            status_code=status_code,
            reason=f"http_{status_code}",
        )

    if status_code in PERMANENT_STATUS_CODES or status_code >= 400:
        reason = "forbidden" if status_code == 403 else f"http_{status_code}"
        raise PermanentCrawlError(
            message=f"HTTP {status_code} while crawling {url}",
            url=url,
            status_code=status_code,
            reason=reason,
        )


def _extract_links_and_text(html: str, final_url: str) -> tuple[str, str, list[str]]:
    """Parse HTML to extract title, visible text, and same-domain internal links."""
    soup = BeautifulSoup(html, "lxml")

    title = soup.title.get_text(strip=True) if soup.title else ""

    for element in soup(["script", "style", "noscript", "svg"]):
        element.decompose()

    text = soup.get_text(separator=" ", strip=True)

    base_domain = (urlparse(final_url).hostname or "").lower().removeprefix("www.")
    internal_links: set[str] = set()

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if not href or href.startswith(("#", "mailto:", "tel:", "javascript:")):
            continue

        absolute_url = urljoin(final_url, href)
        parsed_link = urlparse(absolute_url)

        if parsed_link.scheme not in ("http", "https"):
            continue

        link_domain = (parsed_link.hostname or "").lower().removeprefix("www.")
        if link_domain == base_domain:
            clean_url = parsed_link._replace(fragment="").geturl()
            internal_links.add(clean_url)

    return title, text, sorted(internal_links)


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    retry=retry_if_exception_type(TransientCrawlError),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
async def crawl_page(url: str, timeout: int = 30000) -> dict:
    """
    Open a webpage with Playwright and extract its title, visible text,
    HTML content, status code, and internal links.

    Retries ONLY transient failures (timeouts, HTTP 429/5xx, transient
    network errors) up to 3 times with exponential backoff. Permanent
    failures (invalid URL, DNS failure, HTTP 403/404, bot protection,
    browser launch errors) fail immediately.
    """
    parsed_url = urlparse(url.strip()) if isinstance(url, str) else None
    if (
        not parsed_url
        or parsed_url.scheme not in ("http", "https")
        or not parsed_url.netloc
    ):
        raise ValueError("Please provide a valid HTTP or HTTPS URL.")

    url = url.strip()

    try:
        async with async_playwright() as playwright:
            browser = None
            context = None
            page = None

            try:
                try:
                    browser = await playwright.chromium.launch(headless=True)
                except Exception as launch_error:
                    raise PermanentCrawlError(
                        message=f"Browser launch failed while crawling {url}: {launch_error}",
                        url=url,
                        reason="browser_launch_failure",
                    ) from launch_error

                context = await browser.new_context(
                    user_agent=DEFAULT_USER_AGENT,
                    viewport={"width": 1440, "height": 900},
                )
                page = await context.new_page()

                response = await page.goto(
                    url,
                    wait_until="domcontentloaded",
                    timeout=timeout,
                )

                status_code = response.status if response else None
                final_url = page.url

                # Wait briefly for JS-rendered pages if initial HTML looks sparse.
                html = await page.content()
                title, text, internal_links = _extract_links_and_text(html, final_url)

                if status_code is not None and status_code < 400 and len(text) < 120:
                    try:
                        await page.wait_for_load_state("networkidle", timeout=5000)
                        html = await page.content()
                        title, text, internal_links = _extract_links_and_text(
                            html, final_url
                        )
                    except PlaywrightTimeoutError:
                        logger.debug(
                            f"Networkidle wait timed out for JS page {url}; using available DOM."
                        )

                # Reject anti-bot challenge pages even if they returned HTTP 200.
                if _is_bot_challenge(title, text, status_code):
                    raise PermanentCrawlError(
                        message=f"Bot protection challenge detected at {url}",
                        url=url,
                        status_code=status_code,
                        reason="bot_protection_detected",
                    )

                # Validate HTTP response status strictly.
                _validate_http_status(url, status_code)

                return {
                    "requested_url": url,
                    "final_url": final_url,
                    "status_code": status_code,
                    "title": title,
                    "text": text,
                    "html": html,
                    "internal_links": internal_links,
                    "total_internal_links": len(internal_links),
                }

            finally:
                if page is not None:
                    try:
                        await page.close()
                    except Exception as close_err:
                        logger.debug(f"Error closing page for {url}: {close_err}")
                if context is not None:
                    try:
                        await context.close()
                    except Exception as close_err:
                        logger.debug(f"Error closing context for {url}: {close_err}")
                if browser is not None:
                    try:
                        await browser.close()
                    except Exception as close_err:
                        logger.debug(f"Error closing browser for {url}: {close_err}")

    except (CrawlerError, ValueError):
        raise

    except PlaywrightTimeoutError as error:
        raise TransientCrawlError(
            message=f"Navigation timed out for {url} after {timeout}ms",
            url=url,
            reason="timeout",
        ) from error

    except PlaywrightError as error:
        raise _classify_playwright_error(url, error) from error

    except Exception as error:
        raise _classify_playwright_error(url, error) from error
