import asyncio
from unittest.mock import AsyncMock, patch

from src.crawler.browser import PermanentCrawlError
from src.extraction.content_extractor import (
    clean_content,
    extract_multiple_pages,
    extract_public_emails,
)


def test_clean_content_removes_boilerplate_and_duplicates():
    html = """
    <html>
      <body>
        <header><p>Navigation banner text that should be removed completely.</p></header>
        <nav><p>Home Pricing Docs Login Register</p></nav>
        <main>
          <h1>Acme builds developer tools for API reliability.</h1>
          <p>Acme helps engineering teams monitor and test production APIs faster.</p>
          <p>Acme helps engineering teams monitor and test production APIs faster.</p>
          <p>Short</p>
        </main>
        <footer><p>Copyright Acme Inc. Contact hello@acme.com for enquiries.</p></footer>
        <script>console.log("ignore me completely");</script>
      </body>
    </html>
    """
    cleaned = clean_content(html)

    assert "Acme builds developer tools for API reliability." in cleaned
    assert cleaned.count("monitor and test production APIs faster") == 1
    assert "Navigation banner text" not in cleaned
    assert "ignore me completely" not in cleaned
    assert "Short" not in cleaned


def test_clean_content_empty_and_missing_body():
    assert clean_content("") == ""
    assert clean_content("   ") == ""
    assert clean_content("<html><head><title>No Body</title></head></html>") == ""


def test_extract_public_emails_captures_mailto_and_footer():
    html = """
    <html><body>
      <a href="mailto:sales@acme.com?subject=Demo">Email Sales</a>
      <a href="mailto:bad@example.com">Fake</a>
      <footer>Reach us at support@acme.com or logo@2x.png</footer>
    </body></html>
    """
    emails = extract_public_emails(html)
    assert "sales@acme.com" in emails
    assert "support@acme.com" in emails
    assert "bad@example.com" not in emails
    assert "logo@2x.png" not in emails


def test_extract_multiple_pages_handles_partial_failures():
    async def fake_extract(url: str):
        if "missing" in url:
            raise PermanentCrawlError(
                message="HTTP 404 while crawling",
                url=url,
                status_code=404,
                reason="http_404",
            )
        return {
            "source_url": url,
            "title": "Acme",
            "content": "Acme builds cloud APIs for developers.",
            "emails": [],
            "character_count": 37,
            "status_code": 200,
        }

    with patch("src.extraction.content_extractor.extract_page_content", side_effect=fake_extract):
        result = asyncio.run(
            extract_multiple_pages(
                urls=[
                    "https://acme.com/",
                    "https://acme.com/missing",
                    "https://acme.com/about",
                    "https://acme.com/about",  # duplicate
                ],
                max_pages=5,
            )
        )

    assert result["total_pages_attempted"] == 3
    assert result["successful_pages"] == 2
    assert result["failed_pages"] == 1
    assert result["errors"][0]["status_code"] == 404
    assert result["errors"][0]["reason"] == "http_404"
