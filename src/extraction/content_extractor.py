
import re
from bs4 import BeautifulSoup

from src.crawler.browser import CrawlerError, crawl_page
from src.utils.logger import get_logger


logger = get_logger("ProspectIQ.Extraction")

# Elements that usually contain irrelevant website content
UNWANTED_SELECTORS = [
    "script",
    "style",
    "noscript",
    "svg",
    "nav",
    "footer",
    "header",
    "aside",
    "form",
    "[role='navigation']",
    "[role='contentinfo']",
    "[aria-hidden='true']",
]

EMAIL_REGEX = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

IGNORED_EMAIL_DOMAINS = {
    "example.com",
    "example.org",
    "example.net",
    "sentry.io",
    "wixpress.com",
    "yourdomain.com",
    "domain.com",
}

IGNORED_EMAIL_EXTENSIONS = (
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".css",
    ".js",
)


def extract_public_emails(html: str) -> list[str]:
    """
    Extract publicly displayed email addresses from raw HTML (including
    footer/header mailto links) before boilerplate stripping.
    """
    if not html:
        return []

    soup = BeautifulSoup(html, "lxml")
    found: list[str] = []
    seen: set[str] = set()

    def _add(raw_email: str) -> None:
        email = raw_email.strip().lower().strip(".,;:()<>[]\"'")
        if not email or "@" not in email or email in seen:
            return
        if any(email.endswith(ext) for ext in IGNORED_EMAIL_EXTENSIONS):
            return
        local_part, _, domain_part = email.partition("@")
        if not local_part or not domain_part or "." not in domain_part or domain_part in IGNORED_EMAIL_DOMAINS:
            return
        if re.match(r"^\+?[\d][\d\-().]{3,}[a-z]", local_part):
            return
        seen.add(email)
        found.append(email)

    for anchor in soup.find_all("a", href=True):
        href = anchor["href"].strip()
        if href.lower().startswith("mailto:"):
            address = href[7:].split("?", 1)[0]
            for match in EMAIL_REGEX.findall(address):
                _add(match)

    # Also capture emails visible in footer text since footers are stripped later.
    for footer in soup.find_all("footer"):
        footer_text = footer.get_text(" ", strip=True)
        for match in EMAIL_REGEX.findall(footer_text):
            _add(match)

    return found


def clean_content(html: str) -> str:
    """
    Remove unnecessary HTML elements and extract clean text.
    """
    if not html or not html.strip():
        return ""

    soup = BeautifulSoup(html, "lxml")

    # Remove unwanted elements
    for selector in UNWANTED_SELECTORS:
        for element in soup.select(selector):
            element.decompose()

    # Prefer the main content area when available
    main_content = soup.find("main") or soup.find("article") or soup.body

    if not main_content:
        return ""

    # Extract text from meaningful content elements
    content_elements = main_content.find_all(["h1", "h2", "h3", "p", "li"])

    cleaned_blocks: list[str] = []
    seen_blocks: set[str] = set()

    for element in content_elements:
        text = element.get_text(" ", strip=True)
        text = re.sub(r"\s+", " ", text).strip()

        if len(text) < 25:
            continue

        normalized = text.lower()
        if normalized in seen_blocks:
            continue

        seen_blocks.add(normalized)
        cleaned_blocks.append(text)

    return "\n".join(cleaned_blocks)


async def extract_page_content(url: str) -> dict:
    """
    Crawl one webpage and extract cleaned content and public mailto/footer emails.
    """
    page_data = await crawl_page(url)

    html = page_data.get("html", "")
    cleaned_text = clean_content(html)
    public_emails = extract_public_emails(html)

    return {
        "source_url": page_data["final_url"],
        "title": page_data["title"],
        "content": cleaned_text,
        "emails": public_emails,
        "character_count": len(cleaned_text),
        "status_code": page_data["status_code"],
    }


async def extract_multiple_pages(
    urls: list[str],
    max_pages: int = 10,
) -> dict:
    """
    Extract content from multiple relevant URLs without stopping on failures.
    """
    extracted_pages: list[dict] = []
    failed_pages: list[dict] = []

    # Filter blanks, remove duplicates, and respect max_pages limit.
    cleaned_urls = [u.strip() for u in urls if isinstance(u, str) and u.strip()]
    unique_urls = list(dict.fromkeys(cleaned_urls))[:max_pages]

    for url in unique_urls:
        try:
            page_data = await extract_page_content(url)
            extracted_pages.append(page_data)
            logger.info(
                f"Extracted page ({page_data['status_code']}): {url} "
                f"({page_data['character_count']} chars)"
            )

        except CrawlerError as error:
            failed_pages.append({
                "url": url,
                "status_code": error.status_code,
                "reason": error.reason,
                "error": str(error),
            })
            logger.warning(f"Failed page {url} [{error.reason}]: {error}")

        except Exception as error:
            failed_pages.append({
                "url": url,
                "status_code": None,
                "reason": "extraction_error",
                "error": str(error),
            })
            logger.warning(f"Failed page {url}: {error}")

    return {
        "total_pages_attempted": len(unique_urls),
        "successful_pages": len(extracted_pages),
        "failed_pages": len(failed_pages),
        "pages": extracted_pages,
        "errors": failed_pages,
    }
