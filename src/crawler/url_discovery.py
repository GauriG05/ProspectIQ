
import logging
import re
import xml.etree.ElementTree as ET
from typing import Optional
from urllib.parse import parse_qsl, urlencode, unquote, urlparse, urlunparse
from urllib.robotparser import RobotFileParser

import httpx


logger = logging.getLogger(__name__)

# Pages that are useful for company intelligence
URL_KEYWORDS: dict[str, int] = {
    "about": 10,
    "about-us": 10,
    "company": 9,
    "our-story": 9,
    "who-we-are": 9,
    "team": 10,
    "leadership": 10,
    "management": 9,
    "executives": 9,
    "founders": 10,
    "contact": 10,
    "contact-us": 10,
    "people": 8,
    "mission": 8,
    "story": 7,
    "product": 6,
    "products": 6,
    "platform": 6,
    "solutions": 6,
    "enterprise": 6,
    "customers": 5,
    "press": 5,
    "newsroom": 5,
    "investors": 5,
    "security": 4,
    "careers": 3,
}

# Pages that usually do not contain useful company intelligence
EXCLUDED_KEYWORDS: set[str] = {
    "login",
    "signin",
    "sign-in",
    "signup",
    "sign-up",
    "register",
    "auth",
    "oauth",
    "sso",
    "cart",
    "checkout",
    "pricing",
    "docs",
    "doc",
    "documentation",
    "api-reference",
    "reference",
    "sdk",
    "changelog",
    "blog",
    "posts",
    "articles",
    "category",
    "categories",
    "tag",
    "tags",
    "search",
    "privacy",
    "privacy-policy",
    "terms",
    "terms-of-service",
    "terms-and-conditions",
    "tos",
    "cookie",
    "cookies",
    "cookie-policy",
    "legal",
    "gdpr",
    "dpa",
    "subprocessors",
    "status",
    "forum",
    "community",
    "events",
    "webinars",
    "archive",
    "archives",
}

IGNORED_FILE_EXTENSIONS = (
    ".pdf",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".webp",
    ".ico",
    ".css",
    ".js",
    ".json",
    ".xml",
    ".zip",
    ".tar",
    ".gz",
    ".mp4",
    ".mp3",
    ".woff",
    ".woff2",
)

TRACKING_QUERY_PARAMS = {
    "fbclid",
    "gclid",
    "msclkid",
    "mc_eid",
    "mc_cid",
    "ref",
    "ref_src",
    "source",
}

YEAR_SEGMENT_PATTERN = re.compile(r"^(?:19|20)\d{2}$")

ROBOTS_HEADERS = {
    "User-Agent": "ProspectIQBot/1.0 (+company-intelligence-agent)",
}


def _extract_host(url_or_domain: str) -> str:
    """Return normalized hostname without leading 'www.'."""
    raw = url_or_domain.strip().lower()
    if not raw:
        return ""
    if raw.startswith(("http://", "https://")):
        host = urlparse(raw).hostname or ""
    else:
        host = urlparse(f"https://{raw}").hostname or ""
    return host.removeprefix("www.")


def is_same_domain(url: str, base_domain: str) -> bool:
    """Return True if url belongs to the same domain as base_domain."""
    target_host = _extract_host(url)
    base_host = _extract_host(base_domain)
    if not target_host or not base_host:
        return False
    return target_host == base_host


def canonicalize_url(url: str) -> str:
    """
    Normalize a URL for deduplication:
    - Lowercase scheme and host
    - Remove fragments
    - Drop common tracking query parameters (utm_*, fbclid, etc.)
    - Collapse duplicate path slashes and strip trailing slash
    """
    raw = url.strip()
    if not raw:
        return ""

    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return ""

    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = re.sub(r"/{2,}", "/", parsed.path or "/")
    if path != "/":
        path = path.rstrip("/")

    filtered_params = [
        (k, v)
        for k, v in parse_qsl(parsed.query, keep_blank_values=False)
        if not k.lower().startswith("utm_") and k.lower() not in TRACKING_QUERY_PARAMS
    ]
    filtered_params.sort()
    query = urlencode(filtered_params)

    return urlunparse((scheme, netloc, path, "", query, ""))


def _is_asset_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in IGNORED_FILE_EXTENSIONS)


def fetch_robots_rules(
    base_url: str,
    timeout: float = 5.0,
) -> dict:
    """
    Fetch and parse robots.txt for the target site.

    Returns:
    {
        "fetched": bool,
        "parser": Optional[RobotFileParser],
        "sitemaps": list[str],
    }
    Fails gracefully if robots.txt is missing, blocked, or unreachable.
    """
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"fetched": False, "parser": None, "sitemaps": []}

    robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
    sitemaps: list[str] = []

    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers=ROBOTS_HEADERS,
        ) as client:
            response = client.get(robots_url)

        if response.status_code != 200 or not response.text.strip():
            return {"fetched": False, "parser": None, "sitemaps": []}

        lines = response.text.splitlines()
        for line in lines:
            stripped = line.strip()
            if stripped.lower().startswith("sitemap:"):
                sitemap_url = stripped.split(":", 1)[1].strip()
                if sitemap_url.startswith(("http://", "https://")):
                    sitemaps.append(sitemap_url)

        parser = RobotFileParser()
        parser.set_url(robots_url)
        parser.parse(lines)

        logger.info(
            f"Parsed robots.txt from {robots_url} ({len(sitemaps)} sitemap entries)."
        )
        return {
            "fetched": True,
            "parser": parser,
            "sitemaps": list(dict.fromkeys(sitemaps)),
        }

    except Exception as error:
        logger.debug(f"Could not fetch robots.txt at {robots_url}: {error}")
        return {"fetched": False, "parser": None, "sitemaps": []}


def is_url_allowed_by_robots(
    url: str,
    robot_parser: Optional[RobotFileParser],
    user_agent: str = "*",
) -> bool:
    """Return True if robots.txt allows fetching url (or if no parser exists)."""
    if robot_parser is None:
        return True
    try:
        return bool(robot_parser.can_fetch(user_agent, url))
    except Exception:
        return True


def _parse_sitemap_xml(xml_text: str) -> tuple[list[str], list[str]]:
    """
    Parse a sitemap XML string.
    Returns (page_urls, child_sitemap_urls).
    """
    page_urls: list[str] = []
    child_sitemaps: list[str] = []

    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return page_urls, child_sitemaps

    root_tag = root.tag.lower().split("}")[-1]

    for elem in root.iter():
        tag = elem.tag.lower().split("}")[-1]
        if tag == "loc" and elem.text:
            loc = elem.text.strip()
            if not loc.startswith(("http://", "https://")):
                continue
            if root_tag == "sitemapindex":
                child_sitemaps.append(loc)
            else:
                page_urls.append(loc)

    return page_urls, child_sitemaps


def discover_sitemap_urls(
    base_url: str,
    sitemap_urls: Optional[list[str]] = None,
    max_sitemaps: int = 3,
    max_urls: int = 200,
    timeout: float = 5.0,
) -> list[str]:
    """
    Discover same-domain candidate URLs from sitemap.xml (or robots.txt sitemaps).

    Keeps requests strictly bounded and fails gracefully on errors.
    """
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return []

    origin = f"{parsed.scheme}://{parsed.netloc}"
    queue = list(sitemap_urls) if sitemap_urls else []
    default_sitemap = f"{origin}/sitemap.xml"
    if default_sitemap not in queue:
        queue.append(default_sitemap)

    visited_sitemaps: set[str] = set()
    discovered: list[str] = []
    seen_pages: set[str] = set()

    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers=ROBOTS_HEADERS,
        ) as client:
            while queue and len(visited_sitemaps) < max_sitemaps and len(discovered) < max_urls:
                sitemap_url = queue.pop(0)
                if sitemap_url in visited_sitemaps:
                    continue
                if not is_same_domain(sitemap_url, base_url):
                    continue
                visited_sitemaps.add(sitemap_url)

                try:
                    response = client.get(sitemap_url)
                    if response.status_code != 200 or not response.text.strip():
                        continue

                    page_urls, child_sitemaps = _parse_sitemap_xml(response.text)

                    for child in child_sitemaps:
                        if child not in visited_sitemaps and is_same_domain(child, base_url):
                            queue.append(child)

                    for page_url in page_urls:
                        if len(discovered) >= max_urls:
                            break
                        if not is_same_domain(page_url, base_url):
                            continue
                        canonical = canonicalize_url(page_url)
                        if not canonical or canonical in seen_pages or _is_asset_url(canonical):
                            continue
                        seen_pages.add(canonical)
                        discovered.append(canonical)

                except Exception as error:
                    logger.debug(f"Could not process sitemap {sitemap_url}: {error}")

    except Exception as error:
        logger.debug(f"Sitemap discovery failed for {base_url}: {error}")

    logger.info(
        f"Discovered {len(discovered)} sitemap URLs across "
        f"{len(visited_sitemaps)} sitemap(s) for {origin}."
    )
    return discovered


def calculate_url_score(url: str) -> dict:
    """
    Calculate how relevant a URL is for company intelligence.
    """
    parsed = urlparse(url)
    path = unquote(parsed.path).lower().strip("/")
    segments = [seg for seg in path.replace("_", "-").split("/") if seg]

    score = 0
    matched_keywords: list[str] = []
    seen_keywords: set[str] = set()

    # Check if any segment is excluded (e.g. login, blog, privacy-policy, docs).
    is_excluded = False
    for segment in segments:
        if segment in EXCLUDED_KEYWORDS:
            is_excluded = True
            break
        if YEAR_SEGMENT_PATTERN.match(segment) and len(segments) >= 2:
            # Typical blog/news date archive path like /2024/05/post
            is_excluded = True
            break

    if is_excluded:
        score -= 10

    # Score relevant keywords once per keyword.
    for segment in segments:
        weight = URL_KEYWORDS.get(segment)
        if weight is not None and segment not in seen_keywords:
            score += weight
            matched_keywords.append(segment)
            seen_keywords.add(segment)

    # Penalize overly deep paths unlikely to be core company pages.
    if len(segments) >= 4:
        score -= 3

    # Cap maximum score to prevent runaway keyword stacking.
    score = min(score, 20)

    if score >= 10:
        priority = "high"
    elif score >= 5:
        priority = "medium"
    else:
        priority = "low"

    return {
        "url": url,
        "score": score,
        "priority": priority,
        "matched_keywords": matched_keywords,
    }


def discover_relevant_urls(
    internal_links: list[str],
    max_urls: int = 10,
    base_domain: Optional[str] = None,
    robot_parser: Optional[RobotFileParser] = None,
) -> list[dict]:
    """
    Rank internal URLs by relevance to company intelligence.

    Enforces:
    - Canonical URL normalization and duplicate removal
    - Same-domain restriction (when base_domain is provided)
    - robots.txt disallow awareness (when robot_parser is provided)
    - Exclusion of login, signup, blog archive, docs, legal, privacy, and terms pages
    - Maximum URL limit
    """
    if max_urls <= 0:
        return []

    discovered_urls: list[dict] = []
    seen_urls: set[str] = set()

    for raw_url in internal_links:
        if not isinstance(raw_url, str) or not raw_url.strip():
            continue

        canonical = canonicalize_url(raw_url)
        if not canonical or _is_asset_url(canonical):
            continue

        # Enforce same-domain restriction when base_domain is known.
        if base_domain and not is_same_domain(canonical, base_domain):
            continue

        # Respect robots.txt if provided.
        if robot_parser and not is_url_allowed_by_robots(canonical, robot_parser):
            logger.debug(f"Skipping URL disallowed by robots.txt: {canonical}")
            continue

        dedup_key = canonical.rstrip("/").lower()
        if dedup_key in seen_urls:
            continue
        seen_urls.add(dedup_key)

        result = calculate_url_score(canonical)
        if result["score"] > 0:
            discovered_urls.append(result)

    # Sort highest relevance score first, breaking ties by shorter path (more canonical).
    discovered_urls.sort(
        key=lambda item: (item["score"], -len(urlparse(item["url"]).path)),
        reverse=True,
    )

    return discovered_urls[:max_urls]
