import re
import time
from typing import Any, Awaitable, Callable, Optional
from urllib.parse import unquote, urlparse
from urllib.robotparser import RobotFileParser

from src.crawler.browser import CrawlerError, crawl_page
from src.crawler.url_discovery import (
    calculate_url_score,
    canonicalize_url,
    is_same_domain,
    is_url_allowed_by_robots,
)
from src.extraction.content_extractor import clean_content, extract_public_emails
from src.models.claims import AgentTrace, CrawlDecision
from src.utils.logger import get_logger


logger = get_logger("ProspectIQ.AdaptiveCrawler")

# Keywords mapped to each intelligence gap category.
GAP_KEYWORDS: dict[str, dict[str, int]] = {
    "leadership": {
        "leadership": 15,
        "team": 14,
        "founders": 14,
        "executives": 13,
        "management": 12,
        "about": 10,
        "about-us": 10,
        "company": 9,
        "people": 9,
        "press": 6,
        "newsroom": 6,
    },
    "contact": {
        "contact": 15,
        "contact-us": 15,
        "sales": 12,
        "contact-sales": 12,
        "support": 11,
    },
    "product": {
        "products": 12,
        "product": 12,
        "solutions": 11,
        "platform": 11,
        "enterprise": 9,
        "customers": 7,
    },
    "overview": {
        "about": 12,
        "about-us": 12,
        "company": 11,
        "our-story": 10,
        "who-we-are": 10,
        "mission": 9,
        "story": 8,
    },
}

LEADERSHIP_SIGNAL_PATTERN = re.compile(
    r"\b(?:founder|co[\s-]?founder|cofounder|ceo|cto|coo|cfo|cpo|cmo|cro|"
    r"chief executive officer|chief technology officer|general counsel|"
    r"our leadership|leadership team)\b",
    re.IGNORECASE,
)

EMAIL_SIGNAL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)


def detect_information_gaps(
    pages: list[dict[str, Any]],
    discovered_emails: list[str],
) -> list[str]:
    """
    Identify which core company intelligence fields are still missing or thin
    based on content extracted so far.

    Zero extra LLM calls are required inside the crawl loop.
    """
    combined_text = "\n".join(str(p.get("content", "")) for p in pages)
    gaps: list[str] = []

    if len(combined_text) < 350:
        gaps.append("overview")

    if len(combined_text) < 900:
        gaps.append("product")

    if not LEADERSHIP_SIGNAL_PATTERN.search(combined_text):
        gaps.append("leadership")

    has_email = bool(discovered_emails) or bool(EMAIL_SIGNAL_PATTERN.search(combined_text))
    if not has_email:
        gaps.append("contact")

    return gaps


def _score_url_for_gaps(
    url: str,
    gaps: list[str],
) -> tuple[int, Optional[str], str]:
    """
    Score a candidate URL taking active information gaps into account.

    Returns (combined_score, primary_gap, selection_reason).
    """
    base = calculate_url_score(url)
    base_score = int(base["score"])
    if base_score <= 0:
        return base_score, None, "excluded_or_low_relevance"

    parsed = urlparse(url)
    path = unquote(parsed.path).lower().strip("/")
    segments = [seg for seg in path.replace("_", "-").split("/") if seg]

    best_gap: Optional[str] = None
    best_boost = 0
    best_keyword = ""

    for gap in gaps:
        keyword_map = GAP_KEYWORDS.get(gap, {})
        for seg in segments:
            boost = keyword_map.get(seg, 0)
            if boost > best_boost:
                best_boost = boost
                best_gap = gap
                best_keyword = seg

    if best_gap and best_boost > 0:
        total = base_score + best_boost
        reason = (
            f"Prioritized for missing '{best_gap}' information "
            f"(matched '{best_keyword}', base={base_score}, boost=+{best_boost})."
        )
        return total, best_gap, reason

    # Still usable for general enrichment if budget allows and gaps remain.
    keywords = ", ".join(base["matched_keywords"]) or "general relevance"
    return base_score, "general", f"High general company relevance ({keywords}, score={base_score})."


def select_next_url(
    candidates: list[tuple[str, int]],
    gaps: list[str],
    base_domain: str,
    visited_keys: set[str],
    robot_parser: Optional[RobotFileParser] = None,
    max_depth: int = 2,
) -> Optional[tuple[str, int, str, str]]:
    """
    Choose the highest-priority unvisited candidate URL respecting domain,
    robots.txt, and max_depth restrictions.

    Returns (canonical_url, depth, information_gap, selection_reason) or None.
    """
    best_choice: Optional[tuple[int, int, str, int, str, str]] = None

    for raw_url, depth in candidates:
        if depth > max_depth:
            continue

        canonical = canonicalize_url(raw_url)
        if not canonical:
            continue

        dedup_key = canonical.rstrip("/").lower()
        if dedup_key in visited_keys:
            continue

        if not is_same_domain(canonical, base_domain):
            continue

        if robot_parser and not is_url_allowed_by_robots(canonical, robot_parser):
            continue

        score, gap, reason = _score_url_for_gaps(canonical, gaps)
        if score <= 0 or gap is None:
            continue

        # Prefer higher score, then shallower depth, then shorter URL path.
        rank = (score, -depth, -len(urlparse(canonical).path))
        if best_choice is None or rank > (best_choice[0], best_choice[1], -len(urlparse(best_choice[2]).path)):
            best_choice = (rank[0], rank[1], canonical, depth, gap, reason)

    if best_choice is None:
        return None
    _, _, url, depth, gap, reason = best_choice
    return (url, depth, gap, reason)


async def run_adaptive_crawl(
    homepage_data: dict[str, Any],
    seed_urls: Optional[list[str]] = None,
    robot_parser: Optional[RobotFileParser] = None,
    max_pages: int = 10,
    max_depth: int = 2,
    time_budget_seconds: float = 90.0,
    crawl_fn: Optional[Callable[[str], Awaitable[dict]]] = None,
    clock_fn: Optional[Callable[[], float]] = None,
) -> dict[str, Any]:
    """
    Goal-directed adaptive crawling loop starting from an already-crawled homepage.

    Reuses the existing crawler (`crawl_page`) and cleaner (`clean_content` /
    `extract_public_emails`) while logging explainable decisions and stopping
    once core information gaps are satisfied or budgets are exhausted.

    Returns a dictionary compatible with `extract_multiple_pages()` plus
    `agent_trace` describing every decision and the stop reason.
    """
    fetcher = crawl_fn or crawl_page
    now = clock_fn or time.monotonic
    start_time = now()

    final_homepage_url = str(homepage_data["final_url"])
    homepage_html = str(homepage_data.get("html", ""))
    homepage_cleaned = clean_content(homepage_html)
    homepage_emails = extract_public_emails(homepage_html)

    extracted_pages: list[dict[str, Any]] = [
        {
            "source_url": final_homepage_url,
            "title": str(homepage_data.get("title", "")),
            "content": homepage_cleaned,
            "emails": homepage_emails,
            "character_count": len(homepage_cleaned),
            "status_code": homepage_data.get("status_code"),
        }
    ]
    failed_pages: list[dict[str, Any]] = []
    discovered_emails: list[str] = list(homepage_emails)

    visited_keys: set[str] = set()
    home_key = canonicalize_url(final_homepage_url).rstrip("/").lower()
    if home_key:
        visited_keys.add(home_key)

    decisions: list[CrawlDecision] = [
        CrawlDecision(
            selected_url=final_homepage_url,
            depth=0,
            selection_reason="Initial homepage entry point.",
            information_gap="overview",
            crawl_status="success",
            status_code=homepage_data.get("status_code"),
            extraction_result=f"Extracted {len(homepage_cleaned)} chars, {len(homepage_emails)} email(s).",
        )
    ]

    # Candidate pool stores (url, depth).
    candidate_pool: list[tuple[str, int]] = []
    seen_candidates: set[str] = set(visited_keys)

    def _enqueue(urls: list[str], depth: int) -> None:
        if depth > max_depth:
            return
        for raw in urls:
            canonical = canonicalize_url(raw)
            if not canonical:
                continue
            key = canonical.rstrip("/").lower()
            if key in seen_candidates:
                continue
            if not is_same_domain(canonical, final_homepage_url):
                continue
            seen_candidates.add(key)
            candidate_pool.append((canonical, depth))

    _enqueue(list(homepage_data.get("internal_links", []) or []), depth=1)
    if seed_urls:
        _enqueue(list(seed_urls), depth=1)

    stop_reason = "no_more_relevant_urls"
    pages_attempted = 1

    while True:
        gaps = detect_information_gaps(extracted_pages, discovered_emails)
        if not gaps:
            stop_reason = "required_information_complete"
            break

        if pages_attempted >= max_pages:
            stop_reason = "max_pages_reached"
            break

        elapsed = now() - start_time
        if elapsed >= time_budget_seconds:
            stop_reason = "time_budget_exhausted"
            break

        next_item = select_next_url(
            candidates=candidate_pool,
            gaps=gaps,
            base_domain=final_homepage_url,
            visited_keys=visited_keys,
            robot_parser=robot_parser,
            max_depth=max_depth,
        )

        if next_item is None:
            stop_reason = "no_more_relevant_urls"
            break

        target_url, target_depth, target_gap, selection_reason = next_item
        target_key = target_url.rstrip("/").lower()
        visited_keys.add(target_key)
        pages_attempted += 1

        try:
            page_data = await fetcher(target_url)
            final_url = str(page_data.get("final_url", target_url))
            final_key = canonicalize_url(final_url).rstrip("/").lower()
            if final_key:
                visited_keys.add(final_key)

            html = str(page_data.get("html", ""))
            cleaned = clean_content(html)
            page_emails = extract_public_emails(html)
            for email in page_emails:
                if email not in discovered_emails:
                    discovered_emails.append(email)

            extracted_pages.append(
                {
                    "source_url": final_url,
                    "title": str(page_data.get("title", "")),
                    "content": cleaned,
                    "emails": page_emails,
                    "character_count": len(cleaned),
                    "status_code": page_data.get("status_code"),
                }
            )

            # Enqueue newly discovered internal links for deeper goal-directed traversal.
            _enqueue(list(page_data.get("internal_links", []) or []), depth=target_depth + 1)

            decisions.append(
                CrawlDecision(
                    selected_url=target_url,
                    depth=target_depth,
                    selection_reason=selection_reason,
                    information_gap=target_gap,
                    crawl_status="success",
                    status_code=page_data.get("status_code"),
                    extraction_result=f"Extracted {len(cleaned)} chars, {len(page_emails)} email(s).",
                )
            )
            logger.info(
                f"Adaptive crawl ({page_data.get('status_code')}) [gap={target_gap}, depth={target_depth}]: "
                f"{target_url} ({len(cleaned)} chars)"
            )

        except CrawlerError as error:
            failed_pages.append(
                {
                    "url": target_url,
                    "status_code": error.status_code,
                    "reason": error.reason,
                    "error": str(error),
                }
            )
            decisions.append(
                CrawlDecision(
                    selected_url=target_url,
                    depth=target_depth,
                    selection_reason=selection_reason,
                    information_gap=target_gap,
                    crawl_status="failed",
                    status_code=error.status_code,
                    extraction_result=f"Failed [{error.reason}]: {error}",
                )
            )
            logger.warning(f"Adaptive crawl failed {target_url} [{error.reason}]: {error}")

        except Exception as error:
            failed_pages.append(
                {
                    "url": target_url,
                    "status_code": None,
                    "reason": "extraction_error",
                    "error": str(error),
                }
            )
            decisions.append(
                CrawlDecision(
                    selected_url=target_url,
                    depth=target_depth,
                    selection_reason=selection_reason,
                    information_gap=target_gap,
                    crawl_status="failed",
                    status_code=None,
                    extraction_result=f"Failed [extraction_error]: {error}",
                )
            )
            logger.warning(f"Adaptive crawl failed {target_url}: {error}")

    elapsed_total = round(max(0.0, now() - start_time), 3)

    trace = AgentTrace(
        decisions=decisions,
        pages_selected=len(decisions),
        max_pages=max_pages,
        max_depth=max_depth,
        time_budget_seconds=time_budget_seconds,
        elapsed_seconds=elapsed_total,
        stop_reason=stop_reason,
    )

    logger.info(
        f"Adaptive crawl stopped for {final_homepage_url}: "
        f"reason={stop_reason}, pages={pages_attempted}, elapsed={elapsed_total}s"
    )

    return {
        "total_pages_attempted": pages_attempted,
        "successful_pages": len(extracted_pages),
        "failed_pages": len(failed_pages),
        "pages": extracted_pages,
        "errors": failed_pages,
        "agent_trace": trace.model_dump(mode="json"),
    }
