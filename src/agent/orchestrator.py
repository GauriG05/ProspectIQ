from urllib.parse import urlparse

from src.crawler.adaptive_crawler import run_adaptive_crawl
from src.crawler.browser import crawl_page
from src.crawler.url_discovery import (
    discover_relevant_urls,
    discover_sitemap_urls,
    fetch_robots_rules,
)
from src.extraction.content_extractor import extract_multiple_pages
from src.intelligence.llm_extractor import MODEL_NAME as EXTRACTION_MODEL_NAME
from src.intelligence.llm_extractor import extract_company_intelligence
from src.intelligence.web_enrichment import MODEL_NAME as ENRICHMENT_MODEL_NAME
from src.intelligence.web_enrichment import (
    enrich_company_intelligence,
    is_valid_public_business_email,
)
from src.output.csv_exporter import export_to_csv
from src.output.json_exporter import export_to_json
from src.quality.claim_verifier import build_and_verify_claims, summarize_claim_evidence
from src.quality.confidence import calculate_confidence_score
from src.utils.logger import get_logger
from src.utils.usage import UsageTracker

logger = get_logger("ProspectIQ.Agent")


def normalize_domain(raw_domain: str) -> tuple[str, str]:
    """
    Normalize and validate a user-supplied company domain or URL.

    Returns (normalized_host, homepage_url).
    """
    if not isinstance(raw_domain, str):
        raise ValueError("Please provide a valid company domain.")

    cleaned = raw_domain.strip()
    if not cleaned:
        raise ValueError("Company domain cannot be empty.")

    if any(ch.isspace() for ch in cleaned):
        raise ValueError(f"Invalid company domain: {raw_domain!r}")

    candidate_url = (
        cleaned
        if cleaned.startswith(("http://", "https://"))
        else f"https://{cleaned}"
    )

    parsed = urlparse(candidate_url)
    host = (parsed.hostname or "").lower()

    if (
        parsed.scheme not in ("http", "https")
        or not host
        or ("." not in host and host != "localhost")
    ):
        raise ValueError(f"Please provide a valid company domain: {raw_domain!r}")

    homepage_url = f"{parsed.scheme}://{parsed.netloc}"
    return host, homepage_url


async def enrich_company(
    domain: str,
    max_pages: int = 10,
    max_depth: int = 2,
    time_budget_seconds: float = 90.0,
    use_adaptive_crawl: bool = True,
) -> dict:
    """
    Run the complete ProspectIQ company intelligence and enrichment workflow:

    1. Normalize and validate domain.
    2. Crawl homepage.
    3. Fetch robots.txt & sitemap.xml hints.
    4. Crawl relevant pages (adaptive gap-directed loop by default).
    5. Run Groq LLM extraction and validate with Pydantic.
    6. Enrich via Tavily search and classify leadership evidence tiers (graceful fallback).
    7. Build claim-level evidence verification records.
    8. Merge verified information without overwriting stronger data or duplicating entries.
    9. Calculate final field-completeness-based confidence score.
    10. Export JSON and CSV outputs with usage tracking, crawl summary, and agent trace.
    """
    try:
        # Step 1: Normalize and validate input domain
        normalized_domain, homepage_url = normalize_domain(domain)
        usage_tracker = UsageTracker(domain=normalized_domain, provider="groq")
        logger.info(f"Starting company enrichment: {homepage_url}")

        # Step 2: Crawl homepage
        logger.info("STEP 1: Crawling homepage")
        homepage_data = await crawl_page(homepage_url)
        final_homepage_url = homepage_data["final_url"]
        logger.info(f"Homepage crawled successfully: {final_homepage_url}")

        # Step 3: robots.txt + sitemap.xml discovery
        logger.info("STEP 2: Discovering candidate URLs (robots.txt & sitemap.xml)")
        robots_info = fetch_robots_rules(final_homepage_url)
        robot_parser = robots_info.get("parser")
        sitemap_links = discover_sitemap_urls(
            base_url=final_homepage_url,
            sitemap_urls=robots_info.get("sitemaps"),
            max_sitemaps=3,
            max_urls=150,
        )

        # Step 4: Adaptive autonomous crawling (or legacy static selection)
        logger.info("STEP 3: Extracting website content")
        if use_adaptive_crawl:
            extraction_results = await run_adaptive_crawl(
                homepage_data=homepage_data,
                seed_urls=sitemap_links,
                robot_parser=robot_parser,
                max_pages=max_pages,
                max_depth=max_depth,
                time_budget_seconds=time_budget_seconds,
                crawl_fn=crawl_page,
            )
            agent_trace = extraction_results["agent_trace"]
        else:
            combined_candidate_links = list(
                dict.fromkeys(homepage_data.get("internal_links", []) + sitemap_links)
            )
            discovered_pages = discover_relevant_urls(
                internal_links=combined_candidate_links,
                max_urls=max_pages,
                base_domain=final_homepage_url,
                robot_parser=robot_parser,
            )
            relevant_urls = [page["url"] for page in discovered_pages]
            urls_to_extract = list(dict.fromkeys([final_homepage_url] + relevant_urls))
            extraction_results = await extract_multiple_pages(
                urls=urls_to_extract,
                max_pages=max_pages,
            )
            agent_trace = {
                "decisions": [],
                "pages_selected": extraction_results["total_pages_attempted"],
                "max_pages": max_pages,
                "max_depth": 1,
                "time_budget_seconds": time_budget_seconds,
                "elapsed_seconds": 0.0,
                "stop_reason": "static_discovery_mode",
            }

        if not extraction_results["pages"]:
            raise RuntimeError("No website content could be extracted.")

        logger.info(
            f"Content extraction completed. "
            f"Successful: {extraction_results['successful_pages']}, "
            f"Failed: {extraction_results['failed_pages']}, "
            f"Stop reason: {agent_trace.get('stop_reason', '')}"
        )

        # Collect publicly displayed mailto/footer emails extracted from HTML.
        html_emails: list[str] = []
        seen_html_emails: set[str] = set()
        for page in extraction_results["pages"]:
            for email in page.get("emails", []) or []:
                email_lower = email.strip().lower()
                if (
                    is_valid_public_business_email(email_lower)
                    and email_lower not in seen_html_emails
                ):
                    seen_html_emails.add(email_lower)
                    html_emails.append(email_lower)

        # Combine extracted content with source attribution.
        page_blocks = [
            f"Source: {page['source_url']}\n"
            f"Title: {page['title']}\n"
            f"Content: {page['content']}"
            for page in extraction_results["pages"]
        ]
        # Place discovered mailto/footer emails near the top so they are never truncated.
        if html_emails:
            page_blocks.insert(
                0,
                "Public mailto/footer email addresses discovered on website:\n"
                + "\n".join(html_emails),
            )
        combined_content = "\n\n".join(page_blocks)

        # Step 5: Extract structured company intelligence via Groq + Pydantic validation
        logger.info("STEP 4: Running LLM company intelligence extraction")
        company, extraction_usage = extract_company_intelligence(
            company_content=combined_content,
            domain=normalized_domain,
            return_usage=True,
        )
        usage_tracker.record(
            stage="company_extraction",
            usage=extraction_usage,
            model=EXTRACTION_MODEL_NAME,
            provider="groq",
            domain=normalized_domain,
        )

        company_data = company.model_dump(mode="json")

        # Merge verified mailto/footer emails without duplicating existing entries.
        existing_contacts = {
            c.strip().lower() for c in company_data.get("contact_points", [])
        }
        for email in html_emails:
            if email not in existing_contacts:
                company_data["contact_points"].append(email)
                existing_contacts.add(email)

        logger.info("Company intelligence generated successfully.")

        # Step 6: Web enrichment via Tavily + evidence-tier leadership verification
        logger.info("STEP 5: Running Tavily web enrichment and leadership verification")
        web_enrichment_summary = {
            "search_performed": False,
            "leadership_candidates_accepted": 0,
            "leadership_candidates_unverified": 0,
            "leadership_candidates_rejected": 0,
            "contacts_added": 0,
            "contact_sources": [],
            "evidence_sources_count": 0,
            "evidence": [],
            "errors": [],
        }

        try:
            enriched_payload = enrich_company_intelligence(
                company_data=company_data,
                domain=normalized_domain,
            )

            enrichment_meta = enriched_payload.pop("web_enrichment", {}) or {}
            enrichment_usage = enrichment_meta.pop("usage", None)
            if enrichment_usage and (
                enrichment_usage.get("llm_called", False)
                or enrichment_usage.get("total_tokens", 0) > 0
            ):
                usage_tracker.record(
                    stage="leadership_verification",
                    usage=enrichment_usage,
                    model=ENRICHMENT_MODEL_NAME,
                    provider="groq",
                    domain=normalized_domain,
                )

            company_data = enriched_payload
            web_enrichment_summary = {
                "search_performed": bool(enrichment_meta.get("search_performed", False)),
                "leadership_candidates_accepted": int(
                    enrichment_meta.get("leadership_candidates_accepted", 0)
                ),
                "leadership_candidates_unverified": int(
                    enrichment_meta.get("leadership_candidates_unverified", 0)
                ),
                "leadership_candidates_rejected": int(
                    enrichment_meta.get("leadership_candidates_rejected", 0)
                ),
                "contacts_added": int(enrichment_meta.get("contacts_added", 0)),
                "contact_sources": enrichment_meta.get("contact_sources", []),
                "evidence_sources_count": int(
                    enrichment_meta.get("evidence_sources_count", 0)
                ),
                "evidence": enrichment_meta.get("evidence", []),
                "errors": enrichment_meta.get("errors", []),
            }

            logger.info(
                f"Web enrichment finished: "
                f"search_performed={web_enrichment_summary['search_performed']}, "
                f"accepted={web_enrichment_summary['leadership_candidates_accepted']}, "
                f"unverified={web_enrichment_summary['leadership_candidates_unverified']}, "
                f"rejected={web_enrichment_summary['leadership_candidates_rejected']}, "
                f"evidence_sources={web_enrichment_summary['evidence_sources_count']}"
            )

        except Exception as enrich_error:
            logger.warning(
                f"Web enrichment failed for {normalized_domain}; "
                f"continuing with base website extraction: {enrich_error}"
            )
            web_enrichment_summary["errors"] = [
                {"category": "web_enrichment", "error": str(enrich_error)}
            ]

        # Step 7: Claim-level evidence verification (v2)
        logger.info("STEP 6: Verifying claim-level evidence")
        claim_evidence = build_and_verify_claims(
            company_data=company_data,
            crawled_pages=extraction_results["pages"],
            domain=normalized_domain,
            contact_sources=web_enrichment_summary.get("contact_sources", []),
        )
        claim_counts = summarize_claim_evidence(claim_evidence)
        logger.info(
            f"Claim verification summary: total={claim_counts['total']}, "
            f"verified={claim_counts['verified']}, "
            f"unverified={claim_counts['unverified']}, "
            f"rejected={claim_counts['rejected']}"
        )

        # Step 8: Calculate final completeness-based confidence score
        logger.info("STEP 7: Calculating data confidence score")
        confidence_result = calculate_confidence_score(
            company_data=company_data,
            web_enrichment=web_enrichment_summary,
        )

        company_data["data_confidence_score"] = confidence_result["data_confidence_score"]
        company_data["score_breakdown"] = confidence_result["score_breakdown"]
        company_data["scoring_basis"] = confidence_result["scoring_basis"]

        logger.info(
            f"Data confidence score ({confidence_result['scoring_basis']}): "
            f"{confidence_result['data_confidence_score']}"
        )

        # Step 9: Assemble final structured result (v1 + v2 fields)
        crawl_summary = {
            "pages_attempted": extraction_results["total_pages_attempted"],
            "pages_successful": extraction_results["successful_pages"],
            "pages_failed": extraction_results["failed_pages"],
            "failed_page_details": extraction_results["errors"],
        }

        usage_summary = usage_tracker.summary()

        final_result = {
            "input_domain": normalized_domain,
            "company_intelligence": company_data,
            "web_enrichment": web_enrichment_summary,
            "usage": usage_summary,
            "crawl_summary": crawl_summary,
            # Legacy top-level crawl fields preserved for backward compatibility
            "pages_attempted": crawl_summary["pages_attempted"],
            "pages_successful": crawl_summary["pages_successful"],
            "pages_failed": crawl_summary["pages_failed"],
            "failed_page_details": crawl_summary["failed_page_details"],
            # ProspectIQ v2 extensions (additive & backward-compatible)
            "claim_evidence": claim_evidence,
            "agent_trace": agent_trace,
            "evaluation": {
                "status": "not_run",
                "metrics": {},
            },
        }

        # Step 10: Export JSON
        logger.info("STEP 8: Exporting JSON")
        json_path = export_to_json(
            data=final_result,
            domain=normalized_domain,
        )
        logger.info(f"JSON export successful: {json_path}")

        # Step 11: Export CSV
        logger.info("STEP 9: Exporting CSV")
        csv_path = export_to_csv(
            data=final_result,
            domain=normalized_domain,
        )
        logger.info(f"CSV export successful: {csv_path}")

        final_result["exported_files"] = {
            "json": json_path,
            "csv": csv_path,
        }

        logger.info(
            f"Company enrichment completed: {normalized_domain} "
            f"(tokens={usage_summary['total_tokens']})"
        )

        return final_result

    except Exception:
        logger.exception(f"Company enrichment failed for domain: {domain}")
        raise
