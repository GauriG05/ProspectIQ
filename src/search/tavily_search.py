
import logging
import os
from typing import Optional

from dotenv import load_dotenv
from tavily import TavilyClient


logger = logging.getLogger(__name__)

load_dotenv()

_client: Optional[TavilyClient] = None


def get_tavily_client() -> TavilyClient:
    """Lazily initialize and return the Tavily search client."""
    global _client

    if _client is not None:
        return _client

    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY not found in the .env file."
        )

    _client = TavilyClient(api_key=api_key)
    return _client


def search_company_web(
    domain: str,
    company_name: str | None = None,
) -> dict:
    """
    Search public web sources for additional company intelligence.

    Searches for:
    1. Company leadership and founders.
    2. Public leadership LinkedIn profiles.
    3. Official business contact information.

    Returns search results with source URLs, content, search status,
    and any per-category error details.
    """
    company = company_name or domain

    queries = {
        "leadership": f'"{company}" CEO founders leadership',
        "leadership_profiles": f'"{company}" leadership LinkedIn profiles',
        "contact": f"site:{domain} official contact business email sales support",
    }

    search_results: dict[str, list[dict]] = {}
    errors: list[dict[str, str]] = []
    successful_categories = 0

    try:
        client = get_tavily_client()
    except Exception as error:
        logger.error(f"Tavily client unavailable for {domain}: {error}")
        return {
            "domain": domain,
            "company_name": company,
            "search_performed": False,
            "search_results": {category: [] for category in queries},
            "errors": [{"category": "client", "error": str(error)}],
        }

    for category, query in queries.items():
        try:
            logger.info(f"Tavily search started: {category} for {domain}")

            response = client.search(
                query=query,
                search_depth="advanced",
                max_results=5,
                include_answer=False,
            )

            results = [
                {
                    "title": item.get("title", ""),
                    "url": item.get("url", ""),
                    "content": item.get("content", ""),
                    "score": item.get("score", 0.0),
                }
                for item in response.get("results", [])
            ]

            search_results[category] = results
            successful_categories += 1

            logger.info(f"Tavily found {len(results)} results for {category}")

        except Exception as error:
            logger.warning(f"Tavily search failed for {category} ({domain}): {error}")
            search_results[category] = []
            errors.append({"category": category, "error": str(error)})

    return {
        "domain": domain,
        "company_name": company,
        "search_performed": successful_categories > 0,
        "search_results": search_results,
        "errors": errors,
    }
