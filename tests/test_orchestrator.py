import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from src.agent.orchestrator import enrich_company, normalize_domain
from src.models.company import CompanyIntelligence


def test_normalize_domain():
    assert normalize_domain("postman.com") == ("postman.com", "https://postman.com")
    assert normalize_domain("https://www.vapi.ai/about/") == ("www.vapi.ai", "https://www.vapi.ai")

    for bad in ["", "   ", "not a domain", "invalid"]:
        with pytest.raises(ValueError):
            normalize_domain(bad)


def test_enrich_company_full_pipeline_mocked(tmp_path: Path):
    fake_homepage = {
        "requested_url": "https://acme.com",
        "final_url": "https://acme.com/",
        "status_code": 200,
        "title": "Acme",
        "text": "Acme builds tools.",
        "html": "<html><body>Acme</body></html>",
        "internal_links": ["https://acme.com/about"],
        "total_internal_links": 1,
    }
    fake_extraction = {
        "total_pages_attempted": 2,
        "successful_pages": 2,
        "failed_pages": 0,
        "pages": [
            {
                "source_url": "https://acme.com/",
                "title": "Acme",
                "content": "Acme builds developer APIs for teams.",
                "emails": ["info@acme.com"],
                "character_count": 37,
                "status_code": 200,
            },
            {
                "source_url": "https://acme.com/about",
                "title": "About Acme",
                "content": "Jane Doe is CEO of Acme.",
                "emails": [],
                "character_count": 24,
                "status_code": 200,
            },
        ],
        "errors": [],
        "agent_trace": {
            "decisions": [
                {
                    "selected_url": "https://acme.com/",
                    "depth": 0,
                    "selection_reason": "Initial homepage entry point.",
                    "information_gap": "overview",
                    "crawl_status": "success",
                    "status_code": 200,
                    "extraction_result": "Extracted 37 chars, 1 email(s).",
                }
            ],
            "pages_selected": 2,
            "max_pages": 10,
            "max_depth": 2,
            "time_budget_seconds": 90.0,
            "elapsed_seconds": 0.1,
            "stop_reason": "no_more_relevant_urls",
        },
    }
    fake_company = CompanyIntelligence.model_validate({
        "company_name": "Acme",
        "company_overview": "Acme builds developer APIs for teams. It improves reliability and speed.",
        "industry": "Developer Tools",
        "target_audience": ["Software developers"],
        "leadership": [
            {
                "name": "Jane Doe",
                "role": "CEO",
                "source_url": "https://acme.com/about",
                "evidence": "Jane Doe is CEO of Acme.",
                "evidence_tier": "HIGH",
                "verification_status": "verified",
            }
        ],
        "unverified_leadership_candidates": [],
        "contact_points": [],
    })

    def fake_enrich(company_data: dict, domain: str) -> dict:
        out = dict(company_data)
        out["unverified_leadership_candidates"] = [
            {
                "name": "John Smith",
                "role": "CTO",
                "linkedin_url": None,
                "source_url": "https://www.crunchbase.com/person/john-smith",
                "evidence": "John Smith is CTO at Acme.",
                "evidence_tier": "MEDIUM",
                "verification_status": "unverified",
            }
        ]
        out["web_enrichment"] = {
            "search_performed": True,
            "leadership_candidates_accepted": 0,
            "leadership_candidates_unverified": 1,
            "leadership_candidates_rejected": 0,
            "contacts_added": 0,
            "contact_sources": [],
            "evidence_sources_count": 4,
            "evidence": [
                {
                    "category": "leadership",
                    "source_url": "https://www.crunchbase.com/person/john-smith",
                    "source_title": "CB",
                    "source_score": 0.9,
                }
            ],
            "errors": [],
            "usage": {"prompt_tokens": 200, "completion_tokens": 100, "total_tokens": 300},
        }
        return out

    with patch("src.agent.orchestrator.crawl_page", new=AsyncMock(return_value=fake_homepage)), \
         patch("src.agent.orchestrator.fetch_robots_rules", return_value={"fetched": False, "parser": None, "sitemaps": []}), \
         patch("src.agent.orchestrator.discover_sitemap_urls", return_value=[]), \
         patch("src.agent.orchestrator.run_adaptive_crawl", new=AsyncMock(return_value=fake_extraction)), \
         patch("src.agent.orchestrator.extract_company_intelligence", return_value=(fake_company, {"prompt_tokens": 400, "completion_tokens": 150, "total_tokens": 550})), \
         patch("src.agent.orchestrator.enrich_company_intelligence", side_effect=fake_enrich), \
         patch("src.output.json_exporter.OUTPUT_DIR", tmp_path), \
         patch("src.output.csv_exporter.OUTPUT_DIR", tmp_path):
        result = asyncio.run(enrich_company("acme.com"))

    assert result["input_domain"] == "acme.com"
    assert result["company_intelligence"]["contact_points"] == ["info@acme.com"]
    assert len(result["company_intelligence"]["leadership"]) == 1
    assert len(result["company_intelligence"]["unverified_leadership_candidates"]) == 1
    assert result["web_enrichment"]["search_performed"] is True
    assert result["usage"]["total_tokens"] == 850
    assert result["crawl_summary"]["pages_successful"] == 2
    assert len(result["claim_evidence"]) >= 1
    assert result["agent_trace"]["stop_reason"] == "no_more_relevant_urls"
    assert result["evaluation"]["status"] == "not_run"
    assert Path(result["exported_files"]["json"]).exists()
    assert Path(result["exported_files"]["csv"]).exists()


def test_enrich_company_survives_tavily_failure(tmp_path: Path):
    fake_homepage = {
        "requested_url": "https://acme.com",
        "final_url": "https://acme.com/",
        "status_code": 200,
        "title": "Acme",
        "text": "Acme",
        "html": "<html><body>Acme</body></html>",
        "internal_links": [],
        "total_internal_links": 0,
    }
    fake_extraction = {
        "total_pages_attempted": 1,
        "successful_pages": 1,
        "failed_pages": 0,
        "pages": [
            {
                "source_url": "https://acme.com/",
                "title": "Acme",
                "content": "Acme builds cloud software.",
                "emails": [],
                "character_count": 27,
                "status_code": 200,
            }
        ],
        "errors": [],
        "agent_trace": {
            "decisions": [],
            "pages_selected": 1,
            "max_pages": 10,
            "max_depth": 2,
            "time_budget_seconds": 90.0,
            "elapsed_seconds": 0.05,
            "stop_reason": "no_more_relevant_urls",
        },
    }
    fake_company = CompanyIntelligence.model_validate({
        "company_name": "Acme",
        "company_overview": "Acme builds cloud software for teams. It simplifies deployments.",
        "industry": "Cloud Software",
        "target_audience": ["Engineering teams"],
        "leadership": [],
        "contact_points": [],
    })

    with patch("src.agent.orchestrator.crawl_page", new=AsyncMock(return_value=fake_homepage)), \
         patch("src.agent.orchestrator.fetch_robots_rules", return_value={"fetched": False, "parser": None, "sitemaps": []}), \
         patch("src.agent.orchestrator.discover_sitemap_urls", return_value=[]), \
         patch("src.agent.orchestrator.run_adaptive_crawl", new=AsyncMock(return_value=fake_extraction)), \
         patch("src.agent.orchestrator.extract_company_intelligence", return_value=(fake_company, {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150})), \
         patch("src.agent.orchestrator.enrich_company_intelligence", side_effect=RuntimeError("Tavily timeout")), \
         patch("src.output.json_exporter.OUTPUT_DIR", tmp_path), \
         patch("src.output.csv_exporter.OUTPUT_DIR", tmp_path):
        result = asyncio.run(enrich_company("acme.com"))

    assert result["company_intelligence"]["company_name"] == "Acme"
    assert result["web_enrichment"]["search_performed"] is False
    assert "Tavily timeout" in result["web_enrichment"]["errors"][0]["error"]
    assert result["usage"]["total_tokens"] == 150
    assert "claim_evidence" in result
    assert "agent_trace" in result


def test_batch_isolation_one_domain_failure_does_not_stop_others():
    from test_batch import enrich_multiple_companies

    async def fake_enrich_company(domain: str) -> dict:
        if domain == "broken.invalid":
            raise RuntimeError("DNS failure")
        return {"input_domain": domain, "company_intelligence": {"company_name": domain}}

    with patch("test_batch.enrich_company", side_effect=fake_enrich_company):
        summary = asyncio.run(
            enrich_multiple_companies(["postman.com", "broken.invalid", "vapi.ai"])
        )

    assert summary["total_domains"] == 3
    assert summary["successful"] == 2
    assert summary["failed"] == 1
