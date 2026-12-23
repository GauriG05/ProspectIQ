import asyncio

import pytest

from src.agent.orchestrator import enrich_company


@pytest.mark.integration
@pytest.mark.parametrize("domain", ["postman.com", "supabase.com", "vapi.ai"])
def test_live_enrich_company(domain: str):
    """Live integration test against assignment domains (requires API keys & network)."""
    result = asyncio.run(enrich_company(domain))

    assert result["input_domain"] == domain
    ci = result["company_intelligence"]
    assert ci["company_name"]
    assert ci["company_overview"]
    assert isinstance(ci["leadership"], list)
    assert isinstance(ci["unverified_leadership_candidates"], list)
    assert 0.0 <= ci["data_confidence_score"] <= 1.0
    assert result["usage"]["total_tokens"] > 0
    assert result["crawl_summary"]["pages_successful"] >= 1
    assert "json" in result["exported_files"]
    assert "csv" in result["exported_files"]
