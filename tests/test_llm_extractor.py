import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from src.intelligence.llm_extractor import extract_company_intelligence
from src.utils.usage import UsageTracker, calculate_estimated_cost_usd


def _mock_completion(content: str, prompt_tokens: int = 120, completion_tokens: int = 80):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def test_extract_company_intelligence_valid_with_usage():
    source_content = (
        "Source: https://acme.com/about\n"
        "Title: About Acme\n"
        "Content: Acme builds automated QA tooling. Jane Doe is the CEO and Co-founder of Acme. "
        "Contact us at info@acme.com."
    )
    payload = {
        "company_name": "Acme",
        "company_overview": "Acme builds automated QA tooling for software teams. It helps organizations ship reliable releases faster.",
        "industry": "Developer Tools",
        "target_audience": ["Software engineering teams", "QA engineers"],
        "leadership": [
            {
                "name": "Jane Doe",
                "role": "CEO and Co-founder",
                "linkedin_url": None,
                "source_url": "https://acme.com/about",
                "evidence": "Jane Doe is the CEO and Co-founder of Acme.",
            }
        ],
        "contact_points": ["info@acme.com"],
    }

    with patch(
        "src.intelligence.llm_extractor._call_groq_extraction",
        return_value=_mock_completion(json.dumps(payload), 150, 90),
    ):
        company, usage = extract_company_intelligence(
            company_content=source_content,
            domain="acme.com",
            return_usage=True,
        )

    assert company.company_name == "Acme"
    assert len(company.leadership) == 1
    assert company.leadership[0].evidence_tier == "HIGH"
    assert company.leadership[0].verification_status == "verified"
    assert company.contact_points == ["info@acme.com"]
    assert usage == {
        "prompt_tokens": 150,
        "completion_tokens": 90,
        "total_tokens": 240,
        "usage_available": True,
    }


def test_extract_company_intelligence_drops_ungrounded_leader_and_email():
    source_content = "Source: https://acme.com/\nContent: Acme builds voice agents."
    payload = {
        "company_name": "Acme",
        "company_overview": "Acme builds voice agents for enterprise support. Teams deploy conversational workflows quickly.",
        "industry": "Voice AI",
        "target_audience": ["Enterprise support teams"],
        "leadership": [
            {
                "name": "Hallucinated Person",
                "role": "CEO",
                "linkedin_url": "https://linkedin.com/company/acme",
                "source_url": "https://acme.com/",
                "evidence": "Hallucinated Person is CEO of Acme.",
            }
        ],
        "contact_points": ["fake@acme.com"],
    }

    with patch(
        "src.intelligence.llm_extractor._call_groq_extraction",
        return_value=_mock_completion(json.dumps(payload)),
    ):
        company = extract_company_intelligence(source_content, "acme.com")

    assert company.leadership == []
    assert company.contact_points == []


def test_extract_company_intelligence_invalid_json_raises():
    with patch(
        "src.intelligence.llm_extractor._call_groq_extraction",
        return_value=_mock_completion("not valid json {{{"),
    ), pytest.raises(RuntimeError, match="extraction failed"):
        extract_company_intelligence("Some company content", "acme.com")


def test_extract_company_intelligence_missing_fields_raises():
    bad_payload = {"industry": "Software"}
    with patch(
        "src.intelligence.llm_extractor._call_groq_extraction",
        return_value=_mock_completion(json.dumps(bad_payload)),
    ), pytest.raises(RuntimeError, match="extraction failed"):
        extract_company_intelligence("Some company content", "acme.com")


def test_extract_company_intelligence_empty_content_raises():
    with pytest.raises(ValueError):
        extract_company_intelligence("   ", "acme.com")


def test_usage_tracker_and_configurable_pricing(monkeypatch):
    monkeypatch.delenv("GROQ_INPUT_COST_PER_1M_TOKENS", raising=False)
    monkeypatch.delenv("GROQ_OUTPUT_COST_PER_1M_TOKENS", raising=False)

    assert calculate_estimated_cost_usd(1000, 500) is None

    tracker = UsageTracker()
    tracker.record("company_extraction", {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500})
    tracker.record("leadership_verification", {"prompt_tokens": 500, "completion_tokens": 250, "total_tokens": 750})
    summary = tracker.summary()

    assert summary["prompt_tokens"] == 1500
    assert summary["completion_tokens"] == 750
    assert summary["total_tokens"] == 2250
    assert summary["estimated_cost_usd"] is None
    assert len(summary["calls"]) == 2

    monkeypatch.setenv("GROQ_INPUT_COST_PER_1M_TOKENS", "0.50")
    monkeypatch.setenv("GROQ_OUTPUT_COST_PER_1M_TOKENS", "1.00")
    # 1,000,000 input ($0.50) + 500,000 output ($0.50) = $1.00
    assert calculate_estimated_cost_usd(1_000_000, 500_000) == 1.0
