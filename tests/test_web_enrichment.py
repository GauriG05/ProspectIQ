import json
from types import SimpleNamespace
from unittest.mock import patch

from src.intelligence.web_enrichment import (
    _deduplicate_leaders,
    assess_leader_evidence,
    enrich_company_intelligence,
    is_eligible_leadership_role,
    verify_leadership_with_llm,
)


def _mock_llm_response(leadership: list[dict], prompt_tokens: int = 100, completion_tokens: int = 50):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps({"leadership": leadership})))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        ),
    )


def test_role_eligibility_uses_word_boundaries():
    assert is_eligible_leadership_role("CEO") is True
    assert is_eligible_leadership_role("Co-founder & CEO") is True
    assert is_eligible_leadership_role("Chief Technology Officer") is True
    assert is_eligible_leadership_role("General Counsel") is True
    # Must NOT falsely match substrings inside non-executive titles!
    assert is_eligible_leadership_role("Director of Engineering") is False
    assert is_eligible_leadership_role("Marketing Coordinator") is False
    assert is_eligible_leadership_role("Microservices Architect") is False
    assert is_eligible_leadership_role("VP of Sales") is False
    assert is_eligible_leadership_role("Vice President of Product") is False


def test_high_evidence_official_website_accepted():
    results = [
        {
            "title": "About Vapi",
            "url": "https://vapi.ai/about",
            "content": "Jordan Dearsley is the Co-founder & CEO of Vapi.",
            "score": 0.95,
        }
    ]
    leader = {
        "name": "Jordan Dearsley",
        "role": "Co-founder & CEO",
        "linkedin_url": None,
        "source_url": "https://vapi.ai/about",
        "evidence": "Jordan Dearsley is the Co-founder & CEO of Vapi.",
    }
    assessment = assess_leader_evidence(leader, results, company_name="Vapi", domain="vapi.ai")
    assert assessment["valid"] is True
    assert assessment["evidence_tier"] == "HIGH"
    assert assessment["verification_status"] == "verified"


def test_high_evidence_individual_linkedin_profile_preserves_abbreviated_name():
    results = [
        {
            "title": "Jordan D. - Co-founder & CEO at Vapi | LinkedIn",
            "url": "https://www.linkedin.com/in/jordandearsley-example",
            "content": "Jordan D. is Co-founder & CEO at Vapi building voice AI infrastructure.",
            "score": 0.9,
        }
    ]
    # Exact abbreviated name preserved -> HIGH
    exact_leader = {
        "name": "Jordan D.",
        "role": "Co-founder & CEO",
        "linkedin_url": "https://www.linkedin.com/in/jordandearsley-example",
        "source_url": "https://www.linkedin.com/in/jordandearsley-example",
        "evidence": "Jordan D. is Co-founder & CEO at Vapi",
    }
    ok = assess_leader_evidence(exact_leader, results, company_name="Vapi", domain="vapi.ai")
    assert ok["evidence_tier"] == "HIGH"
    assert ok["verification_status"] == "verified"

    # Expanded full name NOT supported by source -> REJECTED (LOW)
    expanded_leader = {**exact_leader, "name": "Jordan Dearsley"}
    bad = assess_leader_evidence(expanded_leader, results, company_name="Vapi", domain="vapi.ai")
    assert bad["valid"] is False
    assert bad["evidence_tier"] == "LOW"
    assert bad["verification_status"] == "rejected"


def test_medium_evidence_directory_separated_from_verified():
    results = [
        {
            "title": "Nikhil Gupta - Co-founder & CTO at Vapi | Y Combinator",
            "url": "https://www.ycombinator.com/companies/vapi",
            "content": "Nikhil Gupta is Co-founder & CTO at Vapi, a voice AI platform.",
            "score": 0.85,
        }
    ]
    leader = {
        "name": "Nikhil Gupta",
        "role": "Co-founder & CTO",
        "linkedin_url": None,
        "source_url": "https://www.ycombinator.com/companies/vapi",
        "evidence": "Nikhil Gupta is Co-founder & CTO at Vapi",
    }
    assessment = assess_leader_evidence(leader, results, company_name="Vapi", domain="vapi.ai")
    assert assessment["valid"] is True
    assert assessment["evidence_tier"] == "MEDIUM"
    assert assessment["verification_status"] == "unverified"


def test_low_evidence_unsupported_role_and_invalid_linkedin_rejected():
    results = [
        {
            "title": "Random Mention",
            "url": "https://exampleblog.org/post",
            "content": "Jayson Noland is a Co-founder at Vapi.",
            "score": 0.3,
        }
    ]
    # Inflated role ("Co-founder & CEO" when source only says "Co-founder")
    inflated = {
        "name": "Jayson Noland",
        "role": "Co-founder & CEO",
        "linkedin_url": None,
        "source_url": "https://exampleblog.org/post",
        "evidence": "Jayson Noland is a Co-founder at Vapi.",
    }
    assert assess_leader_evidence(inflated, results, company_name="Vapi", domain="vapi.ai")["valid"] is False

    # Invalid LinkedIn company page URL instead of /in/ profile
    bad_li = {
        "name": "Jayson Noland",
        "role": "Co-founder",
        "linkedin_url": "https://www.linkedin.com/company/vapi",
        "source_url": "https://exampleblog.org/post",
        "evidence": "Jayson Noland is a Co-founder at Vapi.",
    }
    assert assess_leader_evidence(bad_li, results, company_name="Vapi", domain="vapi.ai")["valid"] is False


def test_deduplication_never_merges_abbreviated_and_full_name_without_linkedin():
    leaders = [
        {
            "name": "Jordan D.",
            "role": "Co-founder & CEO",
            "linkedin_url": None,
            "source_url": "https://vapi.ai/team",
            "evidence": "Jordan D. is Co-founder & CEO at Vapi.",
            "evidence_tier": "HIGH",
            "verification_status": "verified",
        },
        {
            "name": "Jordan Dearsley",
            "role": "Co-founder & CEO",
            "linkedin_url": None,
            "source_url": "https://www.crunchbase.com/person/jordan-dearsley",
            "evidence": "Jordan Dearsley is Co-founder & CEO at Vapi.",
            "evidence_tier": "MEDIUM",
            "verification_status": "unverified",
        },
        {
            "name": "Nikhil Gupta",
            "role": "Co-founder & CTO",
            "linkedin_url": None,
            "source_url": "https://www.crunchbase.com/person/nikhil-gupta",
            "evidence": "Nikhil Gupta is Co-founder & CTO at Vapi.",
            "evidence_tier": "MEDIUM",
            "verification_status": "unverified",
        },
        {
            "name": "Nikhil Gupta",
            "role": "Co-founder & CTO",
            "linkedin_url": "https://www.linkedin.com/in/nikhilgupta-example",
            "source_url": "https://vapi.ai/about",
            "evidence": "Nikhil Gupta is Co-founder & CTO at Vapi.",
            "evidence_tier": "HIGH",
            "verification_status": "verified",
        },
    ]

    deduped = _deduplicate_leaders(leaders)
    names = [p["name"] for p in deduped]
    assert "Jordan D." in names
    assert "Jordan Dearsley" in names
    assert names.count("Nikhil Gupta") == 1
    nikhil = next(p for p in deduped if p["name"] == "Nikhil Gupta")
    assert nikhil["evidence_tier"] == "HIGH"


def test_verify_leadership_separates_tiers():
    search_results = [
        {
            "title": "Jordan D. - Co-founder & CEO | LinkedIn",
            "url": "https://www.linkedin.com/in/jordan-d-example",
            "content": "Jordan D. is Co-founder & CEO at Vapi.",
            "score": 0.9,
        },
        {
            "title": "Vapi | Y Combinator",
            "url": "https://www.ycombinator.com/companies/vapi",
            "content": "Nikhil Gupta is Co-founder & CTO at Vapi.",
            "score": 0.85,
        },
    ]
    llm_candidates = [
        {
            "name": "Jordan D.",
            "role": "Co-founder & CEO",
            "linkedin_url": "https://www.linkedin.com/in/jordan-d-example",
            "source_url": "https://www.linkedin.com/in/jordan-d-example",
            "evidence": "Jordan D. is Co-founder & CEO at Vapi.",
        },
        {
            "name": "Nikhil Gupta",
            "role": "Co-founder & CTO",
            "linkedin_url": None,
            "source_url": "https://www.ycombinator.com/companies/vapi",
            "evidence": "Nikhil Gupta is Co-founder & CTO at Vapi.",
        },
        {
            "name": "Fake Leader",
            "role": "CEO",
            "linkedin_url": None,
            "source_url": "https://www.ycombinator.com/companies/vapi",
            "evidence": "Fake Leader is CEO at Vapi.",
        },
    ]

    with patch(
        "src.intelligence.web_enrichment._call_leadership_llm",
        return_value=_mock_llm_response(llm_candidates, 200, 100),
    ):
        details = verify_leadership_with_llm(
            company_name="Vapi",
            search_results=search_results,
            domain="vapi.ai",
            return_details=True,
        )

    assert len(details["verified"]) == 1
    assert details["verified"][0]["name"] == "Jordan D."
    assert details["verified"][0]["evidence_tier"] == "HIGH"

    assert len(details["unverified"]) == 1
    assert details["unverified"][0]["name"] == "Nikhil Gupta"
    assert details["unverified"][0]["evidence_tier"] == "MEDIUM"

    assert details["rejected_count"] == 1
    assert details["usage"]["total_tokens"] == 300


def test_enrich_company_intelligence_handles_tavily_failure_gracefully():
    base_data = {
        "company_name": "Vapi",
        "company_overview": "Vapi provides voice AI infrastructure. Teams deploy scalable agents quickly.",
        "industry": "Voice AI",
        "target_audience": ["Developers"],
        "leadership": [],
        "contact_points": ["support@vapi.ai"],
    }

    with patch(
        "src.intelligence.web_enrichment.search_company_web",
        side_effect=RuntimeError("Tavily API down"),
    ):
        result = enrich_company_intelligence(base_data, domain="vapi.ai")

    assert result["company_name"] == "Vapi"
    assert result["contact_points"] == ["support@vapi.ai"]
    assert result["web_enrichment"]["search_performed"] is False
    assert len(result["web_enrichment"]["errors"]) == 1


def test_phone_concatenated_emails_rejected():
    from src.intelligence.web_enrichment import is_valid_public_business_email

    assert is_valid_public_business_email("info@postman.com") is True
    assert is_valid_public_business_email("info-jp@postman.com") is True
    assert is_valid_public_business_email("6470info@postman.com") is False
    assert is_valid_public_business_email("81-3-6843-3777info-jp@postman.com") is False
    assert is_valid_public_business_email("logo@2x.png") is False
