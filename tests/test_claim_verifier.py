from src.models.claims import ClaimEvidence
from src.quality.claim_verifier import (
    build_and_verify_claims,
    classify_source_tier,
    deduplicate_claims,
    summarize_claim_evidence,
    verify_claim,
)


def test_classify_source_tier():
    assert classify_source_tier("https://vapi.ai/about", "vapi.ai") == (
        "official_website",
        "HIGH",
        "verified",
    )
    assert classify_source_tier("https://www.linkedin.com/in/nikhilro", "vapi.ai") == (
        "linkedin_profile",
        "HIGH",
        "verified",
    )
    assert classify_source_tier("https://theorg.com/org/vapi-ai", "vapi.ai") == (
        "reputable_third_party",
        "MEDIUM",
        "unverified",
    )
    assert classify_source_tier("https://unknownblog.example/post", "vapi.ai") == (
        "external_web",
        "MEDIUM",
        "unverified",
    )
    assert classify_source_tier(None, "vapi.ai") == ("unknown", "LOW", "rejected")


def test_verify_claim_valid_official_source():
    sources = {
        "https://vapi.ai/about": {
            "title": "Vapi",
            "content": "Vapi provides infrastructure for building Voice AI agents for enterprises.",
        }
    }
    claim = verify_claim(
        {
            "field": "industry",
            "value": "Voice AI",
            "source_url": "https://vapi.ai/about",
            "evidence_excerpt": "building Voice AI agents",
        },
        sources=sources,
        domain="vapi.ai",
    )
    assert claim.evidence_tier == "HIGH"
    assert claim.verification_status == "verified"
    assert claim.source_type == "official_website"


def test_verify_claim_rejects_invalid_excerpt_and_missing_source():
    sources = {
        "https://vapi.ai": {
            "title": "Vapi",
            "content": "Vapi builds voice agents.",
        }
    }
    bad_excerpt = verify_claim(
        {
            "field": "industry",
            "value": "Voice AI",
            "source_url": "https://vapi.ai",
            "evidence_excerpt": "This fabricated quote does not exist on the site.",
        },
        sources=sources,
        domain="vapi.ai",
    )
    assert bad_excerpt.evidence_tier == "LOW"
    assert bad_excerpt.verification_status == "rejected"

    missing_source = verify_claim(
        {
            "field": "company_name",
            "value": "Vapi",
            "source_url": None,
            "evidence_excerpt": "Vapi builds voice agents.",
        },
        sources=sources,
        domain="vapi.ai",
    )
    assert missing_source.evidence_tier == "LOW"
    assert missing_source.verification_status == "rejected"

    unsupported_value = verify_claim(
        {
            "field": "industry",
            "value": "Biotechnology",
            "source_url": "https://vapi.ai",
            "evidence_excerpt": "Vapi builds voice agents.",
        },
        sources=sources,
        domain="vapi.ai",
    )
    assert unsupported_value.verification_status == "rejected"


def test_verify_claim_medium_third_party_stays_unverified():
    sources = {
        "https://www.crunchbase.com/organization/vapi": {
            "title": "Vapi - Crunchbase",
            "content": "Vapi operates in the Conversational Voice AI market.",
        }
    }
    claim = verify_claim(
        {
            "field": "industry",
            "value": "Voice AI",
            "source_url": "https://www.crunchbase.com/organization/vapi",
            "evidence_excerpt": "Conversational Voice AI market",
        },
        sources=sources,
        domain="vapi.ai",
    )
    assert claim.evidence_tier == "MEDIUM"
    assert claim.verification_status == "unverified"


def test_deduplicate_claims_prefers_higher_tier():
    low = ClaimEvidence(
        field="industry",
        value="Voice AI",
        source_url="https://vapi.ai",
        evidence_excerpt="Voice AI",
        evidence_tier="MEDIUM",
        verification_status="unverified",
        source_type="reputable_third_party",
    )
    high = ClaimEvidence(
        field="industry",
        value="Voice AI",
        source_url="https://vapi.ai",
        evidence_excerpt="Voice AI platform for developers",
        evidence_tier="HIGH",
        verification_status="verified",
        source_type="official_website",
    )
    deduped = deduplicate_claims([low, high])
    assert len(deduped) == 1
    assert deduped[0].evidence_tier == "HIGH"


def test_build_and_verify_claims_end_to_end():
    company_data = {
        "company_name": "Vapi",
        "company_overview": "Vapi provides a platform for building voice AI agents. Enterprises deploy scalable customer support interfaces.",
        "industry": "Voice AI",
        "target_audience": ["Enterprises", "Unrelated Imaginary Segment"],
        "leadership": [
            {
                "name": "Nikhil Gupta",
                "role": "Founder, CTO",
                "source_url": "https://www.linkedin.com/in/nikhilro",
                "evidence": "Nikhil Gupta - Founder, CTO @ Vapi",
                "evidence_tier": "HIGH",
                "verification_status": "verified",
            }
        ],
        "unverified_leadership_candidates": [
            {
                "name": "Jordan Dearsley",
                "role": "Founder, CEO",
                "source_url": "https://theorg.com/org/vapi-ai/teams/executive-leadership",
                "evidence": "Jordan Dearsley, Founder, CEO",
                "evidence_tier": "MEDIUM",
                "verification_status": "unverified",
            }
        ],
        "contact_points": ["support@vapi.ai"],
    }
    pages = [
        {
            "source_url": "https://vapi.ai/",
            "title": "Vapi",
            "content": "Vapi provides a platform for building voice AI agents for enterprises.",
            "emails": [],
        }
    ]
    claims = build_and_verify_claims(
        company_data=company_data,
        crawled_pages=pages,
        domain="vapi.ai",
        contact_sources=[{"email": "support@vapi.ai", "source_url": "https://docs.vapi.ai/support"}],
    )
    summary = summarize_claim_evidence(claims)
    assert summary["verified"] >= 4
    assert summary["unverified"] == 1
    assert summary["rejected"] == 1  # "Unrelated Imaginary Segment"
    rejected_values = [c["value"] for c in claims if c["verification_status"] == "rejected"]
    assert "Unrelated Imaginary Segment" in rejected_values
