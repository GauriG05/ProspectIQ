import csv
import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.models.company import CompanyIntelligence, Leader
from src.output.csv_exporter import CSV_FIELDNAMES, export_batch_to_csv, export_to_csv
from src.output.json_exporter import export_to_json
from src.quality.confidence import SCORING_BASIS, calculate_confidence_score


def test_leader_model_validation():
    valid = Leader.model_validate({
        "name": "Abhinav Asthana",
        "role": "CEO & Co-founder",
        "linkedin_url": "https://www.linkedin.com/in/abhinavasthana",
        "source_url": "https://www.postman.com/company/",
        "evidence": "Abhinav Asthana is CEO & Co-founder of Postman.",
        "evidence_tier": "HIGH",
        "verification_status": "verified",
    })
    assert valid.evidence_tier == "HIGH"

    # Reject company LinkedIn URL
    with pytest.raises(ValidationError):
        Leader.model_validate({
            "name": "Abhinav Asthana",
            "role": "CEO",
            "linkedin_url": "https://www.linkedin.com/company/postman-platform",
            "source_url": "https://www.postman.com/company/",
            "evidence": "Abhinav Asthana is CEO.",
        })

    # Reject missing source_url / evidence
    with pytest.raises(ValidationError):
        Leader.model_validate({
            "name": "Abhinav Asthana",
            "role": "CEO",
        })


def test_confidence_score_excludes_unverified_candidates():
    data_without_unverified = {
        "company_name": "Vapi",
        "company_overview": "Vapi provides voice AI infrastructure. Teams deploy reliable voice agents.",
        "target_audience": ["Developers"],
        "leadership": [],
        "unverified_leadership_candidates": [],
        "contact_points": [],
    }
    data_with_unverified = {
        **data_without_unverified,
        "unverified_leadership_candidates": [
            {
                "name": "Nikhil Gupta",
                "role": "CTO",
                "source_url": "https://www.ycombinator.com/companies/vapi",
                "evidence": "Nikhil Gupta is CTO at Vapi.",
                "evidence_tier": "MEDIUM",
                "verification_status": "unverified",
            }
        ],
    }

    score_a = calculate_confidence_score(data_without_unverified)
    score_b = calculate_confidence_score(data_with_unverified)

    assert score_a["scoring_basis"] == SCORING_BASIS
    assert score_a["data_confidence_score"] == score_b["data_confidence_score"]
    assert score_b["score_breakdown"]["leadership"]["present"] is False


def test_confidence_score_full_verified_company():
    company = {
        "company_name": "Postman",
        "company_overview": "Postman provides an API platform for building APIs. It streamlines collaboration for engineering teams.",
        "target_audience": ["Developers", "Enterprises"],
        "leadership": [
            {
                "name": "Abhinav Asthana",
                "role": "CEO & Co-founder",
                "source_url": "https://www.postman.com/company/",
                "evidence": "Abhinav Asthana is CEO & Co-founder of Postman.",
                "evidence_tier": "HIGH",
                "verification_status": "verified",
            }
        ],
        "contact_points": ["info@postman.com"],
    }
    result = calculate_confidence_score(company)
    assert result["data_confidence_score"] == 1.0
    assert result["score_breakdown"]["evidence_quality"]["score"] == 1.0


def test_json_and_csv_exporters(tmp_path: Path):
    sample = {
        "input_domain": "acme.com",
        "company_intelligence": {
            "company_name": "Acme",
            "company_overview": "Acme builds cloud APIs. Teams ship faster.",
            "industry": "Developer Tools",
            "target_audience": ["Developers"],
            "leadership": [
                {
                    "name": "Jane Doe",
                    "role": "CEO",
                    "linkedin_url": None,
                    "source_url": "https://acme.com/about",
                    "evidence": "Jane Doe is CEO.",
                    "evidence_tier": "HIGH",
                    "verification_status": "verified",
                }
            ],
            "unverified_leadership_candidates": [],
            "contact_points": ["info@acme.com"],
            "data_confidence_score": 1.0,
            "scoring_basis": SCORING_BASIS,
            "score_breakdown": {"company_name": {"present": True}},
        },
        "web_enrichment": {
            "search_performed": True,
            "leadership_candidates_accepted": 1,
            "evidence_sources_count": 3,
            "evidence": [],
        },
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "estimated_cost_usd": None,
        },
        "crawl_summary": {
            "pages_attempted": 2,
            "pages_successful": 2,
            "pages_failed": 0,
        },
    }

    json_file = Path(export_to_json(sample, "acme.com", output_dir=tmp_path))
    csv_file = Path(export_to_csv(sample, "acme.com", output_dir=tmp_path))
    batch_file = Path(export_batch_to_csv([sample], output_dir=tmp_path))

    loaded = json.loads(json_file.read_text(encoding="utf-8"))
    assert loaded["input_domain"] == "acme.com"
    assert loaded["usage"]["total_tokens"] == 150

    with csv_file.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == CSV_FIELDNAMES
        rows = list(reader)
        assert len(rows) == 1
        assert rows[0]["company_name"] == "Acme"
        assert rows[0]["total_tokens"] == "150"
        assert rows[0]["estimated_cost_usd"] == ""
        assert json.loads(rows[0]["leadership_details"])[0]["name"] == "Jane Doe"

    with batch_file.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
        assert len(rows) == 1
