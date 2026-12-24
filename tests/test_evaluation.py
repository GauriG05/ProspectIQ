from evaluation.dataset import GoldCompany, GoldDataset, GoldLeader, load_gold_dataset
from evaluation.metrics import (
    compute_claim_metrics,
    compute_list_prf,
    evaluate_overview_rubric,
    evaluate_predictions,
    exact_match_accuracy,
)


def test_exact_match_accuracy_and_empty():
    assert exact_match_accuracy([]) is None
    assert exact_match_accuracy([("Postman", "postman"), ("Vapi", "Supabase")]) == 0.5


def test_compute_list_prf_and_undefined_cases():
    prf = compute_list_prf(["a@x.com", "b@x.com", "bad@x.com"], ["a@x.com", "b@x.com", "c@x.com"])
    assert prf["tp"] == 2
    assert prf["fp"] == 1
    assert prf["fn"] == 1
    assert prf["precision"] == round(2 / 3, 4)
    assert prf["recall"] == round(2 / 3, 4)
    assert prf["f1"] == round(2 / 3, 4)

    empty = compute_list_prf([], [])
    assert empty["precision"] is None
    assert empty["recall"] is None
    assert empty["f1"] is None


def test_overview_rubric_and_claim_metrics_null_handling():
    ok = evaluate_overview_rubric(
        "Acme builds voice AI agents for enterprises. Developers deploy scalable workflows quickly.",
        ["voice", "ai", "agents"],
    )
    assert ok["rubric_pass"] is True
    assert ok["sentence_count"] == 2

    bad = evaluate_overview_rubric("One sentence only.", ["voice"])
    assert bad["rubric_pass"] is False

    empty_claims = compute_claim_metrics([])
    assert empty_claims["evidence_verification_rate"] is None
    assert empty_claims["unsupported_claim_rate"] is None

    measured = compute_claim_metrics(
        [
            {"verification_status": "verified"},
            {"verification_status": "verified"},
            {"verification_status": "unverified"},
            {"verification_status": "rejected"},
        ]
    )
    assert measured["evidence_verification_rate"] == 0.5
    assert measured["unsupported_claim_rate"] == 0.25


def test_evaluate_predictions_against_gold_dataset():
    gold = GoldDataset(
        dataset_version="test",
        description="Unit test dataset",
        companies=[
            GoldCompany(
                domain="acme.com",
                company_name="Acme",
                industry="Voice AI",
                industry_aliases=["voice ai"],
                overview_key_concepts=["voice", "agents"],
                target_audience=["enterprises", "developers"],
                leadership=[
                    GoldLeader(name="Jane Doe", role="CEO", source_url="https://acme.com/about"),
                    GoldLeader(name="John Roe", role="CTO", source_url="https://acme.com/about"),
                ],
                contact_points=["info@acme.com"],
                verified_date="2026-12-24",
            )
        ],
    )
    preds = {
        "acme.com": {
            "input_domain": "acme.com",
            "company_intelligence": {
                "company_name": "Acme",
                "company_overview": "Acme builds voice agents for enterprise teams. It simplifies deployments.",
                "industry": "Voice AI",
                "target_audience": ["Enterprises using AI", "Developers"],
                "leadership": [
                    {
                        "name": "Jane Doe",
                        "role": "CEO",
                        "source_url": "https://acme.com/about",
                        "evidence": "Jane Doe is CEO.",
                        "evidence_tier": "HIGH",
                        "verification_status": "verified",
                    }
                ],
                "unverified_leadership_candidates": [],
                "contact_points": ["info@acme.com"],
            },
            "claim_evidence": [
                {"verification_status": "verified"},
                {"verification_status": "rejected"},
            ],
        }
    }
    report = evaluate_predictions(gold, preds, model_name="test-model", prompt_version="test")
    s = report["evaluation_summary"]
    assert s["company_name_accuracy"] == 1.0
    assert s["industry_accuracy"] == 1.0
    assert s["leadership_precision"] == 1.0
    assert s["leadership_recall"] == 0.5
    assert s["email_precision"] == 1.0
    assert s["email_recall"] == 1.0
    assert s["evidence_verification_rate"] == 0.5
    assert s["unsupported_claim_rate"] == 0.5
    assert s["structured_output_validation_rate"] == 1.0


def test_real_gold_dataset_loads_and_validates():
    ds = load_gold_dataset()
    domains = [c.domain for c in ds.companies]
    assert domains == ["postman.com", "supabase.com", "vapi.ai"]
    assert len(ds.limitations) >= 1
