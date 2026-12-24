import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.output.csv_exporter import CSV_FIELDNAMES, export_batch_to_csv, export_to_csv
from src.output.json_exporter import export_to_json
from src.utils.usage import (
    UsageTracker,
    aggregate_batch_usage,
    calculate_estimated_cost_usd,
    extract_api_usage,
)


def _clear_pricing_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        "LLM_INPUT_COST_PER_1M_TOKENS",
        "LLM_OUTPUT_COST_PER_1M_TOKENS",
        "GROQ_INPUT_COST_PER_1M_TOKENS",
        "GROQ_OUTPUT_COST_PER_1M_TOKENS",
    ):
        monkeypatch.delenv(var, raising=False)


def test_extract_api_usage_actual_and_missing():
    completion = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=1200, completion_tokens=300, total_tokens=1500)
    )
    assert extract_api_usage(completion) == {
        "prompt_tokens": 1200,
        "completion_tokens": 300,
        "total_tokens": 1500,
        "usage_available": True,
    }

    missing = SimpleNamespace(usage=None)
    assert extract_api_usage(missing) == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "usage_available": False,
    }

    empty_obj = SimpleNamespace(
        usage=SimpleNamespace(prompt_tokens=None, completion_tokens=None, total_tokens=None)
    )
    assert extract_api_usage(empty_obj)["usage_available"] is False


def test_cost_calculation_pricing_variants(monkeypatch: pytest.MonkeyPatch):
    _clear_pricing_env(monkeypatch)
    # Missing pricing -> None
    assert calculate_estimated_cost_usd(1000, 500) is None

    # Primary LLM_* vars
    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_TOKENS", "2.00")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_TOKENS", "4.00")
    # 500k in ($1.00) + 250k out ($1.00) = $2.00
    assert calculate_estimated_cost_usd(500_000, 250_000) == 2.0

    # Zero pricing is valid -> 0.0 (not None)
    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_TOKENS", "0")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_TOKENS", "0.0")
    assert calculate_estimated_cost_usd(10_000, 5_000) == 0.0

    # Invalid pricing values -> None
    for bad in ("abc", "-0.5", "nan", "inf", "  "):
        monkeypatch.setenv("LLM_INPUT_COST_PER_1M_TOKENS", bad)
        monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_TOKENS", "1.0")
        assert calculate_estimated_cost_usd(1000, 500) is None

    # Missing usage metadata -> None even when pricing is configured
    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_TOKENS", "1.0")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_TOKENS", "2.0")
    assert calculate_estimated_cost_usd(1000, 500, usage_available=False) is None


def test_usage_tracker_multiple_calls_and_metadata(monkeypatch: pytest.MonkeyPatch):
    _clear_pricing_env(monkeypatch)
    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_TOKENS", "1.00")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_TOKENS", "2.00")

    tracker = UsageTracker(domain="postman.com", provider="groq")
    tracker.record(
        stage="company_extraction",
        usage={"prompt_tokens": 4000, "completion_tokens": 1000, "total_tokens": 5000, "usage_available": True},
        model="openai/gpt-oss-120b",
    )
    tracker.record(
        stage="leadership_verification",
        usage={"prompt_tokens": 3000, "completion_tokens": 500, "total_tokens": 3500, "usage_available": True},
        model="openai/gpt-oss-120b",
    )

    summary = tracker.summary()
    assert summary["provider"] == "groq"
    assert summary["domain"] == "postman.com"
    assert summary["llm_calls"] == 2
    assert summary["total_input_tokens"] == 7000
    assert summary["total_output_tokens"] == 1500
    assert summary["prompt_tokens"] == 7000
    assert summary["completion_tokens"] == 1500
    assert summary["total_tokens"] == 8500
    assert summary["usage_available"] is True
    assert summary["cost_is_estimate"] is True
    assert summary["pricing_configured"] is True
    # (7000/1e6)*1.0 + (1500/1e6)*2.0 = 0.007 + 0.003 = 0.01
    assert summary["estimated_cost_usd"] == 0.01
    assert all("timestamp_utc" in call for call in summary["calls"])
    assert all(call["domain"] == "postman.com" for call in summary["calls"])


def test_usage_tracker_missing_metadata_and_zero_tokens(monkeypatch: pytest.MonkeyPatch):
    _clear_pricing_env(monkeypatch)
    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_TOKENS", "1.00")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_TOKENS", "2.00")

    # Missing metadata -> summary marks unavailable and cost None
    missing_tracker = UsageTracker(domain="acme.com")
    missing_tracker.record(
        stage="company_extraction",
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usage_available": False},
        model="openai/gpt-oss-120b",
    )
    missing_summary = missing_tracker.summary()
    assert missing_summary["llm_calls"] == 1
    assert missing_summary["usage_available"] is False
    assert missing_summary["estimated_cost_usd"] is None

    # Zero tokens with valid metadata -> cost 0.0
    zero_tracker = UsageTracker(domain="acme.com")
    zero_tracker.record(
        stage="company_extraction",
        usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "usage_available": True},
        model="openai/gpt-oss-120b",
    )
    zero_summary = zero_tracker.summary()
    assert zero_summary["total_tokens"] == 0
    assert zero_summary["usage_available"] is True
    assert zero_summary["estimated_cost_usd"] == 0.0


def test_aggregate_batch_usage_complete_and_incomplete(monkeypatch: pytest.MonkeyPatch):
    _clear_pricing_env(monkeypatch)
    monkeypatch.setenv("LLM_INPUT_COST_PER_1M_TOKENS", "1.00")
    monkeypatch.setenv("LLM_OUTPUT_COST_PER_1M_TOKENS", "2.00")

    company_a = {
        "input_domain": "a.com",
        "usage": {
            "total_input_tokens": 1000,
            "total_output_tokens": 500,
            "total_tokens": 1500,
            "llm_calls": 2,
            "usage_available": True,
            "estimated_cost_usd": 0.002,
        },
    }
    company_b = {
        "input_domain": "b.com",
        "usage": {
            "total_input_tokens": 2000,
            "total_output_tokens": 1000,
            "total_tokens": 3000,
            "llm_calls": 1,
            "usage_available": True,
            "estimated_cost_usd": 0.004,
        },
    }

    agg = aggregate_batch_usage([company_a, company_b])
    assert agg["companies_processed"] == 2
    assert agg["total_llm_calls"] == 3
    assert agg["total_input_tokens"] == 3000
    assert agg["total_output_tokens"] == 1500
    assert agg["total_tokens"] == 4500
    assert agg["estimated_cost_usd"] == 0.006
    assert agg["usage_available"] is True
    assert agg["cost_is_estimate"] is True

    # If one company has missing cost, batch total must return None.
    company_c_missing_cost = {
        "input_domain": "c.com",
        "usage": {
            "total_input_tokens": 500,
            "total_output_tokens": 100,
            "total_tokens": 600,
            "llm_calls": 1,
            "usage_available": True,
            "estimated_cost_usd": None,
        },
    }
    agg_incomplete = aggregate_batch_usage([company_a, company_c_missing_cost])
    assert agg_incomplete["total_tokens"] == 2100
    assert agg_incomplete["estimated_cost_usd"] is None


def test_usage_fields_exported_in_json_and_csv(tmp_path: Path):
    payload = {
        "input_domain": "acme.com",
        "company_intelligence": {
            "company_name": "Acme",
            "company_overview": "Acme builds cloud APIs. Teams ship faster.",
            "industry": "Software",
            "target_audience": ["Developers"],
            "leadership": [],
            "unverified_leadership_candidates": [],
            "contact_points": [],
            "data_confidence_score": 0.55,
            "scoring_basis": "field_completeness_not_factual_accuracy",
            "score_breakdown": {},
        },
        "web_enrichment": {
            "search_performed": False,
            "leadership_candidates_accepted": 0,
            "evidence_sources_count": 0,
            "evidence": [],
        },
        "usage": {
            "provider": "groq",
            "domain": "acme.com",
            "prompt_tokens": 1000,
            "completion_tokens": 250,
            "total_input_tokens": 1000,
            "total_output_tokens": 250,
            "total_tokens": 1250,
            "llm_calls": 2,
            "usage_available": True,
            "cost_is_estimate": True,
            "estimated_cost_usd": 0.0015,
            "calls": [],
        },
        "crawl_summary": {
            "pages_attempted": 1,
            "pages_successful": 1,
            "pages_failed": 0,
        },
    }

    jp = Path(export_to_json(payload, "acme.com", output_dir=tmp_path))
    cp = Path(export_to_csv(payload, "acme.com", output_dir=tmp_path))
    bp = Path(export_batch_to_csv([payload], output_dir=tmp_path))

    loaded = json.loads(jp.read_text(encoding="utf-8"))
    assert loaded["usage"]["llm_calls"] == 2
    assert loaded["usage"]["total_input_tokens"] == 1000
    assert loaded["usage"]["total_output_tokens"] == 250
    assert loaded["usage"]["estimated_cost_usd"] == 0.0015

    for csv_path in (cp, bp):
        with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == CSV_FIELDNAMES
            rows = list(reader)
            assert len(rows) == 1
            assert rows[0]["llm_calls"] == "2"
            assert rows[0]["total_input_tokens"] == "1000"
            assert rows[0]["total_output_tokens"] == "250"
            assert rows[0]["usage_available"] == "True"
            assert rows[0]["cost_is_estimate"] == "True"
            assert rows[0]["estimated_cost_usd"] == "0.0015"
