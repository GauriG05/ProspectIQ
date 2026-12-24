
import csv
import json
import re
from datetime import UTC, datetime
from pathlib import Path

OUTPUT_DIR = Path("output")

CSV_FIELDNAMES = [
    "input_domain",
    "company_name",
    "company_overview",
    "industry",
    "target_audience",
    "leadership",
    "leadership_details",
    "unverified_leadership_candidates",
    "contact_points",
    "data_confidence_score",
    "scoring_basis",
    "score_breakdown",
    "search_performed",
    "leadership_candidates_accepted",
    "evidence_sources_count",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "estimated_cost_usd",
    "pages_attempted",
    "pages_successful",
    "pages_failed",
    "claim_evidence_count",
    "verified_claims_count",
    "unverified_claims_count",
    "claim_evidence",
    "agent_pages_selected",
    "agent_stop_reason",
    "evaluation_status",
    "llm_calls",
    "total_input_tokens",
    "total_output_tokens",
    "usage_available",
    "cost_is_estimate",
]


def _format_leader_summary(leader: dict) -> str:
    """Format a leader dict into readable text with optional evidence tier."""
    name = leader.get("name", "")
    role = leader.get("role", "")
    tier = leader.get("evidence_tier")
    if tier:
        return f"{name} ({role}) [{tier}]"
    return f"{name} ({role})"


def _build_csv_row(data: dict, domain: str = "") -> dict:
    """Build a consistently aligned CSV row dict from a company result."""
    company = data.get("company_intelligence", {}) or {}
    enrichment = data.get("web_enrichment", {}) or {}
    usage = data.get("usage", {}) or {}
    crawl_summary = data.get("crawl_summary", {}) or {}

    leadership_list = company.get("leadership", []) or []
    unverified_list = company.get("unverified_leadership_candidates", []) or []

    leadership = "; ".join(_format_leader_summary(leader) for leader in leadership_list)
    leadership_details = json.dumps(leadership_list, ensure_ascii=False)
    unverified_candidates = json.dumps(unverified_list, ensure_ascii=False)

    target_audience = "; ".join(company.get("target_audience", []) or [])
    contact_points = "; ".join(company.get("contact_points", []) or [])
    score_breakdown = json.dumps(company.get("score_breakdown", {}) or {}, ensure_ascii=False)

    pages_attempted = crawl_summary.get("pages_attempted", data.get("pages_attempted", 0))
    pages_successful = crawl_summary.get("pages_successful", data.get("pages_successful", 0))
    pages_failed = crawl_summary.get("pages_failed", data.get("pages_failed", 0))

    estimated_cost = usage.get("estimated_cost_usd")
    claims = data.get("claim_evidence", []) or []
    verified_claims = sum(
        1 for c in claims if isinstance(c, dict) and c.get("verification_status") == "verified"
    )
    unverified_claims = sum(
        1 for c in claims if isinstance(c, dict) and c.get("verification_status") == "unverified"
    )
    agent_trace = data.get("agent_trace", {}) or {}
    evaluation = data.get("evaluation", {}) or {}

    return {
        "input_domain": data.get("input_domain", domain),
        "company_name": company.get("company_name", ""),
        "company_overview": company.get("company_overview", ""),
        "industry": company.get("industry") or "",
        "target_audience": target_audience,
        "leadership": leadership,
        "leadership_details": leadership_details,
        "unverified_leadership_candidates": unverified_candidates,
        "contact_points": contact_points,
        "data_confidence_score": company.get("data_confidence_score", ""),
        "scoring_basis": company.get("scoring_basis", ""),
        "score_breakdown": score_breakdown,
        "search_performed": enrichment.get("search_performed", False),
        "leadership_candidates_accepted": enrichment.get("leadership_candidates_accepted", 0),
        "evidence_sources_count": enrichment.get("evidence_sources_count", 0),
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "estimated_cost_usd": "" if estimated_cost is None else estimated_cost,
        "pages_attempted": pages_attempted,
        "pages_successful": pages_successful,
        "pages_failed": pages_failed,
        "claim_evidence_count": len(claims),
        "verified_claims_count": verified_claims,
        "unverified_claims_count": unverified_claims,
        "claim_evidence": json.dumps(claims, ensure_ascii=False),
        "agent_pages_selected": agent_trace.get("pages_selected", 0),
        "agent_stop_reason": agent_trace.get("stop_reason", ""),
        "evaluation_status": evaluation.get("status", "not_run"),
        "llm_calls": usage.get("llm_calls", len(usage.get("calls") or [])),
        "total_input_tokens": usage.get("total_input_tokens", usage.get("prompt_tokens", 0)),
        "total_output_tokens": usage.get("total_output_tokens", usage.get("completion_tokens", 0)),
        "usage_available": usage.get("usage_available", True),
        "cost_is_estimate": usage.get("cost_is_estimate", True),
    }


def export_to_csv(
    data: dict,
    domain: str,
    output_dir: Path | None = None,
) -> str:
    """
    Save company intelligence as a single-row CSV file.
    """
    target_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    safe_domain = re.sub(
        r"[^a-zA-Z0-9.-]",
        "_",
        domain,
    ).replace(".", "_")

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    filename = f"{safe_domain}_{timestamp}.csv"
    file_path = target_dir / filename

    row = _build_csv_row(data, domain=domain)

    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerow(row)

    return str(file_path)


def export_batch_to_csv(
    results: list[dict],
    filename_prefix: str = "batch_summary",
    output_dir: Path | None = None,
) -> str:
    """
    Export multiple successful company results into a consolidated CSV file.
    """
    target_dir = Path(output_dir) if output_dir else OUTPUT_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    file_path = target_dir / f"{filename_prefix}_{timestamp}.csv"

    with file_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        for result in results:
            row = _build_csv_row(result, domain=result.get("input_domain", ""))
            writer.writerow(row)

    return str(file_path)
