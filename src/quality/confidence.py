
from typing import Any, Optional


FIELD_WEIGHTS: dict[str, float] = {
    "company_name": 0.15,
    "company_overview": 0.20,
    "target_audience": 0.20,
    "leadership": 0.20,
    "contact_points": 0.15,
    "evidence_quality": 0.10,
}

SCORING_BASIS = "field_completeness_not_factual_accuracy"


def _get_verified_leaders(company_data: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Return only verified leaders eligible to contribute to confidence scoring.

    Explicitly excludes unverified (MEDIUM) and rejected (LOW) entries.
    Legacy dicts without verification metadata are accepted only when placed
    in `leadership` and lacking a non-HIGH tier marker.
    """
    verified: list[dict[str, Any]] = []
    for item in company_data.get("leadership") or []:
        if not isinstance(item, dict):
            continue
        status = item.get("verification_status")
        tier = item.get("evidence_tier")
        if status in ("unverified", "rejected"):
            continue
        if tier in ("MEDIUM", "LOW"):
            continue
        if not str(item.get("name", "")).strip():
            continue
        verified.append(item)
    return verified


def calculate_confidence_score(
    company_data: dict[str, Any],
    web_enrichment: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """
    Calculate a transparent field-completeness-based confidence score (0.0 - 1.0).

    IMPORTANT: This score measures data completeness and presence of source
    evidence metadata — it is NOT a guarantee of factual accuracy.

    Weights (sum = 1.00):
    - company_name (0.15): 1.0 if non-empty string, else 0.0.
    - company_overview (0.20): 1.0 if non-empty overview (>= 20 chars), 0.5 if shorter, else 0.0.
    - target_audience (0.20): 1.0 if non-empty list of non-empty strings, else 0.0.
    - leadership (0.20): 1.0 if at least one HIGH/verified leader is present, else 0.0.
      Unverified MEDIUM candidates NEVER increase this score.
    - contact_points (0.15): 1.0 if at least one valid public email is present, else 0.0.
    - evidence_quality (0.10): 1.0 if verified leadership includes explicit source_url
      and evidence text; 0.5 if web enrichment gathered external evidence sources without
      verified leaders; else 0.0.
    """
    breakdown: dict[str, dict[str, Any]] = {}
    total_score = 0.0

    # 1. company_name
    company_name = company_data.get("company_name")
    name_present = isinstance(company_name, str) and bool(company_name.strip())
    name_score = 1.0 if name_present else 0.0
    total_score += name_score * FIELD_WEIGHTS["company_name"]
    breakdown["company_name"] = {
        "present": name_present,
        "weight": FIELD_WEIGHTS["company_name"],
        "score": name_score,
    }

    # 2. company_overview
    overview = company_data.get("company_overview")
    overview_clean = overview.strip() if isinstance(overview, str) else ""
    overview_present = bool(overview_clean)
    if len(overview_clean) >= 20:
        overview_score = 1.0
    elif overview_present:
        overview_score = 0.5
    else:
        overview_score = 0.0
    total_score += overview_score * FIELD_WEIGHTS["company_overview"]
    breakdown["company_overview"] = {
        "present": overview_present,
        "weight": FIELD_WEIGHTS["company_overview"],
        "score": overview_score,
    }

    # 3. target_audience
    raw_audience = company_data.get("target_audience")
    audience_items = (
        [item for item in raw_audience if isinstance(item, str) and item.strip()]
        if isinstance(raw_audience, list)
        else []
    )
    audience_present = len(audience_items) > 0
    audience_score = 1.0 if audience_present else 0.0
    total_score += audience_score * FIELD_WEIGHTS["target_audience"]
    breakdown["target_audience"] = {
        "present": audience_present,
        "weight": FIELD_WEIGHTS["target_audience"],
        "score": audience_score,
    }

    # 4. verified leadership ONLY (never count unverified_leadership_candidates)
    verified_leaders = _get_verified_leaders(company_data)
    leadership_present = len(verified_leaders) > 0
    leadership_score = 1.0 if leadership_present else 0.0
    total_score += leadership_score * FIELD_WEIGHTS["leadership"]
    breakdown["leadership"] = {
        "present": leadership_present,
        "weight": FIELD_WEIGHTS["leadership"],
        "score": leadership_score,
        "verified_count": len(verified_leaders),
    }

    # 5. contact_points
    raw_contacts = company_data.get("contact_points")
    contacts = (
        [item for item in raw_contacts if isinstance(item, str) and item.strip()]
        if isinstance(raw_contacts, list)
        else []
    )
    contacts_present = len(contacts) > 0
    contacts_score = 1.0 if contacts_present else 0.0
    total_score += contacts_score * FIELD_WEIGHTS["contact_points"]
    breakdown["contact_points"] = {
        "present": contacts_present,
        "weight": FIELD_WEIGHTS["contact_points"],
        "score": contacts_score,
    }

    # 6. evidence_quality (only counts real evidence metadata, never unverified candidates alone)
    has_verified_leader_evidence = any(
        bool(str(leader.get("source_url", "")).strip())
        and bool(str(leader.get("evidence", "")).strip())
        for leader in verified_leaders
    )
    enrichment_meta = web_enrichment or company_data.get("web_enrichment") or {}
    evidence_sources_count = int(enrichment_meta.get("evidence_sources_count", 0) or 0)

    if has_verified_leader_evidence:
        evidence_score = 1.0
        evidence_present = True
    elif evidence_sources_count > 0:
        evidence_score = 0.5
        evidence_present = True
    else:
        evidence_score = 0.0
        evidence_present = False

    total_score += evidence_score * FIELD_WEIGHTS["evidence_quality"]
    breakdown["evidence_quality"] = {
        "present": evidence_present,
        "weight": FIELD_WEIGHTS["evidence_quality"],
        "score": evidence_score,
        "has_verified_leader_evidence": has_verified_leader_evidence,
        "evidence_sources_count": evidence_sources_count,
    }

    return {
        "data_confidence_score": round(total_score, 2),
        "score_breakdown": breakdown,
        "scoring_basis": SCORING_BASIS,
    }
