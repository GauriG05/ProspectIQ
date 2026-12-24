import re
from typing import Any, Callable, Optional

from evaluation.dataset import GoldCompany, GoldDataset
from src.models.company import CompanyIntelligence


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def exact_match_accuracy(pairs: list[tuple[Optional[str], str]]) -> Optional[float]:
    """Compute case/whitespace-insensitive exact-match accuracy (None if empty)."""
    if not pairs:
        return None
    matches = sum(1 for pred, gold in pairs if pred is not None and _norm(pred) == _norm(gold))
    return round(matches / len(pairs), 4)


def industry_match_accuracy(
    records: list[tuple[Optional[str], str, list[str]]],
) -> Optional[float]:
    """
    Compute industry classification accuracy against the canonical label and
    explicitly documented aliases (None if empty).
    """
    if not records:
        return None
    matches = 0
    for pred, gold_label, aliases in records:
        if not pred:
            continue
        pred_norm = _norm(pred)
        accepted = {_norm(gold_label)} | {_norm(a) for a in aliases}
        if pred_norm in accepted:
            matches += 1
    return round(matches / len(records), 4)


def compute_list_prf(
    predicted: list[str],
    expected: list[str],
    match_fn: Optional[Callable[[str, str], bool]] = None,
) -> dict[str, Any]:
    """
    Compute precision, recall, and F1 for list-based fields.

    Returns None for metrics that are mathematically undefined (division by zero).
    """
    matcher = match_fn or (lambda p, g: _norm(p) == _norm(g))

    dedup_pred: list[str] = []
    seen_p: set[str] = set()
    for item in predicted:
        key = _norm(item)
        if key and key not in seen_p:
            seen_p.add(key)
            dedup_pred.append(item)

    dedup_gold: list[str] = []
    seen_g: set[str] = set()
    for item in expected:
        key = _norm(item)
        if key and key not in seen_g:
            seen_g.add(key)
            dedup_gold.append(item)

    matched_gold: set[int] = set()
    tp = 0

    for p_item in dedup_pred:
        for idx, g_item in enumerate(dedup_gold):
            if idx in matched_gold:
                continue
            if matcher(p_item, g_item):
                matched_gold.add(idx)
                tp += 1
                break

    fp = len(dedup_pred) - tp
    fn = len(dedup_gold) - tp

    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    else:
        f1 = None if (precision is None or recall is None) else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _audience_item_matches(predicted: str, gold_term: str) -> bool:
    """Match free-text audience phrases conservatively by substring containment."""
    return _norm(gold_term) in _norm(predicted)


def evaluate_overview_rubric(
    overview: Optional[str],
    key_concepts: list[str],
) -> dict[str, Any]:
    """
    Reproducible human-aligned rubric for company overviews.

    Intentionally does NOT fabricate a single numeric accuracy percentage.
    """
    text = (overview or "").strip()
    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", text)
        if s.strip()
    ]
    sentence_count = len(sentences)
    exactly_two = sentence_count == 2

    text_norm = _norm(text)
    matched_concepts = [c for c in key_concepts if _norm(c) in text_norm]
    missing_concepts = [c for c in key_concepts if _norm(c) not in text_norm]

    checks = {
        "non_empty": bool(text),
        "exactly_two_sentences": exactly_two,
        "covers_all_key_concepts": len(missing_concepts) == 0,
    }
    return {
        "rubric_pass": all(checks.values()),
        "sentence_count": sentence_count,
        "checks": checks,
        "matched_concepts": matched_concepts,
        "missing_concepts": missing_concepts,
        "note": "Evaluated via structural rubric (no synthetic numeric accuracy score).",
    }


def compute_claim_metrics(claims: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Compute evidence verification and unsupported claim rates across claims.

    Returns None when no claim-level evidence records exist.
    """
    if not claims:
        return {
            "total_claims": 0,
            "verified_claims": 0,
            "unverified_claims": 0,
            "rejected_claims": 0,
            "evidence_verification_rate": None,
            "unsupported_claim_rate": None,
            "note": "No claim_evidence records present in evaluated outputs.",
        }

    total = len(claims)
    verified = sum(1 for c in claims if c.get("verification_status") == "verified")
    unverified = sum(1 for c in claims if c.get("verification_status") == "unverified")
    rejected = sum(1 for c in claims if c.get("verification_status") == "rejected")

    return {
        "total_claims": total,
        "verified_claims": verified,
        "unverified_claims": unverified,
        "rejected_claims": rejected,
        "evidence_verification_rate": round(verified / total, 4),
        "unsupported_claim_rate": round(rejected / total, 4),
    }


def _check_structured_validation(result: dict[str, Any]) -> bool:
    """Validate whether a prediction's company_intelligence conforms to Pydantic."""
    ci = result.get("company_intelligence")
    if not isinstance(ci, dict):
        return False
    allowed = {
        k: v
        for k, v in ci.items()
        if k in CompanyIntelligence.model_fields
    }
    try:
        CompanyIntelligence.model_validate(allowed)
        return True
    except Exception:
        return False


def _aggregate_prf(items: list[dict[str, Any]]) -> dict[str, Any]:
    """Micro-average TP/FP/FN across companies."""
    tp = sum(i["tp"] for i in items)
    fp = sum(i["fp"] for i in items)
    fn = sum(i["fn"] for i in items)
    precision = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    recall = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = round(2 * precision * recall / (precision + recall), 4)
    else:
        f1 = None if (precision is None or recall is None) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def evaluate_predictions(
    gold_dataset: GoldDataset,
    predictions_by_domain: dict[str, dict[str, Any]],
    model_name: str = "openai/gpt-oss-120b",
    prompt_version: str = "v2",
    evaluated_date: str = "",
) -> dict[str, Any]:
    """
    Evaluate ProspectIQ predictions against the manually verified gold dataset.
    """
    name_pairs: list[tuple[Optional[str], str]] = []
    industry_records: list[tuple[Optional[str], str, list[str]]] = []
    audience_prfs: list[dict[str, Any]] = []
    email_prfs: list[dict[str, Any]] = []
    leadership_prfs: list[dict[str, Any]] = []
    validation_passes = 0
    evaluated_count = 0
    all_claims: list[dict[str, Any]] = []
    per_company: list[dict[str, Any]] = []
    missing_domains: list[str] = []

    for gold in gold_dataset.companies:
        pred = predictions_by_domain.get(gold.domain)
        if pred is None:
            missing_domains.append(gold.domain)
            continue

        evaluated_count += 1
        ci = pred.get("company_intelligence") or {}
        valid_schema = _check_structured_validation(pred)
        if valid_schema:
            validation_passes += 1

        pred_name = ci.get("company_name")
        pred_industry = ci.get("industry")
        pred_audience = list(ci.get("target_audience") or [])
        pred_emails = list(ci.get("contact_points") or [])
        pred_leaders = [
            str(leader.get("name", ""))
            for leader in (ci.get("leadership") or [])
            if isinstance(leader, dict) and leader.get("name")
        ]

        gold_leaders = [leader.name for leader in gold.leadership]

        name_pairs.append((pred_name, gold.company_name))
        industry_records.append((pred_industry, gold.industry, gold.industry_aliases))

        aud_prf = compute_list_prf(pred_audience, gold.target_audience, match_fn=_audience_item_matches)
        email_prf = compute_list_prf(pred_emails, gold.contact_points)
        lead_prf = compute_list_prf(pred_leaders, gold_leaders)
        overview_eval = evaluate_overview_rubric(ci.get("company_overview"), gold.overview_key_concepts)

        audience_prfs.append(aud_prf)
        email_prfs.append(email_prf)
        leadership_prfs.append(lead_prf)

        company_claims = list(pred.get("claim_evidence") or [])
        all_claims.extend(company_claims)

        per_company.append(
            {
                "domain": gold.domain,
                "structured_validation_passed": valid_schema,
                "company_name_match": bool(pred_name and _norm(pred_name) == _norm(gold.company_name)),
                "industry_match": bool(
                    pred_industry
                    and _norm(pred_industry) in ({_norm(gold.industry)} | {_norm(a) for a in gold.industry_aliases})
                ),
                "overview_rubric": overview_eval,
                "target_audience": aud_prf,
                "contact_points": email_prf,
                "leadership": lead_prf,
                "claim_metrics": compute_claim_metrics(company_claims),
                "notes": gold.notes,
            }
        )

    agg_aud = _aggregate_prf(audience_prfs) if audience_prfs else {"precision": None, "recall": None, "f1": None}
    agg_email = _aggregate_prf(email_prfs) if email_prfs else {"precision": None, "recall": None, "f1": None}
    agg_lead = _aggregate_prf(leadership_prfs) if leadership_prfs else {"precision": None, "recall": None, "f1": None}
    claim_summary = compute_claim_metrics(all_claims)

    validation_rate = round(validation_passes / evaluated_count, 4) if evaluated_count > 0 else None

    return {
        "metadata": {
            "dataset_version": gold_dataset.dataset_version,
            "model_name": model_name,
            "prompt_version": prompt_version,
            "evaluated_date": evaluated_date,
            "companies_in_dataset": len(gold_dataset.companies),
            "companies_evaluated": evaluated_count,
            "missing_domains": missing_domains,
        },
        "evaluation_summary": {
            "company_name_accuracy": exact_match_accuracy(name_pairs),
            "industry_accuracy": industry_match_accuracy(industry_records),
            "target_audience_precision": agg_aud["precision"],
            "target_audience_recall": agg_aud["recall"],
            "target_audience_f1": agg_aud["f1"],
            "email_precision": agg_email["precision"],
            "email_recall": agg_email["recall"],
            "email_f1": agg_email["f1"],
            "leadership_precision": agg_lead["precision"],
            "leadership_recall": agg_lead["recall"],
            "leadership_f1": agg_lead["f1"],
            "evidence_verification_rate": claim_summary["evidence_verification_rate"],
            "unsupported_claim_rate": claim_summary["unsupported_claim_rate"],
            "structured_output_validation_rate": validation_rate,
        },
        "claim_summary": claim_summary,
        "per_company": per_company,
        "dataset_limitations": list(gold_dataset.limitations),
    }
