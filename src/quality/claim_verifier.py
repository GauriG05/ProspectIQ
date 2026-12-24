import re
from typing import Any, Optional
from urllib.parse import urlparse

from src.intelligence.web_enrichment import (
    is_linkedin_profile_url,
    is_linkedin_url,
    is_official_domain,
    is_reputable_third_party_domain,
    normalize_url,
)
from src.models.claims import ClaimEvidence, SourceType
from src.models.company import EvidenceTier, VerificationStatus


STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "has", "have", "had", "into", "over", "under", "about", "their", "they",
    "its", "our", "your", "you", "can", "will", "not", "but", "who", "what",
    "how", "why", "all", "any", "more", "most", "such", "also", "across",
    "using", "used", "help", "helps", "enables", "enable", "provides", "provide",
    "offers", "offer", "build", "builds", "building", "platform", "service",
    "services", "solution", "solutions", "company", "business", "businesses",
    "tool", "tools", "teams", "team",
}


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _content_tokens(text: str) -> list[str]:
    return [
        tok
        for tok in re.findall(r"[a-zA-Z0-9]+", text.casefold())
        if len(tok) >= 3 and tok not in STOPWORDS
    ]


def _is_valid_http_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except Exception:
        return False


def classify_source_tier(
    source_url: Optional[str],
    domain: str,
) -> tuple[SourceType, EvidenceTier, VerificationStatus]:
    """
    Classify source authority strictly based on URL provenance.

    Note: A reputable or official source existing does NOT prove a claim is
    true on its own; excerpt and value checks still run conservatively.
    """
    if not source_url or not _is_valid_http_url(source_url):
        return "unknown", "LOW", "rejected"

    if domain and is_official_domain(source_url, domain):
        return "official_website", "HIGH", "verified"

    if is_linkedin_profile_url(source_url):
        return "linkedin_profile", "HIGH", "verified"

    if is_reputable_third_party_domain(source_url) or is_linkedin_url(source_url):
        return "reputable_third_party", "MEDIUM", "unverified"

    return "external_web", "MEDIUM", "unverified"


def _claim_key(claim: dict[str, Any]) -> tuple[str, str, str]:
    field = _normalize_whitespace(str(claim.get("field", "")))
    value = _normalize_whitespace(str(claim.get("value", "")))
    source = normalize_url(str(claim.get("source_url") or ""))
    return field, value, source


def _value_supported_by_excerpt(
    field: str,
    value: str,
    excerpt: str,
    source_text: str,
) -> bool:
    """
    Conservatively verify that the claim value is supported by the actual
    excerpt or source text (exact match for identifiers, token overlap for
    descriptive/synthesized fields).
    """
    value_norm = _normalize_whitespace(value)
    excerpt_norm = _normalize_whitespace(excerpt)
    source_norm = _normalize_whitespace(source_text)

    if not value_norm:
        return False

    if value_norm in excerpt_norm:
        return True

    # Exact identifier fields must appear verbatim in excerpt or source.
    if field in ("contact_points", "company_name"):
        return value_norm in excerpt_norm or value_norm in source_norm

    if field in ("leadership", "unverified_leadership_candidates"):
        # Expect candidate name (before " (") to appear verbatim in excerpt.
        name_part = value.split(" (", 1)[0].strip()
        return _normalize_whitespace(name_part) in excerpt_norm

    # Descriptive fields (industry, target_audience, company_overview):
    # require meaningful keyword overlap with the quoted excerpt itself.
    value_tokens = set(_content_tokens(value))
    if not value_tokens:
        return False

    excerpt_tokens = set(_content_tokens(excerpt))
    if not excerpt_tokens:
        return False

    overlap = len(value_tokens & excerpt_tokens)
    if field == "industry":
        return overlap >= 1
    if field == "target_audience":
        return overlap >= 1
    if field == "company_overview":
        return overlap >= min(2, len(value_tokens))

    return overlap >= 1


def verify_claim(
    raw_claim: dict[str, Any],
    sources: dict[str, dict[str, str]],
    domain: str,
) -> ClaimEvidence:
    """
    Verify a single claim against supplied source content.

    `sources` maps normalized URL -> {"title": str, "content": str}.

    Rules:
    - Missing source URL -> LOW / rejected.
    - Missing or mismatched excerpt -> LOW / rejected.
    - Unsupported claim value -> LOW / rejected.
    - Official website or individual LinkedIn profile with verified excerpt
      and supported value -> HIGH / verified.
    - Reputable third-party / identifiable external source with verified
      excerpt and supported value -> MEDIUM / unverified.
    """
    field = str(raw_claim.get("field", "")).strip()
    value = str(raw_claim.get("value", "")).strip()
    source_url_raw = raw_claim.get("source_url")
    source_url = str(source_url_raw).strip() if source_url_raw else None
    source_title = str(raw_claim.get("source_title", "")).strip()
    excerpt = str(raw_claim.get("evidence_excerpt", "")).strip()

    def _reject(reason: str, src_type: SourceType = "unknown") -> ClaimEvidence:
        return ClaimEvidence(
            field=field or "unknown",
            value=value or "unknown",
            source_url=source_url if source_url and _is_valid_http_url(source_url) else None,
            source_title=source_title,
            evidence_excerpt=excerpt,
            evidence_tier="LOW",
            verification_status="rejected",
            source_type=src_type,
            reason=reason,
        )

    if not field or not value:
        return _reject("Missing claim field or value.")

    if not source_url or not _is_valid_http_url(source_url):
        return _reject("Missing or invalid source URL.")

    source_type, tier, default_status = classify_source_tier(source_url, domain)

    norm_url = normalize_url(source_url)
    source_record = sources.get(norm_url)
    if not source_record:
        return _reject("Source URL not found in supplied evidence set.", source_type)

    title_text = str(source_record.get("title", ""))
    content_text = str(source_record.get("content", ""))
    combined_source = f"{title_text} {content_text}"

    if not source_title:
        source_title = title_text

    if not excerpt:
        return _reject("Missing evidence excerpt.", source_type)

    # Strict verbatim substring check after whitespace normalization.
    if _normalize_whitespace(excerpt) not in _normalize_whitespace(combined_source):
        return _reject("Evidence excerpt does not appear verbatim in source.", source_type)

    if not _value_supported_by_excerpt(field, value, excerpt, combined_source):
        return _reject("Claim value is not supported by quoted evidence excerpt.", source_type)

    # Respect caller downgrades (e.g. an unverified leadership candidate stays unverified).
    forced_tier = raw_claim.get("evidence_tier")
    forced_status = raw_claim.get("verification_status")
    if forced_tier == "MEDIUM" or forced_status == "unverified":
        tier = "MEDIUM"
        default_status = "unverified"
    elif forced_tier == "LOW" or forced_status == "rejected":
        return _reject("Claim marked LOW / rejected.", source_type)

    reason = (
        f"Verbatim excerpt verified against {source_type.replace('_', ' ')}."
        if default_status == "verified"
        else f"Supporting excerpt found on {source_type.replace('_', ' ')}; kept unverified."
    )

    return ClaimEvidence(
        field=field,
        value=value,
        source_url=source_url,
        source_title=source_title,
        evidence_excerpt=excerpt,
        evidence_tier=tier,
        verification_status=default_status,
        source_type=source_type,
        reason=reason,
    )


def deduplicate_claims(claims: list[ClaimEvidence]) -> list[ClaimEvidence]:
    """
    Remove duplicate claims while keeping the highest evidence tier.
    """
    tier_rank = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    deduped: list[ClaimEvidence] = []
    index_by_key: dict[tuple[str, str, str], int] = {}

    for claim in claims:
        key = _claim_key(claim.model_dump(mode="json"))
        existing_idx = index_by_key.get(key)
        if existing_idx is None:
            index_by_key[key] = len(deduped)
            deduped.append(claim)
            continue

        existing = deduped[existing_idx]
        if tier_rank.get(claim.evidence_tier, 0) > tier_rank.get(existing.evidence_tier, 0):
            deduped[existing_idx] = claim
        elif (
            tier_rank.get(claim.evidence_tier, 0) == tier_rank.get(existing.evidence_tier, 0)
            and len(claim.evidence_excerpt) > len(existing.evidence_excerpt)
        ):
            deduped[existing_idx] = claim

    return deduped


def _find_best_excerpt_in_pages(
    pages: list[dict[str, Any]],
    target_text: str,
    field: str,
) -> Optional[tuple[str, str, str]]:
    """
    Find the best matching (source_url, source_title, verbatim_excerpt) from
    crawled official pages without ever inventing quotations.
    """
    target_norm = _normalize_whitespace(target_text)
    target_tokens = set(_content_tokens(target_text))

    best: Optional[tuple[int, str, str, str]] = None

    for page in pages:
        url = str(page.get("source_url", "")).strip()
        title = str(page.get("title", "")).strip()
        content = str(page.get("content", "")).strip()
        if not url or not content:
            continue

        lines = [line.strip() for line in re.split(r"[\n]+", content) if line.strip()]
        # Include title as a candidate snippet for exact company_name matches.
        if title and field == "company_name":
            lines.insert(0, title)

        for line in lines:
            line_norm = _normalize_whitespace(line)
            if not line_norm:
                continue

            if field in ("company_name", "contact_points"):
                if target_norm in line_norm:
                    excerpt = line[:300]
                    score = 100
                    if best is None or score > best[0]:
                        best = (score, url, title, excerpt)
                        if field == "contact_points":
                            return (url, title, excerpt)
            else:
                if not target_tokens:
                    continue
                line_tokens = set(_content_tokens(line))
                overlap = len(target_tokens & line_tokens)
                min_needed = 2 if field == "company_overview" and len(target_tokens) >= 2 else 1
                if overlap >= min_needed and (best is None or overlap > best[0]):
                    best = (overlap, url, title, line[:300])

    if best is None:
        return None
    return (best[1], best[2], best[3])


def build_and_verify_claims(
    company_data: dict[str, Any],
    crawled_pages: list[dict[str, Any]],
    domain: str,
    contact_sources: Optional[list[dict[str, str]]] = None,
) -> list[dict[str, Any]]:
    """
    Build traceable, verified claim-level evidence records for a company's
    key extracted fields from actual crawled pages and preserved leader/contact
    evidence.

    Does NOT invent quotations. Claims without verbatim supporting excerpts
    in the supplied sources are marked LOW / rejected or omitted from verified.
    """
    sources_map: dict[str, dict[str, str]] = {}
    for page in crawled_pages:
        url = str(page.get("source_url", "")).strip()
        if not url:
            continue
        email_text = " ".join(page.get("emails", []) or [])
        sources_map[normalize_url(url)] = {
            "title": str(page.get("title", "")),
            "content": f"{page.get('content', '')}\n{email_text}".strip(),
        }

    claims: list[ClaimEvidence] = []

    # 1. company_name
    company_name = str(company_data.get("company_name") or "").strip()
    if company_name:
        match = _find_best_excerpt_in_pages(crawled_pages, company_name, "company_name")
        if match:
            url, title, excerpt = match
            claims.append(
                verify_claim(
                    {
                        "field": "company_name",
                        "value": company_name,
                        "source_url": url,
                        "source_title": title,
                        "evidence_excerpt": excerpt,
                    },
                    sources=sources_map,
                    domain=domain,
                )
            )
        else:
            claims.append(
                verify_claim(
                    {"field": "company_name", "value": company_name},
                    sources=sources_map,
                    domain=domain,
                )
            )

    # 2. company_overview
    overview = str(company_data.get("company_overview") or "").strip()
    if overview:
        match = _find_best_excerpt_in_pages(crawled_pages, overview, "company_overview")
        if match:
            url, title, excerpt = match
            claims.append(
                verify_claim(
                    {
                        "field": "company_overview",
                        "value": overview,
                        "source_url": url,
                        "source_title": title,
                        "evidence_excerpt": excerpt,
                    },
                    sources=sources_map,
                    domain=domain,
                )
            )
        else:
            claims.append(
                verify_claim(
                    {"field": "company_overview", "value": overview},
                    sources=sources_map,
                    domain=domain,
                )
            )

    # 3. industry
    industry = str(company_data.get("industry") or "").strip()
    if industry:
        match = _find_best_excerpt_in_pages(crawled_pages, industry, "industry")
        if match:
            url, title, excerpt = match
            claims.append(
                verify_claim(
                    {
                        "field": "industry",
                        "value": industry,
                        "source_url": url,
                        "source_title": title,
                        "evidence_excerpt": excerpt,
                    },
                    sources=sources_map,
                    domain=domain,
                )
            )
        else:
            claims.append(
                ClaimEvidence(
                    field="industry",
                    value=industry,
                    source_url=None,
                    source_title="",
                    evidence_excerpt="",
                    evidence_tier="LOW",
                    verification_status="rejected",
                    source_type="unknown",
                    reason="No verbatim excerpt in crawled pages directly matched the classified industry label.",
                )
            )

    # 4. target_audience
    for segment in company_data.get("target_audience") or []:
        if not isinstance(segment, str) or not segment.strip():
            continue
        seg = segment.strip()
        match = _find_best_excerpt_in_pages(crawled_pages, seg, "target_audience")
        if match:
            url, title, excerpt = match
            claims.append(
                verify_claim(
                    {
                        "field": "target_audience",
                        "value": seg,
                        "source_url": url,
                        "source_title": title,
                        "evidence_excerpt": excerpt,
                    },
                    sources=sources_map,
                    domain=domain,
                )
            )
        else:
            claims.append(
                ClaimEvidence(
                    field="target_audience",
                    value=seg,
                    evidence_tier="LOW",
                    verification_status="rejected",
                    source_type="unknown",
                    reason="No verbatim excerpt in crawled pages matched this audience segment.",
                )
            )

    # 5. Verified leadership (preserve existing v1 verification metadata directly)
    for leader in company_data.get("leadership") or []:
        if not isinstance(leader, dict):
            continue
        name = str(leader.get("name", "")).strip()
        role = str(leader.get("role", "")).strip()
        src = str(leader.get("source_url", "")).strip()
        excerpt = str(leader.get("evidence", "")).strip()
        if not (name and src and excerpt):
            continue
        src_type, tier, status = classify_source_tier(src, domain)
        # Preserve already-verified HIGH status from official/LinkedIn verification.
        if leader.get("evidence_tier") == "HIGH" and leader.get("verification_status") == "verified":
            tier = "HIGH"
            status = "verified"
        claims.append(
            ClaimEvidence(
                field="leadership",
                value=f"{name} ({role})" if role else name,
                source_url=src if _is_valid_http_url(src) else None,
                source_title="",
                evidence_excerpt=excerpt,
                evidence_tier=tier,
                verification_status=status,
                source_type=src_type,
                reason="Preserved from leadership evidence verification pipeline.",
            )
        )

    # 6. Unverified leadership candidates (always kept unverified / MEDIUM)
    for cand in company_data.get("unverified_leadership_candidates") or []:
        if not isinstance(cand, dict):
            continue
        name = str(cand.get("name", "")).strip()
        role = str(cand.get("role", "")).strip()
        src = str(cand.get("source_url", "")).strip()
        excerpt = str(cand.get("evidence", "")).strip()
        if not (name and src and excerpt):
            continue
        src_type, _, _ = classify_source_tier(src, domain)
        claims.append(
            ClaimEvidence(
                field="unverified_leadership_candidates",
                value=f"{name} ({role})" if role else name,
                source_url=src if _is_valid_http_url(src) else None,
                source_title="",
                evidence_excerpt=excerpt,
                evidence_tier="MEDIUM",
                verification_status="unverified",
                source_type=src_type,
                reason="Third-party supporting evidence only; not promoted to verified leadership.",
            )
        )

    # 7. Public contact emails
    contact_src_lookup: dict[str, str] = {}
    for entry in contact_sources or []:
        email = str(entry.get("email", "")).strip().lower()
        url = str(entry.get("source_url", "")).strip()
        if email and url:
            contact_src_lookup[email] = url

    for email in company_data.get("contact_points") or []:
        if not isinstance(email, str) or not email.strip():
            continue
        email_clean = email.strip().lower()
        # First check crawled official HTML pages (including mailto:/footer emails)
        page_match = None
        for page in crawled_pages:
            html_emails = [e.lower() for e in (page.get("emails") or [])]
            content_lower = str(page.get("content", "")).lower()
            if email_clean in html_emails or email_clean in content_lower:
                page_match = (
                    str(page.get("source_url", "")),
                    str(page.get("title", "")),
                    email_clean,
                )
                break

        if page_match:
            url, title, excerpt = page_match
            claims.append(
                verify_claim(
                    {
                        "field": "contact_points",
                        "value": email_clean,
                        "source_url": url,
                        "source_title": title,
                        "evidence_excerpt": excerpt,
                    },
                    sources=sources_map,
                    domain=domain,
                )
            )
        elif email_clean in contact_src_lookup:
            src_url = contact_src_lookup[email_clean]
            src_type, tier, status = classify_source_tier(src_url, domain)
            claims.append(
                ClaimEvidence(
                    field="contact_points",
                    value=email_clean,
                    source_url=src_url if _is_valid_http_url(src_url) else None,
                    source_title="",
                    evidence_excerpt=email_clean,
                    evidence_tier=tier,
                    verification_status=status,
                    source_type=src_type,
                    reason="Official-domain contact email discovered via Tavily search.",
                )
            )
        else:
            claims.append(
                ClaimEvidence(
                    field="contact_points",
                    value=email_clean,
                    evidence_tier="LOW",
                    verification_status="rejected",
                    source_type="unknown",
                    reason="No source attribution available for this contact email.",
                )
            )

    deduped = deduplicate_claims(claims)
    return [claim.model_dump(mode="json") for claim in deduped]


def summarize_claim_evidence(claims: list[dict[str, Any]]) -> dict[str, Any]:
    """Return verification tier counts for logging and CSV export."""
    verified = sum(1 for c in claims if c.get("verification_status") == "verified")
    unverified = sum(1 for c in claims if c.get("verification_status") == "unverified")
    rejected = sum(1 for c in claims if c.get("verification_status") == "rejected")
    return {
        "total": len(claims),
        "verified": verified,
        "unverified": unverified,
        "rejected": rejected,
    }
