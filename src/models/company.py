
from typing import Literal, Optional
from urllib.parse import urlparse

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    field_validator
)


EvidenceTier = Literal["HIGH", "MEDIUM", "LOW"]
VerificationStatus = Literal["verified", "unverified", "rejected"]


def is_valid_linkedin_profile_url(url: str) -> bool:
    """
    Validate that a URL is an individual LinkedIn profile URL
    (e.g. https://www.linkedin.com/in/<slug>), not a company page,
    post, feed, jobs, or school page.
    """
    if not url or not isinstance(url, str):
        return False

    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False

    if parsed.scheme not in ("http", "https"):
        return False

    hostname = (parsed.hostname or "").lower()
    if not (
        hostname == "linkedin.com"
        or hostname.endswith(".linkedin.com")
    ):
        return False

    parts = [segment for segment in parsed.path.split("/") if segment]
    if len(parts) < 2:
        return False

    return parts[0].lower() in ("in", "pub") and bool(parts[1].strip())


class Leader(BaseModel):
    """Structured information about a company leader with evidence metadata."""

    model_config = ConfigDict(extra="forbid")

    name: str
    role: str
    linkedin_url: Optional[HttpUrl] = None
    source_url: HttpUrl
    evidence: str
    evidence_tier: Optional[EvidenceTier] = None
    verification_status: Optional[VerificationStatus] = None

    @field_validator("name", "role", "evidence")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        value = value.strip()

        if not value:
            raise ValueError("This field cannot be empty.")

        return value

    @field_validator("linkedin_url")
    @classmethod
    def validate_linkedin_url(
        cls,
        value: Optional[HttpUrl]
    ) -> Optional[HttpUrl]:

        if value is None:
            return value

        url_str = str(value)
        if not is_valid_linkedin_profile_url(url_str):
            raise ValueError(
                "LinkedIn URL must be a valid individual profile URL "
                "(e.g. https://www.linkedin.com/in/<profile>)."
            )

        return value


class CompanyIntelligence(BaseModel):
    """Structured company intelligence extracted by ProspectIQ."""

    model_config = ConfigDict(extra="forbid")

    company_name: str
    company_overview: str
    industry: Optional[str] = None
    target_audience: list[str] = Field(default_factory=list)
    leadership: list[Leader] = Field(default_factory=list)
    unverified_leadership_candidates: list[Leader] = Field(default_factory=list)
    contact_points: list[str] = Field(default_factory=list)
