from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator

from src.models.company import EvidenceTier, VerificationStatus


SourceType = Literal[
    "official_website",
    "linkedin_profile",
    "reputable_third_party",
    "external_web",
    "unknown",
]


class ClaimEvidence(BaseModel):
    """Structured claim-level evidence and conservative verification metadata."""

    model_config = ConfigDict(extra="forbid")

    field: str
    value: str
    source_url: Optional[HttpUrl] = None
    source_title: str = ""
    evidence_excerpt: str = ""
    evidence_tier: EvidenceTier = "LOW"
    verification_status: VerificationStatus = "rejected"
    source_type: SourceType = "unknown"
    reason: str = ""

    @field_validator("field", "value")
    @classmethod
    def validate_non_empty(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Claim field and value cannot be empty.")
        return cleaned


class CrawlDecision(BaseModel):
    """Single explainable navigation decision recorded by the adaptive crawler."""

    model_config = ConfigDict(extra="forbid")

    selected_url: str
    depth: int = 0
    selection_reason: str
    information_gap: str
    crawl_status: Literal["success", "failed", "skipped"] = "success"
    status_code: Optional[int] = None
    extraction_result: str = ""


class AgentTrace(BaseModel):
    """Complete trace of adaptive crawling decisions and stopping rationale."""

    model_config = ConfigDict(extra="forbid")

    decisions: list[CrawlDecision] = Field(default_factory=list)
    pages_selected: int = 0
    max_pages: int = 10
    max_depth: int = 2
    time_budget_seconds: float = 90.0
    elapsed_seconds: float = 0.0
    stop_reason: str = ""
