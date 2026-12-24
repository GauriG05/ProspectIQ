import json
from pathlib import Path
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


DEFAULT_GOLD_DATASET_PATH = Path("evaluation/gold_dataset.json")


class GoldLeader(BaseModel):
    """Manually verified leadership record in the gold evaluation dataset."""

    model_config = ConfigDict(extra="forbid")

    name: str
    role: str
    source_url: str


class GoldCompany(BaseModel):
    """Authoritative ground-truth record for a single benchmark company."""

    model_config = ConfigDict(extra="forbid")

    domain: str
    company_name: str
    industry: str
    industry_aliases: list[str] = Field(default_factory=list)
    overview_key_concepts: list[str] = Field(default_factory=list)
    target_audience: list[str] = Field(default_factory=list)
    leadership: list[GoldLeader] = Field(default_factory=list)
    contact_points: list[str] = Field(default_factory=list)
    authoritative_sources: list[str] = Field(default_factory=list)
    verified_date: str
    notes: str = ""


class GoldDataset(BaseModel):
    """Container for manually verified evaluation ground truth."""

    model_config = ConfigDict(extra="forbid")

    dataset_version: str
    description: str
    limitations: list[str] = Field(default_factory=list)
    companies: list[GoldCompany] = Field(default_factory=list)


def load_gold_dataset(path: Optional[Path] = None) -> GoldDataset:
    """Load and validate the gold evaluation dataset from JSON."""
    dataset_path = Path(path) if path else DEFAULT_GOLD_DATASET_PATH
    raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    return GoldDataset.model_validate(raw)
