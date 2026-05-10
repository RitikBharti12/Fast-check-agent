from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class VerificationStatus(str, Enum):
    VERIFIED = "VERIFIED"
    INACCURATE = "INACCURATE"
    FALSE = "FALSE"
    UNKNOWN = "UNKNOWN"


@dataclass
class ExtractedClaim:
    claim: str
    entity: str = ""
    metric: str = ""
    date: str = ""
    category: str = "general"
    reason: str = ""
    page: int | None = None
    search_query: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvidenceSource:
    title: str
    url: str
    snippet: str
    score: float = 0.0
    published_date: str = ""
    credibility: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VerificationResult:
    claim: ExtractedClaim
    status: VerificationStatus
    confidence: int
    correct_fact: str
    evidence_summary: str
    reasoning: str
    sources: list[EvidenceSource] = field(default_factory=list)
    checked_at: str = field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds") + "Z")

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data


@dataclass
class DocumentRun:
    filename: str
    text_chars: int
    claims_found: int
    results: list[VerificationResult]
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat(timespec="seconds") + "Z")

    def to_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "text_chars": self.text_chars,
            "claims_found": self.claims_found,
            "created_at": self.created_at,
            "results": [result.to_dict() for result in self.results],
        }
