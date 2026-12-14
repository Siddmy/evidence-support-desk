"""Policy corpus: schema, loading, validation and current-version resolution.

Conflict-resolution rule (applied inside each (policy_id, region) group):
  1. status   - only documents with status ``current`` whose effective date is not in the future are eligible;
  2. date     - among eligible documents the latest effective date wins;
  3. authority- on a date tie the higher authority level wins;
  4. version  - on a full tie the higher version number wins (keeps the result deterministic).
Everything that loses is kept, with the reason, so it can be shown as filtered-out evidence.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

AUTHORITY_RANK = {"company_policy": 3, "department_standard": 2, "team_guideline": 1}
POLICY_ID_RE = re.compile(r"^POL-[A-Z]{3,5}-\d{3}$")
REGIONS = ("GLOBAL", "EU")
DEFAULT_CORPUS_DIR = Path(__file__).resolve().parents[2] / "corpus" / "policies"


class CorpusError(ValueError):
    """Raised when the corpus fails schema or cross-reference validation."""


class Section(BaseModel):
    model_config = ConfigDict(extra="forbid")
    section_id: str
    heading: str = Field(min_length=3)
    text: str = Field(min_length=20)
    overrides: Optional[str] = None


class PolicyDoc(BaseModel):
    model_config = ConfigDict(extra="forbid")
    doc_id: str
    policy_id: str
    title: str = Field(min_length=3)
    topic: Literal["billing", "account", "data", "security", "support", "product"]
    version: int = Field(ge=1)
    status: Literal["current", "retired", "draft"]
    effective_date: dt.date
    retired_date: Optional[dt.date] = None
    supersedes: Optional[str] = None
    replaced_by: Optional[str] = None
    authority: Literal["company_policy", "department_standard", "team_guideline"]
    region: Literal["GLOBAL", "EU"]
    owner: str
    sections: list[Section] = Field(min_length=1)

    @field_validator("policy_id")
    @classmethod
    def _policy_id_format(cls, v: str) -> str:
        if not POLICY_ID_RE.match(v):
            raise ValueError(f"policy_id {v!r} does not match POL-AREA-NNN")
        return v

    @model_validator(mode="after")
    def _internal_consistency(self) -> PolicyDoc:
        if not self.doc_id.startswith(self.policy_id + "."):
            raise ValueError(f"doc_id {self.doc_id!r} must start with its policy_id")
        if self.status == "retired" and self.retired_date is None:
            raise ValueError(f"{self.doc_id}: retired documents need a retired_date")
        if self.status != "retired" and self.retired_date is not None:
            raise ValueError(f"{self.doc_id}: only retired documents may have a retired_date")
        if self.retired_date and self.retired_date < self.effective_date:
            raise ValueError(f"{self.doc_id}: retired_date is before effective_date")
        seen = set()
        for s in self.sections:
            if not s.section_id.startswith(self.policy_id + "-"):
                raise ValueError(f"{self.doc_id}: section {s.section_id!r} must start with the policy_id")
            if s.section_id in seen:
                raise ValueError(f"{self.doc_id}: duplicate section_id {s.section_id}")
            seen.add(s.section_id)
            if s.overrides and self.region == "GLOBAL":
                raise ValueError(f"{self.doc_id}: only regional documents may override a section")
        return self

    @property
    def authority_rank(self) -> int:
        return AUTHORITY_RANK[self.authority]


@dataclass(frozen=True)
class SectionRecord:
    """One section of one document version, flattened for indexing."""

    uid: str
    doc_id: str
    policy_id: str
    section_id: str
    title: str
    heading: str
    text: str
    topic: str
    version: int
    status: str
    effective_date: str
    retired_date: Optional[str]
    authority: str
    region: str
    overrides: Optional[str]
    is_current: bool
    filter_reason: Optional[str]
    superseded_by: Optional[str]

    @property
    def index_text(self) -> str:
        return f"{self.title}. {self.heading}. {self.text}"

    def citation(self) -> dict:
        return {
            "policy_id": self.policy_id,
            "section_id": self.section_id,
            "version": self.version,
            "effective_date": self.effective_date,
            "doc_id": self.doc_id,
            "title": self.title,
            "heading": self.heading,
            "status": self.status,
            "authority": self.authority,
            "region": self.region,
        }


@dataclass
class Resolution:
    winners: dict[tuple[str, str], PolicyDoc]
    losers: list[tuple[PolicyDoc, str, Optional[str]]]  # (doc, reason, winning doc_id)


def load_corpus(corpus_dir: Path | str | None = None) -> list[PolicyDoc]:
    """Load and validate every YAML file in the corpus directory."""
    corpus_dir = Path(corpus_dir) if corpus_dir else DEFAULT_CORPUS_DIR
    files = sorted(corpus_dir.glob("*.yaml"))
    if not files:
        raise CorpusError(f"no policy files found in {corpus_dir}")
    docs: list[PolicyDoc] = []
    for f in files:
        raw = yaml.safe_load(f.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            raise CorpusError(f"{f.name}: expected a list of policy documents")
        for item in raw:
            try:
                docs.append(PolicyDoc.model_validate(item))
            except Exception as exc:  # pydantic.ValidationError -> one consistent error type
                raise CorpusError(f"{f.name}: {exc}") from exc
    validate_cross_references(docs)
    return docs


def validate_cross_references(docs: list[PolicyDoc]) -> None:
    by_id: dict[str, PolicyDoc] = {}
    for d in docs:
        if d.doc_id in by_id:
            raise CorpusError(f"duplicate doc_id {d.doc_id}")
        by_id[d.doc_id] = d
    policy_ids = {d.policy_id for d in docs}
    global_sections = {s.section_id for d in docs if d.region == "GLOBAL" for s in d.sections}
    for d in docs:
        if d.supersedes:
            prev = by_id.get(d.supersedes)
            if prev is None:
                raise CorpusError(f"{d.doc_id}: supersedes unknown document {d.supersedes}")
            if prev.policy_id != d.policy_id:
                raise CorpusError(f"{d.doc_id}: supersedes a document of another policy")
            if prev.version >= d.version or prev.effective_date > d.effective_date:
                raise CorpusError(f"{d.doc_id}: must be newer than the document it supersedes")
        if d.replaced_by and d.replaced_by not in policy_ids:
            raise CorpusError(f"{d.doc_id}: replaced_by unknown policy {d.replaced_by}")
        for s in d.sections:
            if s.overrides and s.overrides not in global_sections:
                raise CorpusError(f"{d.doc_id}: section {s.section_id} overrides unknown section {s.overrides}")


def resolve_current(docs: list[PolicyDoc], as_of: dt.date | None = None) -> Resolution:
    """Apply the documented conflict-resolution rule and return winners and losers."""
    as_of = as_of or dt.date.today()
    groups: dict[tuple[str, str], list[PolicyDoc]] = {}
    for d in docs:
        groups.setdefault((d.policy_id, d.region), []).append(d)
    winners: dict[tuple[str, str], PolicyDoc] = {}
    losers: list[tuple[PolicyDoc, str, Optional[str]]] = []
    for key, group in groups.items():
        eligible = [d for d in group if d.status == "current" and d.effective_date <= as_of]
        winner = None
        if eligible:
            winner = max(eligible, key=lambda d: (d.effective_date, d.authority_rank, d.version))
            winners[key] = winner
        for d in group:
            if d is winner:
                continue
            wid = winner.doc_id if winner else None
            if d.status == "retired":
                reason = "retired"
            elif d.status == "draft":
                reason = "draft"
            elif d.effective_date > as_of:
                reason = "not_yet_effective"
            elif winner is not None and d.effective_date < winner.effective_date:
                reason = "conflict_older_effective_date"
            elif winner is not None and d.authority_rank < winner.authority_rank:
                reason = "conflict_lower_authority"
            else:
                reason = "conflict_lower_version"
            losers.append((d, reason, wid))
    return Resolution(winners=winners, losers=losers)


def _records(doc: PolicyDoc, is_current: bool, reason: Optional[str], winner: Optional[str]) -> list[SectionRecord]:
    return [
        SectionRecord(
            uid=f"{doc.doc_id}#{s.section_id}",
            doc_id=doc.doc_id,
            policy_id=doc.policy_id,
            section_id=s.section_id,
            title=doc.title,
            heading=s.heading,
            text=s.text.strip(),
            topic=doc.topic,
            version=doc.version,
            status=doc.status,
            effective_date=doc.effective_date.isoformat(),
            retired_date=doc.retired_date.isoformat() if doc.retired_date else None,
            authority=doc.authority,
            region=doc.region,
            overrides=s.overrides,
            is_current=is_current,
            filter_reason=reason,
            superseded_by=winner,
        )
        for s in doc.sections
    ]


def build_section_records(docs: list[PolicyDoc], as_of: dt.date | None = None) -> list[SectionRecord]:
    """Flatten all documents into section records; current winners first, in stable order."""
    res = resolve_current(docs, as_of)
    current: list[SectionRecord] = []
    for key in sorted(res.winners):
        current.extend(_records(res.winners[key], True, None, None))
    seen: dict[str, str] = {}
    for r in current:
        if r.section_id in seen:
            raise CorpusError(f"section_id {r.section_id} is current in both {seen[r.section_id]} and {r.doc_id}")
        seen[r.section_id] = r.doc_id
    filtered: list[SectionRecord] = []
    for doc, reason, winner in sorted(res.losers, key=lambda x: x[0].doc_id):
        filtered.extend(_records(doc, False, reason, winner))
    return current + filtered


def corpus_summary(docs: list[PolicyDoc], as_of: dt.date | None = None) -> dict:
    res = resolve_current(docs, as_of)
    reasons: dict[str, int] = {}
    for _, reason, _ in res.losers:
        reasons[reason] = reasons.get(reason, 0) + 1
    return {
        "documents": len(docs),
        "policies": len({d.policy_id for d in docs}),
        "policies_with_current_version": len({k[0] for k in res.winners}),
        "current_documents": len(res.winners),
        "filtered_documents": len(res.losers),
        "filtered_by_reason": dict(sorted(reasons.items())),
        "sections_total": sum(len(d.sections) for d in docs),
        "sections_current": sum(len(d.sections) for d in res.winners.values()),
    }
