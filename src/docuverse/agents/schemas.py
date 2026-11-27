from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlannedBranch(Contract):
    query: str = Field(min_length=1, max_length=16000)
    department: str
    required_aspects: list[str] = Field(min_length=1, max_length=8)


class PlannerOutput(Contract):
    branches: list[PlannedBranch] = Field(min_length=1, max_length=3)


class QueryBranch(Contract):
    branch_id: str
    query: str = Field(min_length=1, max_length=16000)
    department: str
    doc_ids: list[str] = Field(min_length=1)
    required_aspects: list[str] = Field(min_length=1, max_length=8)

    @property
    def required_aspect_ids(self) -> list[str]:
        return [
            f"{self.branch_id}:aspect:{index}"
            for index, _ in enumerate(self.required_aspects, start=1)
        ]


class QueryPlan(Contract):
    branches: list[QueryBranch] = Field(min_length=1, max_length=3)
    clarification_question: str = ""


class Evidence(Contract):
    evidence_id: int
    chunk_id: str
    doc_id: str
    doc_title: str
    locator: str
    quote: str
    quote_hash: str
    branch_ids: list[str] = Field(min_length=1)


class EvidenceSelection(Contract):
    evidence_ids: list[int]


class DraftAnswer(Contract):
    answer: str
    citation_ids: list[int]
    insufficient_evidence: bool
    covered_branch_ids: list[str] = Field(default_factory=list)
    covered_aspect_ids: list[str] = Field(default_factory=list)


class AgentResponse(Contract):
    status: Literal[
        "ANSWER", "CONDITIONAL", "CLARIFY", "ESCALATE"
    ]
    answer: str
    citations: list[Evidence]
    confidence: float = Field(
        ge=0,
        le=1,
        description="Эвристический балл полноты/релевантности, не вероятность.",
    )
    escalated_to_human: bool
    clarification_question: str = ""
    escalation_reason: str = ""
    reasoning_trace: list[str] = Field(default_factory=list)
