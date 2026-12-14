from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.knowledge.models import KnowledgeBase
from app.memory.models import LearnerProfile


class CitationAudit(BaseModel):
    cited_ids: list[str] = Field(default_factory=list)
    valid_ids: list[str] = Field(default_factory=list)
    invalid_ids: list[str] = Field(default_factory=list)
    in_context_ids: list[str] = Field(default_factory=list)
    citation_count: int = 0
    citation_precision: float = 0.0


class SandboxCheck(BaseModel):
    ran: bool = False
    ok: bool = True
    stdout: str = ""
    result_value: Any = None
    error: str = ""
    code: str = ""
    assertions_passed: int = 0
    duration_ms: float = 0.0


class DiagnosisPlan(BaseModel):
    diagnosed_concepts: list[str] = Field(default_factory=list)
    prerequisite_gaps: list[str] = Field(default_factory=list)
    detected_misconceptions: list[dict[str, Any]] = Field(default_factory=list)
    learner_stuck_point: str = ""
    recommended_scaffolding: str = "guided_causal_chain"
    recommended_analogy_anchor: str = ""
    needs_code_verification: bool = False
    verification_python: str = ""


class CriticReport(BaseModel):
    scores: dict[str, float] = Field(default_factory=dict)
    unsupported_claims: list[str] = Field(default_factory=list)
    revision_instructions: str = ""
    pass_threshold: bool = True


class AgentTurnTrace(BaseModel):
    agent_name: str
    retrieval_mode: str
    retrieved_span_ids: list[str] = Field(default_factory=list)
    retrieval_sources: dict[str, int] = Field(default_factory=dict)
    diagnosis: DiagnosisPlan | None = None
    sandbox: SandboxCheck = Field(default_factory=SandboxCheck)
    critic_initial: CriticReport | None = None
    critic_final: CriticReport | None = None
    revision_count: int = 0
    citation_audit: CitationAudit = Field(default_factory=CitationAudit)
    blind_solver: dict[str, Any] | None = None
    usage: dict[str, Any] = Field(default_factory=dict)


class SolveResponse(BaseModel):
    agent_name: str
    answer_markdown: str
    cited_spans: list[dict[str, Any]] = Field(default_factory=list)
    detected_concepts: list[str] = Field(default_factory=list)
    cognitive_snapshot: dict[str, Any] = Field(default_factory=dict)
    trace: AgentTurnTrace


class PracticeQuestion(BaseModel):
    question_id: str
    agent_name: str
    kb_id: str
    learner_id: str
    question_type: Literal["multiple_choice", "short_answer", "diagnostic"] = "multiple_choice"
    bloom_level: str = "Analyze"
    format_style: str = "counterfactual_perturbation"
    target_concept_id: str
    target_concept_name: str = ""
    bridge_concept_id: str | None = None
    bridge_concept_name: str | None = None
    bridge_rationale: str = ""
    difficulty_irt: float = 0.0
    stem: str
    options: list[str] = Field(default_factory=list)
    correct_answer: str
    worked_solution: str
    distractor_diagnostics: dict[str, str] = Field(default_factory=dict)
    citations: list[str] = Field(default_factory=list)
    cited_spans: list[dict[str, Any]] = Field(default_factory=list)
    blind_solver_verified: bool = False
    sandbox_verified: bool = False
    trace: AgentTurnTrace


class PracticeFeedback(BaseModel):
    question_id: str
    submitted_answer: str
    correct_answer: str
    is_correct: bool
    misconception_diagnosis: str
    targeted_remediation: str
    worked_solution: str
    updated_mastery: dict[str, Any] = Field(default_factory=dict)
    cognitive_snapshot: dict[str, Any] = Field(default_factory=dict)


class BaseTutorAgent(ABC):
    """Unified interface for ApexTutor, DeepTutor baseline, DirectRAG, and official TutorBench adapters."""

    name: str = "base"

    @abstractmethod
    async def solve(
        self,
        kb: KnowledgeBase,
        profile: LearnerProfile,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> SolveResponse:
        raise NotImplementedError

    @abstractmethod
    async def generate_practice(
        self,
        kb: KnowledgeBase,
        profile: LearnerProfile,
        *,
        preferred_concept_id: str | None = None,
        recent_dialogue: list[dict[str, str]] | None = None,
    ) -> PracticeQuestion:
        raise NotImplementedError
