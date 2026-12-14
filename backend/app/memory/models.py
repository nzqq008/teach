from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

ErrorType = Literal["conceptual", "procedural", "prerequisite_gap", "transfer", "careless"]
MisconceptionStatus = Literal["active", "improving", "resolved"]


class ConceptMastery(BaseModel):
    concept_id: str
    mastery_prob: float = 0.45  # BKT P(L_t) in [0.05, 0.99]
    stability_turns: float = 3.0  # FSRS-inspired stability in interaction turns
    attempts: int = 0
    correct_count: int = 0
    last_updated_turn: int = 0


class MisconceptionRecord(BaseModel):
    misconception_id: str
    concept_id: str
    description: str
    error_type: ErrorType = "conceptual"
    severity: float = 0.65  # 0.0 - 1.0
    status: MisconceptionStatus = "active"
    evidence: str = ""
    occurrences: int = 1


class PracticeHistoryRecord(BaseModel):
    question_id: str
    target_concept_id: str
    bridge_concept_id: str | None = None
    bloom_level: str
    format_style: str
    difficulty_irt: float = 0.0
    correct: bool | None = None


class EpisodicTrace(BaseModel):
    turn: int
    summary: str
    concept_ids: list[str] = Field(default_factory=list)
    importance: float = 0.7
    outcome: Literal["struggled", "partial", "breakthrough", "practice_pass", "practice_fail"] = "partial"


class LearnerProfile(BaseModel):
    learner_id: str
    name: str
    kb_id: str
    domain: str
    background: str
    learning_style: str
    analogy_domains: list[str] = Field(default_factory=list)
    goal: str = ""
    theta_ability: float = -0.1  # IRT latent ability [-2.0, +2.0]
    mastery: dict[str, ConceptMastery] = Field(default_factory=dict)
    misconceptions: list[MisconceptionRecord] = Field(default_factory=list)
    practice_history: list[PracticeHistoryRecord] = Field(default_factory=list)
    episodic_traces: list[EpisodicTrace] = Field(default_factory=list)
    turn_counter: int = 0

    def clone_fresh(self) -> "LearnerProfile":
        return LearnerProfile.model_validate(self.model_dump())
