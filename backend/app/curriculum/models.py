from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class CalculusKC(BaseModel):
    id: str
    name: str
    module: str
    description: str
    prerequisites: list[str] = Field(default_factory=list)
    soft_prerequisites: list[str] = Field(default_factory=list)
    key_formulas: list[str] = Field(default_factory=list)
    authority_sources: list[str] = Field(default_factory=list)
    prereq_evidence: str = ""


class KCEdge(BaseModel):
    source: str
    target: str
    relation: str = "prerequisite"  # "prerequisite" (hard) | "soft_prerequisite" (weak/pedagogical)
    evidence: str = ""


class CalculusMisconception(BaseModel):
    id: str
    kc_id: str
    name: str
    trigger_condition: str
    error_manifestation: str
    root_cause: str
    remediation_hint: str


class ExamQuestion(BaseModel):
    id: str
    module: str
    title: str
    stem: str
    question_type: Literal["choice", "symbolic"] = "choice"
    options: dict[str, str] = Field(default_factory=dict)
    correct_answer: str
    sympy_expr: str = ""
    sympy_var: str = "x"
    points: float = 10.0
    difficulty: float = 0.0  # IRT difficulty b_i in [-1.5, 1.5]
    q_matrix: dict[str, float] = Field(default_factory=dict)  # kc_id -> weight (sums to 1.0)
    misconception_ids: list[str] = Field(default_factory=list)
    trap_option_map: dict[str, str] = Field(default_factory=dict)  # option letter -> misconception_id
    solution_steps: str = ""


class CalculusOntology(BaseModel):
    course_id: str = "calculus_tongji_v1"
    version: str = "1.0.0"
    subject: str = "高等数学（同济上下册）"
    modules: list[str]
    kcs: list[CalculusKC]
    edges: list[KCEdge]
    misconceptions: list[CalculusMisconception]
    exam_questions: list[ExamQuestion]

    def kc_map(self) -> dict[str, CalculusKC]:
        return {k.id: k for k in self.kcs}

    def misconception_map(self) -> dict[str, CalculusMisconception]:
        return {m.id: m for m in self.misconceptions}

    def question_map(self) -> dict[str, ExamQuestion]:
        return {q.id: q for q in self.exam_questions}

    def children_map(self, hard_only: bool = True) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {k.id: [] for k in self.kcs}
        for e in self.edges:
            if hard_only and e.relation != "prerequisite":
                continue
            if e.source in out:
                out[e.source].append(e.target)
        return out

    def parents_map(self, hard_only: bool = True) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {k.id: [] for k in self.kcs}
        for e in self.edges:
            if hard_only and e.relation != "prerequisite":
                continue
            if e.target in out:
                out[e.target].append(e.source)
        return out


class CoursePackMeta(BaseModel):
    id: str
    name: str
    subject: str
    version: str = "1.0.0"
    language: str = "zh-CN"
    description: str = ""
    textbook_reference: str = ""
    author: str = "ApexTutor"
    tags: list[str] = Field(default_factory=list)
    is_builtin: bool = False
    module_count: int = 0
    kc_count: int = 0
    misconception_count: int = 0
    exam_count: int = 0
    updated_at: str = Field(default_factory=utc_now_iso)


class CoursePack(BaseModel):
    meta: CoursePackMeta
    ontology: CalculusOntology


class MaterialSection(BaseModel):
    id: str
    title: str
    kc_ids: list[str] = Field(default_factory=list)
    misconception_ids: list[str] = Field(default_factory=list)
    case_type: Literal["theorem_anchor", "worked_example", "counterexample", "intuition", "general"] = "general"
    source_anchor: str = ""
    content: str


class TeachingMaterial(BaseModel):
    id: str
    name: str
    style: str
    description: str
    pedagogical_focus: str
    sections: list[MaterialSection] = Field(default_factory=list)
    is_custom: bool = False
    created_at: str = Field(default_factory=utc_now_iso)


class TwinDeltaItem(BaseModel):
    kc_id: str
    kc_name: str
    prev_status: str = "unseen"
    new_status: str = "needs_verification"
    reason: str
    update_type: Literal["observation", "instructional_transition"] = "observation"


class MisconceptionEvidence(BaseModel):
    misconception_id: str
    name: str
    kc_id: str
    status: Literal["unobserved", "suspected", "confirmed", "resolved", "cleared"] = "unobserved"
    support_count: int = 0
    refute_count: int = 0
    probed_count: int = 0
    evidence: str = ""


class KCEvidenceRecord(BaseModel):
    """Structured objective evidence ledger for a single KC (assistance-aware verification gate)."""

    unassisted_correct: int = 0
    unassisted_wrong: int = 0
    hinted_correct: int = 0
    hinted_wrong: int = 0
    self_report_understood: int = 0
    explain_count: int = 0
    recent_independent_outcomes: list[int] = Field(default_factory=list)  # sliding window (1=correct, 0=wrong)
    cleared_misconception_ids: list[str] = Field(default_factory=list)
    gate_status: Literal["unseen", "needs_verification", "struggling", "verified_mastered"] = "unseen"
    last_evidence_turn: int = 0
    recent_reasons: list[str] = Field(default_factory=list)


class DynamicMisconception(BaseModel):
    """Open-world learner-specific misconception discovered dynamically outside the static catalog."""

    id: str
    kc_id: str
    name: str
    error_pattern: str
    root_cause: str = ""
    remediation_hint: str = ""
    status: Literal["suspected", "confirmed", "resolved"] = "suspected"
    first_seen_turn: int = 1
    last_seen_turn: int = 1
    occurrences: int = 1
    refute_count: int = 0
    evidence_quotes: list[str] = Field(default_factory=list)


class CognitiveTwinState(BaseModel):
    """Evidence-driven Open Learner Model visible to the learner and Teaching Agent."""

    turn: int = 0
    pending_verify_kcs: list[str] = Field(default_factory=list)
    kc_evidence_ledger: dict[str, KCEvidenceRecord] = Field(default_factory=dict)
    misconceptions: dict[str, MisconceptionEvidence] = Field(default_factory=dict)
    dynamic_misconceptions: list[DynamicMisconception] = Field(default_factory=list)
    observed_kcs: list[str] = Field(default_factory=list)
    inferred_style: str = ""
    effective_cues: list[str] = Field(default_factory=list)
    lesson_milestones: list[str] = Field(default_factory=list)
    summary: str = "刚进入微积分课堂，尚未建立独立作答记录，将在互动中逐步诊断并验证掌握情况。"
    last_turn_deltas: list[TwinDeltaItem] = Field(default_factory=list)


class MicroExercise(BaseModel):
    """In-dialogue adaptive diagnostic probe (choice or SymPy-verified symbolic expression)."""

    exercise_id: str
    purpose: Literal["verify_taught", "remediate_misconception", "probe_adjacent"] = "verify_taught"
    question_type: Literal["choice", "symbolic"] = "choice"
    kc_ids: list[str] = Field(default_factory=list)
    misconception_ids: list[str] = Field(default_factory=list)
    difficulty: float = 0.0
    stem: str
    options: dict[str, str] = Field(default_factory=dict)
    correct_answer: str
    expected_expr: str = ""
    sympy_var: str = "x"
    answer_placeholder: str = ""
    trap_option_map: dict[str, str] = Field(default_factory=dict)
    trap_expr_map: list[dict[str, str]] = Field(default_factory=list)
    sympy_verified: bool = False
    explanation: str = ""
    student_answer: str | None = None
    is_correct: bool | None = None
    grading_method: Literal["choice", "sympy", ""] = ""
    triggered_misconception_ids: list[str] = Field(default_factory=list)
    cleared_misconception_ids: list[str] = Field(default_factory=list)
    answered_at: str | None = None


class ChatMessage(BaseModel):
    turn: int
    role: Literal["student", "teacher"]
    content: str
    target_kcs: list[str] = Field(default_factory=list)
    twin_update_summary: str = ""
    material_refs: list[str] = Field(default_factory=list)
    pedagogical_actions: list[str] = Field(default_factory=list)
    exercise: MicroExercise | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
