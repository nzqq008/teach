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


class TrueStudentState(BaseModel):
    """Hidden ground-truth cognitive state P*_t (strictly invisible to Teacher Agent)."""

    turn: int = 0
    mastery: dict[str, float] = Field(default_factory=dict)
    misconceptions: dict[str, float] = Field(default_factory=dict)  # misconception_id -> active strength [0,1]
    learning_rate: float = 0.25
    persona_note: str = ""
    delta_note: str = ""
    learned_notes: list[str] = Field(default_factory=list)


class SimulatedStudentArchetype(BaseModel):
    id: str
    name: str
    tagline: str
    background: str
    learning_style: str
    initial_state: TrueStudentState
    opening_topics: list[str] = Field(default_factory=list)


class TwinDeltaItem(BaseModel):
    kc_id: str
    kc_name: str
    prev_mastery: float
    new_mastery: float
    prev_uncertainty: float
    new_uncertainty: float
    reason: str
    update_type: Literal["observation", "dag_propagation", "instructional_transition"] = "observation"


class MisconceptionEvidence(BaseModel):
    misconception_id: str
    name: str
    kc_id: str
    probability: float = 0.25
    status: Literal["unobserved", "suspected", "confirmed", "resolved"] = "unobserved"
    evidence: str = ""


class DynamicMisconception(BaseModel):
    """Open-world learner-specific misconception discovered dynamically outside the static catalog."""

    id: str
    kc_id: str
    name: str
    error_pattern: str
    root_cause: str = ""
    remediation_hint: str = ""
    probability: float = 0.65
    status: Literal["suspected", "confirmed", "resolved"] = "suspected"
    first_seen_turn: int = 1
    last_seen_turn: int = 1
    occurrences: int = 1
    evidence_quotes: list[str] = Field(default_factory=list)


class CognitiveTwinState(BaseModel):
    """Teacher's inferred cognitive digital twin P_hat_t (Open Learner Model visible to student)."""

    turn: int = 0
    mastery: dict[str, float] = Field(default_factory=dict)
    uncertainty: dict[str, float] = Field(default_factory=dict)
    beta_alpha: dict[str, float] = Field(default_factory=dict)
    beta_beta: dict[str, float] = Field(default_factory=dict)
    latent_theta: float = 0.50
    module_theta: dict[str, float] = Field(default_factory=dict)
    inferred_learning_rate: float = 0.18
    pending_verify_kcs: list[str] = Field(default_factory=list)
    misconceptions: dict[str, MisconceptionEvidence] = Field(default_factory=dict)
    dynamic_misconceptions: list[DynamicMisconception] = Field(default_factory=list)
    observed_kcs: list[str] = Field(default_factory=list)
    inferred_style: str = ""
    effective_cues: list[str] = Field(default_factory=list)
    lesson_milestones: list[str] = Field(default_factory=list)
    summary: str = "刚进入微积分课堂，尚未对你的各知识点掌握情况建立足够观测。"
    last_turn_deltas: list[TwinDeltaItem] = Field(default_factory=list)


class MicroExercise(BaseModel):
    """In-dialogue adaptive micro-exercise (strictly separate from the hold-out blind exam)."""

    exercise_id: str
    purpose: Literal["verify_taught", "remediate_misconception", "probe_adjacent"] = "verify_taught"
    kc_ids: list[str] = Field(default_factory=list)
    misconception_ids: list[str] = Field(default_factory=list)
    difficulty: float = 0.0
    stem: str
    options: dict[str, str] = Field(default_factory=dict)
    correct_answer: str
    trap_option_map: dict[str, str] = Field(default_factory=dict)
    explanation: str = ""
    student_answer: str | None = None
    is_correct: bool | None = None
    triggered_misconception_ids: list[str] = Field(default_factory=list)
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


class ItemExamResult(BaseModel):
    question_id: str
    module: str
    title: str
    student_answer: str
    correct_answer: str
    is_correct: bool
    points_earned: float
    points_possible: float
    grading_method: str
    triggered_misconception_ids: list[str] = Field(default_factory=list)
    reasoning: str = ""


class ExamAttempt(BaseModel):
    taker_type: Literal["true_student", "surrogate_twin", "human_student", "pretest_true_student"]
    state_turn: int
    total_score: float
    max_score: float
    accuracy: float
    items: list[ItemExamResult] = Field(default_factory=list)


class ProbabilisticItemPrediction(BaseModel):
    question_id: str
    title: str
    module: str
    predicted_prob: float
    expected_points: float
    points_possible: float
    kc_readiness: float
    trap_penalty: float
    dominant_risk_misconception: str | None = None


class DiagnosticProbeItem(BaseModel):
    question_id: str
    module: str
    title: str
    uncertainty: float
    expected_ci_reduction: float
    reason: str = ""


class ModeAPrediction(BaseModel):
    state_turn: int
    predicted_score: float
    max_score: float
    predicted_accuracy: float
    score_std: float = 0.0
    score_ci_low: float = 0.0
    score_ci_high: float = 100.0
    unobserved_weight_ratio: float = 0.0
    recommended_probes: list[DiagnosticProbeItem] = Field(default_factory=list)
    items: list[ProbabilisticItemPrediction] = Field(default_factory=list)


class ModeBPrediction(BaseModel):
    attempt: ExamAttempt


class TrajectoryPoint(BaseModel):
    turn: int
    true_mean_mastery: float
    inferred_mean_mastery: float
    mastery_mae: float
    mean_uncertainty: float
    active_true_misconceptions: int
    detected_misconceptions: int
    true_mastery_by_kc: dict[str, float] = Field(default_factory=dict)
    inferred_mastery_by_kc: dict[str, float] = Field(default_factory=dict)


class ProfileAlignmentMetrics(BaseModel):
    mastery_mae: float
    mastery_rmse: float
    mastery_pearson: float
    observed_kc_mae: float
    misconception_precision: float
    misconception_recall: float
    misconception_f1: float
    kc_comparison: list[dict[str, Any]] = Field(default_factory=list)
    misconception_comparison: list[dict[str, Any]] = Field(default_factory=list)


class ScorePredictionComparison(BaseModel):
    true_score: float
    max_score: float
    pretest_score: float | None = None
    learning_gain: float | None = None
    mode_a_predicted_score: float
    mode_a_abs_error: float
    mode_a_brier_score: float
    mode_a_item_agreement: float
    mode_b_predicted_score: float
    mode_b_abs_error: float
    mode_b_item_agreement: float
    item_comparison: list[dict[str, Any]] = Field(default_factory=list)


class BlindEvalReport(BaseModel):
    session_id: str
    student_mode: Literal["simulated", "human"]
    student_name: str
    material_id: str
    material_name: str
    final_turn: int
    profile_alignment: ProfileAlignmentMetrics | None = None
    score_comparison: ScorePredictionComparison
    trajectory: list[TrajectoryPoint] = Field(default_factory=list)
    true_exam: ExamAttempt
    mode_a: ModeAPrediction
    mode_b: ModeBPrediction
    final_true_state: TrueStudentState | None = None
    final_inferred_twin: CognitiveTwinState
    created_at: str = Field(default_factory=utc_now_iso)


class MaterialComparisonEntry(BaseModel):
    session_id: str = ""
    material_id: str
    material_name: str
    material_style: str
    student_archetype_id: str
    student_name: str
    turns: int
    pretest_score: float
    posttest_true_score: float
    learning_gain: float
    mastery_mae: float
    misconception_f1: float
    mode_a_predicted_score: float
    mode_a_abs_error: float
    mode_b_predicted_score: float
    mode_b_abs_error: float
    direct_llm_predicted_score: float = 0.0
    direct_llm_abs_error: float = 0.0


class MaterialComparisonReport(BaseModel):
    run_id: str
    turns_per_session: int
    entries: list[MaterialComparisonEntry] = Field(default_factory=list)
    material_summaries: list[dict[str, Any]] = Field(default_factory=list)
    convergence_curves: list[dict[str, Any]] = Field(default_factory=list)
    calibration_summary: dict[str, Any] | None = None
    note: str = ""
    created_at: str = Field(default_factory=utc_now_iso)
