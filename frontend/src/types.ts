export interface CalculusKC {
  id: string;
  name: string;
  module: string;
  description: string;
  prerequisites: string[];
  soft_prerequisites?: string[];
  key_formulas: string[];
  authority_sources?: string[];
  prereq_evidence?: string;
}

export interface CalculusMisconception {
  id: string;
  kc_id: string;
  name: string;
  trigger_condition: string;
  error_manifestation: string;
  root_cause: string;
  remediation_hint: string;
}

export interface ExamQuestion {
  id: string;
  module: string;
  title: string;
  stem: string;
  question_type: 'choice' | 'symbolic';
  options: Record<string, string>;
  correct_answer: string;
  points: number;
  difficulty: number;
  q_matrix: Record<string, number>;
  misconception_ids: string[];
  solution_steps: string;
}

export interface CalculusOntology {
  subject: string;
  modules: string[];
  kcs: CalculusKC[];
  edges: { source: string; target: string; relation: string; evidence?: string }[];
  misconceptions: CalculusMisconception[];
  exam_questions: ExamQuestion[];
}

export interface StudentArchetype {
  id: string;
  name: string;
  tagline: string;
  background: string;
  learning_style: string;
  opening_topics: string[];
}

export interface TeachingMaterial {
  id: string;
  name: string;
  style: string;
  description: string;
  pedagogical_focus: string;
  sections: { id: string; title: string; kc_ids: string[]; content: string }[];
  is_custom: boolean;
}

export interface TwinDeltaItem {
  kc_id: string;
  kc_name: string;
  prev_mastery: number;
  new_mastery: number;
  prev_uncertainty: number;
  new_uncertainty: number;
  reason: string;
  update_type: 'observation' | 'dag_propagation' | 'instructional_transition';
}

export interface MisconceptionEvidence {
  misconception_id: string;
  name: string;
  kc_id: string;
  probability: number;
  status: 'unobserved' | 'suspected' | 'confirmed' | 'resolved';
  evidence: string;
}

export interface DynamicMisconception {
  id: string;
  kc_id: string;
  name: string;
  error_pattern: string;
  root_cause: string;
  remediation_hint: string;
  probability: number;
  status: 'suspected' | 'confirmed' | 'resolved';
  first_seen_turn: number;
  last_seen_turn: number;
  occurrences: number;
  evidence_quotes: string[];
}

export interface CognitiveTwinState {
  turn: number;
  mastery: Record<string, number>;
  uncertainty: Record<string, number>;
  latent_theta?: number;
  module_theta?: Record<string, number>;
  inferred_learning_rate?: number;
  pending_verify_kcs?: string[];
  misconceptions: Record<string, MisconceptionEvidence>;
  dynamic_misconceptions?: DynamicMisconception[];
  observed_kcs: string[];
  inferred_style?: string;
  effective_cues?: string[];
  lesson_milestones?: string[];
  summary: string;
  last_turn_deltas: TwinDeltaItem[];
}

export interface MicroExercise {
  exercise_id: string;
  purpose: 'verify_taught' | 'remediate_misconception' | 'probe_adjacent';
  kc_ids: string[];
  misconception_ids: string[];
  difficulty: number;
  stem: string;
  options: Record<string, string>;
  correct_answer: string;
  trap_option_map: Record<string, string>;
  explanation: string;
  student_answer?: string | null;
  is_correct?: boolean | null;
  triggered_misconception_ids?: string[];
  answered_at?: string | null;
}

export interface ChatMessage {
  turn: number;
  role: 'student' | 'teacher';
  content: string;
  target_kcs: string[];
  twin_update_summary: string;
  material_refs: string[];
  pedagogical_actions?: string[];
  exercise?: MicroExercise | null;
  timestamp: string;
}

export interface DiagnosticProbeItem {
  question_id: string;
  module: string;
  title: string;
  uncertainty: number;
  expected_ci_reduction: number;
  reason?: string;
}

export interface TeachingSessionPublic {
  session_id: string;
  mode: 'simulated' | 'human';
  student_name: string;
  archetype_id: string | null;
  material_id: string;
  material_name: string;
  material_style: string;
  turn: number;
  twin: CognitiveTwinState;
  messages: ChatMessage[];
  has_eval_report: boolean;
  live_predicted_score?: number;
  live_max_score?: number;
  live_score_delta?: number;
  live_score_ci_low?: number;
  live_score_ci_high?: number;
  live_score_std?: number;
  live_unobserved_ratio?: number;
  recommended_probes?: DiagnosticProbeItem[];
}

export interface BlindEvalReport {
  session_id: string;
  student_mode: 'simulated' | 'human';
  student_name: string;
  material_id: string;
  material_name: string;
  final_turn: number;
  profile_alignment: {
    mastery_mae: number;
    mastery_rmse: number;
    mastery_pearson: number;
    observed_kc_mae: number;
    misconception_precision: number;
    misconception_recall: number;
    misconception_f1: number;
    kc_comparison: {
      kc_id: string;
      kc_name: string;
      module: string;
      true_mastery: number;
      inferred_mastery: number;
      abs_error: number;
      uncertainty: number;
      observed: boolean;
    }[];
    misconception_comparison: {
      misconception_id: string;
      name: string;
      true_strength: number;
      inferred_prob: number;
      inferred_status: string;
      hit: boolean;
    }[];
  } | null;
  score_comparison: {
    true_score: number;
    max_score: number;
    pretest_score: number | null;
    learning_gain: number | null;
    mode_a_predicted_score: number;
    mode_a_abs_error: number;
    mode_a_brier_score: number;
    mode_a_item_agreement: number;
    mode_b_predicted_score: number;
    mode_b_abs_error: number;
    mode_b_item_agreement: number;
    item_comparison: {
      question_id: string;
      module: string;
      title: string;
      points_possible: number;
      true_answer: string;
      correct_answer: string;
      true_correct: boolean;
      mode_a_prob: number;
      mode_a_expected_points: number;
      mode_b_answer: string;
      mode_b_correct: boolean;
      dominant_risk_misconception: string | null;
    }[];
  };
  trajectory: {
    turn: number;
    true_mean_mastery: number;
    inferred_mean_mastery: number;
    mastery_mae: number;
    mean_uncertainty: number;
  }[];
}

export interface MaterialComparisonReport {
  run_id: string;
  turns_per_session: number;
  note?: string;
  created_at?: string;
  entries: {
    session_id?: string;
    material_id: string;
    material_name: string;
    material_style: string;
    student_name: string;
    pretest_score: number;
    posttest_true_score: number;
    learning_gain: number;
    mastery_mae: number;
    misconception_f1: number;
    mode_a_predicted_score: number;
    mode_a_abs_error: number;
    mode_b_predicted_score: number;
    mode_b_abs_error: number;
    direct_llm_predicted_score?: number;
    direct_llm_abs_error?: number;
  }[];
  material_summaries: {
    material_id: string;
    material_name: string;
    material_style: string;
    avg_learning_gain: number;
    avg_posttest_score: number;
    avg_mastery_mae: number;
    avg_misconception_f1: number;
    avg_mode_a_error: number;
    avg_mode_b_error: number;
    avg_direct_llm_error?: number;
  }[];
  convergence_curves?: Record<string, number>[];
  calibration_summary?: {
    available: boolean;
    sample_sessions: number;
    sample_items: number;
    raw_mode_a_mae?: number;
    calibrated_mode_a_mae?: number;
    mae_improvement?: number;
    raw_brier?: number;
    calibrated_brier?: number;
    learned_weights?: {
      intercept: number;
      kc_readiness: number;
      item_difficulty: number;
      misconception_trap: number;
    };
    note?: string;
  } | null;
}

export interface ExperimentSummary {
  run_id: string;
  created_at: string;
  turns_per_session: number;
  material_count: number;
  student_count: number;
  entry_count: number;
  materials: string[];
  students: string[];
  note?: string;
}
