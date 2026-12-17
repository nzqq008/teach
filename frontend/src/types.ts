export interface CalculusKC {
  id: string;
  name: string;
  module: string;
  description: string;
  prerequisites: string[];
  soft_prerequisites?: string[];
  authority_sources?: string[];
}

export interface KCEdge {
  source: string;
  target: string;
  weight: number;
  relation?: 'hard' | 'soft';
  authority_source?: string;
}

export interface CalculusMisconception {
  id: string;
  kc_id: string;
  name: string;
  trigger_condition?: string;
  error_manifestation: string;
  root_cause: string;
  remediation_hint: string;
}

export interface ExamQuestion {
  id: string;
  module: string;
  title: string;
  question_type: 'choice' | 'symbolic' | 'numeric';
  stem: string;
  options: Record<string, string>;
  correct_answer: string;
  points: number;
  difficulty: number;
  q_matrix: Record<string, number>;
  misconception_ids: string[];
  trap_option_map: Record<string, string>;
  solution_brief: string;
  solution_steps: string;
}

export interface CalculusOntology {
  subject: string;
  modules: string[];
  kcs: CalculusKC[];
  edges: KCEdge[];
  misconceptions: CalculusMisconception[];
  exam_questions: ExamQuestion[];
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
  prev_status: string;
  new_status: string;
  reason: string;
  update_type: 'observation' | 'instructional_transition';
}

export interface MisconceptionEvidence {
  misconception_id: string;
  name: string;
  kc_id: string;
  status: 'unobserved' | 'suspected' | 'confirmed' | 'resolved' | 'cleared';
  support_count?: number;
  refute_count?: number;
  probed_count?: number;
  evidence: string;
}

export interface KCEvidenceRecord {
  unassisted_correct: number;
  unassisted_wrong: number;
  hinted_correct: number;
  hinted_wrong: number;
  self_report_understood: number;
  explain_count: number;
  recent_independent_outcomes?: number[];
  cleared_misconception_ids?: string[];
  gate_status: 'unseen' | 'needs_verification' | 'struggling' | 'verified_mastered';
  last_evidence_turn: number;
  recent_reasons: string[];
}

export interface DynamicMisconception {
  id: string;
  kc_id: string;
  name: string;
  error_pattern: string;
  root_cause: string;
  remediation_hint: string;
  status: 'suspected' | 'confirmed' | 'resolved';
  first_seen_turn: number;
  last_seen_turn: number;
  occurrences: number;
  refute_count?: number;
  evidence_quotes: string[];
}

export interface CognitiveTwinState {
  turn: number;
  pending_verify_kcs?: string[];
  kc_evidence_ledger?: Record<string, KCEvidenceRecord>;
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
  question_type?: 'choice' | 'symbolic';
  kc_ids: string[];
  misconception_ids: string[];
  difficulty: number;
  stem: string;
  options: Record<string, string>;
  correct_answer: string;
  expected_expr?: string;
  sympy_var?: string;
  answer_placeholder?: string;
  trap_option_map: Record<string, string>;
  sympy_verified?: boolean;
  explanation: string;
  student_answer?: string | null;
  is_correct?: boolean | null;
  grading_method?: 'choice' | 'sympy' | '';
  triggered_misconception_ids?: string[];
  cleared_misconception_ids?: string[];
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

export interface TeachingSessionPublic {
  session_id: string;
  title?: string;
  mode: 'human';
  student_name: string;
  material_id: string;
  material_name: string;
  turn: number;
  messages: ChatMessage[];
  twin: CognitiveTwinState;
  compacted_up_to?: number;
  active_context_tokens?: number;
  created_at: string;
}
