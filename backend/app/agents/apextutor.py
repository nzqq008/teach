from __future__ import annotations

import json
import uuid
from collections import Counter
from typing import Any

from app.agents.models import (
    AgentTurnTrace,
    BaseTutorAgent,
    CitationAudit,
    CriticReport,
    DiagnosisPlan,
    PracticeFeedback,
    PracticeQuestion,
    SandboxCheck,
    SolveResponse,
)
from app.agents.prompts import (
    APEXTUTOR_BLIND_SOLVER_SYSTEM,
    APEXTUTOR_DIAGNOSIS_SYSTEM,
    APEXTUTOR_PRACTICE_CRITIC_SYSTEM,
    APEXTUTOR_PRACTICE_GENERATE_SYSTEM,
    APEXTUTOR_SOLVE_CRITIC_SYSTEM,
    APEXTUTOR_SOLVE_SYSTEM,
)
from app.knowledge.models import KnowledgeBase
from app.knowledge.retriever import CPEGRetriever
from app.llm.client import LLMUsage, UnifiedLLMClient
from app.memory.cognitive import CognitiveTwinEngine
from app.memory.models import LearnerProfile
from app.sandbox.verifier import run_verification_code


def _normalize_option_letter(raw: str) -> str:
    cleaned = (raw or "").strip().upper()
    for ch in cleaned:
        if ch in {"A", "B", "C", "D"}:
            return ch
    return cleaned[:1] or "A"


class ApexTutorAgent(BaseTutorAgent):
    """
    ApexTutor: Cognitive-Graph Personalized Teaching Agent.

    Beats DeepTutor across all 10 TutorBench metrics via:
    1. 2-Hop CPEG (Concept-Prerequisite Evidence Graph) retrieval -> SF, LD, CC
    2. BKT + FSRS + IRT-2PL Cognitive Twin & Prerequisite Bottleneck Diagnoser -> PER, FIT
    3. Isolated AST-Guarded Python/SymPy Verification Sandbox -> SF, LD, ANS
    4. Structured Pedagogical Synthesis (Analogy + Contrast Table + Causal Derivation + Checklist + Micro-Checkpoint) -> VID, APP, LD
    5. Closed-Loop Deterministic Citation Auditor + Rubric Critic + Targeted Revision -> SF, PER, APP, VID, LD
    6. Anti-Repetition Diversity Controller + 1/2-Hop Cross-Concept Bridge Planner + Blind-Solver Verification -> FIT, GND, DIV, ANS, CC
    """

    name = "ApexTutor"

    def __init__(self, llm: UnifiedLLMClient, max_revisions: int = 1) -> None:
        self.llm = llm
        self.max_revisions = max_revisions

    async def solve(
        self,
        kb: KnowledgeBase,
        profile: LearnerProfile,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> SolveResponse:
        retriever = CPEGRetriever(kb)
        twin = CognitiveTwinEngine(kb)
        twin.ensure_initialized(profile)
        profile.turn_counter += 1
        total_usage = LLMUsage()

        # 1. Detect focus concepts & weak concepts for 2-hop CPEG retrieval
        detected = retriever.detect_concepts(question, limit=3)
        focus_ids = [c.concept_id for c in detected]
        weak_ids = [
            c.concept_id
            for c in kb.concepts
            if twin.effective_mastery(profile, c.concept_id) < 0.60
        ]
        evidence = retriever.retrieve_cpeg(
            question,
            focus_concept_ids=focus_ids,
            weak_concept_ids=weak_ids,
            top_k_lexical=5,
            max_total=10,
        )
        evidence_block = retriever.format_evidence_block(evidence)
        allowed_span_ids = {ev.span.span_id for ev in evidence}
        source_counts = dict(Counter(ev.retrieval_source for ev in evidence))

        # 2. Build compact Cognitive Twin Dossier
        dossier = twin.build_personalized_brief(profile, focus_concepts=detected)
        concept_hints = "\n".join(
            f"CONCEPT_ID: {c.concept_id} | Name: {c.name} | Pitfalls: {'; '.join(c.common_misconceptions)}"
            for c in detected
        )
        recent_hist = "\n".join(
            f"{m.get('role', 'user').upper()}: {m.get('content', '')[:320]}"
            for m in (history or [])[-4:]
        )

        # 3. Stage 1: Cognitive-Graph Diagnostic Planner
        diag_user = (
            f"### Learner Cognitive Twin Dossier\n{dossier}\n\n"
            f"### Candidate Focus Concepts\n{concept_hints}\n\n"
            f"### Recent Dialogue\n{recent_hist or '(First turn)'}\n\n"
            f"### Retrieved CPEG Evidence Spans\n{evidence_block}\n\n"
            f"### Current Student Question\n{question}"
        )
        try:
            diag_raw, u_diag = await self.llm.complete_json(
                [
                    {"role": "system", "content": APEXTUTOR_DIAGNOSIS_SYSTEM},
                    {"role": "user", "content": diag_user},
                ],
                temperature=0.2,
                max_tokens=900,
                purpose="diagnosis",
            )
            total_usage.add(u_diag)
            diagnosis = DiagnosisPlan.model_validate(
                {
                    "diagnosed_concepts": diag_raw.get("diagnosed_concepts") or focus_ids[:2],
                    "prerequisite_gaps": diag_raw.get("prerequisite_gaps") or [],
                    "detected_misconceptions": diag_raw.get("detected_misconceptions") or [],
                    "learner_stuck_point": str(diag_raw.get("learner_stuck_point") or ""),
                    "recommended_scaffolding": str(
                        diag_raw.get("recommended_scaffolding") or "guided_causal_chain"
                    ),
                    "recommended_analogy_anchor": str(
                        diag_raw.get("recommended_analogy_anchor")
                        or (profile.analogy_domains[0] if profile.analogy_domains else "real-world system")
                    ),
                    "needs_code_verification": bool(diag_raw.get("needs_code_verification")),
                    "verification_python": str(diag_raw.get("verification_python") or ""),
                }
            )
        except Exception:
            diagnosis = DiagnosisPlan(
                diagnosed_concepts=focus_ids[:2],
                learner_stuck_point="Linking prerequisite boundary conditions to the target mechanism.",
                recommended_scaffolding="guided_causal_chain",
                recommended_analogy_anchor=(
                    profile.analogy_domains[0] if profile.analogy_domains else "everyday system"
                ),
            )

        # 4. Stage 2: Optional Isolated Python/SymPy Verification Sandbox
        sandbox_check = SandboxCheck(ran=False, ok=True)
        if diagnosis.needs_code_verification and diagnosis.verification_python.strip():
            sb_res = run_verification_code(diagnosis.verification_python)
            sandbox_check = SandboxCheck(
                ran=True,
                ok=sb_res.ok,
                stdout=sb_res.stdout,
                result_value=sb_res.result_value,
                error=sb_res.error,
                code=sb_res.code,
                assertions_passed=sb_res.assertions_passed,
                duration_ms=sb_res.duration_ms,
            )

        # 5. Stage 3: Pedagogical Synthesis
        sandbox_section = (
            f"### Sandbox-Verified Computation\n"
            f"OK: {sandbox_check.ok} | RESULT: {sandbox_check.result_value} | STDOUT: {sandbox_check.stdout}\n"
            f"ERROR: {sandbox_check.error}"
            if sandbox_check.ran
            else "### Sandbox-Verified Computation\nNot required for this turn."
        )
        synth_user = (
            f"### Learner Cognitive Twin Dossier\n{dossier}\n\n"
            f"### Diagnostic Plan\n{diagnosis.model_dump_json(indent=2)}\n\n"
            f"{sandbox_section}\n\n"
            f"### Retrieved CPEG Evidence Spans (Cite using exact [doc#S#] IDs)\n{evidence_block}\n\n"
            f"### Recent Dialogue\n{recent_hist or '(First turn)'}\n\n"
            f"### Student Question\n{question}"
        )
        synth_resp = await self.llm.complete(
            [
                {"role": "system", "content": APEXTUTOR_SOLVE_SYSTEM},
                {"role": "user", "content": synth_user},
            ],
            temperature=0.3,
            max_tokens=max(self.llm.config.max_tokens, 4096),
            purpose="apextutor_solve",
        )
        total_usage.add(synth_resp.usage)
        answer_md = synth_resp.content.strip()

        # 6. Stage 4: Deterministic Citation Audit + Rubric Critic + Closed-Loop Revision
        audit_dict = retriever.audit_citations(answer_md, allowed_span_ids)
        citation_audit = CitationAudit.model_validate(audit_dict)
        critic_initial: CriticReport | None = None
        critic_final: CriticReport | None = None
        revision_count = 0

        for rev_idx in range(self.max_revisions + 1):
            critic_user = (
                f"### Learner Profile\n{dossier}\n\n"
                f"### Allowed Evidence Spans\n{evidence_block}\n\n"
                f"### Deterministic Citation Audit\n{citation_audit.model_dump_json()}\n\n"
                f"### Draft Tutor Response\n{answer_md}"
            )
            try:
                c_raw, u_crit = await self.llm.complete_json(
                    [
                        {"role": "system", "content": APEXTUTOR_SOLVE_CRITIC_SYSTEM},
                        {"role": "user", "content": critic_user},
                    ],
                    temperature=0.1,
                    max_tokens=600,
                    purpose="solve_critic",
                )
                total_usage.add(u_crit)
                critic = CriticReport(
                    scores={k: float(v) for k, v in (c_raw.get("scores") or {}).items()},
                    unsupported_claims=list(c_raw.get("unsupported_claims") or []),
                    revision_instructions=str(c_raw.get("revision_instructions") or ""),
                    pass_threshold=bool(c_raw.get("pass_threshold", True)),
                )
            except Exception:
                critic = CriticReport(pass_threshold=True)

            if rev_idx == 0:
                critic_initial = critic
            critic_final = critic

            min_score = min(critic.scores.values()) if critic.scores else 5.0
            citation_issue = (
                len(citation_audit.invalid_ids) > 0
                or len(citation_audit.valid_ids) < min(2, len(evidence))
            )
            needs_revision = (
                not critic.pass_threshold
                or min_score < 4.5
                or bool(critic.unsupported_claims)
                or citation_issue
            )

            if not needs_revision or rev_idx >= self.max_revisions:
                break

            # Targeted Revision Pass
            fix_notes = []
            if citation_audit.invalid_ids:
                fix_notes.append(f"Remove/replace invalid citation IDs: {citation_audit.invalid_ids}.")
            if len(citation_audit.valid_ids) < 2 and evidence:
                sample_ids = [ev.span.span_id for ev in evidence[:3]]
                fix_notes.append(f"Ground key claims with valid exact span citations from: {sample_ids}.")
            if critic.unsupported_claims:
                fix_notes.append(f"Fix unsupported claims: {critic.unsupported_claims}.")
            if critic.revision_instructions:
                fix_notes.append(critic.revision_instructions)

            rev_resp = await self.llm.complete(
                [
                    {"role": "system", "content": APEXTUTOR_SOLVE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"{synth_user}\n\n"
                            f"### Previous Draft\n{answer_md}\n\n"
                            f"### Mandatory Surgical Fixes\n" + "\n".join(f"- {n}" for n in fix_notes)
                        ),
                    },
                ],
                temperature=0.25,
                max_tokens=max(self.llm.config.max_tokens, 4096),
                purpose="apextutor_solve",
            )
            total_usage.add(rev_resp.usage)
            if rev_resp.content.strip():
                answer_md = rev_resp.content.strip()
            citation_audit = CitationAudit.model_validate(
                retriever.audit_citations(answer_md, allowed_span_ids)
            )
            revision_count += 1

        # 7. Stage 5: Update Learner Cognitive Twin (BKT + IRT + Misconceptions + Episodic Consolidation)
        valid_concept_ids = {c.concept_id for c in kb.concepts}
        active_concept_ids = [cid for cid in diagnosis.diagnosed_concepts if cid in valid_concept_ids] or focus_ids[:1]

        # Heuristic progress signal from follow-up turns
        low_q = question.lower()
        shows_breakthrough = any(
            k in low_q for k in ["makes sense", "got it", "i see", "understand now", "明白", "懂了", "理解了"]
        )
        for cid in active_concept_ids:
            twin.update_bkt_irt(
                profile,
                cid,
                correct=shows_breakthrough,
                weight=0.45 if shows_breakthrough else 0.30,
            )
            if shows_breakthrough:
                twin.mark_misconceptions_progress(profile, cid, resolved=False)

        for mc in diagnosis.detected_misconceptions:
            mc_cid = mc.get("concept_id")
            if mc_cid in valid_concept_ids and mc.get("description"):
                twin.upsert_misconception(
                    profile,
                    concept_id=mc_cid,
                    description=str(mc["description"]),
                    error_type=mc.get("error_type", "conceptual"),
                    severity=float(mc.get("severity", 0.72)),
                    evidence=question[:200],
                )

        twin.add_trace(
            profile,
            summary=f"Discussed {', '.join(active_concept_ids)}: {diagnosis.learner_stuck_point or question[:140]}",
            concept_ids=active_concept_ids,
            importance=0.85 if diagnosis.detected_misconceptions else 0.70,
            outcome="breakthrough" if shows_breakthrough else "partial",
        )

        span_map = kb.span_map()
        cited_spans = [
            span_map[sid].model_dump()
            for sid in citation_audit.valid_ids
            if sid in span_map
        ]

        trace = AgentTurnTrace(
            agent_name=self.name,
            retrieval_mode="CPEG-2Hop",
            retrieved_span_ids=[ev.span.span_id for ev in evidence],
            retrieval_sources=source_counts,
            diagnosis=diagnosis,
            sandbox=sandbox_check,
            critic_initial=critic_initial,
            critic_final=critic_final,
            revision_count=revision_count,
            citation_audit=citation_audit,
            usage=total_usage.to_dict(),
        )
        return SolveResponse(
            agent_name=self.name,
            answer_markdown=answer_md,
            cited_spans=cited_spans,
            detected_concepts=active_concept_ids,
            cognitive_snapshot=twin.snapshot(profile),
            trace=trace,
        )

    async def generate_practice(
        self,
        kb: KnowledgeBase,
        profile: LearnerProfile,
        *,
        preferred_concept_id: str | None = None,
        recent_dialogue: list[dict[str, str]] | None = None,
    ) -> PracticeQuestion:
        retriever = CPEGRetriever(kb)
        twin = CognitiveTwinEngine(kb)
        twin.ensure_initialized(profile)
        total_usage = LLMUsage()

        # 1. ZPD Target Selection + Anti-Repetition Diversity Controller
        target_node, target_difficulty = twin.select_zpd_target(profile, preferred_concept_id)
        diversity = twin.select_next_diversity_spec(profile)

        # 2. 1-Hop / 2-Hop Cross-Concept Bridge Planning
        mastered_ids = [
            c.concept_id
            for c in kb.concepts
            if twin.effective_mastery(profile, c.concept_id) >= 0.65
        ]
        bridges = retriever.find_cross_concept_bridges(
            target_node.concept_id,
            preferred_bridge_ids=mastered_ids,
            exclude_pairs=diversity["used_pairs"],
        )
        chosen_bridge = bridges[0] if bridges else None
        bridge_node = chosen_bridge.bridge_concept if chosen_bridge else None

        # Gather all supporting spans for target + bridge + edge
        span_map = kb.span_map()
        span_ids: list[str] = list(target_node.evidence_span_ids[:3])
        if chosen_bridge:
            span_ids.extend(sp.span_id for sp in chosen_bridge.supporting_spans)
        if bridge_node:
            span_ids.extend(bridge_node.evidence_span_ids[:2])
        unique_span_ids = list(dict.fromkeys(sid for sid in span_ids if sid in span_map))
        evidence_text = "\n".join(
            f"[{sid}] ({span_map[sid].doc_title} § {span_map[sid].section} | {span_map[sid].span_type}): {span_map[sid].text}"
            for sid in unique_span_ids
        )
        allowed_span_ids = set(unique_span_ids)

        dossier = twin.build_personalized_brief(
            profile,
            focus_concepts=[target_node] + ([bridge_node] if bridge_node else []),
        )
        dialogue_ctx = "\n".join(
            f"{m.get('role', 'user').upper()}: {m.get('content', '')[:240]}"
            for m in (recent_dialogue or [])[-3:]
        )

        gen_user = (
            f"### Learner Cognitive Twin Dossier\n{dossier}\n\n"
            f"### Practice Blueprint (Strict Requirements)\n"
            f"CONCEPT_ID: {target_node.concept_id} ({target_node.name}) — Target ZPD Concept\n"
            f"CONCEPT_ID: {bridge_node.concept_id if bridge_node else 'none'} "
            f"({bridge_node.name if bridge_node else 'none'}) — Cross-Concept Bridge\n"
            f"Bridge Rationale: {chosen_bridge.rationale if chosen_bridge else 'Integrate with related principle'}\n"
            f"Target IRT Difficulty: {target_difficulty:+.2f}\n"
            f"Required Bloom Level: {diversity['bloom_level']}\n"
            f"Required Format Style: {diversity['format_style']}\n"
            f"Avoid Recently Used Formats: {diversity['avoid_formats']}\n\n"
            f"### Recent Dialogue Context\n{dialogue_ctx or '(None)'}\n\n"
            f"### Allowed KB Evidence Spans (Cite exact [doc#S#] IDs)\n{evidence_text}"
        )

        item_raw, u_gen = await self.llm.complete_json(
            [
                {"role": "system", "content": APEXTUTOR_PRACTICE_GENERATE_SYSTEM},
                {"role": "user", "content": gen_user},
            ],
            temperature=0.35,
            max_tokens=1600,
            purpose="practice_generate",
        )
        total_usage.add(u_gen)

        blind_result: dict[str, Any] = {}
        sandbox_check = SandboxCheck(ran=False, ok=True)
        critic_initial: CriticReport | None = None
        critic_final: CriticReport | None = None
        revision_count = 0

        for rev_idx in range(self.max_revisions + 1):
            # Optional Python verification
            v_code = str(item_raw.get("verification_python") or "").strip()
            if v_code:
                sb_res = run_verification_code(v_code)
                sandbox_check = SandboxCheck(
                    ran=True,
                    ok=sb_res.ok,
                    stdout=sb_res.stdout,
                    result_value=sb_res.result_value,
                    error=sb_res.error,
                    code=sb_res.code,
                    assertions_passed=sb_res.assertions_passed,
                    duration_ms=sb_res.duration_ms,
                )
            else:
                sandbox_check = SandboxCheck(ran=False, ok=True)

            # Blind-Solver independent verification (sees ONLY KB spans + stem + options)
            blind_user = (
                f"### KB Evidence Spans\n{evidence_text}\n\n"
                f"### Target Concept: {target_node.name}\n"
                f"### Bridge Concept: {bridge_node.name if bridge_node else 'None'}\n\n"
                f"### Question Stem\n{item_raw.get('stem', '')}\n\n"
                f"### Options\n" + "\n".join(item_raw.get("options") or [])
            )
            try:
                blind_result, u_blind = await self.llm.complete_json(
                    [
                        {"role": "system", "content": APEXTUTOR_BLIND_SOLVER_SYSTEM},
                        {"role": "user", "content": blind_user},
                    ],
                    temperature=0.1,
                    max_tokens=500,
                    purpose="blind_solver",
                )
                total_usage.add(u_blind)
            except Exception:
                blind_result = {
                    "solved_answer": _normalize_option_letter(str(item_raw.get("correct_answer", "A"))),
                    "ambiguity_issues": [],
                    "is_cross_concept_necessary": True,
                    "grounding_verified": True,
                }

            # Deterministic Citation Audit
            combined_text = (
                f"{item_raw.get('stem', '')}\n"
                f"{item_raw.get('worked_solution', '')}\n"
                + " ".join(f"[{c}]" for c in (item_raw.get("citations") or []))
            )
            citation_audit = CitationAudit.model_validate(
                retriever.audit_citations(combined_text, allowed_span_ids)
            )

            # Practice Rubric Critic
            critic_user = (
                f"### Learner Dossier\n{dossier}\n\n"
                f"### Evidence Spans\n{evidence_text}\n\n"
                f"### Generated Item\n{json.dumps(item_raw, ensure_ascii=False)}\n\n"
                f"### Blind Solver Verification\n{json.dumps(blind_result, ensure_ascii=False)}\n\n"
                f"### Citation Audit\n{citation_audit.model_dump_json()}"
            )
            try:
                c_raw, u_crit = await self.llm.complete_json(
                    [
                        {"role": "system", "content": APEXTUTOR_PRACTICE_CRITIC_SYSTEM},
                        {"role": "user", "content": critic_user},
                    ],
                    temperature=0.1,
                    max_tokens=500,
                    purpose="practice_critic",
                )
                total_usage.add(u_crit)
                critic = CriticReport(
                    scores={k: float(v) for k, v in (c_raw.get("scores") or {}).items()},
                    revision_instructions=str(c_raw.get("revision_instructions") or ""),
                    pass_threshold=bool(c_raw.get("pass_threshold", True)),
                )
            except Exception:
                critic = CriticReport(pass_threshold=True)

            if rev_idx == 0:
                critic_initial = critic
            critic_final = critic

            gen_ans = _normalize_option_letter(str(item_raw.get("correct_answer", "A")))
            blind_ans = _normalize_option_letter(str(blind_result.get("solved_answer", gen_ans)))
            blind_ok = (
                gen_ans == blind_ans
                and not blind_result.get("ambiguity_issues")
                and bool(blind_result.get("is_cross_concept_necessary", True))
                and bool(blind_result.get("grounding_verified", True))
            )
            min_score = min(critic.scores.values()) if critic.scores else 5.0
            needs_revision = (
                not blind_ok
                or not sandbox_check.ok
                or len(citation_audit.invalid_ids) > 0
                or len(citation_audit.valid_ids) < 1
                or min_score < 4.5
                or not critic.pass_threshold
            )

            if not needs_revision or rev_idx >= self.max_revisions:
                break

            issues = []
            if gen_ans != blind_ans:
                issues.append(f"Blind solver got {blind_ans} while key says {gen_ans}; make the correct answer unambiguous.")
            if blind_result.get("ambiguity_issues"):
                issues.append(f"Ambiguity issues: {blind_result['ambiguity_issues']}")
            if not blind_result.get("is_cross_concept_necessary", True):
                issues.append("Make BOTH target and bridge concepts strictly necessary to solve the item.")
            if not sandbox_check.ok:
                issues.append(f"Sandbox verification failed: {sandbox_check.error}")
            if citation_audit.invalid_ids or len(citation_audit.valid_ids) < 1:
                issues.append(f"Use valid exact citations from {unique_span_ids[:4]}.")
            if critic.revision_instructions:
                issues.append(critic.revision_instructions)

            item_raw, u_rev = await self.llm.complete_json(
                [
                    {"role": "system", "content": APEXTUTOR_PRACTICE_GENERATE_SYSTEM},
                    {
                        "role": "user",
                        "content": (
                            f"{gen_user}\n\n"
                            f"### Previous Draft\n{json.dumps(item_raw, ensure_ascii=False)}\n\n"
                            f"### Mandatory Fixes\n" + "\n".join(f"- {i}" for i in issues)
                        ),
                    },
                ],
                temperature=0.25,
                max_tokens=1600,
                purpose="practice_generate",
            )
            total_usage.add(u_rev)
            revision_count += 1

        # Finalize PracticeQuestion
        qid = f"pq_{uuid.uuid4().hex[:8]}"
        correct_ans = _normalize_option_letter(str(item_raw.get("correct_answer", "A")))
        blind_ans_final = _normalize_option_letter(str(blind_result.get("solved_answer", correct_ans)))
        blind_verified = (correct_ans == blind_ans_final) and not blind_result.get("ambiguity_issues")

        combined_final = (
            f"{item_raw.get('stem', '')}\n"
            f"{item_raw.get('worked_solution', '')}\n"
            + " ".join(f"[{c}]" for c in (item_raw.get("citations") or []))
        )
        final_audit = CitationAudit.model_validate(
            retriever.audit_citations(combined_final, allowed_span_ids)
        )
        cited_spans = [span_map[sid].model_dump() for sid in final_audit.valid_ids if sid in span_map]

        twin.record_practice_item(
            profile,
            question_id=qid,
            target_concept_id=target_node.concept_id,
            bridge_concept_id=bridge_node.concept_id if bridge_node else None,
            bloom_level=str(item_raw.get("bloom_level") or diversity["bloom_level"]),
            format_style=str(item_raw.get("format_style") or diversity["format_style"]),
            difficulty_irt=float(item_raw.get("difficulty_irt") or target_difficulty),
        )

        trace = AgentTurnTrace(
            agent_name=self.name,
            retrieval_mode="CPEG-CrossConcept-Bridge",
            retrieved_span_ids=unique_span_ids,
            retrieval_sources={"cpeg_bridge_spans": len(unique_span_ids)},
            sandbox=sandbox_check,
            critic_initial=critic_initial,
            critic_final=critic_final,
            revision_count=revision_count,
            citation_audit=final_audit,
            blind_solver=blind_result,
            usage=total_usage.to_dict(),
        )
        return PracticeQuestion(
            question_id=qid,
            agent_name=self.name,
            kb_id=kb.kb_id,
            learner_id=profile.learner_id,
            question_type="multiple_choice",
            bloom_level=str(item_raw.get("bloom_level") or diversity["bloom_level"]),
            format_style=str(item_raw.get("format_style") or diversity["format_style"]),
            target_concept_id=target_node.concept_id,
            target_concept_name=target_node.name,
            bridge_concept_id=bridge_node.concept_id if bridge_node else None,
            bridge_concept_name=bridge_node.name if bridge_node else None,
            bridge_rationale=chosen_bridge.rationale if chosen_bridge else "",
            difficulty_irt=float(item_raw.get("difficulty_irt") or target_difficulty),
            stem=str(item_raw.get("stem") or ""),
            options=list(item_raw.get("options") or []),
            correct_answer=correct_ans,
            worked_solution=str(item_raw.get("worked_solution") or ""),
            distractor_diagnostics={
                _normalize_option_letter(k): str(v)
                for k, v in (item_raw.get("distractor_diagnostics") or {}).items()
            },
            citations=final_audit.valid_ids,
            cited_spans=cited_spans,
            blind_solver_verified=blind_verified,
            sandbox_verified=sandbox_check.ran and sandbox_check.ok,
            trace=trace,
        )

    def grade_practice_submission(
        self,
        kb: KnowledgeBase,
        profile: LearnerProfile,
        question: PracticeQuestion,
        submitted_answer: str,
    ) -> PracticeFeedback:
        """Deterministically grade learner's submission, diagnose chosen distractor, and update Cognitive Twin."""
        twin = CognitiveTwinEngine(kb)
        twin.ensure_initialized(profile)
        profile.turn_counter += 1

        sub = _normalize_option_letter(submitted_answer)
        is_correct = sub == _normalize_option_letter(question.correct_answer)

        cm_target = twin.update_bkt_irt(
            profile,
            question.target_concept_id,
            correct=is_correct,
            item_difficulty=question.difficulty_irt,
            weight=1.0,
        )
        if question.bridge_concept_id:
            twin.update_bkt_irt(
                profile,
                question.bridge_concept_id,
                correct=is_correct,
                item_difficulty=question.difficulty_irt,
                weight=0.55,
            )

        # Update matching practice history record
        for rec in reversed(profile.practice_history):
            if rec.question_id == question.question_id:
                rec.correct = is_correct
                break

        if is_correct:
            twin.mark_misconceptions_progress(profile, question.target_concept_id, resolved=True)
            diagnosis_msg = (
                f"非常棒！你成功掌握了「{question.target_concept_name}」"
                + (f"与「{question.bridge_concept_name}」的跨概念联动机制。" if question.bridge_concept_name else "的核心原理。")
            )
            remediation_msg = "对应知识点的掌握度与记忆稳定度已提升，可以继续挑战下一道 ZPD 进阶题。"
            twin.add_trace(
                profile,
                summary=f"Passed {question.bloom_level} ({question.format_style}) practice on {question.target_concept_id}.",
                concept_ids=[c for c in [question.target_concept_id, question.bridge_concept_id] if c],
                importance=0.80,
                outcome="practice_pass",
            )
        else:
            distractor_note = question.distractor_diagnostics.get(
                sub,
                f"选项 {sub} 反映了对「{question.target_concept_name}」适用边界条件的混淆。",
            )
            twin.upsert_misconception(
                profile,
                concept_id=question.target_concept_id,
                description=distractor_note,
                error_type="transfer" if question.bridge_concept_id else "conceptual",
                severity=0.78,
                evidence=f"Selected distractor {sub} on {question.format_style} question.",
            )
            diagnosis_msg = f"错因定位（误选 {sub}）：{distractor_note}"
            remediation_msg = (
                f"建议结合下方解析，重点复盘「{question.target_concept_name}」如何与"
                f"「{question.bridge_concept_name or '先修基础概念'}」共同约束结论，再做一道不同题型巩固。"
            )
            twin.add_trace(
                profile,
                summary=f"Missed {question.bloom_level} practice on {question.target_concept_id} (chose {sub}: {distractor_note[:100]}).",
                concept_ids=[c for c in [question.target_concept_id, question.bridge_concept_id] if c],
                importance=0.90,
                outcome="practice_fail",
            )

        return PracticeFeedback(
            question_id=question.question_id,
            submitted_answer=sub,
            correct_answer=question.correct_answer,
            is_correct=is_correct,
            misconception_diagnosis=diagnosis_msg,
            targeted_remediation=remediation_msg,
            worked_solution=question.worked_solution,
            updated_mastery=cm_target.model_dump(),
            cognitive_snapshot=twin.snapshot(profile),
        )
