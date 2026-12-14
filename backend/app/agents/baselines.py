from __future__ import annotations

import uuid
from typing import Any

from app.agents.models import (
    AgentTurnTrace,
    BaseTutorAgent,
    CitationAudit,
    PracticeQuestion,
    SolveResponse,
)
from app.knowledge.models import KnowledgeBase
from app.knowledge.retriever import CPEGRetriever
from app.llm.client import LLMUsage, UnifiedLLMClient
from app.memory.cognitive import CognitiveTwinEngine
from app.memory.models import LearnerProfile
from app.memory.trace_forest import TraceForestMemory


class DeepTutorAgent(BaseTutorAgent):
    """
    Faithful baseline implementation of DeepTutor (HKUDS, arXiv:2604.26962):
    - Plain chunk RAG (`retrieve_plain_rag`)
    - 3-level Trace Forest memory (`TraceForestMemory`)
    - Dual-loop Analysis/Plan -> Solve -> Validator
    - Standard single-concept practice generation
    """

    name = "DeepTutor"

    def __init__(self, llm: UnifiedLLMClient) -> None:
        self.llm = llm
        self._forests: dict[str, TraceForestMemory] = {}

    def _get_forest(self, profile: LearnerProfile) -> TraceForestMemory:
        if profile.learner_id not in self._forests:
            forest = TraceForestMemory()
            forest.seed_from_profile(profile)
            self._forests[profile.learner_id] = forest
        return self._forests[profile.learner_id]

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
        forest = self._get_forest(profile)
        total_usage = LLMUsage()

        # Plain chunk RAG + Trace Forest retrieval
        evidence = retriever.retrieve_plain_rag(question, top_k=5)
        evidence_block = retriever.format_evidence_block(evidence)
        allowed_span_ids = {ev.span.span_id for ev in evidence}
        trace_context = forest.retrieve(question, top_k=5)
        detected = retriever.detect_concepts(question, limit=2)
        focus_ids = [c.concept_id for c in detected]

        # Loop 1: Analysis & Planning
        analysis_raw, u_an = await self.llm.complete_json(
            [
                {
                    "role": "system",
                    "content": "You are DeepTutor's Analysis & Planning agent. Return JSON with keys: intent, knowledge_gaps (list), plan (list of steps).",
                },
                {
                    "role": "user",
                    "content": (
                        f"CONCEPT_ID: {focus_ids[0] if focus_ids else 'core'}\n"
                        f"Trace Forest Memory:\n{trace_context}\n\n"
                        f"Retrieved Reference Chunks:\n{evidence_block}\n\n"
                        f"Student Question:\n{question}"
                    ),
                },
            ],
            temperature=0.3,
            max_tokens=500,
            purpose="deeptutor_analysis",
        )
        total_usage.add(u_an)

        # Loop 2: Solve Execution
        solve_resp = await self.llm.complete(
            [
                {
                    "role": "system",
                    "content": (
                        "You are DeepTutor, a helpful personalized AI tutor. "
                        "Use the retrieved reference chunks and trace memory to explain the answer clearly step by step. "
                        "Cite source spans like [doc#S#] when referencing the textbook."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"CONCEPT_ID: {focus_ids[0] if focus_ids else 'core'}\n"
                        f"Analysis Plan: {analysis_raw}\n\n"
                        f"Trace Memory:\n{trace_context}\n\n"
                        f"Retrieved Chunks:\n{evidence_block}\n\n"
                        f"Student Question:\n{question}"
                    ),
                },
            ],
            temperature=0.35,
            max_tokens=1400,
            purpose="deeptutor_solve",
        )
        total_usage.add(solve_resp.usage)
        answer_md = solve_resp.content.strip()

        # Lightweight Validator
        try:
            _, u_val = await self.llm.complete_json(
                [
                    {
                        "role": "system",
                        "content": "Check if the explanation aligns with the retrieved chunks. Return JSON: {valid: bool, issues: [], feedback: str}.",
                    },
                    {"role": "user", "content": f"Chunks:\n{evidence_block}\n\nAnswer:\n{answer_md}"},
                ],
                temperature=0.1,
                max_tokens=300,
                purpose="deeptutor_validator",
            )
            total_usage.add(u_val)
        except Exception:
            pass

        forest.add_interaction(
            session_summary=f"Q: {question[:160]}",
            plan_text=str(analysis_raw.get("plan", "")),
            execution_note=answer_md[:180],
            tags=focus_ids,
        )

        audit = CitationAudit.model_validate(retriever.audit_citations(answer_md, allowed_span_ids))
        span_map = kb.span_map()
        cited_spans = [span_map[sid].model_dump() for sid in audit.valid_ids if sid in span_map]

        trace = AgentTurnTrace(
            agent_name=self.name,
            retrieval_mode="Plain-Chunk-RAG + TraceForest",
            retrieved_span_ids=[ev.span.span_id for ev in evidence],
            retrieval_sources={"lexical_hybrid": len(evidence)},
            citation_audit=audit,
            usage=total_usage.to_dict(),
        )
        return SolveResponse(
            agent_name=self.name,
            answer_markdown=answer_md,
            cited_spans=cited_spans,
            detected_concepts=focus_ids,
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
        forest = self._get_forest(profile)
        total_usage = LLMUsage()

        target = kb.concept_map().get(preferred_concept_id or "") or kb.concepts[0]
        evidence = retriever.retrieve_plain_rag(f"{target.name} {target.summary}", top_k=4)
        evidence_block = retriever.format_evidence_block(evidence)
        allowed_span_ids = {ev.span.span_id for ev in evidence}
        trace_context = forest.retrieve(target.name, top_k=4)

        item_raw, u_gen = await self.llm.complete_json(
            [
                {
                    "role": "system",
                    "content": (
                        "You are DeepTutor's Question Generator. Generate one multiple-choice practice question grounded in the reference chunks. "
                        "Return JSON with keys: stem, options (list of 4 strings A-D), correct_answer (A|B|C|D), worked_solution, citations (list of span IDs)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"CONCEPT_ID: {target.concept_id}\n"
                        f"Topic: {target.name}\n"
                        f"Trace Memory:\n{trace_context}\n\n"
                        f"Reference Chunks:\n{evidence_block}"
                    ),
                },
            ],
            temperature=0.4,
            max_tokens=1100,
            purpose="deeptutor_practice",
        )
        total_usage.add(u_gen)

        stem = str(
            item_raw.get("stem")
            or f"According to the course notes on {target.name}, which statement best describes the core rule?"
        )
        options = list(
            item_raw.get("options")
            or [
                f"A. {target.summary}",
                "B. The rule applies unconditionally without boundary assumptions.",
                "C. The relationship is always strictly linear.",
                "D. None of the course principles apply here.",
            ]
        )
        correct_ans = str(item_raw.get("correct_answer") or "A").strip().upper()[:1] or "A"
        worked = str(
            item_raw.get("worked_solution")
            or f"Based on {evidence[0].span.span_id if evidence else 'course notes'}, option {correct_ans} matches the textbook definition of {target.name}."
        )
        raw_cites = list(item_raw.get("citations") or ([evidence[0].span.span_id] if evidence else []))
        combined = f"{stem}\n{worked}\n" + " ".join(f"[{c}]" for c in raw_cites)
        audit = CitationAudit.model_validate(retriever.audit_citations(combined, allowed_span_ids))
        span_map = kb.span_map()

        trace = AgentTurnTrace(
            agent_name=self.name,
            retrieval_mode="Plain-Chunk-RAG",
            retrieved_span_ids=[ev.span.span_id for ev in evidence],
            retrieval_sources={"lexical_hybrid": len(evidence)},
            citation_audit=audit,
            usage=total_usage.to_dict(),
        )
        return PracticeQuestion(
            question_id=f"dt_{uuid.uuid4().hex[:8]}",
            agent_name=self.name,
            kb_id=kb.kb_id,
            learner_id=profile.learner_id,
            question_type="multiple_choice",
            bloom_level="Understand",
            format_style="standard_mcq",
            target_concept_id=target.concept_id,
            target_concept_name=target.name,
            bridge_concept_id=None,
            bridge_concept_name=None,
            difficulty_irt=target.difficulty_base,
            stem=stem,
            options=options,
            correct_answer=correct_ans,
            worked_solution=worked,
            distractor_diagnostics={},
            citations=audit.valid_ids,
            cited_spans=[span_map[s].model_dump() for s in audit.valid_ids if s in span_map],
            blind_solver_verified=False,
            sandbox_verified=False,
            trace=trace,
        )


class DirectRAGAgent(BaseTutorAgent):
    """Single-pass plain RAG baseline without personalization memory or verification loops."""

    name = "DirectRAG"

    def __init__(self, llm: UnifiedLLMClient) -> None:
        self.llm = llm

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
        evidence = retriever.retrieve_plain_rag(question, top_k=4)
        evidence_block = retriever.format_evidence_block(evidence)
        allowed_span_ids = {ev.span.span_id for ev in evidence}

        resp = await self.llm.complete(
            [
                {"role": "system", "content": "Answer the student's question clearly using the provided context."},
                {"role": "user", "content": f"Context:\n{evidence_block}\n\nQuestion:\n{question}"},
            ],
            temperature=0.4,
            max_tokens=1000,
            purpose="direct_rag_solve",
        )
        answer_md = resp.content.strip()
        audit = CitationAudit.model_validate(retriever.audit_citations(answer_md, allowed_span_ids))
        span_map = kb.span_map()

        return SolveResponse(
            agent_name=self.name,
            answer_markdown=answer_md,
            cited_spans=[span_map[s].model_dump() for s in audit.valid_ids if s in span_map],
            detected_concepts=[c.concept_id for c in retriever.detect_concepts(question, limit=2)],
            cognitive_snapshot=twin.snapshot(profile),
            trace=AgentTurnTrace(
                agent_name=self.name,
                retrieval_mode="Plain-Chunk-RAG",
                retrieved_span_ids=[ev.span.span_id for ev in evidence],
                retrieval_sources={"lexical_hybrid": len(evidence)},
                citation_audit=audit,
                usage=resp.usage.to_dict(),
            ),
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
        target = kb.concept_map().get(preferred_concept_id or "") or kb.concepts[0]
        evidence = retriever.retrieve_plain_rag(target.name, top_k=3)
        evidence_block = retriever.format_evidence_block(evidence)
        allowed_span_ids = {ev.span.span_id for ev in evidence}

        item_raw, usage = await self.llm.complete_json(
            [
                {
                    "role": "system",
                    "content": "Create a simple multiple-choice question from the text. Return JSON: {stem, options, correct_answer, worked_solution}.",
                },
                {"role": "user", "content": f"Context:\n{evidence_block}\n\nTopic: {target.name}"},
            ],
            temperature=0.4,
            max_tokens=800,
            purpose="direct_rag_practice",
        )
        stem = str(item_raw.get("stem") or f"Which statement summarizes {target.name}?")
        options = list(
            item_raw.get("options")
            or [f"A. {target.summary}", "B. Opposite statement.", "C. Unrelated claim.", "D. Always constant."]
        )
        correct_ans = str(item_raw.get("correct_answer") or "A").strip().upper()[:1] or "A"
        worked = str(item_raw.get("worked_solution") or f"Option {correct_ans} matches {target.name}.")
        audit = CitationAudit.model_validate(retriever.audit_citations(f"{stem}\n{worked}", allowed_span_ids))

        return PracticeQuestion(
            question_id=f"rag_{uuid.uuid4().hex[:8]}",
            agent_name=self.name,
            kb_id=kb.kb_id,
            learner_id=profile.learner_id,
            question_type="multiple_choice",
            bloom_level="Remember",
            format_style="standard_mcq",
            target_concept_id=target.concept_id,
            target_concept_name=target.name,
            difficulty_irt=target.difficulty_base,
            stem=stem,
            options=options,
            correct_answer=correct_ans,
            worked_solution=worked,
            distractor_diagnostics={},
            citations=audit.valid_ids,
            cited_spans=[],
            blind_solver_verified=False,
            sandbox_verified=False,
            trace=AgentTurnTrace(
                agent_name=self.name,
                retrieval_mode="Plain-Chunk-RAG",
                retrieved_span_ids=[ev.span.span_id for ev in evidence],
                retrieval_sources={"lexical_hybrid": len(evidence)},
                citation_audit=audit,
                usage=usage.to_dict(),
            ),
        )
