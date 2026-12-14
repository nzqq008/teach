from __future__ import annotations

"""
Official HKUDS/DeepTutor GitHub (`eval` branch) Adapter for ApexTutor.

Allows running HKUDS/DeepTutor's official TutorBench evaluation harness
(https://github.com/HKUDS/DeepTutor/tree/eval) directly against ApexTutor:
  1. `ApexTutorOfficialAdapter.answer_turn(...)`: Drop-in async/sync wrapper for
     official TutorBench Solve evaluation scripts (accepts raw textbook/KB text,
     student persona dict, dialogue history, and current question).
  2. `ApexTutorOfficialAdapter.generate_practice_item(...)`: Drop-in wrapper for
     official TutorBench Practice evaluation scripts.
  3. Also exposed via FastAPI `/api/official-eval/solve` and `/api/official-eval/practice`
     so external official eval scripts can evaluate ApexTutor over HTTP without
     importing internal Python modules.
"""

import asyncio
import hashlib
from typing import Any

from app.agents.apextutor import ApexTutorAgent
from app.knowledge.indexer import build_kb_from_raw_document
from app.knowledge.models import KnowledgeBase
from app.llm.client import UnifiedLLMClient
from app.memory.models import LearnerProfile, MisconceptionRecord


class ApexTutorOfficialAdapter:
    """Stateless/session-aware adapter bridging official HKUDS/DeepTutor eval scripts to ApexTutor."""

    def __init__(self, llm: UnifiedLLMClient, max_revisions: int = 1) -> None:
        self.agent = ApexTutorAgent(llm=llm, max_revisions=max_revisions)
        self._kb_cache: dict[str, KnowledgeBase] = {}
        self._profile_cache: dict[str, LearnerProfile] = {}

    def _get_or_build_kb(self, reference_text: str, domain: str = "General", title: str = "Reference Text") -> KnowledgeBase:
        key = hashlib.sha256(f"{domain}:{title}:{reference_text}".encode("utf-8")).hexdigest()[:16]
        if key not in self._kb_cache:
            self._kb_cache[key] = build_kb_from_raw_document(
                kb_id=f"ext_{key}",
                name=title,
                domain=domain,
                description=f"Official TutorBench document: {title}",
                doc_id=f"doc_{key[:6]}",
                doc_title=title,
                raw_content=reference_text,
                source_ref="HKUDS/DeepTutor Official TutorBench",
            )
        return self._kb_cache[key]

    def _get_or_build_profile(
        self,
        session_id: str,
        kb: KnowledgeBase,
        persona: dict[str, Any] | None = None,
    ) -> LearnerProfile:
        if session_id in self._profile_cache:
            return self._profile_cache[session_id]

        p = persona or {}
        raw_mcs = p.get("misconceptions") or []
        mcs: list[MisconceptionRecord] = []
        default_cid = kb.concepts[0].concept_id if kb.concepts else "core"
        for i, item in enumerate(raw_mcs):
            if isinstance(item, str):
                mcs.append(
                    MisconceptionRecord(
                        misconception_id=f"{session_id}_mc{i+1}",
                        concept_id=default_cid,
                        description=item,
                    )
                )
            elif isinstance(item, dict):
                mcs.append(
                    MisconceptionRecord(
                        misconception_id=f"{session_id}_mc{i+1}",
                        concept_id=str(item.get("concept_id") or default_cid),
                        description=str(item.get("description") or ""),
                        error_type=item.get("error_type", "conceptual"),
                        severity=float(item.get("severity", 0.72)),
                    )
                )

        profile = LearnerProfile(
            learner_id=session_id,
            name=str(p.get("name") or "TutorBench Student"),
            kb_id=kb.kb_id,
            domain=kb.domain,
            background=str(p.get("background") or p.get("persona") or "University learner studying the source text."),
            learning_style=str(p.get("learning_style") or "Prefers structured causal explanations, analogies, and contrast tables."),
            analogy_domains=list(p.get("analogy_domains") or ["everyday real-world systems"]),
            goal=str(p.get("goal") or "Master the core concepts in the reference text."),
            theta_ability=float(p.get("theta_ability", 0.0)),
            misconceptions=mcs,
        )
        self._profile_cache[session_id] = profile
        return profile

    async def answer_turn(
        self,
        *,
        session_id: str,
        reference_text: str,
        question: str,
        domain: str = "General",
        doc_title: str = "Reference Text",
        persona: dict[str, Any] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        kb = self._get_or_build_kb(reference_text, domain=domain, title=doc_title)
        profile = self._get_or_build_profile(session_id, kb, persona=persona)
        res = await self.agent.solve(kb, profile, question, history=history)
        return {
            "session_id": session_id,
            "response": res.answer_markdown,
            "cited_spans": res.cited_spans,
            "citation_audit": res.trace.citation_audit.model_dump(),
            "cognitive_snapshot": res.cognitive_snapshot,
            "usage": res.trace.usage,
        }

    async def generate_practice_item(
        self,
        *,
        session_id: str,
        reference_text: str,
        domain: str = "General",
        doc_title: str = "Reference Text",
        persona: dict[str, Any] | None = None,
        recent_dialogue: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        kb = self._get_or_build_kb(reference_text, domain=domain, title=doc_title)
        profile = self._get_or_build_profile(session_id, kb, persona=persona)
        pq = await self.agent.generate_practice(kb, profile, recent_dialogue=recent_dialogue)
        return pq.model_dump()

    def answer_turn_sync(self, **kwargs: Any) -> dict[str, Any]:
        return asyncio.run(self.answer_turn(**kwargs))

    def generate_practice_item_sync(self, **kwargs: Any) -> dict[str, Any]:
        return asyncio.run(self.generate_practice_item(**kwargs))
