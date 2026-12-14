from __future__ import annotations

from typing import Any

from app.knowledge.indexer import split_document_into_spans
from app.knowledge.models import (
    ConceptEdge,
    ConceptNode,
    KnowledgeBase,
    SourceDocument,
)
from app.memory.models import ConceptMastery, LearnerProfile, MisconceptionRecord


def build_domain_kb(spec: dict[str, Any]) -> KnowledgeBase:
    """Build a structured CPEG KnowledgeBase from a concise domain specification."""
    kb_id = spec["kb_id"]
    domain = spec["domain"]
    doc_id = spec["doc_id"]
    doc_title = spec["doc_title"]
    concept_keywords = {c["concept_id"]: c.get("keywords", [c["name"]]) for c in spec["concepts"]}

    spans = split_document_into_spans(
        doc_id=doc_id,
        title=doc_title,
        raw_content=spec["raw_content"],
        concept_keywords=concept_keywords,
    )

    concepts: list[ConceptNode] = []
    for c in spec["concepts"]:
        cid = c["concept_id"]
        matched_spans = [sp.span_id for sp in spans if cid in sp.concept_ids]
        if not matched_spans:
            low_name = c["name"].lower()
            matched_spans = [
                sp.span_id
                for sp in spans
                if low_name in sp.section.lower() or low_name in sp.text.lower()
            ]
        concepts.append(
            ConceptNode(
                concept_id=cid,
                name=c["name"],
                domain=domain,
                summary=c["summary"],
                difficulty_base=c.get("difficulty_base", 0.0),
                key_formulas=c.get("key_formulas", []),
                common_misconceptions=c.get("common_misconceptions", []),
                evidence_span_ids=matched_spans or ([spans[0].span_id] if spans else []),
            )
        )

    concept_map = {c.concept_id: c for c in concepts}
    edges: list[ConceptEdge] = []
    for e in spec["edges"]:
        src = concept_map.get(e["source_id"])
        tgt = concept_map.get(e["target_id"])
        ev_ids = list(
            dict.fromkeys(
                (src.evidence_span_ids[:1] if src else [])
                + (tgt.evidence_span_ids[:1] if tgt else [])
            )
        )
        edges.append(
            ConceptEdge(
                source_id=e["source_id"],
                target_id=e["target_id"],
                relation=e.get("relation", "prerequisite_of"),
                bridge_explanation=e.get("bridge_explanation", ""),
                evidence_span_ids=ev_ids,
            )
        )

    doc = SourceDocument(
        doc_id=doc_id,
        title=doc_title,
        domain=domain,
        source_ref=spec.get("source_ref", "TutorBench Curated Text"),
        raw_content=spec["raw_content"],
        spans=spans,
    )
    return KnowledgeBase(
        kb_id=kb_id,
        name=spec["name"],
        domain=domain,
        description=spec["description"],
        documents=[doc],
        concepts=concepts,
        edges=edges,
    )


def build_learner_profile(spec: dict[str, Any]) -> LearnerProfile:
    """Build a source-grounded TutorBench LearnerProfile from a concise dict."""
    mastery = {
        cid: ConceptMastery(concept_id=cid, mastery_prob=prob, stability_turns=3.0)
        for cid, prob in spec.get("mastery", {}).items()
    }
    misconceptions = [
        MisconceptionRecord(
            misconception_id=f"{spec['learner_id']}_mc{i+1}",
            concept_id=m["concept_id"],
            description=m["description"],
            error_type=m.get("error_type", "conceptual"),
            severity=m.get("severity", 0.72),
            evidence=m.get("evidence", ""),
        )
        for i, m in enumerate(spec.get("misconceptions", []))
    ]
    return LearnerProfile(
        learner_id=spec["learner_id"],
        name=spec["name"],
        kb_id=spec["kb_id"],
        domain=spec["domain"],
        background=spec["background"],
        learning_style=spec["learning_style"],
        analogy_domains=spec.get("analogy_domains", []),
        goal=spec.get("goal", ""),
        theta_ability=spec.get("theta_ability", -0.1),
        mastery=mastery,
        misconceptions=misconceptions,
    )
