from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

SpanType = Literal["definition", "theorem", "mechanism", "example", "pitfall", "general"]
EdgeRelation = Literal[
    "prerequisite_of",
    "couples_with",
    "contrasts_with",
    "generalizes",
    "applies_to",
]


class EvidenceSpan(BaseModel):
    span_id: str  # e.g. "thermo_ch1#S3"
    doc_id: str
    doc_title: str
    section: str
    text: str
    span_type: SpanType = "general"
    concept_ids: list[str] = Field(default_factory=list)
    formulas: list[str] = Field(default_factory=list)


class SourceDocument(BaseModel):
    doc_id: str
    title: str
    domain: str
    source_ref: str = ""
    raw_content: str
    spans: list[EvidenceSpan] = Field(default_factory=list)


class ConceptNode(BaseModel):
    concept_id: str
    name: str
    domain: str
    summary: str
    difficulty_base: float = 0.0  # IRT scale roughly [-2.0, +2.0]
    key_formulas: list[str] = Field(default_factory=list)
    common_misconceptions: list[str] = Field(default_factory=list)
    evidence_span_ids: list[str] = Field(default_factory=list)


class ConceptEdge(BaseModel):
    source_id: str
    target_id: str
    relation: EdgeRelation = "prerequisite_of"
    bridge_explanation: str = ""
    evidence_span_ids: list[str] = Field(default_factory=list)


class KnowledgeBase(BaseModel):
    kb_id: str
    name: str
    domain: str  # Sciences | Engineering | Humanities | Business | Frontier Research | Custom
    description: str
    documents: list[SourceDocument] = Field(default_factory=list)
    concepts: list[ConceptNode] = Field(default_factory=list)
    edges: list[ConceptEdge] = Field(default_factory=list)

    def span_map(self) -> dict[str, EvidenceSpan]:
        out: dict[str, EvidenceSpan] = {}
        for doc in self.documents:
            for sp in doc.spans:
                out[sp.span_id] = sp
        return out

    def concept_map(self) -> dict[str, ConceptNode]:
        return {c.concept_id: c for c in self.concepts}

    def prerequisites_of(self, concept_id: str) -> list[str]:
        return [
            e.source_id
            for e in self.edges
            if e.target_id == concept_id and e.relation == "prerequisite_of"
        ]

    def neighbors_of(self, concept_id: str) -> list[tuple[str, ConceptEdge]]:
        out: list[tuple[str, ConceptEdge]] = []
        for e in self.edges:
            if e.source_id == concept_id:
                out.append((e.target_id, e))
            elif e.target_id == concept_id:
                out.append((e.source_id, e))
        return out


class RetrievedEvidence(BaseModel):
    span: EvidenceSpan
    score: float
    retrieval_source: Literal["lexical_hybrid", "concept_direct", "graph_prerequisite", "graph_bridge"] = "lexical_hybrid"
    linked_concept_id: str | None = None


class CrossConceptBridge(BaseModel):
    target_concept: ConceptNode
    bridge_concept: ConceptNode
    edge: ConceptEdge | None = None
    hop_distance: int = 1
    rationale: str = ""
    supporting_spans: list[EvidenceSpan] = Field(default_factory=list)
