from __future__ import annotations

import re
from collections import deque

from app.knowledge.indexer import HybridLexicalIndex, tokenize
from app.knowledge.models import (
    ConceptEdge,
    ConceptNode,
    CrossConceptBridge,
    EvidenceSpan,
    KnowledgeBase,
    RetrievedEvidence,
)

CITATION_RE = re.compile(r"\[([A-Za-z0-9_:-]+#S\d+)\]")


class CPEGRetriever:
    """Dual-mode retriever supporting both plain chunk RAG (DeepTutor baseline) and 2-hop CPEG (ApexTutor)."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.spans = [sp for doc in kb.documents for sp in doc.spans]
        self.span_by_id = kb.span_map()
        self.concept_by_id = kb.concept_map()
        self.index = HybridLexicalIndex(self.spans)

    def retrieve_plain_rag(self, query: str, top_k: int = 5) -> list[RetrievedEvidence]:
        """Standard chunk RAG (used by DeepTutor and Naive/CoT/ReAct baselines)."""
        hits = self.index.search(query, top_k=top_k)
        return [
            RetrievedEvidence(
                span=sp,
                score=score,
                retrieval_source="lexical_hybrid",
                linked_concept_id=sp.concept_ids[0] if sp.concept_ids else None,
            )
            for sp, score in hits
        ]

    def detect_concepts(self, text: str, limit: int = 3) -> list[ConceptNode]:
        """Identify the most relevant concepts in the KB for a given student utterance or query."""
        q_toks = set(tokenize(text))
        scored: list[tuple[ConceptNode, float]] = []
        for c in self.kb.concepts:
            c_toks = set(tokenize(f"{c.name} {c.summary} {' '.join(c.common_misconceptions)}"))
            overlap = len(q_toks & c_toks)
            name_bonus = 2.0 if c.name.lower() in text.lower() else 0.0
            score = overlap / max(1.0, len(c_toks) ** 0.5) + name_bonus
            if score > 0:
                scored.append((c, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        if not scored:
            # Fallback via lexical span hits
            hits = self.index.search(text, top_k=3)
            found: list[ConceptNode] = []
            for sp, _ in hits:
                for cid in sp.concept_ids:
                    c = self.concept_by_id.get(cid)
                    if c and c not in found:
                        found.append(c)
            return found[:limit] or self.kb.concepts[:limit]
        return [c for c, _ in scored[:limit]]

    def retrieve_cpeg(
        self,
        query: str,
        *,
        focus_concept_ids: list[str] | None = None,
        weak_concept_ids: list[str] | None = None,
        top_k_lexical: int = 5,
        max_total: int = 10,
    ) -> list[RetrievedEvidence]:
        """ApexTutor's multi-hop Concept-Prerequisite Evidence Graph retrieval."""
        collected: dict[str, RetrievedEvidence] = {}

        # 1. Lexical hybrid anchor spans
        for sp, score in self.index.search(query, top_k=top_k_lexical):
            collected[sp.span_id] = RetrievedEvidence(
                span=sp,
                score=score,
                retrieval_source="lexical_hybrid",
                linked_concept_id=sp.concept_ids[0] if sp.concept_ids else None,
            )

        # 2. Direct concept activation spans (definitions, theorems, pitfalls)
        seed_ids: list[str] = list(focus_concept_ids or [])
        for c in self.detect_concepts(query, limit=2):
            if c.concept_id not in seed_ids:
                seed_ids.append(c.concept_id)

        for cid in seed_ids:
            c = self.concept_by_id.get(cid)
            if not c:
                continue
            for sid in c.evidence_span_ids[:3]:
                sp = self.span_by_id.get(sid)
                if sp and sid not in collected:
                    bonus = 0.85 if sp.span_type in {"definition", "theorem", "pitfall"} else 0.72
                    collected[sid] = RetrievedEvidence(
                        span=sp,
                        score=bonus,
                        retrieval_source="concept_direct",
                        linked_concept_id=cid,
                    )

        # 3. 1-hop Prerequisite & Bridge spans along CPEG edges
        weak_set = set(weak_concept_ids or [])
        for cid in seed_ids[:2]:
            for neighbor_id, edge in self.kb.neighbors_of(cid):
                is_prereq = edge.relation == "prerequisite_of" and edge.target_id == cid
                source_tag = "graph_prerequisite" if is_prereq else "graph_bridge"
                priority = 0.82 if (is_prereq or neighbor_id in weak_set) else 0.68
                for sid in edge.evidence_span_ids[:2]:
                    sp = self.span_by_id.get(sid)
                    if sp and sid not in collected:
                        collected[sid] = RetrievedEvidence(
                            span=sp,
                            score=priority,
                            retrieval_source=source_tag,  # type: ignore[arg-type]
                            linked_concept_id=neighbor_id,
                        )
                neighbor = self.concept_by_id.get(neighbor_id)
                if neighbor and neighbor.evidence_span_ids:
                    sid = neighbor.evidence_span_ids[0]
                    sp = self.span_by_id.get(sid)
                    if sp and sid not in collected:
                        collected[sid] = RetrievedEvidence(
                            span=sp,
                            score=priority - 0.04,
                            retrieval_source=source_tag,  # type: ignore[arg-type]
                            linked_concept_id=neighbor_id,
                        )

        ranked = sorted(collected.values(), key=lambda r: r.score, reverse=True)
        return ranked[:max_total]

    def find_cross_concept_bridges(
        self,
        target_concept_id: str,
        *,
        preferred_bridge_ids: list[str] | None = None,
        exclude_pairs: set[tuple[str, str]] | None = None,
    ) -> list[CrossConceptBridge]:
        """Plan 1-hop and 2-hop cross-concept bridges for high Cross-Concept (CC) practice items."""
        target = self.concept_by_id.get(target_concept_id)
        if not target:
            if not self.kb.concepts:
                return []
            target = self.kb.concepts[0]
            target_concept_id = target.concept_id

        excluded = exclude_pairs or set()
        preferred = set(preferred_bridge_ids or [])
        bridges: list[CrossConceptBridge] = []
        seen_bridge_ids: set[str] = {target_concept_id}

        # 1-hop direct graph neighbors
        for nb_id, edge in self.kb.neighbors_of(target_concept_id):
            if nb_id in seen_bridge_ids:
                continue
            pair = tuple(sorted((target_concept_id, nb_id)))
            nb = self.concept_by_id.get(nb_id)
            if not nb:
                continue
            seen_bridge_ids.add(nb_id)
            span_ids = list(
                dict.fromkeys(
                    target.evidence_span_ids[:2]
                    + nb.evidence_span_ids[:2]
                    + edge.evidence_span_ids[:2]
                )
            )
            spans = [self.span_by_id[s] for s in span_ids if s in self.span_by_id]
            bridges.append(
                CrossConceptBridge(
                    target_concept=target,
                    bridge_concept=nb,
                    edge=edge,
                    hop_distance=1,
                    rationale=edge.bridge_explanation
                    or f"Couple `{target.name}` with `{nb.name}` via `{edge.relation}`.",
                    supporting_spans=spans,
                )
            )
            if pair in excluded:
                bridges[-1].hop_distance = 3  # Deprioritize previously used pair

        # 2-hop BFS bridges for richer cross-concept diversity
        queue: deque[tuple[str, int, ConceptEdge | None]] = deque([(target_concept_id, 0, None)])
        visited = {target_concept_id}
        while queue:
            cur, dist, first_edge = queue.popleft()
            if dist >= 2:
                continue
            for nb_id, edge in self.kb.neighbors_of(cur):
                if nb_id in visited:
                    continue
                visited.add(nb_id)
                next_dist = dist + 1
                queue.append((nb_id, next_dist, first_edge or edge))
                if next_dist == 2 and nb_id not in seen_bridge_ids:
                    nb = self.concept_by_id.get(nb_id)
                    if not nb:
                        continue
                    seen_bridge_ids.add(nb_id)
                    span_ids = list(
                        dict.fromkeys(target.evidence_span_ids[:2] + nb.evidence_span_ids[:2])
                    )
                    spans = [self.span_by_id[s] for s in span_ids if s in self.span_by_id]
                    bridges.append(
                        CrossConceptBridge(
                            target_concept=target,
                            bridge_concept=nb,
                            edge=edge,
                            hop_distance=2,
                            rationale=f"2-hop synthesis connecting `{target.name}` and `{nb.name}` through intermediate mechanism `{self.concept_by_id[cur].name}`.",
                            supporting_spans=spans,
                        )
                    )

        # Fallback if isolated graph
        if not bridges:
            for c in self.kb.concepts:
                if c.concept_id != target_concept_id:
                    span_ids = list(dict.fromkeys(target.evidence_span_ids[:2] + c.evidence_span_ids[:2]))
                    spans = [self.span_by_id[s] for s in span_ids if s in self.span_by_id]
                    bridges.append(
                        CrossConceptBridge(
                            target_concept=target,
                            bridge_concept=c,
                            edge=None,
                            hop_distance=2,
                            rationale=f"Synthesize `{target.name}` with `{c.name}` in a unified scenario.",
                            supporting_spans=spans,
                        )
                    )
                    break

        def _sort_key(b: CrossConceptBridge) -> tuple[int, int, int]:
            pair = tuple(sorted((b.target_concept.concept_id, b.bridge_concept.concept_id)))
            used_penalty = 1 if pair in excluded else 0
            pref_bonus = 0 if b.bridge_concept.concept_id in preferred else 1
            return (used_penalty, pref_bonus, b.hop_distance)

        bridges.sort(key=_sort_key)
        return bridges

    def audit_citations(self, text: str, allowed_span_ids: set[str] | None = None) -> dict:
        """Deterministically verify every [doc#S#] citation against KB spans."""
        cited = CITATION_RE.findall(text)
        unique_cited = list(dict.fromkeys(cited))
        valid = [c for c in unique_cited if c in self.span_by_id]
        invalid = [c for c in unique_cited if c not in self.span_by_id]
        in_context = (
            [c for c in valid if c in allowed_span_ids] if allowed_span_ids is not None else valid
        )
        precision = len(valid) / len(unique_cited) if unique_cited else 0.0
        return {
            "cited_ids": unique_cited,
            "valid_ids": valid,
            "invalid_ids": invalid,
            "in_context_ids": in_context,
            "citation_count": len(unique_cited),
            "citation_precision": round(precision, 3),
        }

    def format_evidence_block(self, items: list[RetrievedEvidence]) -> str:
        lines: list[str] = []
        for ev in items:
            tag = ev.retrieval_source.upper()
            sp = ev.span
            lines.append(
                f"[{sp.span_id}] ({sp.doc_title} § {sp.section} | {sp.span_type} | {tag}): {sp.text}"
            )
        return "\n".join(lines)
