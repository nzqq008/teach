from __future__ import annotations

from dataclasses import dataclass, field

from app.knowledge.indexer import tokenize
from app.memory.models import LearnerProfile


@dataclass
class TraceNode:
    level: int  # 1 = session summary, 2 = planning step, 3 = execution/error record
    text: str
    tags: list[str] = field(default_factory=list)


class TraceForestMemory:
    """Faithful 3-level Trace Forest (DeepTutor arXiv:2604.26962 §3.2) for fair baseline comparison."""

    def __init__(self) -> None:
        self.nodes: list[TraceNode] = []

    def seed_from_profile(self, profile: LearnerProfile) -> None:
        self.nodes.clear()
        self.nodes.append(
            TraceNode(
                level=1,
                text=f"Student {profile.name} ({profile.background}). Style: {profile.learning_style}. Goal: {profile.goal}",
                tags=[profile.domain],
            )
        )
        for m in profile.misconceptions:
            if m.status == "active":
                self.nodes.append(
                    TraceNode(
                        level=3,
                        text=f"Past error on {m.concept_id}: {m.description}. Evidence: {m.evidence}",
                        tags=[m.concept_id, m.error_type],
                    )
                )
        for tr in profile.episodic_traces:
            self.nodes.append(
                TraceNode(level=2, text=f"Turn {tr.turn}: {tr.summary}", tags=list(tr.concept_ids))
            )

    def add_interaction(self, session_summary: str, plan_text: str, execution_note: str, tags: list[str]) -> None:
        self.nodes.append(TraceNode(level=1, text=session_summary[:260], tags=tags))
        self.nodes.append(TraceNode(level=2, text=plan_text[:260], tags=tags))
        self.nodes.append(TraceNode(level=3, text=execution_note[:260], tags=tags))

    def retrieve(self, query: str, top_k: int = 5) -> str:
        """Semantic/lexical similarity retrieval across the 3-level Trace Forest."""
        q_toks = set(tokenize(query))
        scored: list[tuple[TraceNode, float]] = []
        for node in self.nodes:
            n_toks = set(tokenize(node.text + " " + " ".join(node.tags)))
            overlap = len(q_toks & n_toks)
            score = overlap / max(1.0, len(n_toks) ** 0.5)
            # Slight recency/level tie-breaker
            scored.append((node, score + 0.05 * (4 - node.level)))
        scored.sort(key=lambda x: x[1], reverse=True)
        picked = [n for n, _ in scored[:top_k]]
        if not picked:
            return "No prior trace memory."
        return "\n".join(f"- [L{n.level}] {n.text}" for n in picked)
