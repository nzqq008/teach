from __future__ import annotations

import math
import uuid
from typing import Any

from app.knowledge.models import ConceptNode, KnowledgeBase
from app.memory.models import (
    ConceptMastery,
    EpisodicTrace,
    ErrorType,
    LearnerProfile,
    MisconceptionRecord,
    PracticeHistoryRecord,
)

BLOOM_LEVELS_STANDARD = ["Apply", "Analyze", "Evaluate", "Create"]
BLOOM_LEVELS_FOUNDATION = ["Understand", "Apply", "Analyze", "Evaluate"]
FORMAT_STYLES = [
    "diagnostic_error_spotting",
    "counterfactual_perturbation",
    "scenario_transfer",
    "quantitative_derivation",
    "comparative_synthesis",
    "mechanism_trace",
]


class CognitiveTwinEngine:
    """BKT + FSRS decay + IRT-2PL ZPD frontier + Misconception Causal Engine."""

    def __init__(self, kb: KnowledgeBase) -> None:
        self.kb = kb
        self.concept_by_id = kb.concept_map()

    def ensure_initialized(self, profile: LearnerProfile) -> None:
        for c in self.kb.concepts:
            if c.concept_id not in profile.mastery:
                # Derive prior mastery from IRT ability vs concept difficulty
                prior = 1.0 / (1.0 + math.exp(-(profile.theta_ability - c.difficulty_base)))
                prior = max(0.15, min(0.85, prior))
                profile.mastery[c.concept_id] = ConceptMastery(
                    concept_id=c.concept_id,
                    mastery_prob=round(prior, 3),
                    stability_turns=3.0,
                    last_updated_turn=profile.turn_counter,
                )

    def effective_mastery(self, profile: LearnerProfile, concept_id: str) -> float:
        """Apply FSRS-inspired forgetting decay based on elapsed turns since last reinforcement."""
        cm = profile.mastery.get(concept_id)
        if not cm:
            return 0.45
        delta = max(0, profile.turn_counter - cm.last_updated_turn)
        if delta == 0:
            return cm.mastery_prob
        retrievability = 1.0 / (1.0 + delta / (9.0 * max(1.0, cm.stability_turns)))
        # Decay pulls mastery gently toward baseline 0.25 without erasing deep mastery
        eff = 0.25 + (cm.mastery_prob - 0.25) * retrievability
        return round(max(0.05, min(0.99, eff)), 3)

    def update_bkt_irt(
        self,
        profile: LearnerProfile,
        concept_id: str,
        correct: bool,
        *,
        item_difficulty: float | None = None,
        weight: float = 1.0,
    ) -> ConceptMastery:
        """Exact Bayesian Knowledge Tracing + FSRS stability + IRT-2PL ability update."""
        self.ensure_initialized(profile)
        cm = profile.mastery.get(concept_id)
        if cm is None:
            cm = ConceptMastery(concept_id=concept_id, mastery_prob=0.45)
            profile.mastery[concept_id] = cm

        p_l = self.effective_mastery(profile, concept_id)
        p_slip = 0.10
        p_guess = 0.20
        p_transit = 0.18 * weight

        if correct:
            num = p_l * (1.0 - p_slip)
            den = num + (1.0 - p_l) * p_guess
            post = num / max(1e-6, den)
            cm.correct_count += 1
            cm.stability_turns = min(30.0, cm.stability_turns * 1.45)
        else:
            num = p_l * p_slip
            den = num + (1.0 - p_l) * (1.0 - p_guess)
            post = num / max(1e-6, den)
            cm.stability_turns = max(1.5, cm.stability_turns * 0.72)

        next_p = post + (1.0 - post) * p_transit
        # Blend by weight when updating from dialogue inference vs direct quiz attempt
        blended = p_l + weight * (next_p - p_l)
        cm.mastery_prob = round(max(0.05, min(0.99, blended)), 3)
        cm.attempts += 1
        cm.last_updated_turn = profile.turn_counter

        # Online IRT-2PL update for global ability theta
        c_node = self.concept_by_id.get(concept_id)
        b = item_difficulty if item_difficulty is not None else (c_node.difficulty_base if c_node else 0.0)
        a = 1.25
        prob_correct = 1.0 / (1.0 + math.exp(-a * (profile.theta_ability - b)))
        eta = 0.28 * weight
        obs = 1.0 if correct else 0.0
        profile.theta_ability = round(
            max(-2.0, min(2.0, profile.theta_ability + eta * a * (obs - prob_correct))),
            3,
        )
        return cm

    def upsert_misconception(
        self,
        profile: LearnerProfile,
        *,
        concept_id: str,
        description: str,
        error_type: ErrorType = "conceptual",
        severity: float = 0.7,
        evidence: str = "",
    ) -> MisconceptionRecord:
        desc_norm = description.strip().lower()
        for m in profile.misconceptions:
            if m.concept_id == concept_id and (
                desc_norm[:45] in m.description.lower() or m.description.lower()[:45] in desc_norm
            ):
                m.occurrences += 1
                m.severity = round(min(1.0, max(m.severity, severity)), 2)
                m.status = "active"
                if evidence:
                    m.evidence = evidence[:240]
                return m

        rec = MisconceptionRecord(
            misconception_id=f"mc_{uuid.uuid4().hex[:8]}",
            concept_id=concept_id,
            description=description.strip(),
            error_type=error_type,
            severity=round(max(0.1, min(1.0, severity)), 2),
            status="active",
            evidence=evidence[:240],
            occurrences=1,
        )
        profile.misconceptions.append(rec)
        return rec

    def mark_misconceptions_progress(self, profile: LearnerProfile, concept_id: str, resolved: bool = False) -> None:
        for m in profile.misconceptions:
            if m.concept_id == concept_id and m.status != "resolved":
                if resolved or m.status == "improving":
                    m.status = "resolved"
                    m.severity = round(max(0.1, m.severity * 0.4), 2)
                else:
                    m.status = "improving"
                    m.severity = round(max(0.2, m.severity * 0.7), 2)

    def add_trace(
        self,
        profile: LearnerProfile,
        *,
        summary: str,
        concept_ids: list[str],
        importance: float = 0.75,
        outcome: Any = "partial",
    ) -> None:
        profile.episodic_traces.append(
            EpisodicTrace(
                turn=profile.turn_counter,
                summary=summary[:300],
                concept_ids=concept_ids,
                importance=round(importance, 2),
                outcome=outcome,
            )
        )
        # Importance-weighted memory consolidation (addresses DeepTutor §8 future work!)
        if len(profile.episodic_traces) > 16:
            # Keep the 6 most recent + top 10 highest-importance older traces
            recent = profile.episodic_traces[-6:]
            older = sorted(profile.episodic_traces[:-6], key=lambda t: t.importance, reverse=True)[:10]
            older.sort(key=lambda t: t.turn)
            profile.episodic_traces = older + recent

    def diagnose_prerequisite_bottlenecks(
        self, profile: LearnerProfile, concept_ids: list[str]
    ) -> list[tuple[ConceptNode, float]]:
        """Walk upstream prerequisite edges to detect causal root gaps."""
        self.ensure_initialized(profile)
        bottlenecks: list[tuple[ConceptNode, float]] = []
        seen: set[str] = set()
        for cid in concept_ids:
            for pre_id in self.kb.prerequisites_of(cid):
                if pre_id in seen:
                    continue
                seen.add(pre_id)
                eff = self.effective_mastery(profile, pre_id)
                if eff < 0.65 and pre_id in self.concept_by_id:
                    bottlenecks.append((self.concept_by_id[pre_id], eff))
        bottlenecks.sort(key=lambda x: x[1])
        return bottlenecks

    def select_zpd_target(
        self, profile: LearnerProfile, preferred_concept_id: str | None = None
    ) -> tuple[ConceptNode, float]:
        """Choose the ideal Zone of Proximal Development (ZPD) concept and target IRT difficulty."""
        self.ensure_initialized(profile)
        target_difficulty = round(max(-1.4, min(1.8, profile.theta_ability + 0.35)), 2)

        if preferred_concept_id and preferred_concept_id in self.concept_by_id:
            return self.concept_by_id[preferred_concept_id], target_difficulty

        active_mc_counts: dict[str, int] = {}
        for m in profile.misconceptions:
            if m.status == "active":
                active_mc_counts[m.concept_id] = active_mc_counts.get(m.concept_id, 0) + 1

        recent_targets = [h.target_concept_id for h in profile.practice_history[-2:]]
        best_node: ConceptNode | None = None
        best_score = -1e9

        for c in self.kb.concepts:
            eff = self.effective_mastery(profile, c.concept_id)
            prereqs = self.kb.prerequisites_of(c.concept_id)
            prereq_ready = (
                sum(self.effective_mastery(profile, p) for p in prereqs) / len(prereqs)
                if prereqs
                else 0.85
            )
            # Peak ZPD priority when mastery is around 0.25-0.68 and prerequisites are ready
            weakness = 1.0 - eff
            mc_bonus = 0.35 * active_mc_counts.get(c.concept_id, 0)
            readiness_bonus = 0.55 * prereq_ready if prereq_ready >= 0.55 else -0.45 * (0.55 - prereq_ready)
            recency_penalty = -0.30 if c.concept_id in recent_targets else 0.0
            score = weakness + mc_bonus + readiness_bonus + recency_penalty
            if score > best_score:
                best_score = score
                best_node = c

        assert best_node is not None
        return best_node, target_difficulty

    def select_next_diversity_spec(self, profile: LearnerProfile) -> dict[str, Any]:
        """Enforce anti-repetition across Bloom cognitive levels, item formats, and concept pairs."""
        bloom_pool = BLOOM_LEVELS_FOUNDATION if profile.theta_ability < -0.6 else BLOOM_LEVELS_STANDARD
        used_blooms = [h.bloom_level for h in profile.practice_history]
        used_formats = [h.format_style for h in profile.practice_history]
        used_pairs = {
            tuple(sorted((h.target_concept_id, h.bridge_concept_id)))
            for h in profile.practice_history
            if h.bridge_concept_id
        }

        # Pick least-used Bloom level, breaking ties by avoiding the immediately previous one
        last_bloom = used_blooms[-1] if used_blooms else None
        bloom_counts = {b: used_blooms.count(b) for b in bloom_pool}
        next_bloom = min(bloom_pool, key=lambda b: (bloom_counts[b], 1 if b == last_bloom else 0))

        last_format = used_formats[-1] if used_formats else None
        fmt_counts = {f: used_formats.count(f) for f in FORMAT_STYLES}
        next_format = min(FORMAT_STYLES, key=lambda f: (fmt_counts[f], 1 if f == last_format else 0))

        return {
            "bloom_level": next_bloom,
            "format_style": next_format,
            "avoid_formats": used_formats[-2:],
            "used_pairs": used_pairs,
            "history_count": len(profile.practice_history),
        }

    def record_practice_item(
        self,
        profile: LearnerProfile,
        *,
        question_id: str,
        target_concept_id: str,
        bridge_concept_id: str | None,
        bloom_level: str,
        format_style: str,
        difficulty_irt: float,
    ) -> None:
        profile.practice_history.append(
            PracticeHistoryRecord(
                question_id=question_id,
                target_concept_id=target_concept_id,
                bridge_concept_id=bridge_concept_id,
                bloom_level=bloom_level,
                format_style=format_style,
                difficulty_irt=difficulty_irt,
            )
        )

    def build_personalized_brief(
        self, profile: LearnerProfile, focus_concepts: list[ConceptNode] | None = None
    ) -> str:
        """Compact, structured cognitive dossier injected into ApexTutor's diagnostic & synthesis prompts."""
        self.ensure_initialized(profile)
        mastered = []
        weak = []
        for c in self.kb.concepts:
            eff = self.effective_mastery(profile, c.concept_id)
            if eff >= 0.72:
                mastered.append(f"{c.name} ({eff:.2f})")
            elif eff < 0.62:
                weak.append(f"{c.name} [{c.concept_id}] ({eff:.2f})")

        active_mcs = [m for m in profile.misconceptions if m.status == "active"]
        active_mcs.sort(key=lambda m: m.severity, reverse=True)
        mc_lines = [
            f"- [{m.concept_id}] ({m.error_type}, sev={m.severity:.2f}): {m.description}"
            + (f" | Evidence: {m.evidence}" if m.evidence else "")
            for m in active_mcs[:5]
        ]

        focus_ids = [c.concept_id for c in (focus_concepts or [])]
        bottlenecks = self.diagnose_prerequisite_bottlenecks(profile, focus_ids)
        bn_lines = [f"- {node.name} [{node.concept_id}] (effective mastery={eff:.2f})" for node, eff in bottlenecks[:3]]

        recent_traces = profile.episodic_traces[-4:]
        trace_lines = [f"- Turn {t.turn} ({t.outcome}): {t.summary}" for t in recent_traces]

        return "\n".join(
            [
                f"Learner: {profile.name} | Domain: {profile.domain} | IRT Ability θ={profile.theta_ability:+.2f}",
                f"Background: {profile.background}",
                f"Learning Style: {profile.learning_style}",
                f"Preferred Analogy Domains: {', '.join(profile.analogy_domains) or 'everyday real-world systems'}",
                f"Mastered Strengths (use as anchors): {', '.join(mastered[:5]) or 'Foundational intuition'}",
                f"Current Weak / ZPD Concepts: {', '.join(weak[:5]) or 'Advanced synthesis'}",
                "Active Misconceptions:\n" + ("\n".join(mc_lines) if mc_lines else "- None recorded yet."),
                "Upstream Prerequisite Bottlenecks:\n" + ("\n".join(bn_lines) if bn_lines else "- Prerequisites look solid."),
                "Recent Episodic Memory:\n" + ("\n".join(trace_lines) if trace_lines else "- First turn in session."),
            ]
        )

    def snapshot(self, profile: LearnerProfile) -> dict[str, Any]:
        """Frontend-ready cognitive state payload."""
        self.ensure_initialized(profile)
        zpd_node, target_b = self.select_zpd_target(profile)
        mastery_list = []
        for c in self.kb.concepts:
            cm = profile.mastery[c.concept_id]
            eff = self.effective_mastery(profile, c.concept_id)
            status = "mastered" if eff >= 0.75 else ("zpd" if eff >= 0.45 else "gap")
            mastery_list.append(
                {
                    "concept_id": c.concept_id,
                    "name": c.name,
                    "mastery_prob": cm.mastery_prob,
                    "effective_mastery": eff,
                    "stability_turns": round(cm.stability_turns, 1),
                    "attempts": cm.attempts,
                    "correct_count": cm.correct_count,
                    "status": status,
                }
            )
        return {
            "learner_id": profile.learner_id,
            "name": profile.name,
            "kb_id": profile.kb_id,
            "domain": profile.domain,
            "background": profile.background,
            "learning_style": profile.learning_style,
            "analogy_domains": profile.analogy_domains,
            "theta_ability": profile.theta_ability,
            "turn_counter": profile.turn_counter,
            "zpd_target": {
                "concept_id": zpd_node.concept_id,
                "name": zpd_node.name,
                "target_difficulty_irt": target_b,
            },
            "mastery": mastery_list,
            "misconceptions": [m.model_dump() for m in profile.misconceptions],
            "episodic_traces": [t.model_dump() for t in profile.episodic_traces[-8:]],
            "practice_count": len(profile.practice_history),
        }
