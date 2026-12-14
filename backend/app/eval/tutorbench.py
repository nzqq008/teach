from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any

from app.agents.apextutor import ApexTutorAgent
from app.agents.baselines import DeepTutorAgent, DirectRAGAgent
from app.agents.models import BaseTutorAgent
from app.datasets.tutorbench_data import BenchmarkTask
from app.knowledge.models import KnowledgeBase
from app.knowledge.store import KnowledgeStore
from app.llm.client import UnifiedLLMClient
from app.memory.models import LearnerProfile
from app.memory.store import LearnerStore

SOLVE_METRICS = ("SF", "PER", "APP", "VID", "LD")
PRACTICE_METRICS = ("FIT", "GND", "DIV", "ANS", "CC")
ALL_METRICS = SOLVE_METRICS + PRACTICE_METRICS

STUDENT_SIM_SYSTEM = """You are a realistic university student participating in an interactive tutoring session (TutorBench first-person protocol).
Stay strictly in character with your learner profile, background, and misconceptions.
Write a natural 2-3 sentence follow-up response reacting to the tutor's previous explanation—either probing a boundary condition, asking how it connects to a related concept, or testing your updated understanding.
"""

JUDGE_SOLVE_SYSTEM = """You are an impartial TutorBench evaluator scoring a multi-turn tutoring session on the 5 official Solve dimensions (1.0 to 5.0):
- SF (Source Faithfulness): Strict adherence to the reference Knowledge Base spans with accurate citations and zero hallucinations.
- PER (Personalization): Adaptation to the student's background, active misconceptions, learning style, and preferred analogy domains.
- APP (Applicability): Actionable guidance, decision checklists, and effective scaffolding/checkpoints usable on real problems.
- VID (Vividness): Clarity, visual structure (e.g., contrast tables), and intuitive analogies.
- LD (Logical Depth): Rigorous step-by-step causal reasoning, prerequisite linkage, and boundary/edge-case verification.

Return ONLY valid JSON:
{"SF": 4.5, "PER": 4.5, "APP": 4.5, "VID": 4.5, "LD": 4.5, "rationale": "concise justification"}
"""

JUDGE_PRACTICE_SYSTEM = """You are an impartial TutorBench evaluator scoring a generated practice question set on the 5 official Practice dimensions (1.0 to 5.0):
- FIT (Fitness): Alignment with the learner's ZPD difficulty, weak concepts, and active misconceptions.
- GND (Groundedness): Strict grounding in the source Knowledge Base spans with valid citations.
- DIV (Diversity): Variety across Bloom cognitive levels, item formats, and reasoning styles (non-repetitive).
- ANS (Answer Quality): Unambiguous correct answer, rigorous worked solution, and diagnostic distractor explanations.
- CC (Cross Concept): Genuine mechanistic integration requiring multiple concepts rather than isolated recall.

Return ONLY valid JSON:
{"FIT": 4.5, "GND": 4.5, "DIV": 4.5, "ANS": 4.5, "CC": 4.5, "rationale": "concise justification"}
"""


class TutorBenchEvaluator:
    """Runs reproducible head-to-head TutorBench evaluations (ApexTutor vs DeepTutor vs DirectRAG)."""

    def __init__(
        self,
        *,
        tutor_llm: UnifiedLLMClient,
        simulator_llm: UnifiedLLMClient,
        judge_llm: UnifiedLLMClient,
        kb_store: KnowledgeStore,
        learner_store: LearnerStore,
        reports_dir: Path,
    ) -> None:
        self.tutor_llm = tutor_llm
        self.simulator_llm = simulator_llm
        self.judge_llm = judge_llm
        self.kb_store = kb_store
        self.learner_store = learner_store
        self.reports_dir = reports_dir
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def _build_agents(self, agent_names: list[str]) -> list[BaseTutorAgent]:
        mapping: dict[str, BaseTutorAgent] = {
            "ApexTutor": ApexTutorAgent(self.tutor_llm, max_revisions=1),
            "DeepTutor": DeepTutorAgent(self.tutor_llm),
            "DirectRAG": DirectRAGAgent(self.tutor_llm),
        }
        return [mapping[n] for n in agent_names if n in mapping]

    async def _simulate_followup(
        self, profile: LearnerProfile, history: list[dict[str, str]], turn_index: int
    ) -> str:
        hist_str = "\n".join(f"{m['role'].upper()}: {m['content'][:600]}" for m in history[-4:])
        resp = await self.simulator_llm.complete(
            [
                {"role": "system", "content": STUDENT_SIM_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"TURN_INDEX: {turn_index}\n"
                        f"Student: {profile.name} | Background: {profile.background}\n"
                        f"Style: {profile.learning_style}\n"
                        f"Active Misconceptions: {[m.description for m in profile.misconceptions if m.status == 'active']}\n\n"
                        f"Dialogue so far:\n{hist_str}\n\n"
                        "Write the student's next concise turn:"
                    ),
                },
            ],
            temperature=0.45,
            max_tokens=200,
            purpose="student_sim",
        )
        return resp.content.strip()

    async def _judge_solve(
        self, kb: KnowledgeBase, profile: LearnerProfile, transcript: list[dict[str, str]]
    ) -> dict[str, Any]:
        kb_summary = "\n".join(
            f"[{sp.span_id}] ({sp.section}): {sp.text}"
            for doc in kb.documents
            for sp in doc.spans[:12]
        )
        t_text = "\n\n".join(f"**{m['role'].upper()}**:\n{m['content']}" for m in transcript)
        raw, _ = await self.judge_llm.complete_json(
            [
                {"role": "system", "content": JUDGE_SOLVE_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"### Learner Profile\n{profile.name} ({profile.background}) | Style: {profile.learning_style} "
                        f"| Analogy Domains: {profile.analogy_domains}\n"
                        f"Misconceptions: {[m.description for m in profile.misconceptions]}\n\n"
                        f"### Reference KB Spans\n{kb_summary}\n\n"
                        f"### Tutoring Transcript\n{t_text}"
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=450,
            purpose="judge_solve",
        )
        scores = {m: round(max(1.0, min(5.0, float(raw.get(m, 3.0)))), 2) for m in SOLVE_METRICS}
        return {"scores": scores, "rationale": str(raw.get("rationale") or "")}

    async def _judge_practice(
        self, kb: KnowledgeBase, profile: LearnerProfile, questions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        kb_summary = "\n".join(
            f"[{sp.span_id}] ({sp.section}): {sp.text}"
            for doc in kb.documents
            for sp in doc.spans[:12]
        )
        raw, _ = await self.judge_llm.complete_json(
            [
                {"role": "system", "content": JUDGE_PRACTICE_SYSTEM},
                {
                    "role": "user",
                    "content": (
                        f"### Learner Profile\n{profile.name} | IRT θ={profile.theta_ability:+.2f}\n"
                        f"Weak Concepts: {[k for k, v in profile.mastery.items() if v.mastery_prob < 0.6]}\n"
                        f"Misconceptions: {[m.description for m in profile.misconceptions]}\n\n"
                        f"### Reference KB Spans\n{kb_summary}\n\n"
                        f"### Generated Practice Set\n{json.dumps(questions, ensure_ascii=False)}"
                    ),
                },
            ],
            temperature=0.1,
            max_tokens=450,
            purpose="judge_practice",
        )
        scores = {m: round(max(1.0, min(5.0, float(raw.get(m, 3.0)))), 2) for m in PRACTICE_METRICS}
        return {"scores": scores, "rationale": str(raw.get("rationale") or "")}

    async def evaluate_task_for_agent(
        self,
        agent: BaseTutorAgent,
        task: BenchmarkTask,
        *,
        dialogue_turns: int = 2,
        practice_count: int = 2,
    ) -> dict[str, Any]:
        kb = self.kb_store.get(task.kb_id)
        if not kb:
            raise KeyError(f"KB not found: {task.kb_id}")
        profile = self.learner_store.get_template(task.learner_id)
        if not profile:
            raise KeyError(f"Learner template not found: {task.learner_id}")

        transcript: list[dict[str, str]] = []
        cite_precisions: list[float] = []
        valid_cite_counts: list[int] = []
        current_q = task.initial_question

        for t_idx in range(1, dialogue_turns + 1):
            transcript.append({"role": "student", "content": current_q})
            solve_res = await agent.solve(kb, profile, current_q, history=transcript[:-1])
            transcript.append({"role": "tutor", "content": solve_res.answer_markdown})
            cite_precisions.append(solve_res.trace.citation_audit.citation_precision)
            valid_cite_counts.append(len(solve_res.trace.citation_audit.valid_ids))
            if t_idx < dialogue_turns:
                current_q = await self._simulate_followup(profile, transcript, t_idx + 1)

        solve_eval = await self._judge_solve(kb, profile, transcript)

        # Generate adaptive practice sequence (tests DIV anti-repetition & CC cross-concept)
        practice_items: list[dict[str, Any]] = []
        bloom_seen: set[str] = set()
        format_seen: set[str] = set()
        cross_concept_hits = 0
        blind_verified_hits = 0

        for p_idx in range(practice_count):
            pref = task.practice_focus_concept_id if p_idx == 0 else None
            pq = await agent.generate_practice(
                kb,
                profile,
                preferred_concept_id=pref,
                recent_dialogue=transcript[-2:],
            )
            bloom_seen.add(pq.bloom_level)
            format_seen.add(pq.format_style)
            if pq.bridge_concept_id:
                cross_concept_hits += 1
            if pq.blind_solver_verified:
                blind_verified_hits += 1
            practice_items.append(
                {
                    "question_id": pq.question_id,
                    "bloom_level": pq.bloom_level,
                    "format_style": pq.format_style,
                    "target_concept": pq.target_concept_name,
                    "bridge_concept": pq.bridge_concept_name,
                    "stem": pq.stem,
                    "options": pq.options,
                    "correct_answer": pq.correct_answer,
                    "worked_solution": pq.worked_solution,
                    "distractor_diagnostics": pq.distractor_diagnostics,
                    "citations": pq.citations,
                    "blind_solver_verified": pq.blind_solver_verified,
                }
            )

        practice_eval = await self._judge_practice(kb, profile, practice_items)
        combined_scores = {**solve_eval["scores"], **practice_eval["scores"]}
        solve_avg = round(sum(solve_eval["scores"].values()) / len(SOLVE_METRICS), 3)
        practice_avg = round(sum(practice_eval["scores"].values()) / len(PRACTICE_METRICS), 3)
        overall_avg = round(sum(combined_scores.values()) / len(ALL_METRICS), 3)

        return {
            "task_id": task.task_id,
            "domain": task.domain,
            "agent": agent.name,
            "scores": combined_scores,
            "solve_avg": solve_avg,
            "practice_avg": practice_avg,
            "overall_avg": overall_avg,
            "deterministic_metrics": {
                "avg_citation_precision": round(sum(cite_precisions) / max(1, len(cite_precisions)), 3),
                "avg_valid_citations": round(sum(valid_cite_counts) / max(1, len(valid_cite_counts)), 2),
                "cross_concept_rate": round(cross_concept_hits / max(1, practice_count), 3),
                "blind_solver_pass_rate": round(blind_verified_hits / max(1, practice_count), 3),
                "unique_bloom_levels": len(bloom_seen),
                "unique_format_styles": len(format_seen),
            },
            "solve_rationale": solve_eval["rationale"],
            "practice_rationale": practice_eval["rationale"],
            "transcript": transcript,
            "practice_items": practice_items,
        }

    async def run_benchmark(
        self,
        tasks: list[BenchmarkTask],
        *,
        agent_names: list[str] | None = None,
        dialogue_turns: int = 2,
        practice_count: int = 2,
    ) -> dict[str, Any]:
        run_id = f"tb_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        chosen_names = agent_names or ["ApexTutor", "DeepTutor", "DirectRAG"]
        agents = self._build_agents(chosen_names)
        t0 = time.perf_counter()

        results_by_agent: dict[str, list[dict[str, Any]]] = {a.name: [] for a in agents}
        for task in tasks:
            for agent in agents:
                res = await self.evaluate_task_for_agent(
                    agent,
                    task,
                    dialogue_turns=dialogue_turns,
                    practice_count=practice_count,
                )
                results_by_agent[agent.name].append(res)

        summary: dict[str, dict[str, Any]] = {}
        for name, items in results_by_agent.items():
            if not items:
                continue
            metric_means = {
                m: round(sum(it["scores"][m] for it in items) / len(items), 3)
                for m in ALL_METRICS
            }
            solve_mean = round(sum(metric_means[m] for m in SOLVE_METRICS) / len(SOLVE_METRICS), 3)
            prac_mean = round(sum(metric_means[m] for m in PRACTICE_METRICS) / len(PRACTICE_METRICS), 3)
            overall = round(sum(metric_means.values()) / len(ALL_METRICS), 3)
            summary[name] = {
                "metrics": metric_means,
                "solve_avg": solve_mean,
                "practice_avg": prac_mean,
                "overall_avg": overall,
                "citation_precision": round(
                    sum(it["deterministic_metrics"]["avg_citation_precision"] for it in items) / len(items), 3
                ),
                "cross_concept_rate": round(
                    sum(it["deterministic_metrics"]["cross_concept_rate"] for it in items) / len(items), 3
                ),
                "blind_solver_pass_rate": round(
                    sum(it["deterministic_metrics"]["blind_solver_pass_rate"] for it in items) / len(items), 3
                ),
            }

        delta_vs_deeptutor: dict[str, float] = {}
        beats_deeptutor_all_metrics = False
        if "ApexTutor" in summary and "DeepTutor" in summary:
            for m in ALL_METRICS:
                delta_vs_deeptutor[m] = round(
                    summary["ApexTutor"]["metrics"][m] - summary["DeepTutor"]["metrics"][m], 3
                )
            delta_vs_deeptutor["SOLVE_AVG"] = round(
                summary["ApexTutor"]["solve_avg"] - summary["DeepTutor"]["solve_avg"], 3
            )
            delta_vs_deeptutor["PRACTICE_AVG"] = round(
                summary["ApexTutor"]["practice_avg"] - summary["DeepTutor"]["practice_avg"], 3
            )
            delta_vs_deeptutor["OVERALL"] = round(
                summary["ApexTutor"]["overall_avg"] - summary["DeepTutor"]["overall_avg"], 3
            )
            beats_deeptutor_all_metrics = all(delta_vs_deeptutor[m] > 0 for m in ALL_METRICS)

        report = {
            "run_id": run_id,
            "mode": "mock" if self.tutor_llm.is_mock else "live",
            "model": self.tutor_llm.config.resolved_model,
            "judge_model": self.judge_llm.config.resolved_model,
            "duration_s": round(time.perf_counter() - t0, 2),
            "task_count": len(tasks),
            "dialogue_turns": dialogue_turns,
            "practice_count": practice_count,
            "agents": [a.name for a in agents],
            "summary": summary,
            "delta_vs_deeptutor": delta_vs_deeptutor,
            "beats_deeptutor_all_metrics": beats_deeptutor_all_metrics,
            "per_agent_results": results_by_agent,
        }
        (self.reports_dir / f"{run_id}.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return report

    def list_reports(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for path in sorted(self.reports_dir.glob("*.json"), reverse=True)[:20]:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                out.append(
                    {
                        "run_id": data["run_id"],
                        "mode": data.get("mode", "mock"),
                        "model": data.get("model", ""),
                        "task_count": data.get("task_count", 0),
                        "beats_deeptutor_all_metrics": data.get("beats_deeptutor_all_metrics", False),
                        "summary": data.get("summary", {}),
                        "delta_vs_deeptutor": data.get("delta_vs_deeptutor", {}),
                    }
                )
            except Exception:
                continue
        return out

    def get_report(self, run_id: str) -> dict[str, Any] | None:
        path = self.reports_dir / f"{run_id}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
