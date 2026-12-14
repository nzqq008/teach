from __future__ import annotations

from pydantic import BaseModel

from app.datasets import (
    domain_business,
    domain_engineering,
    domain_humanities,
    domain_research,
    domain_sciences,
)
from app.knowledge.models import KnowledgeBase
from app.memory.models import LearnerProfile


class BenchmarkTask(BaseModel):
    task_id: str
    domain: str
    kb_id: str
    learner_id: str
    initial_question: str
    target_concept_id: str
    practice_focus_concept_id: str


_MODULES = [
    domain_sciences,
    domain_engineering,
    domain_humanities,
    domain_business,
    domain_research,
]

BUILTIN_KBS: list[KnowledgeBase] = [m.KB for m in _MODULES]
BUILTIN_PROFILES: list[LearnerProfile] = [m.LEARNER for m in _MODULES]

BENCHMARK_TASKS: list[BenchmarkTask] = [
    BenchmarkTask(
        task_id="tb_sciences_1",
        domain="Sciences",
        kb_id=domain_sciences.KB.kb_id,
        learner_id=domain_sciences.LEARNER.learner_id,
        initial_question=domain_sciences.SEED_QUESTIONS[0],
        target_concept_id="entropy_second_law",
        practice_focus_concept_id="gibbs_free_energy",
    ),
    BenchmarkTask(
        task_id="tb_engineering_1",
        domain="Engineering",
        kb_id=domain_engineering.KB.kb_id,
        learner_id=domain_engineering.LEARNER.learner_id,
        initial_question=domain_engineering.SEED_QUESTIONS[0],
        target_concept_id="state_transition",
        practice_focus_concept_id="bellman_ford",
    ),
    BenchmarkTask(
        task_id="tb_humanities_1",
        domain="Humanities",
        kb_id=domain_humanities.KB.kb_id,
        learner_id=domain_humanities.LEARNER.learner_id,
        initial_question=domain_humanities.SEED_QUESTIONS[0],
        target_concept_id="rawls_justice",
        practice_focus_concept_id="reflective_equilibrium",
    ),
    BenchmarkTask(
        task_id="tb_business_1",
        domain="Business",
        kb_id=domain_business.KB.kb_id,
        learner_id=domain_business.LEARNER.learner_id,
        initial_question=domain_business.SEED_QUESTIONS[0],
        target_concept_id="wacc_structure",
        practice_focus_concept_id="capm_beta",
    ),
    BenchmarkTask(
        task_id="tb_research_1",
        domain="Frontier Research",
        kb_id=domain_research.KB.kb_id,
        learner_id=domain_research.LEARNER.learner_id,
        initial_question=domain_research.SEED_QUESTIONS[0],
        target_concept_id="kv_cache_gqa",
        practice_focus_concept_id="dpo_alignment",
    ),
]


def get_builtin_kbs() -> list[KnowledgeBase]:
    return list(BUILTIN_KBS)


def get_builtin_profiles() -> list[LearnerProfile]:
    return [p.clone_fresh() for p in BUILTIN_PROFILES]


def get_benchmark_tasks() -> list[BenchmarkTask]:
    return list(BENCHMARK_TASKS)
