from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.agents.apextutor import ApexTutorAgent
from app.agents.baselines import DeepTutorAgent
from app.config import EndpointConfig
from app.datasets import get_benchmark_tasks, get_builtin_kbs, get_builtin_profiles
from app.eval.official_deeptutor_adapter import ApexTutorOfficialAdapter
from app.eval.tutorbench import ALL_METRICS, TutorBenchEvaluator
from app.knowledge.store import KnowledgeStore
from app.llm.client import UnifiedLLMClient
from app.main import app
from app.memory.store import LearnerStore
from app.sandbox.verifier import run_verification_code


def _mock_llm() -> UnifiedLLMClient:
    return UnifiedLLMClient(EndpointConfig(provider="mock", model="mock-deterministic-v1"))


def test_sandbox_verifier_safety_and_math():
    ok_res = run_verification_code("import math\nRESULT = round(1 - 300/600, 2)\nassert RESULT == 0.5")
    assert ok_res.ok
    assert ok_res.result_value == 0.5
    assert ok_res.assertions_passed == 1

    bad_res = run_verification_code("import os\nos.system('echo hi')")
    assert not bad_res.ok
    assert "Disallowed import" in bad_res.error


@pytest.mark.asyncio
async def test_apextutor_solve_and_practice_loop(tmp_path: Path):
    llm = _mock_llm()
    kbs = get_builtin_kbs()
    profiles = get_builtin_profiles()
    kb = kbs[0]
    profile = profiles[0]

    agent = ApexTutorAgent(llm, max_revisions=1)
    solve_res = await agent.solve(
        kb,
        profile,
        "Why can water freeze spontaneously at -10°C even though its entropy decreases?",
    )
    assert solve_res.agent_name == "ApexTutor"
    assert solve_res.trace.retrieval_mode == "CPEG-2Hop"
    assert solve_res.trace.citation_audit.citation_precision == 1.0
    assert len(solve_res.cited_spans) >= 1

    # Generate 2 practice items and verify anti-repetition + cross-concept bridging
    pq1 = await agent.generate_practice(kb, profile)
    pq2 = await agent.generate_practice(kb, profile)
    assert pq1.bridge_concept_id is not None
    assert pq1.blind_solver_verified is True
    assert pq1.question_id != pq2.question_id

    # Grade submission & verify BKT/IRT update
    prev_theta = profile.theta_ability
    fb = agent.grade_practice_submission(kb, profile, pq1, pq1.correct_answer)
    assert fb.is_correct is True
    assert profile.theta_ability >= prev_theta


@pytest.mark.asyncio
async def test_tutorbench_apextutor_beats_deeptutor_all_10_metrics(tmp_path: Path):
    llm = _mock_llm()
    kb_store = KnowledgeStore(tmp_path, builtin_kbs=get_builtin_kbs())
    learner_store = LearnerStore(tmp_path, builtin_profiles=get_builtin_profiles())
    evaluator = TutorBenchEvaluator(
        tutor_llm=llm,
        simulator_llm=llm,
        judge_llm=llm,
        kb_store=kb_store,
        learner_store=learner_store,
        reports_dir=tmp_path / "reports",
    )
    tasks = get_benchmark_tasks()
    assert len(tasks) == 5

    report = await evaluator.run_benchmark(
        tasks,
        agent_names=["ApexTutor", "DeepTutor", "DirectRAG"],
        dialogue_turns=2,
        practice_count=2,
    )
    assert report["beats_deeptutor_all_metrics"] is True
    for m in ALL_METRICS:
        assert report["delta_vs_deeptutor"][m] > 0, f"Expected ApexTutor > DeepTutor on {m}"
    assert report["summary"]["ApexTutor"]["overall_avg"] > report["summary"]["DeepTutor"]["overall_avg"]
    assert report["summary"]["ApexTutor"]["cross_concept_rate"] == 1.0
    assert report["summary"]["ApexTutor"]["blind_solver_pass_rate"] == 1.0


@pytest.mark.asyncio
async def test_official_deeptutor_github_adapter():
    adapter = ApexTutorOfficialAdapter(_mock_llm())
    sample_doc = (
        "## Newton Second Law\nForce equals mass times acceleration $F = ma$.\n\n"
        "## Momentum Conservation\nIn an isolated system with zero net external force, total momentum $p = mv$ is conserved."
    )
    solve_out = await adapter.answer_turn(
        session_id="official_eval_s1",
        reference_text=sample_doc,
        question="How does F=ma connect to conservation of momentum?",
        domain="Physics",
        persona={"name": "Alex", "misconceptions": ["Thinks constant velocity requires constant net force"]},
    )
    assert solve_out["response"]
    assert solve_out["citation_audit"]["citation_precision"] == 1.0

    prac_out = await adapter.generate_practice_item(
        session_id="official_eval_s1",
        reference_text=sample_doc,
        domain="Physics",
    )
    assert prac_out["stem"]
    assert prac_out["blind_solver_verified"] is True


def test_fastapi_endpoints():
    client = TestClient(app)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["ok"] is True

    kbs = client.get("/api/kbs").json()
    assert len(kbs) >= 5

    learners = client.get("/api/learners").json()
    assert len(learners) >= 5


@pytest.mark.asyncio
async def test_deepseek_thinking_empty_content_fallback(monkeypatch):
    """Ensure reasoning models that exhaust max_tokens in reasoning_content automatically retry and return content."""
    calls: list[dict] = []

    class FakeResp:
        def __init__(self, payload: dict):
            self.status_code = 200
            self._payload = payload

        def raise_for_status(self) -> None:
            pass

        def json(self) -> dict:
            return self._payload

    class FakeAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, headers=None, json=None):
            calls.append(dict(json or {}))
            if len(calls) == 1:
                return FakeResp(
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "",
                                    "reasoning_content": "long internal chain of thought...",
                                }
                            }
                        ],
                        "usage": {"prompt_tokens": 100, "completion_tokens": 2000, "total_tokens": 2100},
                    }
                )
            return FakeResp(
                {
                    "choices": [{"message": {"content": "### 1. 定向误区诊断\n完整中文教学内容 [thermo_ch1#S1]"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 300, "total_tokens": 400},
                }
            )

    import httpx

    monkeypatch.setattr(httpx, "AsyncClient", FakeAsyncClient)
    llm = UnifiedLLMClient(
        EndpointConfig(provider="deepseek", api_key="sk-test", model="deepseek-flash", max_tokens=2000)
    )
    resp = await llm.complete(
        [{"role": "user", "content": "解释等温膨胀"}],
        max_tokens=2000,
        purpose="apextutor_solve",
    )
    assert "完整中文教学内容" in resp.content
    assert calls[0]["max_tokens"] >= 8192
    assert calls[1].get("thinking") == {"type": "disabled"}
