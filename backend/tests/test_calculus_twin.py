from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.calculus.ontology import get_calculus_ontology, grade_exam_answer
from app.config import EndpointConfig
from app.engine.session_manager import SessionManager
from app.llm.client import UnifiedLLMClient
from app.main import app


def _mock_llm() -> UnifiedLLMClient:
    return UnifiedLLMClient(EndpointConfig(provider="mock", model="mock-deterministic-v1"))


@pytest.mark.asyncio
async def test_offline_teacher_follows_topic_changes_and_clarifications() -> None:
    llm = _mock_llm()
    messages = [
        {"role": "system", "content": "绘图示例：tan x - sin x；也可以讨论变上限积分。"},
        {"role": "user", "content": "为什么不能把 tan x 和 sin x 都换成 x 再相减？"},
    ]

    async def reply() -> str:
        result = await llm.complete(messages, purpose="calculus_teach")
        messages.append({"role": "assistant", "content": result.content})
        return result.content

    assert "抵消" in await reply()
    messages.append({"role": "user", "content": "懂了，加减项的一阶项抵消。那如果分子分母都趋于 2，能用洛必达吗？"})
    assert "直接相除得 1" in await reply()
    messages.append({"role": "user", "content": "调和级数为什么发散？"})
    streamed = "".join([part async for part in llm.stream(messages, purpose="calculus_teach")])
    assert "部分和" in streamed and "洛必达" not in streamed
    messages.append({"role": "assistant", "content": streamed})
    messages.append({"role": "user", "content": "有点没听明白"})
    hint = await reply()
    assert "第 5 到 8 项" in hint and hint != streamed


def test_calculus_ontology_integrity() -> None:
    ont = get_calculus_ontology()
    assert len(ont.modules) == 12
    assert len(ont.kcs) >= 70
    assert len(ont.misconceptions) >= 50
    assert len(ont.exam_questions) == 20
    assert sum(q.points for q in ont.exam_questions) == 100.0
    kc_ids = {k.id for k in ont.kcs}
    for e in ont.edges:
        assert e.source in kc_ids and e.target in kc_ids
    for m in ont.misconceptions:
        assert m.kc_id in kc_ids


def test_objective_sympy_and_choice_grading() -> None:
    ont = get_calculus_ontology()
    q_map = ont.question_map()
    assert all(q.question_type == "choice" for q in ont.exam_questions)

    # Choice exact + misconception attribution
    ok1, _, trig1 = grade_exam_answer(q_map["Q01"], "B")
    assert ok1 and trig1 == []
    ok2, _, trig2 = grade_exam_answer(q_map["Q01"], "A")
    assert not ok2 and "M03_equiv_infinitesimal_in_sum" in trig2
    ok_q12, _, trig_q12 = grade_exam_answer(q_map["Q12"], "A")
    assert not ok_q12 and "M24_ftc_var_limit_drop_chain" in trig_q12

    # SymPy algebraic equivalence (reordered / different formatting)
    sym_q = q_map["Q04"].model_copy(update={"question_type": "symbolic", "correct_answer": "2*x*cos(x**2)"})
    ok3, method3, _ = grade_exam_answer(sym_q, "cos(x^2) * 2x")
    assert ok3 and method3 in {"symbolic_exact", "sympy_equivalence"}


@pytest.mark.asyncio
async def test_coevolution_blind_isolation_and_dual_prediction() -> None:
    mgr = SessionManager()
    llm = _mock_llm()
    sess = mgr.create_session(mode="simulated", archetype_id="stu_lim_chain", material_id="mat_intuition")

    # Strict blindness: public dict must never expose true student state
    pub0 = sess.to_public_dict()
    assert "true_history" not in pub0 and "sim_student" not in pub0
    assert pub0["turn"] == 0

    p0_mean = sum(sess.true_history[0].mastery.values()) / 16.0
    for _ in range(3):
        await mgr.step_turn(sess.session_id, teacher_llm=llm, student_llm=llm)

    assert sess.twin.turn == 3
    assert len(sess.twin_history) == 4
    assert len(sess.true_history) == 4
    # Both true student P*_t and teacher twin P_hat_t dynamically evolved
    p3_mean = sum(sess.true_history[-1].mastery.values()) / 16.0
    assert p3_mean > p0_mean
    assert len(sess.twin.observed_kcs) >= 2

    # Blind evaluation runs true exam + Mode A + Mode B
    rep = await mgr.evaluate_session(sess.session_id, teacher_llm=llm, student_llm=llm, include_pretest=True)
    assert rep.profile_alignment is not None
    assert 0.0 <= rep.profile_alignment.mastery_mae <= 1.0
    assert 0.0 <= rep.mode_a.predicted_score <= 100.0
    assert 0.0 <= rep.mode_b.attempt.total_score <= 100.0
    assert len(rep.trajectory) == 4
    assert rep.score_comparison.learning_gain is not None


@pytest.mark.asyncio
async def test_material_comparison_runner() -> None:
    mgr = SessionManager()
    llm = _mock_llm()
    rep = await mgr.compare_materials(
        material_ids=["mat_intuition", "mat_concise"],
        archetype_ids=["stu_lim_chain"],
        turns=2,
        teacher_llm=llm,
        student_llm=llm,
    )
    assert len(rep.entries) == 2
    assert len(rep.material_summaries) == 2


def test_fastapi_endpoints_human_and_simulated() -> None:
    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert len(client.get("/api/calculus/ontology").json()["kcs"]) >= 55
    assert len(client.get("/api/materials").json()) >= 3
    assert len(client.get("/api/students/archetypes").json()) >= 5

    # Human session flow
    s = client.post("/api/sessions", json={"mode": "human", "human_name": "测试同学", "material_id": "mat_rigorous"}).json()
    assert s["mode"] == "human"
    assert s["twin"]["turn"] == 0


def test_hierarchical_beta_bkt_evi_and_calibration() -> None:
    from app.calculus.materials import material_store
    from app.engine.predictors import predict_exam_mode_a
    from app.engine.teacher_agent import CalculusTeacherAgent
    from app.engine.twin_estimator import CalculusCognitiveTwinEstimator

    ont = get_calculus_ontology()
    est = CalculusCognitiveTwinEstimator()
    twin0 = est.create_initial_twin(ont)
    assert twin0.latent_theta == 0.50

    # Apply strong positive evidence on an advanced KC -> should confirm prerequisites & lift latent_theta
    twin1 = est._apply_bayesian_update(
        twin0,
        ont,
        {
            "kc_observations": [
                {
                    "kc_id": "ftc_definite_integral",
                    "evidence_type": "mastered",
                    "evidence_strength": "strong",
                    "teaching_effectiveness": "mild",
                    "reason": "准确推导变上限积分求导",
                }
            ],
            "misconception_updates": [],
            "summary": "掌握良好",
        },
    )
    assert twin1.mastery["ftc_definite_integral"] > 0.65
    assert twin1.latent_theta > 0.50
    assert "ftc_definite_integral" in twin1.pending_verify_kcs
    # Unobserved KCs shrink gently toward latent_theta > 0.50
    assert twin1.mastery["limit_concept"] > 0.50

    # Teacher pedagogical policy should trigger closed-loop verification & EVI probing
    teacher = CalculusTeacherAgent(ont, material_store, est)
    _, actions, _ = teacher._plan_pedagogical_policy(twin1, ["lhopital_rule"])
    assert any("闭环复核" in a for a in actions)
    assert any("EVI主动探测" in a for a in actions)

    # Mode A uncertainty attenuation & DINA conjunctive readiness should yield valid calibrated probs
    pred = predict_exam_mode_a(twin1, ont)
    assert 0.0 < pred.predicted_score < 100.0
    assert all(0.03 <= it.predicted_prob <= 0.98 for it in pred.items)


def test_course_pack_and_open_world_misconception_lifecycle() -> None:
    from app.calculus.course_registry import DEFAULT_COURSE_ID, get_course_registry, validate_course_pack
    from app.calculus.materials import material_store
    from app.calculus.models import KCEdge
    from app.engine.teacher_agent import CalculusTeacherAgent
    from app.engine.twin_estimator import CalculusCognitiveTwinEstimator

    reg = get_course_registry()
    courses = reg.list_courses()
    assert any(c.id == DEFAULT_COURSE_ID for c in courses)
    pack = reg.get_course(DEFAULT_COURSE_ID)
    assert validate_course_pack(pack) == []

    # Cycle detection should reject cyclic prerequisite graph
    bad_pack = pack.model_copy(deep=True)
    bad_pack.ontology.edges.append(KCEdge(source=bad_pack.ontology.kcs[1].id, target=bad_pack.ontology.kcs[0].id))
    bad_pack.ontology.edges.append(KCEdge(source=bad_pack.ontology.kcs[0].id, target=bad_pack.ontology.kcs[1].id))
    assert any("cycle" in e.lower() for e in validate_course_pack(bad_pack))

    # Open-world dynamic misconception: discover -> deduplicate -> policy trigger -> Bayesian resolve
    ont = pack.ontology
    est = CalculusCognitiveTwinEstimator()
    twin0 = est.create_initial_twin(ont)
    twin1 = est._apply_bayesian_update(
        twin0,
        ont,
        {
            "kc_observations": [],
            "misconception_updates": [],
            "new_misconceptions": [
                {
                    "kc_id": "concavity_taylor",
                    "name": "误以为二阶导为零必为拐点",
                    "error_pattern": "解出 f''(x)=0 就直接判为拐点，不检验左右变号",
                    "root_cause": "把拐点必要条件当成充分条件",
                    "remediation_hint": "用 f(x)=x^4 在 x=0 处的反例戳破",
                    "evidence": "f''(0)=0 所以 0 一定是拐点吧",
                }
            ],
        },
        apply_transition=False,
    )
    assert len(twin1.dynamic_misconceptions) == 1
    dyn = twin1.dynamic_misconceptions[0]
    assert dyn.id == "DYN_01" and dyn.status == "confirmed"

    # Similar misconception on same KC should deduplicate and increment occurrences
    twin2 = est._apply_bayesian_update(
        twin1,
        ont,
        {
            "kc_observations": [],
            "misconception_updates": [],
            "new_misconceptions": [
                {
                    "kc_id": "concavity_taylor",
                    "name": "误以为二阶导为零就是拐点",
                    "error_pattern": "未检验二阶导变号",
                    "evidence": "二阶导等于0不就是拐点吗",
                }
            ],
        },
        apply_transition=False,
    )
    assert len(twin2.dynamic_misconceptions) == 1
    assert twin2.dynamic_misconceptions[0].occurrences == 2

    # Teacher agent policy should prioritize dynamic misconception remediation
    teacher = CalculusTeacherAgent(ont, material_store, est)
    _, actions, _ = teacher._plan_pedagogical_policy(twin2, ["concavity_taylor"])
    assert any("定向纠偏(个性错因)" in a for a in actions)

    # Repeated corrected signals should decay probability into resolved status
    twin3 = twin2
    for _ in range(3):
        twin3 = est._apply_bayesian_update(
            twin3,
            ont,
            {
                "kc_observations": [],
                "misconception_updates": [{"misconception_id": "DYN_01", "signal": "corrected", "evidence": "明白了，x^4 在 0 处不变号"}],
            },
            apply_transition=False,
        )
    assert twin3.dynamic_misconceptions[0].status == "resolved"

    # Course API endpoint check
    client = TestClient(app)
    resp = client.get("/api/courses")
    assert resp.status_code == 200
    assert any(c["id"] == DEFAULT_COURSE_ID for c in resp.json())


@pytest.mark.asyncio
async def test_material_to_course_pack_compiler() -> None:
    from app.calculus.course_compiler import compile_material_to_course_pack
    from app.calculus.course_registry import COURSES_DIR, get_course_registry, validate_course_pack
    from app.calculus.materials import material_store

    mat = material_store.get("mat_intuition")
    test_cid = "test_auto_compiled_pack"
    try:
        pack = await compile_material_to_course_pack(
            mat,
            course_id=test_cid,
            course_name="测试自动编译课程包",
            subject="线性代数示范",
            llm=_mock_llm(),
            max_batches=3,
        )
        assert pack.meta.id == test_cid
        assert len(pack.ontology.kcs) >= 4
        assert len(pack.ontology.misconceptions) >= 2
        assert validate_course_pack(pack) == []
        assert any(c.id == test_cid for c in get_course_registry().list_courses())
    finally:
        out_file = COURSES_DIR / f"{test_cid}.json"
        if out_file.exists():
            out_file.unlink()
        get_course_registry().reload()


def test_tongji_structured_exemplars_coverage_and_dedup() -> None:
    from app.calculus.materials import material_store

    ont = get_calculus_ontology()
    mat = material_store.get("mat_tongji_structured")
    assert mat.id == "mat_tongji_structured"
    assert len(mat.sections) >= 110

    # Every single KC in the full Tongji Calculus ontology must have >= 1 primary exemplar
    covered = {s.kc_ids[0] for s in mat.sections if s.kc_ids}
    assert {k.id for k in ont.kcs}.issubset(covered)

    # Misconception trigger should rank counterexample first, and exclude_anchors should rotate to fresh exemplar
    first = material_store.retrieve_for_diagnosis(
        "mat_tongji_structured",
        target_kcs=["improper_integral"],
        active_misconception_ids=["M40_improper_integral_miss_interior_singularity"],
        top_k=1,
    )
    assert first and first[0].case_type == "counterexample"
    second = material_store.retrieve_for_diagnosis(
        "mat_tongji_structured",
        target_kcs=["improper_integral"],
        exclude_anchors={first[0].source_anchor},
        top_k=1,
    )
    assert second and second[0].id != first[0].id


def test_dag_transitive_prerequisite_mastery_implication() -> None:
    from app.engine.twin_estimator import CalculusCognitiveTwinEstimator

    ont = get_calculus_ontology()
    est = CalculusCognitiveTwinEstimator()
    twin0 = est.create_initial_twin(ont)
    # Mark one upstream prerequisite as having a confirmed misconception to verify safeguard
    bug_mid = next(m.id for m in ont.misconceptions if m.kc_id == "series_abs_cond")
    twin0.misconceptions[bug_mid].status = "confirmed"
    twin0.misconceptions[bug_mid].probability = 0.85
    twin0.mastery["series_abs_cond"] = 0.38

    # Strong mastery on an advanced KC (power_fourier_series) should light up its upstream prerequisite DAG chain
    twin1 = est._apply_bayesian_update(
        twin0,
        ont,
        {
            "kc_observations": [
                {"kc_id": "power_fourier_series", "evidence_type": "mastered", "evidence_strength": "strong", "reason": "完整求出收敛域与和函数"}
            ],
            "misconception_updates": [],
        },
        apply_transition=True,
    )
    assert twin1.mastery["power_fourier_series"] >= 0.62
    # Upstream prerequisites (within 3 hops) should be inferred as mastered & added to observed_kcs
    assert "power_series_operations" in twin1.observed_kcs
    assert "power_series_domain" in twin1.observed_kcs
    assert "taylor_formula" in twin1.observed_kcs
    assert twin1.mastery["power_series_domain"] >= 0.58
    assert twin1.uncertainty["power_series_domain"] < 0.70
    assert len(twin1.observed_kcs) >= 5
    # Safeguard: prerequisite with confirmed misconception must NOT be blindly overwritten
    assert twin1.mastery["series_abs_cond"] == 0.38


@pytest.mark.asyncio
async def test_ablation_experiment_probing_modes_and_loso_calibration() -> None:
    from app.calculus.materials import material_store
    from app.engine.teacher_agent import CalculusTeacherAgent
    from app.engine.twin_estimator import CalculusCognitiveTwinEstimator, EstimatorConfig

    ont = get_calculus_ontology()
    # 1) Probing mode switches & adjacent-chapter EVI constraint
    t_prompt = CalculusTeacherAgent(ont, material_store, probing_mode="prompt_only")
    t_none = CalculusTeacherAgent(ont, material_store, probing_mode="none")
    twin0 = t_prompt.init_twin()
    _, acts_p, _ = t_prompt._plan_pedagogical_policy(twin0, ["limit_concept"])
    _, acts_n, _ = t_none._plan_pedagogical_policy(twin0, ["limit_concept"])
    assert any("纯Prompt探测" in a for a in acts_p)
    assert not any("探测" in a for a in acts_n)

    # 2) EstimatorConfig DAG ablation switch
    est_no_dag = CalculusCognitiveTwinEstimator(EstimatorConfig(enable_dag_propagation=False))
    t_no_dag = est_no_dag._apply_bayesian_update(
        est_no_dag.create_initial_twin(ont),
        ont,
        {"kc_observations": [{"kc_id": "power_fourier_series", "evidence_type": "mastered", "evidence_strength": "strong"}]},
        apply_transition=False,
    )
    assert "series_abs_cond" not in t_no_dag.observed_kcs

    # 3) End-to-end ablation runner with Direct-LLM baseline, convergence curves & LOSO calibration
    mgr = SessionManager()
    llm = _mock_llm()
    rep = await mgr.run_ablation_experiment(
        material_id="mat_intuition",
        archetype_ids=["stu_lim_chain"],
        turns=2,
        variants=["full_evi", "prompt_probe", "no_dag"],
        teacher_llm=llm,
        student_llm=llm,
    )
    assert len(rep.entries) == 3
    assert all(e.direct_llm_predicted_score > 0 for e in rep.entries)
    assert len(rep.convergence_curves) == 3  # turn 0, 1, 2
    assert rep.calibration_summary is not None
    assert rep.calibration_summary["available"] is True
    assert "learned_weights" in rep.calibration_summary

    # 4) Pedagogical guardrail on EVI + Uncertainty-aware CI + Minimal Probe Recommender + Localized-Topic Stress Test
    from app.engine.predictors import predict_exam_mode_a

    t_evi = CalculusTeacherAgent(ont, material_store, probing_mode="evi")
    twin_weak = t_evi.init_twin()
    twin_weak.mastery["limit_concept"] = 0.30
    _, acts_guard, _ = t_evi._plan_pedagogical_policy(twin_weak, ["limit_concept"])
    assert any("暂缓主动探测" in a for a in acts_guard)

    pred_ci = predict_exam_mode_a(twin_weak, ont)
    assert pred_ci.score_std > 0
    assert pred_ci.score_ci_low <= pred_ci.predicted_score <= pred_ci.score_ci_high
    assert len(pred_ci.recommended_probes) >= 2
    assert pred_ci.unobserved_weight_ratio > 0.5

    rep_local = await mgr.run_ablation_experiment(
        material_id="mat_intuition",
        archetype_ids=["stu_lim_chain"],
        turns=2,
        variants=["full_evi", "no_dag"],
        focus_module="一元函数积分学",
        teacher_llm=llm,
        student_llm=llm,
    )
    assert "一元函数积分学" in rep_local.note
    assert len(rep_local.entries) == 2


@pytest.mark.asyncio
async def test_in_dialogue_micro_exercise_agent_and_hard_evidence_update() -> None:
    mgr = SessionManager()
    llm = _mock_llm()
    ont = get_calculus_ontology()
    exam_stems = {q.stem.strip() for q in ont.exam_questions}

    sess = mgr.create_session(mode="simulated", archetype_id="stu_lim_chain", material_id="mat_intuition")
    await mgr.generate_micro_exercise(sess.session_id, teacher_llm=llm, mode="auto")
    pub_before = sess.to_public_dict()
    ex_msg = next(m for m in pub_before["messages"] if m.get("exercise"))
    ex = ex_msg["exercise"]
    # Hold-out exam isolation & hidden answer before submission
    assert ex["stem"].strip() not in exam_stems
    assert ex["correct_answer"] == ""

    # Submit answer (simulated student auto-answers) -> hard-evidence Beta-BKT update + reveal answer
    prev_turn = sess.twin.turn
    await mgr.submit_micro_exercise(
        sess.session_id, ex["exercise_id"], answer=None, teacher_llm=llm, student_llm=llm
    )
    assert sess.twin.turn == prev_turn + 1
    pub_after = sess.to_public_dict()
    ex_after = next(m for m in pub_after["messages"] if m.get("exercise"))["exercise"]
    assert ex_after["student_answer"] in {"A", "B", "C", "D"}
    assert ex_after["correct_answer"] in {"A", "B", "C", "D"}
    assert len(sess.twin.observed_kcs) >= 1






