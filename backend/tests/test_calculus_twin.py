from __future__ import annotations

import uuid
import pytest
from fastapi.testclient import TestClient

from app.config import EndpointConfig
from app.curriculum.ontology import get_calculus_ontology, grade_exam_answer
from app.llm.client import UnifiedLLMClient
from app.main import app
from app.memory.session_manager import SessionManager


def _mock_llm() -> UnifiedLLMClient:
    return UnifiedLLMClient(EndpointConfig(provider="mock", api_key="", base_url="", model="mock-calculus"))


@pytest.mark.asyncio
async def test_offline_teacher_follows_topic_changes_and_clarifications() -> None:
    llm = _mock_llm()
    first = await llm.complete(
        [{"role": "user", "content": "洛必达法则什么时候能用？"}],
        purpose="calculus_teach",
    )
    assert "零比零" in first.content

    followup = await llm.complete(
        [
            {"role": "user", "content": "洛必达法则什么时候能用？"},
            {"role": "assistant", "content": first.content},
            {"role": "user", "content": "我没听懂，能换个说法吗？"},
        ],
        purpose="calculus_teach",
    )
    assert "先遮住分母" in followup.content

    new_topic = await llm.complete(
        [
            {"role": "user", "content": "洛必达法则什么时候能用？"},
            {"role": "assistant", "content": first.content},
            {"role": "user", "content": "明白了洛必达，换个问题，调和级数为什么发散？"},
        ],
        purpose="calculus_teach",
    )
    assert "调和级数" in new_topic.content


def test_calculus_ontology_integrity() -> None:
    ont = get_calculus_ontology()
    assert len(ont.modules) >= 12
    assert len(ont.kcs) >= 70
    assert len(ont.misconceptions) >= 50
    assert len(ont.exam_questions) == 20
    kc_ids = {k.id for k in ont.kcs}
    for edge in ont.edges:
        assert edge.source in kc_ids and edge.target in kc_ids
    for m in ont.misconceptions:
        assert m.kc_id in kc_ids


def test_objective_sympy_and_choice_grading() -> None:
    from app.tools.math_verifier import run_verification_code

    ont = get_calculus_ontology()
    q_choice = next(q for q in ont.exam_questions if q.question_type == "choice")
    ok, method, _ = grade_exam_answer(q_choice, q_choice.correct_answer)
    assert ok is True and method == "choice_exact"

    res = run_verification_code("import sympy as sp\nx = sp.Symbol('x')\nprint(sp.diff(sp.sin(x**2), x))")
    assert res.ok is True
    assert "2*x*cos(x**2)" in res.stdout


@pytest.mark.asyncio
async def test_evidence_gated_ledger_and_anti_illusion_of_mastery() -> None:
    from app.agents.teacher_agent import CalculusTeacherAgent
    from app.curriculum.materials import material_store
    from app.memory.cognitive_model import CalculusCognitiveTwinEstimator

    ont = get_calculus_ontology()
    est = CalculusCognitiveTwinEstimator()
    twin0 = est.create_initial_twin(ont)
    assert twin0.kc_evidence_ledger["chain_product_rule"].gate_status == "unseen"

    # 1) Verbal "I got it" (self_report) NEVER marks mastered and locks needs_verification
    twin1 = est._apply_evidence_update(
        twin0,
        ont,
        {
            "kc_observations": [
                {"kc_id": "chain_product_rule", "help_level": "self_report", "outcome": "none", "reason": "口头说懂了"}
            ],
            "misconception_updates": [],
        },
    )
    assert twin1.kc_evidence_ledger["chain_product_rule"].self_report_understood == 1
    assert twin1.kc_evidence_ledger["chain_product_rule"].gate_status == "needs_verification"
    assert "chain_product_rule" in twin1.pending_verify_kcs

    # 2) Hinted correct NEVER marks mastered and keeps needs_verification
    twin2 = est._apply_evidence_update(
        twin1,
        ont,
        {
            "kc_observations": [
                {"kc_id": "chain_product_rule", "help_level": "hinted", "outcome": "correct", "reason": "提示下补对内层导数"}
            ],
            "misconception_updates": [],
        },
    )
    assert twin2.kc_evidence_ledger["chain_product_rule"].hinted_correct == 1
    assert twin2.kc_evidence_ledger["chain_product_rule"].gate_status == "needs_verification"
    assert "chain_product_rule" in twin2.pending_verify_kcs

    # 3) Repeated teacher explanations on a struggling KC trigger strategy switching and preserve prior pending KCs
    twin_err = est._apply_evidence_update(
        twin2,
        ont,
        {"kc_observations": [{"kc_id": "lhopital_rule", "help_level": "none", "outcome": "incorrect"}]},
    )
    twin_taught = await est.predict_after_teaching(
        twin_err, ont, ["lhopital_rule"], "洛必达法则使用前必须先代入检查是否为 0/0 或 ∞/∞ 未定式。", llm=None
    )
    twin_taught = await est.predict_after_teaching(
        twin_taught, ont, ["lhopital_rule"], "我们换个反例看 (x^2+1)/(x+1) 在 x=1 处不能套洛必达。", llm=None
    )
    assert twin_taught.kc_evidence_ledger["lhopital_rule"].explain_count == 2
    assert twin_taught.kc_evidence_ledger["lhopital_rule"].gate_status == "struggling"
    assert "chain_product_rule" in twin_taught.pending_verify_kcs
    assert "lhopital_rule" in twin_taught.pending_verify_kcs

    teacher = CalculusTeacherAgent(ont, material_store, est)
    _, actions_switch, _ = teacher._plan_pedagogical_policy(twin_taught, ["lhopital_rule"])
    assert any("策略换法" in a for a in actions_switch)

    # 4) Single unassisted correct stays needs_verification; 2 consecutive unassisted corrects unlock verified_mastered
    twin_pass1 = est._apply_evidence_update(
        twin_taught,
        ont,
        {"kc_observations": [{"kc_id": "chain_product_rule", "help_level": "none", "outcome": "correct"}]},
    )
    assert twin_pass1.kc_evidence_ledger["chain_product_rule"].gate_status == "needs_verification"
    assert "chain_product_rule" in twin_pass1.pending_verify_kcs

    twin_pass2 = est._apply_evidence_update(
        twin_pass1,
        ont,
        {"kc_observations": [{"kc_id": "chain_product_rule", "help_level": "none", "outcome": "correct"}]},
    )
    assert twin_pass2.kc_evidence_ledger["chain_product_rule"].gate_status == "verified_mastered"
    assert "chain_product_rule" not in twin_pass2.pending_verify_kcs
    assert twin_pass2.kc_evidence_ledger["limit_concept"].gate_status == "unseen"


def test_course_pack_and_open_world_misconception_lifecycle() -> None:
    from app.agents.teacher_agent import CalculusTeacherAgent
    from app.curriculum.course_registry import DEFAULT_COURSE_ID, get_course_registry, validate_course_pack
    from app.curriculum.materials import material_store
    from app.curriculum.models import KCEdge
    from app.memory.cognitive_model import CalculusCognitiveTwinEstimator

    reg = get_course_registry()
    assert any(c.id == DEFAULT_COURSE_ID for c in reg.list_courses())
    pack = reg.get_course(DEFAULT_COURSE_ID)
    assert validate_course_pack(pack) == []

    bad_pack = pack.model_copy(deep=True)
    bad_pack.ontology.edges.append(KCEdge(source=bad_pack.ontology.kcs[1].id, target=bad_pack.ontology.kcs[0].id))
    bad_pack.ontology.edges.append(KCEdge(source=bad_pack.ontology.kcs[0].id, target=bad_pack.ontology.kcs[1].id))
    assert any("cycle" in e.lower() for e in validate_course_pack(bad_pack))

    ont = pack.ontology
    est = CalculusCognitiveTwinEstimator()
    twin0 = est.create_initial_twin(ont)
    twin1 = est._apply_evidence_update(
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
    )
    assert len(twin1.dynamic_misconceptions) == 1
    assert twin1.dynamic_misconceptions[0].id == "DYN_01"
    assert twin1.dynamic_misconceptions[0].status == "confirmed"

    # Deduplicate similar dynamic misconception
    twin2 = est._apply_evidence_update(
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
    )
    assert len(twin2.dynamic_misconceptions) == 1
    assert twin2.dynamic_misconceptions[0].occurrences == 2

    teacher = CalculusTeacherAgent(ont, material_store, est)
    _, actions, _ = teacher._plan_pedagogical_policy(twin2, ["concavity_taylor"])
    assert any("定向纠偏(个性错因)" in a for a in actions)

    # Deterministic refute/resolve after 2 corrections
    twin3 = twin2
    for _ in range(2):
        twin3 = est._apply_evidence_update(
            twin3,
            ont,
            {
                "kc_observations": [],
                "misconception_updates": [{"misconception_id": "DYN_01", "signal": "corrected", "evidence": "明白了，x^4 不变号"}],
            },
        )
    assert twin3.dynamic_misconceptions[0].status == "resolved"


def test_dag_authoritative_navigation_and_cross_session_persistence() -> None:
    from app.agents.teacher_agent import CalculusTeacherAgent
    from app.curriculum.materials import material_store

    mgr = SessionManager()
    ont = get_calculus_ontology()
    est = mgr.teacher.estimator
    teacher = CalculusTeacherAgent(ont, material_store, est)
    learner_name = f"测试学习者_{uuid.uuid4().hex[:6]}"

    # Prerequisite backtrack cue when DAG parent is struggling
    prereq_kc = ont.parents_map()["chain_product_rule"][0]
    twin_bt = est._apply_evidence_update(
        est.create_initial_twin(ont),
        ont,
        {"kc_observations": [{"kc_id": prereq_kc, "help_level": "none", "outcome": "incorrect"}]},
    )
    _, actions_bt, extra_kcs = teacher._plan_pedagogical_policy(twin_bt, ["chain_product_rule"])
    assert any("先修回退" in a for a in actions_bt)
    assert prereq_kc in extra_kcs

    # 1st independent correct -> transfer check + cross-session inheritance
    s1 = mgr.create_session(human_name=learner_name, material_id="mat_intuition")
    s1.twin = est._apply_evidence_update(
        s1.twin,
        ont,
        {"kc_observations": [{"kc_id": "chain_product_rule", "help_level": "none", "outcome": "correct"}]},
    )
    _, acts1, _ = teacher._plan_pedagogical_policy(s1.twin, ["chain_product_rule"])
    assert any("迁移验证" in a for a in acts1)

    s2 = mgr.create_session(human_name=learner_name, material_id="mat_intuition")
    assert s2.twin.turn == 0
    assert "chain_product_rule" in s2.twin.observed_kcs
    assert s2.twin.kc_evidence_ledger["chain_product_rule"].unassisted_correct == 1

    # 2nd consecutive independent correct -> verified_mastered + DAG ZPD next step
    s2.twin = est._apply_evidence_update(
        s2.twin,
        ont,
        {"kc_observations": [{"kc_id": "chain_product_rule", "help_level": "none", "outcome": "correct"}]},
    )
    assert s2.twin.kc_evidence_ledger["chain_product_rule"].gate_status == "verified_mastered"
    _, acts2, _ = teacher._plan_pedagogical_policy(s2.twin, ["chain_product_rule"])
    assert any("ZPD进阶" in a for a in acts2)


@pytest.mark.asyncio
async def test_material_to_course_pack_compiler_and_tongji_coverage() -> None:
    from app.curriculum.course_compiler import compile_material_to_course_pack
    from app.curriculum.course_registry import COURSES_DIR, get_course_registry, validate_course_pack
    from app.curriculum.materials import material_store

    ont = get_calculus_ontology()
    mat = material_store.get("mat_tongji_structured")
    assert len(mat.sections) >= 110
    covered = {s.kc_ids[0] for s in mat.sections if s.kc_ids}
    assert {k.id for k in ont.kcs}.issubset(covered)

    first = material_store.retrieve_for_diagnosis(
        "mat_tongji_structured",
        target_kcs=["improper_integral"],
        active_misconception_ids=["M40_improper_integral_miss_interior_singularity"],
        top_k=1,
    )
    assert first and first[0].case_type == "counterexample"

    test_cid = "test_auto_compiled_pack"
    try:
        pack = await compile_material_to_course_pack(
            material_store.get("mat_intuition"),
            course_id=test_cid,
            course_name="测试自动编译课程包",
            subject="微积分示范",
            llm=_mock_llm(),
            max_batches=2,
        )
        assert pack.meta.id == test_cid
        assert validate_course_pack(pack) == []
    finally:
        out_file = COURSES_DIR / f"{test_cid}.json"
        if out_file.exists():
            out_file.unlink()
        get_course_registry().reload()


@pytest.mark.asyncio
async def test_human_session_api_and_micro_exercise_flow() -> None:
    from app.config import config_manager

    prev_provider = config_manager.config.llm.provider
    config_manager.update(provider="mock")
    try:
        client = TestClient(app)
        assert client.get("/api/health").status_code == 200
        assert client.get("/api/courses").status_code == 200
        assert client.get("/api/materials").status_code == 200
        assert len(client.get("/api/calculus/ontology").json()["kcs"]) >= 70

        learner = f"api_learner_{uuid.uuid4().hex[:6]}"
        create_res = client.post("/api/sessions", json={"human_name": learner, "material_id": "mat_intuition"})
        assert create_res.status_code == 200
        sid = create_res.json()["session_id"]

        step_res = client.post(
            f"/api/sessions/{sid}/step",
            json={"human_message": "老师，计算 tan x - sin x 除以 x^3 的极限为什么不能直接都换成 x？"},
        )
        assert step_res.status_code == 200
        assert step_res.json()["turn"] == 1

        gen_res = client.post(f"/api/sessions/{sid}/exercise/generate", json={"mode": "auto"})
        assert gen_res.status_code == 200
        ex_msg = next(m for m in reversed(gen_res.json()["messages"]) if m.get("exercise"))
        ex = ex_msg["exercise"]
        assert ex["correct_answer"] == ""

        sub_res = client.post(f"/api/sessions/{sid}/exercise/{ex['exercise_id']}/submit", json={"answer": "B"})
        assert sub_res.status_code == 200
        ex_after = next(
            m["exercise"] for m in sub_res.json()["messages"]
            if m.get("exercise") and m["exercise"]["exercise_id"] == ex["exercise_id"]
        )
        assert ex_after["student_answer"] == "B"
        assert ex_after["correct_answer"] in {"A", "B", "C", "D"}
    finally:
        config_manager.update(provider=prev_provider)


@pytest.mark.asyncio
async def test_symbolic_probe_sympy_grading_trap_matching_and_clearance() -> None:
    from app.config import config_manager
    from app.prompts import render_prompt
    from app.tools import match_trap_expression, verify_symbolic_equivalence

    # 1) Prompt template loader preserves LaTeX & JSON braces cleanly
    rendered = render_prompt(
        "post_teach_audit",
        kc_desc="- infinitesimal_equiv: 等价无穷小",
        reply_clean=r"注意 $\frac{\tan x - \sin x}{x^3}$ 不能在加减中替换。",
    )
    assert "infinitesimal_equiv" in rendered and '"taught_kcs"' in rendered

    # 2) SymPy symbolic equivalence & trap bug-signature matching
    ok_frac, _ = verify_symbolic_equivalence("0.5", "1/2")
    assert ok_frac is True
    ok_expr, _ = verify_symbolic_equivalence("6x*cos(3x^2)", "6*x*cos(3*x**2)")
    assert ok_expr is True
    hits = match_trap_expression(
        "0",
        [{"expr": "0", "misconception_id": "M03_equiv_infinitesimal_in_sum"}],
    )
    assert hits == ["M03_equiv_infinitesimal_in_sum"]

    # 3) End-to-end symbolic probe API + streaming clinical feedback + misconception clearance
    prev_provider = config_manager.config.llm.provider
    config_manager.update(provider="mock")
    try:
        client = TestClient(app)
        learner = f"sympy_learner_{uuid.uuid4().hex[:6]}"
        sid = client.post("/api/sessions", json={"human_name": learner, "material_id": "mat_intuition"}).json()[
            "session_id"
        ]
        client.post(
            f"/api/sessions/{sid}/step",
            json={"human_message": "老师，tan x - sin x 除以 x^3 为什么不能直接等价无穷小替换？"},
        )

        # Generate a symbolic probe (answer hidden before submission)
        gen_res = client.post(
            f"/api/sessions/{sid}/exercise/generate",
            json={"mode": "verify", "question_type": "symbolic"},
        )
        assert gen_res.status_code == 200
        ex = next(m["exercise"] for m in reversed(gen_res.json()["messages"]) if m.get("exercise"))
        assert ex["question_type"] == "symbolic"
        assert ex["sympy_verified"] is True
        assert ex["correct_answer"] == ""
        assert ex["expected_expr"] == ""

        # Submit wrong trap answer "0" via SSE stream -> triggers M03_equiv_infinitesimal_in_sum
        stream_res = client.post(
            f"/api/sessions/{sid}/exercise/{ex['exercise_id']}/submit/stream",
            json={"answer": "0"},
        )
        assert stream_res.status_code == 200
        assert "probe_graded" in stream_res.text
        assert "turn_complete" in stream_res.text

        sess_after_wrong = client.get(f"/api/sessions/{sid}").json()
        ex_wrong = next(
            m["exercise"]
            for m in sess_after_wrong["messages"]
            if m.get("exercise") and m["exercise"]["exercise_id"] == ex["exercise_id"]
        )
        assert ex_wrong["is_correct"] is False
        assert ex_wrong["grading_method"] == "sympy"
        assert "M03_equiv_infinitesimal_in_sum" in ex_wrong["triggered_misconception_ids"]
        assert sess_after_wrong["twin"]["misconceptions"]["M03_equiv_infinitesimal_in_sum"]["status"] == "confirmed"

        # Generate another symbolic probe and answer correctly with equivalent expression "0.5"
        gen_res2 = client.post(
            f"/api/sessions/{sid}/exercise/generate",
            json={"mode": "verify", "question_type": "symbolic"},
        )
        ex2 = next(m["exercise"] for m in reversed(gen_res2.json()["messages"]) if m.get("exercise"))
        # Pick the exact equivalent answer for whichever fallback symbolic probe was selected
        # First probe avoids repeating (tan x - sin x)/x^3 and picks (sin x - x)/x^3 -> -1/6
        ans2 = "-1/6" if r"\sin x - x" in ex2["stem"] else ("0.5" if "tan x" in ex2["stem"] else "6x*cos(3x^2)")
        sub_res2 = client.post(
            f"/api/sessions/{sid}/exercise/{ex2['exercise_id']}/submit",
            json={"answer": ans2},
        )
        assert sub_res2.status_code == 200
        ex2_after = next(
            m["exercise"]
            for m in sub_res2.json()["messages"]
            if m.get("exercise") and m["exercise"]["exercise_id"] == ex2["exercise_id"]
        )
        assert ex2_after["is_correct"] is True
        assert ex2_after["grading_method"] == "sympy"
        assert len(ex2_after["cleared_misconception_ids"]) >= 1

        # 4) Autonomous TeacherAgent [[ISSUE_PROBE:...]] directive extraction & double-question guard
        from app.agents.teacher_agent import extract_probe_directive

        raw_reply = (
            "既然你觉得懂了，那我不给提示，试试下面这道小变式：\n"
            '[[ISSUE_PROBE: {"mode": "verify", "question_type": "symbolic", '
            '"kc_id": "chain_product_rule", "misconception_id": "M07_chain_rule_drop_inner"}]]'
        )
        clean, req = extract_probe_directive(raw_reply)
        assert "ISSUE_PROBE" not in clean
        assert req is not None
        assert req["question_type"] == "symbolic"
        assert req["kc_id"] == "chain_product_rule"
        assert req["misconception_id"] == "M07_chain_rule_drop_inner"

        # If teacher prose ALREADY ends with ANY question (math or conceptual), suppress duplicate probe card!
        conflicting_reply = (
            "来，你自己动手验一下：$\\lim_{x\\to 0}\\frac{\\tan 2x(1-\\cos x)}{x^3}$ 等于多少？先判断结构再动手。\n"
            '[[ISSUE_PROBE: {"mode": "verify", "question_type": "symbolic", "kc_id": "infinitesimal_equiv"}]]'
        )
        clean_c, req_c = extract_probe_directive(conflicting_reply)
        assert "ISSUE_PROBE" not in clean_c
        assert req_c is None

        conceptual_q_reply = (
            "你能用一句话说说为什么这里不能直接把 sin x 换成 x 吗？\n"
            '[[ISSUE_PROBE: {"mode": "verify", "question_type": "choice", "kc_id": "infinitesimal_equiv"}]]'
        )
        clean_q, req_q = extract_probe_directive(conceptual_q_reply)
        assert "ISSUE_PROBE" not in clean_q
        assert req_q is None

        # 5) Maclaurin / Taylor KC routing stays top-ranked even when 5 other KCs are pending
        from app.memory.cognitive_model import CalculusCognitiveTwinEstimator

        est = CalculusCognitiveTwinEstimator()
        ont = get_calculus_ontology()
        busy_twin = est.create_initial_twin(ont)
        busy_twin.pending_verify_kcs = [
            "infinitesimal_equiv",
            "lhopital_rule",
            "chain_product_rule",
            "substitution_method",
            "integration_by_parts",
        ]
        cands, cand_miscs = est._route_candidate_kcs_and_miscs(
            busy_twin, ont, [], "老师，麦克劳林展开我总是不知道展开到几阶"
        )
        assert any(k.id == "taylor_formula" for k in cands)
        assert any(m.id == "M59_taylor_order_or_peano_mismatch" for m in cand_miscs)
    finally:
        config_manager.update(provider=prev_provider)


@pytest.mark.asyncio
async def test_full_kc_misconception_coverage_and_token_budget_compaction() -> None:
    from app.config import config_manager
    from app.curriculum.models import ChatMessage
    from app.memory.compactor import ContextBudget, SessionCompactor, estimate_messages_tokens

    # 1) Every KC in the 70-node calculus ontology now has at least 1 classic misconception prior
    ont = get_calculus_ontology()
    covered_kcs = {m.kc_id for m in ont.misconceptions}
    missing_kcs = [k.id for k in ont.kcs if k.id not in covered_kcs]
    assert len(ont.kcs) == 70
    assert len(ont.misconceptions) >= 79
    assert missing_kcs == [], f"Uncovered KCs remain: {missing_kcs}"

    # 2) Token-budget L3 Auto-Compaction splits on clean student-turn boundaries without touching cognitive state
    compactor = SessionCompactor(
        ContextBudget(compact_trigger_tokens=180, keep_recent_tokens=70, min_messages_to_compact=4)
    )
    mock_llm = UnifiedLLMClient(EndpointConfig(provider="mock"))
    msgs = [
        ChatMessage(turn=1, role="student", content="老师，计算极限 (tan x - sin x)/x^3 为什么不能直接都换成 x？" * 2),
        ChatMessage(turn=1, role="teacher", content="因为加减项中一阶无穷小会互相抵消，必须展开到三阶或者提取公因子。" * 3),
        ChatMessage(turn=2, role="student", content="那我换一道题，f(x)=sin(3x^2) 求导为什么还要乘以 6x 呢？" * 2),
        ChatMessage(turn=2, role="teacher", content="链式法则要求外层求导后必须乘以内层导数，3x^2 的导数是 6x。" * 3),
        ChatMessage(turn=3, role="student", content="明白啦，那变上限积分求导也是用链式法则吗？"),
        ChatMessage(turn=3, role="teacher", content="是的，把上限代入被积函数后再乘以上限对 x 的导数。"),
    ]
    assert compactor.needs_compaction(msgs, 0) is True
    summary, split_idx, did = await compactor.compact(
        messages=msgs, existing_summary="", compacted_up_to=0, llm=mock_llm
    )
    assert did is True
    assert split_idx > 0 and split_idx < len(msgs)
    assert msgs[split_idx].role == "student"  # clean Q&A boundary preserved
    assert "tan x" in summary
    assert estimate_messages_tokens(msgs[split_idx:]) < estimate_messages_tokens(msgs)

    # 3) Manual /compact API endpoint works cleanly and preserves cognitive state
    prev_provider = config_manager.config.llm.provider
    config_manager.update(provider="mock")
    try:
        client = TestClient(app)
        learner = f"compact_learner_{uuid.uuid4().hex[:6]}"
        sid = client.post("/api/sessions", json={"human_name": learner, "material_id": "mat_intuition"}).json()[
            "session_id"
        ]
        client.post(f"/api/sessions/{sid}/step", json={"human_message": "老师，tan x - sin x 除以 x^3 怎么算？"})
        client.post(f"/api/sessions/{sid}/step", json={"human_message": "那链式法则求 sin(3x^2) 导数怎么算？"})
        c_res = client.post(f"/api/sessions/{sid}/compact")
        assert c_res.status_code == 200
        cdata = c_res.json()
        assert cdata["compacted"] is True
        assert cdata["compacted_up_to"] > 0
        assert cdata["active_context_tokens"] > 0

        # 4) SQLite rename & delete session lifecycle
        ren_res = client.patch(f"/api/sessions/{sid}", json={"title": "等价无穷小与链式法则专练"})
        assert ren_res.status_code == 200
        assert ren_res.json()["title"] == "等价无穷小与链式法则专练"

        del_res = client.delete(f"/api/sessions/{sid}")
        assert del_res.status_code == 200
        assert del_res.json()["ok"] is True
        assert client.get(f"/api/sessions/{sid}").status_code == 404
    finally:
        config_manager.update(provider=prev_provider)
