from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Literal

SESSIONS_STORE_PATH = Path(__file__).resolve().parents[2] / "data" / "sessions.json"
EXPERIMENTS_STORE_PATH = Path(__file__).resolve().parents[2] / "data" / "experiments.json"

from app.calculus.materials import material_store
from app.calculus.models import (
    BlindEvalReport,
    ChatMessage,
    CognitiveTwinState,
    ExamAttempt,
    ItemExamResult,
    MaterialComparisonEntry,
    MaterialComparisonReport,
    TrueStudentState,
    utc_now_iso,
)
from app.calculus.ontology import get_calculus_ontology, grade_exam_answer
from app.calculus.students import get_archetype
from app.engine.deeptutor_baseline import DeepTutorCalculusBaseline
from app.engine.exercise_agent import MicroExerciseAgent
from app.engine.evaluator import (
    compute_profile_alignment,
    compute_score_comparison,
    compute_trajectory,
)
from app.engine.predictors import (
    predict_exam_direct_llm,
    predict_exam_mode_a,
    predict_exam_mode_b,
    run_loso_calibration,
)
from app.engine.student_sim import SimulatedStudentAgent, run_agent_exam
from app.engine.teacher_agent import CalculusTeacherAgent
from app.engine.twin_estimator import CalculusCognitiveTwinEstimator, EstimatorConfig
from app.llm.client import UnifiedLLMClient


@dataclass
class TeachingSession:
    session_id: str
    mode: Literal["simulated", "human"]
    student_name: str
    archetype_id: str | None
    material_id: str
    twin: CognitiveTwinState
    twin_history: list[CognitiveTwinState] = field(default_factory=list)
    messages: list[ChatMessage] = field(default_factory=list)
    # Hidden ground truth (only for simulated mode; NEVER passed to Teacher or exposed before blind eval)
    sim_student: SimulatedStudentAgent | None = None
    true_history: list[TrueStudentState] = field(default_factory=list)
    pretest_exam: ExamAttempt | None = None
    eval_report: BlindEvalReport | None = None
    created_at: str = field(default_factory=utc_now_iso)

    def to_public_dict(self) -> dict[str, Any]:
        """Strictly blind public payload: exposes ONLY Teacher's Open Learner Model (P_hat_t)."""
        mat = material_store.get(self.material_id)
        ont = get_calculus_ontology()
        live_pred = predict_exam_mode_a(self.twin, ont)
        live_delta = 0.0
        if len(self.twin_history) >= 2:
            prev_pred = predict_exam_mode_a(self.twin_history[-2], ont)
            live_delta = round(live_pred.predicted_score - prev_pred.predicted_score, 2)
        public_msgs = []
        for m in self.messages:
            md = m.model_dump()
            if md.get("exercise") and not md["exercise"].get("student_answer"):
                md["exercise"]["correct_answer"] = ""
                md["exercise"]["explanation"] = ""
            public_msgs.append(md)
        return {
            "session_id": self.session_id,
            "mode": self.mode,
            "student_name": self.student_name,
            "archetype_id": self.archetype_id,
            "material_id": self.material_id,
            "material_name": mat.name,
            "material_style": mat.style,
            "turn": self.twin.turn,
            "twin": self.twin.model_dump(),
            "messages": public_msgs,
            "has_eval_report": self.eval_report is not None,
            "live_predicted_score": live_pred.predicted_score,
            "live_max_score": live_pred.max_score,
            "live_score_delta": live_delta,
            "live_score_ci_low": live_pred.score_ci_low,
            "live_score_ci_high": live_pred.score_ci_high,
            "live_score_std": live_pred.score_std,
            "live_unobserved_ratio": live_pred.unobserved_weight_ratio,
            "recommended_probes": [p.model_dump() for p in live_pred.recommended_probes],
            "created_at": self.created_at,
        }


class SessionManager:
    def __init__(self) -> None:
        self.ontology = get_calculus_ontology()
        self.teacher = CalculusTeacherAgent(self.ontology, material_store)
        self.exercise_agent = MicroExerciseAgent(self.ontology)
        self._sessions: dict[str, TeachingSession] = {}
        self._experiments: dict[str, MaterialComparisonReport] = {}
        self._load_sessions()
        self._load_experiments()
        self._bootstrap_legacy_experiments_if_empty()

    def _serialize_session(self, s: TeachingSession) -> dict[str, Any]:
        return {
            "session_id": s.session_id,
            "mode": s.mode,
            "student_name": s.student_name,
            "archetype_id": s.archetype_id,
            "material_id": s.material_id,
            "twin": s.twin.model_dump(),
            "twin_history": [t.model_dump() for t in s.twin_history],
            "messages": [m.model_dump() for m in s.messages],
            "true_history": [t.model_dump() for t in s.true_history],
            "eval_report": s.eval_report.model_dump() if s.eval_report else None,
            "created_at": s.created_at,
        }

    def _save_sessions(self) -> None:
        try:
            SESSIONS_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
            items = [self._serialize_session(s) for s in self._sessions.values()][-40:]
            SESSIONS_STORE_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _load_sessions(self) -> None:
        if not SESSIONS_STORE_PATH.exists():
            return
        try:
            items = json.loads(SESSIONS_STORE_PATH.read_text(encoding="utf-8"))
            for raw in items:
                mode = raw.get("mode", "simulated")
                arch_id = raw.get("archetype_id")
                true_hist = [TrueStudentState.model_validate(t) for t in raw.get("true_history") or []]
                sim = None
                if mode == "simulated" and arch_id:
                    sim = SimulatedStudentAgent(get_archetype(arch_id))
                    if true_hist:
                        sim.state = true_hist[-1].model_copy(deep=True)
                sess = TeachingSession(
                    session_id=raw["session_id"],
                    mode=mode,
                    student_name=raw.get("student_name") or "同学",
                    archetype_id=arch_id,
                    material_id=raw.get("material_id") or "mat_intuition",
                    twin=CognitiveTwinState.model_validate(raw["twin"]),
                    twin_history=[CognitiveTwinState.model_validate(t) for t in raw.get("twin_history") or []],
                    messages=[ChatMessage.model_validate(m) for m in raw.get("messages") or []],
                    sim_student=sim,
                    true_history=true_hist,
                    eval_report=BlindEvalReport.model_validate(raw["eval_report"]) if raw.get("eval_report") else None,
                    created_at=raw.get("created_at") or utc_now_iso(),
                )
                self._sessions[sess.session_id] = sess
        except Exception:
            pass

    def list_sessions(self) -> list[dict[str, Any]]:
        ordered = sorted(self._sessions.values(), key=lambda s: s.created_at, reverse=True)
        return [s.to_public_dict() for s in ordered]

    def get(self, session_id: str) -> TeachingSession:
        if session_id not in self._sessions:
            raise KeyError(f"Session not found: {session_id}")
        return self._sessions[session_id]

    def create_session(
        self,
        *,
        mode: Literal["simulated", "human"] = "simulated",
        archetype_id: str = "stu_lim_chain",
        human_name: str = "真人同学",
        material_id: str = "mat_intuition",
    ) -> TeachingSession:
        sid = f"sess_{uuid.uuid4().hex[:8]}"
        twin = self.teacher.init_twin()
        sim: SimulatedStudentAgent | None = None
        true_hist: list[TrueStudentState] = []
        if mode == "simulated":
            arch = get_archetype(archetype_id)
            sim = SimulatedStudentAgent(arch)
            true_hist = [sim.state.model_copy(deep=True)]
            stu_name = arch.name
        else:
            stu_name = human_name.strip() or "真人同学"

        sess = TeachingSession(
            session_id=sid,
            mode=mode,
            student_name=stu_name,
            archetype_id=archetype_id if mode == "simulated" else None,
            material_id=material_store.get(material_id).id,
            twin=twin,
            twin_history=[twin.model_copy(deep=True)],
            sim_student=sim,
            true_history=true_hist,
        )
        self._sessions[sid] = sess
        self._save_sessions()
        return sess

    async def step_turn(
        self,
        session_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
        human_message: str | None = None,
    ) -> TeachingSession:
        sess = self.get(session_id)
        # If previous teacher message attached an unanswered micro-exercise, answer it first for hard-evidence diagnosis
        last_unanswered = next(
            (m for m in reversed(sess.messages[-2:]) if m.role == "teacher" and m.exercise and not m.exercise.student_answer),
            None,
        )
        if sess.mode == "simulated" and last_unanswered is not None and last_unanswered.exercise is not None:
            return await self.submit_micro_exercise(
                session_id,
                last_unanswered.exercise.exercise_id,
                answer=None,
                teacher_llm=teacher_llm,
                student_llm=student_llm,
            )

        if sess.mode == "human":
            stu_msg = (human_message or "").strip()
            if not stu_msg:
                raise ValueError("学生消息不能为空")
        else:
            assert sess.sim_student is not None
            stu_msg = await sess.sim_student.next_utterance(sess.messages, self.ontology, student_llm)

        next_turn = sess.twin.turn + 1
        sess.messages.append(ChatMessage(turn=next_turn, role="student", content=stu_msg))

        # Teacher strictly sees ONLY conversation + material + its own inferred twin
        reply, new_twin, target_kcs, mat_refs, policy_actions = await self.teacher.teach_turn(
            student_message=stu_msg,
            history=sess.messages[:-1],
            twin=sess.twin,
            material_id=sess.material_id,
            llm=teacher_llm,
        )
        sess.twin = new_twin
        sess.twin_history.append(new_twin.model_copy(deep=True))

        # Auto-attach an in-dialogue micro-exercise when pedagogically appropriate
        attached_ex = None
        should_ex, ex_mode = self.exercise_agent.should_auto_trigger(new_twin, sess.messages, policy_actions)
        if should_ex:
            attached_ex = await self.exercise_agent.generate_exercise(
                twin=new_twin, history=sess.messages, llm=teacher_llm, mode=ex_mode
            )
            policy_actions = list(policy_actions) + [f"自动随堂微练习：{attached_ex.purpose}"]

        sess.messages.append(
            ChatMessage(
                turn=next_turn,
                role="teacher",
                content=reply,
                target_kcs=target_kcs,
                twin_update_summary=new_twin.summary,
                material_refs=mat_refs,
                pedagogical_actions=policy_actions,
                exercise=attached_ex,
            )
        )

        # Simulated student independently co-evolves P*_t -> P*_{t+1}
        if sess.sim_student is not None:
            new_true = await sess.sim_student.evolve_after_teacher_reply(
                student_message=stu_msg,
                teacher_reply=reply,
                ontology=self.ontology,
                llm=student_llm,
            )
            sess.true_history.append(new_true.model_copy(deep=True))
        self._save_sessions()
        return sess

    async def step_turn_stream(
        self,
        session_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
        human_message: str | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream one tutoring turn as structured SSE events."""
        sess = self.get(session_id)
        last_unanswered = next(
            (m for m in reversed(sess.messages[-2:]) if m.role == "teacher" and m.exercise and not m.exercise.student_answer),
            None,
        )
        if sess.mode == "simulated" and last_unanswered is not None and last_unanswered.exercise is not None:
            updated = await self.submit_micro_exercise(
                session_id,
                last_unanswered.exercise.exercise_id,
                answer=None,
                teacher_llm=teacher_llm,
                student_llm=student_llm,
            )
            yield {"event": "turn_complete", "turn": updated.twin.turn, "session": updated.to_public_dict()}
            return
        if sess.mode == "human":
            stu_msg = (human_message or "").strip()
            if not stu_msg:
                raise ValueError("学生消息不能为空")
        else:
            assert sess.sim_student is not None
            stu_msg = await sess.sim_student.next_utterance(sess.messages, self.ontology, student_llm)

        next_turn = sess.twin.turn + 1
        stu_chat = ChatMessage(turn=next_turn, role="student", content=stu_msg)
        sess.messages.append(stu_chat)
        yield {"event": "student_message", "turn": next_turn, "message": stu_chat.model_dump()}

        reply = ""
        new_twin = sess.twin
        target_kcs: list[str] = []
        mat_refs: list[str] = []
        policy_actions: list[str] = []

        async for ev_type, payload in self.teacher.teach_turn_stream(
            student_message=stu_msg,
            history=sess.messages[:-1],
            twin=sess.twin,
            material_id=sess.material_id,
            llm=teacher_llm,
        ):
            if ev_type == "token":
                yield {"event": "teacher_token", "turn": next_turn, "delta": payload}
            elif ev_type == "done":
                reply, new_twin, target_kcs, mat_refs, policy_actions = payload

        sess.twin = new_twin
        sess.twin_history.append(new_twin.model_copy(deep=True))

        attached_ex = None
        should_ex, ex_mode = self.exercise_agent.should_auto_trigger(new_twin, sess.messages, policy_actions)
        if should_ex:
            attached_ex = await self.exercise_agent.generate_exercise(
                twin=new_twin, history=sess.messages, llm=teacher_llm, mode=ex_mode
            )
            policy_actions = list(policy_actions) + [f"自动随堂微练习：{attached_ex.purpose}"]

        sess.messages.append(
            ChatMessage(
                turn=next_turn,
                role="teacher",
                content=reply,
                target_kcs=target_kcs,
                twin_update_summary=new_twin.summary,
                material_refs=mat_refs,
                pedagogical_actions=policy_actions,
                exercise=attached_ex,
            )
        )

        if sess.sim_student is not None:
            new_true = await sess.sim_student.evolve_after_teacher_reply(
                student_message=stu_msg,
                teacher_reply=reply,
                ontology=self.ontology,
                llm=student_llm,
            )
            sess.true_history.append(new_true.model_copy(deep=True))

        self._save_sessions()
        yield {"event": "turn_complete", "turn": next_turn, "session": sess.to_public_dict()}

    async def generate_micro_exercise(
        self,
        session_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        mode: Literal["auto", "verify", "probe"] = "auto",
    ) -> TeachingSession:
        sess = self.get(session_id)
        ex = await self.exercise_agent.generate_exercise(
            twin=sess.twin,
            history=sess.messages,
            llm=teacher_llm,
            mode=mode,
        )
        kc_map = self.ontology.kc_map()
        kc_names = "、".join(kc_map[k].name for k in ex.kc_ids if k in kc_map) or "微积分核心概念"
        purpose_text = {
            "verify_taught": f"我们来用 1 道随堂小题验证一下刚讲过的「{kc_names}」：",
            "remediate_misconception": f"针对刚才提到的易错点，做 1 道小变式题检验一下「{kc_names}」：",
            "probe_adjacent": f"顺便用 1 道 10 秒小题摸底一下相邻知识点「{kc_names}」：",
        }[ex.purpose]
        sess.messages.append(
            ChatMessage(
                turn=sess.twin.turn,
                role="teacher",
                content=purpose_text,
                target_kcs=ex.kc_ids,
                pedagogical_actions=[f"出题智能体：{ex.purpose}"],
                exercise=ex,
            )
        )
        self._save_sessions()
        return sess

    async def submit_micro_exercise(
        self,
        session_id: str,
        exercise_id: str,
        *,
        answer: str | None,
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
    ) -> TeachingSession:
        sess = self.get(session_id)
        target_msg = next(
            (m for m in reversed(sess.messages) if m.exercise is not None and m.exercise.exercise_id == exercise_id),
            None,
        )
        if target_msg is None or target_msg.exercise is None:
            raise KeyError(f"Exercise not found: {exercise_id}")
        ex = target_msg.exercise
        if ex.student_answer is not None:
            return sess

        if sess.mode == "simulated" and not (answer or "").strip():
            assert sess.sim_student is not None
            picked = await sess.sim_student.answer_micro_exercise(ex, self.ontology, student_llm)
        else:
            picked = (answer or "").strip().upper()[:1]
            if picked not in {"A", "B", "C", "D"}:
                raise ValueError("请选择 A / B / C / D 选项")

        is_ok = picked == ex.correct_answer.upper()
        triggered: list[str] = []
        if not is_ok and picked in ex.trap_option_map:
            triggered.append(ex.trap_option_map[picked])

        ex.student_answer = picked
        ex.is_correct = is_ok
        ex.triggered_misconception_ids = triggered
        ex.answered_at = utc_now_iso()

        # Hard-evidence Beta-BKT update on cognitive twin
        assert isinstance(self.teacher.estimator, CalculusCognitiveTwinEstimator)
        new_twin = self.teacher.estimator.update_from_exercise(
            sess.twin, self.ontology, ex, is_ok, triggered
        )
        sess.twin = new_twin
        sess.twin_history.append(new_twin.model_copy(deep=True))

        # Append concise student choice + immediate teacher diagnostic feedback
        misc_map = self.ontology.misconception_map()
        stu_turn = new_twin.turn
        sess.messages.append(
            ChatMessage(turn=stu_turn, role="student", content=f"我选 **{picked}**（{ex.options.get(picked, '')}）")
        )
        if is_ok:
            fb = f"答对了！你稳稳选出了 **{ex.correct_answer}**。{ex.explanation}"
        else:
            trap_note = ""
            if triggered and triggered[0] in misc_map:
                m_obj = misc_map[triggered[0]]
                trap_note = f"你选的 **{picked}** 刚好踩中了经典误区「{m_obj.name}」（{m_obj.root_cause}）。"
            fb = f"这道题选 **{picked}** 稍微差了一点，正确答案是 **{ex.correct_answer}**。{trap_note}{ex.explanation}"

        sess.messages.append(
            ChatMessage(
                turn=stu_turn,
                role="teacher",
                content=fb,
                target_kcs=ex.kc_ids,
                twin_update_summary=new_twin.summary,
                pedagogical_actions=["随堂硬证据更新：" + ("答对强化" if is_ok else "陷阱纠偏")],
            )
        )

        # Keep simulated student's true_history aligned with twin_history
        if sess.sim_student is not None:
            new_true = await sess.sim_student.evolve_after_teacher_reply(
                student_message=f"随堂题作答：{picked}（{'正确' if is_ok else '错误'}）",
                teacher_reply=fb,
                ontology=self.ontology,
                llm=student_llm,
            )
            sess.true_history.append(new_true.model_copy(deep=True))

        self._save_sessions()
        return sess

    async def evaluate_session(
        self,
        session_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
        human_answers: dict[str, str] | None = None,
        include_pretest: bool = True,
    ) -> BlindEvalReport:
        sess = self.get(session_id)
        mat = material_store.get(sess.material_id)

        # 1) Teacher predictions based strictly on final P_hat_T (Mode A + Mode B)
        mode_a = predict_exam_mode_a(sess.twin, self.ontology)
        mode_b = await predict_exam_mode_b(sess.twin, self.ontology, teacher_llm)

        # 2) Ground-truth exam
        pretest_score: float | None = None
        profile_align = None
        trajectory = []
        final_true: TrueStudentState | None = None

        if sess.mode == "simulated" and sess.sim_student is not None:
            final_true = sess.sim_student.state.model_copy(deep=True)
            if include_pretest and sess.true_history:
                if sess.pretest_exam is None:
                    p0 = sess.true_history[0]
                    sess.pretest_exam = await run_agent_exam(
                        taker_type="pretest_true_student",
                        state_turn=0,
                        mastery=p0.mastery,
                        misconceptions=p0.misconceptions,
                        ontology=self.ontology,
                        llm=student_llm,
                        purpose="true_student_exam",
                    )
                pretest_score = sess.pretest_exam.total_score
            true_exam = await run_agent_exam(
                taker_type="true_student",
                state_turn=final_true.turn,
                mastery=final_true.mastery,
                misconceptions=final_true.misconceptions,
                ontology=self.ontology,
                llm=student_llm,
                purpose="true_student_exam",
                learned_notes=final_true.learned_notes,
            )
            profile_align = compute_profile_alignment(final_true, sess.twin, self.ontology)
            trajectory = compute_trajectory(sess.true_history, sess.twin_history, self.ontology)
        else:
            answers = human_answers or {}
            items: list[ItemExamResult] = []
            earned, max_pts, ok_cnt = 0.0, 0.0, 0
            for q in self.ontology.exam_questions:
                raw = str(answers.get(q.id, "")).strip()
                ok, method, trig = grade_exam_answer(q, raw)
                pts = q.points if ok else 0.0
                earned += pts
                max_pts += q.points
                ok_cnt += 1 if ok else 0
                items.append(
                    ItemExamResult(
                        question_id=q.id, module=q.module, title=q.title,
                        student_answer=raw or "（未作答）", correct_answer=q.correct_answer,
                        is_correct=ok, points_earned=pts, points_possible=q.points,
                        grading_method=method, triggered_misconception_ids=trig,
                    )
                )
            true_exam = ExamAttempt(
                taker_type="human_student", state_turn=sess.twin.turn,
                total_score=round(earned, 2), max_score=round(max_pts, 2),
                accuracy=round(ok_cnt / max(1, len(items)), 4), items=items,
            )

        score_comp = compute_score_comparison(true_exam, mode_a, mode_b, pretest_score=pretest_score)
        report = BlindEvalReport(
            session_id=sess.session_id,
            student_mode=sess.mode,
            student_name=sess.student_name,
            material_id=mat.id,
            material_name=mat.name,
            final_turn=sess.twin.turn,
            profile_alignment=profile_align,
            score_comparison=score_comp,
            trajectory=trajectory,
            true_exam=true_exam,
            mode_a=mode_a,
            mode_b=mode_b,
            final_true_state=final_true,
            final_inferred_twin=sess.twin.model_copy(deep=True),
        )
        sess.eval_report = report
        self._save_sessions()
        return report

    async def _shared_pretests(
        self, archetype_ids: list[str], student_llm: UnifiedLLMClient
    ) -> dict[str, ExamAttempt]:
        """Compute one shared pretest per student archetype so all systems/materials face the exact same P*_0."""
        sem = asyncio.Semaphore(3)
        out: dict[str, ExamAttempt] = {}

        async def _run_one(arch_id: str) -> None:
            arch = get_archetype(arch_id)
            p0 = arch.initial_state
            async with sem:
                out[arch_id] = await run_agent_exam(
                    taker_type="pretest_true_student",
                    state_turn=0,
                    mastery=p0.mastery,
                    misconceptions=p0.misconceptions,
                    ontology=self.ontology,
                    llm=student_llm,
                    purpose="true_student_exam",
                )

        await asyncio.gather(*(_run_one(aid) for aid in dict.fromkeys(archetype_ids)))
        return out

    async def compare_materials(
        self,
        *,
        material_ids: list[str],
        archetype_ids: list[str],
        turns: int,
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
    ) -> MaterialComparisonReport:
        pretests = await self._shared_pretests(archetype_ids, student_llm)
        sem = asyncio.Semaphore(3)
        safe_turns = max(1, min(30, turns))

        async def _run_pair(mat_id: str, arch_id: str) -> MaterialComparisonEntry:
            mat = material_store.get(mat_id)
            async with sem:
                sess = self.create_session(mode="simulated", archetype_id=arch_id, material_id=mat.id)
                sess.pretest_exam = pretests.get(arch_id)
                for _ in range(safe_turns):
                    await self.step_turn(sess.session_id, teacher_llm=teacher_llm, student_llm=student_llm)
                rep = await self.evaluate_session(
                    sess.session_id, teacher_llm=teacher_llm, student_llm=student_llm, include_pretest=True
                )
            pa = rep.profile_alignment
            sc = rep.score_comparison
            return MaterialComparisonEntry(
                session_id=sess.session_id,
                material_id=mat.id, material_name=mat.name, material_style=mat.style,
                student_archetype_id=arch_id, student_name=sess.student_name, turns=rep.final_turn,
                pretest_score=sc.pretest_score or 0.0, posttest_true_score=sc.true_score,
                learning_gain=sc.learning_gain or 0.0,
                mastery_mae=pa.mastery_mae if pa else 0.0,
                misconception_f1=pa.misconception_f1 if pa else 0.0,
                mode_a_predicted_score=sc.mode_a_predicted_score, mode_a_abs_error=sc.mode_a_abs_error,
                mode_b_predicted_score=sc.mode_b_predicted_score, mode_b_abs_error=sc.mode_b_abs_error,
            )

        tasks = [_run_pair(m_id, a_id) for m_id in material_ids for a_id in archetype_ids]
        entries = list(await asyncio.gather(*tasks))
        summaries = self._build_material_summaries(material_ids, entries)
        report = MaterialComparisonReport(
            run_id=f"cmp_{uuid.uuid4().hex[:8]}",
            turns_per_session=safe_turns,
            entries=entries,
            material_summaries=summaries,
        )
        self._experiments[report.run_id] = report
        self._save_experiments()
        return report

    async def compare_with_deeptutor(
        self,
        *,
        material_id: str,
        archetype_ids: list[str],
        turns: int,
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
    ) -> MaterialComparisonReport:
        """Head-to-head controlled experiment: Our Cognitive-Twin Teacher vs DeepTutor Baseline."""
        mat = material_store.get(material_id)
        pretests = await self._shared_pretests(archetype_ids, student_llm)
        baseline = DeepTutorCalculusBaseline(self.ontology, material_store)
        sem = asyncio.Semaphore(3)
        safe_turns = max(1, min(30, turns))

        async def _run_ours(arch_id: str) -> MaterialComparisonEntry:
            async with sem:
                sess = self.create_session(mode="simulated", archetype_id=arch_id, material_id=mat.id)
                sess.pretest_exam = pretests.get(arch_id)
                for _ in range(safe_turns):
                    await self.step_turn(sess.session_id, teacher_llm=teacher_llm, student_llm=student_llm)
                rep = await self.evaluate_session(
                    sess.session_id, teacher_llm=teacher_llm, student_llm=student_llm, include_pretest=True
                )
            pa, sc = rep.profile_alignment, rep.score_comparison
            return MaterialComparisonEntry(
                session_id=sess.session_id,
                material_id="sys_cognitive_twin",
                material_name=f"本系统·认知孪生教师（{mat.style}）",
                material_style="本系统（认知孪生）",
                student_archetype_id=arch_id, student_name=sess.student_name, turns=rep.final_turn,
                pretest_score=sc.pretest_score or 0.0, posttest_true_score=sc.true_score,
                learning_gain=sc.learning_gain or 0.0,
                mastery_mae=pa.mastery_mae if pa else 0.0,
                misconception_f1=pa.misconception_f1 if pa else 0.0,
                mode_a_predicted_score=sc.mode_a_predicted_score, mode_a_abs_error=sc.mode_a_abs_error,
                mode_b_predicted_score=sc.mode_b_predicted_score, mode_b_abs_error=sc.mode_b_abs_error,
            )

        async def _run_deeptutor(arch_id: str) -> MaterialComparisonEntry:
            async with sem:
                sess = self.create_session(mode="simulated", archetype_id=arch_id, material_id=mat.id)
                sess.twin = baseline.init_twin()
                sess.twin_history = [sess.twin.model_copy(deep=True)]
                sess.pretest_exam = pretests.get(arch_id)
                for _ in range(safe_turns):
                    assert sess.sim_student is not None
                    stu_msg = await sess.sim_student.next_utterance(sess.messages, self.ontology, student_llm)
                    next_turn = sess.twin.turn + 1
                    sess.messages.append(ChatMessage(turn=next_turn, role="student", content=stu_msg))
                    reply, new_twin, target_kcs, mat_refs, actions = await baseline.teach_turn(
                        session_id=sess.session_id,
                        student_message=stu_msg,
                        history=sess.messages[:-1],
                        twin=sess.twin,
                        material_id=mat.id,
                        llm=teacher_llm,
                    )
                    sess.twin = new_twin
                    sess.twin_history.append(new_twin.model_copy(deep=True))
                    sess.messages.append(
                        ChatMessage(
                            turn=next_turn, role="teacher", content=reply,
                            target_kcs=target_kcs, twin_update_summary=new_twin.summary,
                            material_refs=mat_refs, pedagogical_actions=actions,
                        )
                    )
                    new_true = await sess.sim_student.evolve_after_teacher_reply(
                        student_message=stu_msg, teacher_reply=reply, ontology=self.ontology, llm=student_llm
                    )
                    sess.true_history.append(new_true.model_copy(deep=True))
                self._save_sessions()
                rep = await self.evaluate_session(
                    sess.session_id, teacher_llm=teacher_llm, student_llm=student_llm, include_pretest=True
                )
            pa, sc = rep.profile_alignment, rep.score_comparison
            return MaterialComparisonEntry(
                session_id=sess.session_id,
                material_id="sys_deeptutor",
                material_name=f"DeepTutor 基线（{mat.style}）",
                material_style="DeepTutor 基线",
                student_archetype_id=arch_id, student_name=sess.student_name, turns=rep.final_turn,
                pretest_score=sc.pretest_score or 0.0, posttest_true_score=sc.true_score,
                learning_gain=sc.learning_gain or 0.0,
                mastery_mae=pa.mastery_mae if pa else 0.0,
                misconception_f1=pa.misconception_f1 if pa else 0.0,
                mode_a_predicted_score=sc.mode_a_predicted_score, mode_a_abs_error=sc.mode_a_abs_error,
                mode_b_predicted_score=sc.mode_b_predicted_score, mode_b_abs_error=sc.mode_b_abs_error,
            )

        ours_entries = list(await asyncio.gather(*(_run_ours(a) for a in archetype_ids)))
        dt_entries = list(await asyncio.gather(*(_run_deeptutor(a) for a in archetype_ids)))
        entries = ours_entries + dt_entries
        summaries = self._build_material_summaries(["sys_cognitive_twin", "sys_deeptutor"], entries)
        report = MaterialComparisonReport(
            run_id=f"pk_dt_{uuid.uuid4().hex[:8]}",
            turns_per_session=safe_turns,
            entries=entries,
            material_summaries=summaries,
            note=f"头对头对照实验（同教材：{mat.name}，同模型，同 20 题盲测卷）：本系统（三段式 POMDP 认知孪生）vs DeepTutor 基线（Plain RAG + 自由文本 Trace Memory）。",
        )
        self._experiments[report.run_id] = report
        self._save_experiments()
        return report

    async def run_ablation_experiment(
        self,
        *,
        material_id: str,
        archetype_ids: list[str],
        turns: int,
        variants: list[str],
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
        focus_module: str | None = None,
    ) -> MaterialComparisonReport:
        """Controlled ablation & baseline study: probing modes, DAG/post-teach ablations, Direct-LLM & LOSO calibration."""
        mat = material_store.get(material_id)
        pretests = await self._shared_pretests(archetype_ids, student_llm)
        sem = asyncio.Semaphore(3)
        safe_turns = max(1, min(30, turns))

        variant_specs: dict[str, tuple[str, str, EstimatorConfig, Literal["evi", "prompt_only", "none"], bool]] = {
            "full_evi": (
                "完整版（EVI主动探测+DAG+课后转移）",
                "完整版(EVI)",
                EstimatorConfig(True, True, True),
                "evi",
                False,
            ),
            "with_micro_ex": (
                "对话内嵌微练习闭环（自动出题+硬证据）",
                "内嵌微练习闭环",
                EstimatorConfig(True, True, True),
                "evi",
                True,
            ),
            "prompt_probe": (
                "纯Prompt关联探测（对照EVI）",
                "纯Prompt探测",
                EstimatorConfig(True, True, True),
                "prompt_only",
                False,
            ),
            "no_probe": (
                "无主动探测（纯被动回答）",
                "无主动探测",
                EstimatorConfig(True, True, True),
                "none",
                False,
            ),
            "no_dag": (
                "消融：去先修DAG传播",
                "去DAG传播",
                EstimatorConfig(False, True, True),
                "evi",
                False,
            ),
            "no_post_teach": (
                "消融：去课后乐观加分",
                "去课后加分",
                EstimatorConfig(True, True, False),
                "evi",
                False,
            ),
        }
        chosen = [v for v in variants if v in variant_specs] or ["full_evi", "with_micro_ex", "prompt_probe", "no_dag"]

        eval_samples: list[tuple[CognitiveTwinState, ExamAttempt]] = []
        # variant_id -> turn -> list of (mae, score_err)
        curve_buckets: dict[str, dict[int, list[tuple[float, float]]]] = {v: {} for v in chosen}

        async def _run_variant_student(var_id: str, arch_id: str) -> MaterialComparisonEntry:
            label_full, label_short, est_cfg, p_mode, use_micro_ex = variant_specs[var_id]
            est_inst = CalculusCognitiveTwinEstimator(est_cfg)
            teacher = CalculusTeacherAgent(
                self.ontology,
                material_store,
                estimator=est_inst,
                probing_mode=p_mode,
            )
            async with sem:
                sess = self.create_session(mode="simulated", archetype_id=arch_id, material_id=mat.id)
                sess.twin = teacher.init_twin()
                sess.twin_history = [sess.twin.model_copy(deep=True)]
                sess.pretest_exam = pretests.get(arch_id)

                for _ in range(safe_turns):
                    assert sess.sim_student is not None
                    # If previous turn attached an unanswered micro-exercise, answer & update with hard evidence
                    last_ex_msg = next(
                        (m for m in reversed(sess.messages[-2:]) if m.role == "teacher" and m.exercise and not m.exercise.student_answer),
                        None,
                    )
                    if use_micro_ex and last_ex_msg is not None and last_ex_msg.exercise is not None:
                        ex = last_ex_msg.exercise
                        picked = await sess.sim_student.answer_micro_exercise(ex, self.ontology, student_llm)
                        is_ok = picked == ex.correct_answer.upper()
                        trig = [ex.trap_option_map[picked]] if (not is_ok and picked in ex.trap_option_map) else []
                        ex.student_answer, ex.is_correct, ex.triggered_misconception_ids = picked, is_ok, trig
                        new_twin = est_inst.update_from_exercise(sess.twin, self.ontology, ex, is_ok, trig)
                        sess.twin = new_twin
                        sess.twin_history.append(new_twin.model_copy(deep=True))
                        fb = f"{'答对了' if is_ok else f'选错了，正确答案是 {ex.correct_answer}'}。{ex.explanation}"
                        sess.messages.append(ChatMessage(turn=new_twin.turn, role="student", content=f"随堂题我选 {picked}"))
                        sess.messages.append(ChatMessage(turn=new_twin.turn, role="teacher", content=fb, target_kcs=ex.kc_ids))
                        new_true = await sess.sim_student.evolve_after_teacher_reply(
                            student_message=f"随堂题作答：{picked}", teacher_reply=fb, ontology=self.ontology, llm=student_llm
                        )
                        sess.true_history.append(new_true.model_copy(deep=True))
                        continue

                    stu_msg = await sess.sim_student.next_utterance(
                        sess.messages, self.ontology, student_llm, focus_module=focus_module
                    )
                    next_turn = sess.twin.turn + 1
                    sess.messages.append(ChatMessage(turn=next_turn, role="student", content=stu_msg))
                    reply, new_twin, target_kcs, mat_refs, actions = await teacher.teach_turn(
                        student_message=stu_msg,
                        history=sess.messages[:-1],
                        twin=sess.twin,
                        material_id=mat.id,
                        llm=teacher_llm,
                    )
                    sess.twin = new_twin
                    sess.twin_history.append(new_twin.model_copy(deep=True))
                    attached_ex = None
                    if use_micro_ex:
                        should_ex, ex_mode = self.exercise_agent.should_auto_trigger(new_twin, sess.messages, actions)
                        if should_ex:
                            attached_ex = await self.exercise_agent.generate_exercise(
                                twin=new_twin, history=sess.messages, llm=teacher_llm, mode=ex_mode
                            )
                    sess.messages.append(
                        ChatMessage(
                            turn=next_turn,
                            role="teacher",
                            content=reply,
                            target_kcs=target_kcs,
                            twin_update_summary=new_twin.summary,
                            material_refs=mat_refs,
                            pedagogical_actions=actions,
                            exercise=attached_ex,
                        )
                    )
                    new_true = await sess.sim_student.evolve_after_teacher_reply(
                        student_message=stu_msg,
                        teacher_reply=reply,
                        ontology=self.ontology,
                        llm=student_llm,
                    )
                    sess.true_history.append(new_true.model_copy(deep=True))

                self._save_sessions()
                rep = await self.evaluate_session(
                    sess.session_id,
                    teacher_llm=teacher_llm,
                    student_llm=student_llm,
                    include_pretest=True,
                )
                direct_pred = await predict_exam_direct_llm(sess.messages, self.ontology, teacher_llm)

            eval_samples.append((sess.twin.model_copy(deep=True), rep.true_exam))

            # Record per-turn convergence points (MAE & Mode A score error vs true-state reference)
            n_pts = min(len(sess.true_history), len(sess.twin_history))
            kc_ids = [k.id for k in self.ontology.kcs]
            for t_idx in range(n_pts):
                ts = sess.true_history[t_idx]
                tw = sess.twin_history[t_idx]
                mae_t = sum(abs(ts.mastery.get(k, 0.5) - tw.mastery.get(k, 0.5)) for k in kc_ids) / max(1, len(kc_ids))
                ref_twin = CognitiveTwinState(
                    turn=ts.turn,
                    mastery=dict(ts.mastery),
                    uncertainty={k: 0.05 for k in kc_ids},
                )
                ref_score = predict_exam_mode_a(ref_twin, self.ontology).predicted_score
                pred_score = predict_exam_mode_a(tw, self.ontology).predicted_score
                curve_buckets[var_id].setdefault(t_idx, []).append((mae_t, abs(pred_score - ref_score)))

            pa, sc = rep.profile_alignment, rep.score_comparison
            direct_err = round(abs(direct_pred.predicted_score - sc.true_score), 2)
            return MaterialComparisonEntry(
                session_id=sess.session_id,
                material_id=f"abl_{var_id}",
                material_name=label_full,
                material_style=label_short,
                student_archetype_id=arch_id,
                student_name=sess.student_name,
                turns=rep.final_turn,
                pretest_score=sc.pretest_score or 0.0,
                posttest_true_score=sc.true_score,
                learning_gain=sc.learning_gain or 0.0,
                mastery_mae=pa.mastery_mae if pa else 0.0,
                misconception_f1=pa.misconception_f1 if pa else 0.0,
                mode_a_predicted_score=sc.mode_a_predicted_score,
                mode_a_abs_error=sc.mode_a_abs_error,
                mode_b_predicted_score=sc.mode_b_predicted_score,
                mode_b_abs_error=sc.mode_b_abs_error,
                direct_llm_predicted_score=direct_pred.predicted_score,
                direct_llm_abs_error=direct_err,
            )

        tasks = [_run_variant_student(v, a) for v in chosen for a in archetype_ids]
        entries = list(await asyncio.gather(*tasks))
        var_mat_ids = [f"abl_{v}" for v in chosen]
        summaries = self._build_material_summaries(var_mat_ids, entries)

        # Build unified per-turn convergence curve rows for Recharts
        convergence: list[dict[str, Any]] = []
        for t_idx in range(safe_turns + 1):
            row: dict[str, Any] = {"turn": t_idx}
            for v in chosen:
                pts = curve_buckets[v].get(t_idx) or []
                if pts:
                    short_name = variant_specs[v][1]
                    row[f"{short_name}_mae"] = round(sum(p[0] for p in pts) / len(pts), 4)
                    row[f"{short_name}_score_err"] = round(sum(p[1] for p in pts) / len(pts), 2)
            convergence.append(row)

        cal_summary = run_loso_calibration(eval_samples, self.ontology)
        focus_tag = f"｜局部主题压力测试：聚焦「{focus_module}」" if focus_module else "｜全书自然对话"
        report = MaterialComparisonReport(
            run_id=f"abl_{uuid.uuid4().hex[:8]}",
            turns_per_session=safe_turns,
            entries=entries,
            material_summaries=summaries,
            convergence_curves=convergence,
            calibration_summary=cal_summary,
            note=f"消融与预测基线对照实验（教材：{mat.name}{focus_tag}，共 {len(chosen)} 组变体 × {len(archetype_ids)} 名学生 × {safe_turns} 轮；同步评测纯 LLM 直猜基线与 LOSO 数据校准）。",
        )
        self._experiments[report.run_id] = report
        self._save_experiments()
        return report

    def _build_material_summaries(
        self, material_ids: list[str], entries: list[MaterialComparisonEntry]
    ) -> list[dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        for mat_id in material_ids:
            sub = [e for e in entries if e.material_id == mat_id]
            if not sub:
                continue
            n = len(sub)
            summaries.append(
                {
                    "material_id": mat_id,
                    "material_name": sub[0].material_name,
                    "material_style": sub[0].material_style,
                    "avg_learning_gain": round(sum(e.learning_gain for e in sub) / n, 2),
                    "avg_posttest_score": round(sum(e.posttest_true_score for e in sub) / n, 2),
                    "avg_mastery_mae": round(sum(e.mastery_mae for e in sub) / n, 4),
                    "avg_misconception_f1": round(sum(e.misconception_f1 for e in sub) / n, 4),
                    "avg_mode_a_error": round(sum(e.mode_a_abs_error for e in sub) / n, 2),
                    "avg_mode_b_error": round(sum(e.mode_b_abs_error for e in sub) / n, 2),
                    "avg_direct_llm_error": round(sum(e.direct_llm_abs_error for e in sub) / n, 2),
                }
            )
        return summaries

    def _save_experiments(self) -> None:
        try:
            EXPERIMENTS_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
            items = [r.model_dump() for r in self._experiments.values()][-30:]
            EXPERIMENTS_STORE_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    def _load_experiments(self) -> None:
        if not EXPERIMENTS_STORE_PATH.exists():
            return
        try:
            items = json.loads(EXPERIMENTS_STORE_PATH.read_text(encoding="utf-8"))
            for raw in items:
                rep = MaterialComparisonReport.model_validate(raw)
                self._experiments[rep.run_id] = rep
        except Exception:
            pass

    def _bootstrap_legacy_experiments_if_empty(self) -> None:
        """One-time recovery of past compare_materials batches saved only in sessions.json."""
        if EXPERIMENTS_STORE_PATH.exists() or self._experiments:
            return
        sim_sessions = [
            s for s in self._sessions.values()
            if s.mode == "simulated" and s.twin.turn >= 2 and s.true_history and s.archetype_id
        ]
        if len(sim_sessions) < 2:
            return
        sim_sessions.sort(key=lambda s: s.created_at)

        def _ts(iso: str) -> float:
            try:
                return datetime.fromisoformat(iso.replace("Z", "+00:00")).timestamp()
            except Exception:
                return 0.0

        batches: list[list[TeachingSession]] = []
        cur: list[TeachingSession] = []
        for s in sim_sessions:
            if not cur:
                cur = [s]
            elif abs(_ts(s.created_at) - _ts(cur[-1].created_at)) <= 1200 and s.twin.turn == cur[0].twin.turn:
                cur.append(s)
            else:
                batches.append(cur)
                cur = [s]
        if cur:
            batches.append(cur)

        recovered = False
        for batch in batches:
            mat_ids = list(dict.fromkeys(s.material_id for s in batch))
            stu_ids = list(dict.fromkeys(s.archetype_id for s in batch if s.archetype_id))
            if len(mat_ids) < 2 or len(batch) < 3:
                continue
            entries: list[MaterialComparisonEntry] = []
            for s in batch:
                mat = material_store.get(s.material_id)
                p0 = s.true_history[0]
                pt = s.true_history[-1]
                pa = compute_profile_alignment(pt, s.twin, self.ontology)
                mode_a = predict_exam_mode_a(s.twin, self.ontology)
                pre_twin = CognitiveTwinState(
                    turn=0,
                    mastery=dict(p0.mastery),
                    uncertainty={k: 0.05 for k in p0.mastery},
                    misconception_probs={m.id: (0.85 if m.id in p0.misconceptions else 0.05) for m in self.ontology.misconceptions},
                )
                post_twin = CognitiveTwinState(
                    turn=pt.turn,
                    mastery=dict(pt.mastery),
                    uncertainty={k: 0.05 for k in pt.mastery},
                    misconception_probs={m.id: (0.85 if m.id in pt.misconceptions else 0.05) for m in self.ontology.misconceptions},
                )
                pre_exp = predict_exam_mode_a(pre_twin, self.ontology).predicted_score
                post_exp = predict_exam_mode_a(post_twin, self.ontology).predicted_score
                err_a = round(abs(mode_a.predicted_score - post_exp), 2)
                entries.append(
                    MaterialComparisonEntry(
                        session_id=s.session_id,
                        material_id=mat.id, material_name=mat.name, material_style=mat.style,
                        student_archetype_id=s.archetype_id or "", student_name=s.student_name,
                        turns=s.twin.turn,
                        pretest_score=round(pre_exp, 2),
                        posttest_true_score=round(post_exp, 2),
                        learning_gain=round(post_exp - pre_exp, 2),
                        mastery_mae=pa.mastery_mae,
                        misconception_f1=pa.misconception_f1,
                        mode_a_predicted_score=mode_a.predicted_score,
                        mode_a_abs_error=err_a,
                        mode_b_predicted_score=0.0,
                        mode_b_abs_error=0.0,
                    )
                )
            run_id = f"cmp_hist_{batch[0].session_id[-6:]}"
            rep = MaterialComparisonReport(
                run_id=run_id,
                turns_per_session=batch[0].twin.turn,
                entries=entries,
                material_summaries=self._build_material_summaries(mat_ids, entries),
                note="由历史会话自动恢复：画像 MAE/F1 与方式 A 预测为精确重算；前/后测分为基于真实状态 P*_0/P*_T 的解析期望参考分（该次运行时未持久化方式 B 答卷）。",
                created_at=batch[0].created_at,
            )
            self._experiments[rep.run_id] = rep
            recovered = True
        if recovered:
            self._save_experiments()

    def list_experiments(self) -> list[dict[str, Any]]:
        reports = sorted(self._experiments.values(), key=lambda r: r.created_at, reverse=True)
        out: list[dict[str, Any]] = []
        for r in reports:
            mats = list(dict.fromkeys(e.material_name for e in r.entries))
            stus = list(dict.fromkeys(e.student_name for e in r.entries))
            out.append(
                {
                    "run_id": r.run_id,
                    "created_at": r.created_at,
                    "turns_per_session": r.turns_per_session,
                    "material_count": len(mats),
                    "student_count": len(stus),
                    "entry_count": len(r.entries),
                    "materials": mats,
                    "students": stus,
                    "note": r.note,
                }
            )
        return out

    def get_experiment(self, run_id: str) -> MaterialComparisonReport:
        if run_id not in self._experiments:
            raise KeyError(f"Unknown experiment: {run_id}")
        return self._experiments[run_id]

    def delete_experiment(self, run_id: str) -> None:
        if run_id not in self._experiments:
            raise KeyError(f"Unknown experiment: {run_id}")
        del self._experiments[run_id]
        self._save_experiments()

    async def reevaluate_experiment(
        self,
        run_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        student_llm: UnifiedLLMClient,
    ) -> MaterialComparisonReport:
        """Re-run full blind evaluation (Mode A + Mode B + true pre/post exam) for saved sessions."""
        old = self.get_experiment(run_id)
        sem = asyncio.Semaphore(3)

        async def _eval_entry(entry: MaterialComparisonEntry) -> MaterialComparisonEntry:
            if not entry.session_id or entry.session_id not in self._sessions:
                return entry
            async with sem:
                rep = await self.evaluate_session(
                    entry.session_id,
                    teacher_llm=teacher_llm,
                    student_llm=student_llm,
                    include_pretest=True,
                )
            pa = rep.profile_alignment
            sc = rep.score_comparison
            return MaterialComparisonEntry(
                session_id=entry.session_id,
                material_id=entry.material_id,
                material_name=entry.material_name,
                material_style=entry.material_style,
                student_archetype_id=entry.student_archetype_id,
                student_name=entry.student_name,
                turns=rep.final_turn,
                pretest_score=sc.pretest_score or 0.0,
                posttest_true_score=sc.true_score,
                learning_gain=sc.learning_gain or 0.0,
                mastery_mae=pa.mastery_mae if pa else entry.mastery_mae,
                misconception_f1=pa.misconception_f1 if pa else entry.misconception_f1,
                mode_a_predicted_score=sc.mode_a_predicted_score,
                mode_a_abs_error=sc.mode_a_abs_error,
                mode_b_predicted_score=sc.mode_b_predicted_score,
                mode_b_abs_error=sc.mode_b_abs_error,
            )

        new_entries = list(await asyncio.gather(*(_eval_entry(e) for e in old.entries)))
        mat_ids = list(dict.fromkeys(e.material_id for e in new_entries))
        updated = MaterialComparisonReport(
            run_id=old.run_id,
            turns_per_session=old.turns_per_session,
            entries=new_entries,
            material_summaries=self._build_material_summaries(mat_ids, new_entries),
            note="",
            created_at=old.created_at,
        )
        self._experiments[updated.run_id] = updated
        self._save_experiments()
        return updated


session_manager = SessionManager()
