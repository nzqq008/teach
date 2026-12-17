from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, AsyncIterator, Literal

from app.agents.exercise_agent import MicroExerciseAgent
from app.agents.teacher_agent import CalculusTeacherAgent, _reply_ends_with_question
from app.curriculum.materials import material_store
from app.curriculum.models import (
    ChatMessage,
    CognitiveTwinState,
    utc_now_iso,
)
from app.curriculum.ontology import get_calculus_ontology
from app.llm.client import UnifiedLLMClient
from app.memory.cognitive_model import CalculusCognitiveTwinEstimator
from app.memory.compactor import SessionCompactor, estimate_messages_tokens
from app.memory.sqlite_store import SQLiteSessionStore

DATA_DIR = Path(__file__).resolve().parents[2] / "data"
SESSIONS_STORE_PATH = DATA_DIR / "sessions.json"
SESSIONS_DB_PATH = DATA_DIR / "apextutor.db"


@dataclass
class TeachingSession:
    session_id: str
    student_name: str
    material_id: str
    twin: CognitiveTwinState
    title: str = ""
    twin_history: list[CognitiveTwinState] = field(default_factory=list)
    messages: list[ChatMessage] = field(default_factory=list)
    compacted_summary: str = ""
    compacted_up_to: int = 0
    created_at: str = field(default_factory=utc_now_iso)

    def resolved_title(self) -> str:
        if self.title.strip():
            return self.title.strip()
        first_stu = next((m.content.strip() for m in self.messages if m.role == "student" and m.content.strip()), "")
        if first_stu:
            return first_stu[:28] + ("…" if len(first_stu) > 28 else "")
        return "新微积分对话"

    def to_public_dict(self) -> dict[str, Any]:
        mat = material_store.get(self.material_id)
        msgs_pub: list[dict[str, Any]] = []
        for m in self.messages:
            md = m.model_dump()
            if md.get("exercise") and not md["exercise"].get("student_answer"):
                md["exercise"]["correct_answer"] = ""
                md["exercise"]["expected_expr"] = ""
                md["exercise"]["trap_expr_map"] = []
                md["exercise"]["explanation"] = ""
            msgs_pub.append(md)
        start = max(0, min(self.compacted_up_to, len(self.messages)))
        return {
            "session_id": self.session_id,
            "title": self.resolved_title(),
            "mode": "human",
            "student_name": self.student_name,
            "material_id": self.material_id,
            "material_name": mat.name,
            "turn": self.twin.turn,
            "messages": msgs_pub,
            "twin": self.twin.model_dump(),
            "compacted_up_to": self.compacted_up_to,
            "active_context_tokens": estimate_messages_tokens(self.messages[start:]),
            "created_at": self.created_at,
        }


class SessionManager:
    """Manages human calculus learning sessions with SQLite persistence & cross-session continuity."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.ontology = get_calculus_ontology()
        self.teacher = CalculusTeacherAgent(self.ontology, material_store)
        self.exercise_agent = MicroExerciseAgent(self.ontology)
        self.compactor = SessionCompactor()
        self.store = SQLiteSessionStore(db_path or SESSIONS_DB_PATH)
        self.store.migrate_from_json(SESSIONS_STORE_PATH)
        self._sessions: dict[str, TeachingSession] = {}
        self._load_sessions()

    def _persist_session(self, s: TeachingSession) -> None:
        self.store.upsert(
            {
                "session_id": s.session_id,
                "title": s.title,
                "student_name": s.student_name,
                "material_id": s.material_id,
                "twin": s.twin.model_dump(mode="json"),
                "twin_history": [t.model_dump(mode="json") for t in s.twin_history[-20:]],
                "messages": [m.model_dump(mode="json") for m in s.messages],
                "compacted_summary": s.compacted_summary,
                "compacted_up_to": s.compacted_up_to,
                "created_at": s.created_at,
                "updated_at": utc_now_iso(),
            }
        )

    def _load_sessions(self) -> None:
        for raw in self.store.load_all(limit=80):
            try:
                sess = TeachingSession(
                    session_id=raw["session_id"],
                    title=str(raw.get("title") or ""),
                    student_name=raw.get("student_name") or "学习者",
                    material_id=raw.get("material_id") or "mat_tongji_structured",
                    twin=CognitiveTwinState.model_validate(raw["twin"]),
                    twin_history=[CognitiveTwinState.model_validate(t) for t in raw.get("twin_history") or []],
                    messages=[ChatMessage.model_validate(m) for m in raw.get("messages") or []],
                    compacted_summary=str(raw.get("compacted_summary") or ""),
                    compacted_up_to=int(raw.get("compacted_up_to") or 0),
                    created_at=raw.get("created_at") or utc_now_iso(),
                )
                self._sessions[sess.session_id] = sess
            except Exception:
                continue

    def rename_session(self, session_id: str, title: str) -> TeachingSession:
        sess = self.get(session_id)
        cleaned = title.strip()[:80]
        if not cleaned:
            raise ValueError("会话名称不能为空")
        sess.title = cleaned
        self.store.rename(session_id, cleaned)
        return sess

    def delete_session(self, session_id: str) -> None:
        if session_id not in self._sessions:
            raise KeyError(f"Session not found: {session_id}")
        del self._sessions[session_id]
        self.store.delete(session_id)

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
        human_name: str = "学习者",
        material_id: str = "mat_tongji_structured",
    ) -> TeachingSession:
        sid = f"sess_{uuid.uuid4().hex[:8]}"
        stu_name = human_name.strip() or "学习者"
        twin = self.teacher.init_twin()

        # Silently inherit long-term cognitive ledger from this learner's latest session
        prev_human = sorted(
            (
                s
                for s in self._sessions.values()
                if s.student_name == stu_name and len(s.twin.observed_kcs) > 0
            ),
            key=lambda s: s.created_at,
            reverse=True,
        )
        if prev_human:
            inherited = prev_human[0].twin.model_copy(deep=True)
            inherited.turn = 0
            inherited.last_turn_deltas = []
            for kc in self.ontology.kcs:
                inherited.kc_evidence_ledger.setdefault(kc.id, twin.kc_evidence_ledger[kc.id])
            for m in self.ontology.misconceptions:
                inherited.misconceptions.setdefault(m.id, twin.misconceptions[m.id])
            inherited.summary = "已自动延续你之前的学习记录，可以直接发新问题，或继续巩固待独立验证的知识点。"
            twin = inherited

        sess = TeachingSession(
            session_id=sid,
            student_name=stu_name,
            material_id=material_store.get(material_id).id,
            twin=twin,
            twin_history=[twin.model_copy(deep=True)],
        )
        self._sessions[sid] = sess
        self._persist_session(sess)
        return sess

    async def _resolve_attached_probe(
        self,
        *,
        probe_request: dict[str, Any] | None,
        new_twin: CognitiveTwinState,
        messages: list[ChatMessage],
        teacher_llm: UnifiedLLMClient,
        latest_teacher_reply: str = "",
    ) -> tuple[Any, bool]:
        """Attach a diagnostic probe card when TeacherAgent autonomously hands off,
        or as a lightweight anti-illusion safety net ONLY if TeacherAgent didn't already ask a question.

        Returns: (exercise_or_none, used_fallback_bridge)
        """
        if probe_request is not None:
            ex = await self.exercise_agent.generate_exercise(
                twin=new_twin,
                history=messages,
                llm=teacher_llm,
                mode=probe_request.get("mode", "verify"),
                question_type=probe_request.get("question_type", "auto"),
                preferred_kc_id=probe_request.get("kc_id"),
                preferred_misconception_id=probe_request.get("misconception_id"),
                latest_teacher_reply=latest_teacher_reply,
                teacher_focus=probe_request.get("focus") or "",
            )
            return ex, False
        if _reply_ends_with_question(latest_teacher_reply):
            return None, False
        should_fb, fb_mode = self.exercise_agent.should_fallback_trigger(new_twin, messages)
        if should_fb:
            ex = await self.exercise_agent.generate_exercise(
                twin=new_twin,
                history=messages,
                llm=teacher_llm,
                mode=fb_mode,
                latest_teacher_reply=latest_teacher_reply,
            )
            return ex, True
        return None, False

    async def _maybe_compact(self, sess: TeachingSession, llm: UnifiedLLMClient, *, force: bool = False) -> bool:
        """Auto-compact earlier messages when active working window exceeds token budget."""
        new_summary, new_idx, did = await self.compactor.compact(
            messages=sess.messages,
            existing_summary=sess.compacted_summary,
            compacted_up_to=sess.compacted_up_to,
            llm=llm,
            force=force,
        )
        if did:
            sess.compacted_summary = new_summary
            sess.compacted_up_to = new_idx
        return did

    async def compact_session(
        self,
        session_id: str,
        *,
        fast_llm: UnifiedLLMClient,
        force: bool = True,
    ) -> dict[str, Any]:
        sess = self.get(session_id)
        did = await self._maybe_compact(sess, fast_llm, force=force)
        if did:
            self._persist_session(sess)
        return {
            "compacted": did,
            "compacted_up_to": sess.compacted_up_to,
            "active_context_tokens": self.compactor.active_tokens(sess.messages, sess.compacted_up_to),
            "summary_preview": sess.compacted_summary[:300],
        }

    async def step_turn(
        self,
        session_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        human_message: str,
        fast_llm: UnifiedLLMClient | None = None,
    ) -> TeachingSession:
        sess = self.get(session_id)
        stu_msg = human_message.strip()
        if not stu_msg:
            raise ValueError("学生消息不能为空")

        next_turn = sess.twin.turn + 1
        sess.messages.append(ChatMessage(turn=next_turn, role="student", content=stu_msg))

        reply, new_twin, target_kcs, mat_refs, policy_actions, probe_request = await self.teacher.teach_turn(
            student_message=stu_msg,
            history=sess.messages[:-1],
            twin=sess.twin,
            material_id=sess.material_id,
            llm=teacher_llm,
            fast_llm=fast_llm,
            compacted_summary=sess.compacted_summary,
            compacted_up_to=sess.compacted_up_to,
        )
        sess.twin = new_twin
        sess.twin_history.append(new_twin.model_copy(deep=True))

        attached_ex, used_bridge = await self._resolve_attached_probe(
            probe_request=probe_request,
            new_twin=new_twin,
            messages=sess.messages,
            teacher_llm=teacher_llm,
            latest_teacher_reply=reply,
        )
        if attached_ex is not None:
            if used_bridge:
                reply = reply.rstrip() + "\n\n趁热打铁，不给提示，用下面这道小题独立验一下："
            policy_actions = list(policy_actions) + [f"随堂检验：{attached_ex.purpose}"]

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
        await self._maybe_compact(sess, fast_llm or teacher_llm)
        self._persist_session(sess)
        return sess

    async def step_turn_stream(
        self,
        session_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        human_message: str,
        fast_llm: UnifiedLLMClient | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """Stream one tutoring turn as structured SSE events."""
        sess = self.get(session_id)
        stu_msg = human_message.strip()
        if not stu_msg:
            raise ValueError("学生消息不能为空")

        next_turn = sess.twin.turn + 1
        stu_chat = ChatMessage(turn=next_turn, role="student", content=stu_msg)
        sess.messages.append(stu_chat)
        yield {"event": "student_message", "turn": next_turn, "message": stu_chat.model_dump()}

        reply = ""
        new_twin = sess.twin
        target_kcs: list[str] = []
        mat_refs: list[str] = []
        policy_actions: list[str] = []
        probe_request: dict[str, Any] | None = None

        async for ev_type, payload in self.teacher.teach_turn_stream(
            student_message=stu_msg,
            history=sess.messages[:-1],
            twin=sess.twin,
            material_id=sess.material_id,
            llm=teacher_llm,
            fast_llm=fast_llm,
            compacted_summary=sess.compacted_summary,
            compacted_up_to=sess.compacted_up_to,
        ):
            if ev_type == "token":
                yield {"event": "teacher_token", "turn": next_turn, "delta": payload}
            elif ev_type == "done":
                reply, new_twin, target_kcs, mat_refs, policy_actions, probe_request = payload

        sess.twin = new_twin
        sess.twin_history.append(new_twin.model_copy(deep=True))

        will_probe = probe_request is not None or (
            not _reply_ends_with_question(reply)
            and self.exercise_agent.should_fallback_trigger(new_twin, sess.messages)[0]
        )
        if will_probe:
            yield {"event": "status", "phase": "preparing_probe", "turn": next_turn}

        attached_ex, used_bridge = await self._resolve_attached_probe(
            probe_request=probe_request,
            new_twin=new_twin,
            messages=sess.messages,
            teacher_llm=teacher_llm,
            latest_teacher_reply=reply,
        )
        if attached_ex is not None:
            if used_bridge:
                bridge = "\n\n趁热打铁，不给提示，用下面这道小题独立验一下："
                reply = reply.rstrip() + bridge
                yield {"event": "teacher_token", "turn": next_turn, "delta": bridge}
            policy_actions = list(policy_actions) + [f"随堂检验：{attached_ex.purpose}"]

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
        await self._maybe_compact(sess, fast_llm or teacher_llm)
        self._persist_session(sess)
        yield {"event": "turn_complete", "turn": next_turn, "session": sess.to_public_dict()}

    async def generate_micro_exercise(
        self,
        session_id: str,
        *,
        teacher_llm: UnifiedLLMClient,
        mode: Literal["auto", "verify", "probe"] = "auto",
        question_type: Literal["auto", "choice", "symbolic"] = "auto",
    ) -> TeachingSession:
        sess = self.get(session_id)
        ex = await self.exercise_agent.generate_exercise(
            twin=sess.twin,
            history=sess.messages,
            llm=teacher_llm,
            mode=mode,
            question_type=question_type,
        )
        kc_map = self.ontology.kc_map()
        kc_names = "、".join(kc_map[k].name for k in ex.kc_ids if k in kc_map) or "微积分核心概念"
        mode_hint = "无提示表达式探针" if ex.question_type == "symbolic" else "随堂诊断探针"
        purpose_text = {
            "verify_taught": f"我们来用 1 道{mode_hint}验证一下刚讲过的「{kc_names}」：",
            "remediate_misconception": f"针对刚才提到的易错点，做 1 道{mode_hint}检验一下「{kc_names}」：",
            "probe_adjacent": f"顺便用 1 道{mode_hint}摸底一下相邻知识点「{kc_names}」：",
        }[ex.purpose]
        sess.messages.append(
            ChatMessage(
                turn=sess.twin.turn,
                role="teacher",
                content=purpose_text,
                target_kcs=ex.kc_ids,
                pedagogical_actions=[f"随堂检验：{ex.purpose}"],
                exercise=ex,
            )
        )
        self._persist_session(sess)
        return sess

    def _grade_and_record_exercise(
        self,
        sess: TeachingSession,
        exercise_id: str,
        answer: str,
    ) -> tuple[Any, bool, list[str], str, bool]:
        target_msg = next(
            (m for m in reversed(sess.messages) if m.exercise is not None and m.exercise.exercise_id == exercise_id),
            None,
        )
        if target_msg is None or target_msg.exercise is None:
            raise KeyError(f"Exercise not found: {exercise_id}")
        ex = target_msg.exercise
        if ex.student_answer is not None:
            return ex, bool(ex.is_correct), list(ex.triggered_misconception_ids), ex.student_answer, True

        is_ok, triggered, norm_ans, grading_method = self.exercise_agent.grade_submission(ex, answer)

        ex.student_answer = norm_ans
        ex.is_correct = is_ok
        ex.grading_method = grading_method
        ex.triggered_misconception_ids = triggered
        ex.answered_at = utc_now_iso()

        assert isinstance(self.teacher.estimator, CalculusCognitiveTwinEstimator)
        new_twin = self.teacher.estimator.update_from_exercise(
            sess.twin, self.ontology, ex, is_ok, triggered
        )
        sess.twin = new_twin
        sess.twin_history.append(new_twin.model_copy(deep=True))

        stu_content = (
            f"我选 **{norm_ans}**（{ex.options.get(norm_ans, '')}）"
            if ex.question_type == "choice"
            else f"我的独立作答：`{norm_ans}`"
        )
        sess.messages.append(ChatMessage(turn=new_twin.turn, role="student", content=stu_content))
        return ex, is_ok, triggered, norm_ans, False

    async def submit_micro_exercise(
        self,
        session_id: str,
        exercise_id: str,
        *,
        answer: str,
    ) -> TeachingSession:
        sess = self.get(session_id)
        ex, is_ok, triggered, norm_ans, already_answered = self._grade_and_record_exercise(
            sess, exercise_id, answer
        )
        if already_answered:
            return sess

        new_twin = sess.twin
        misc_map = self.ontology.misconception_map()
        kc_map = self.ontology.kc_map()
        children_map = self.ontology.children_map()
        parents_map = self.ontology.parents_map()
        stu_turn = new_twin.turn

        primary_kc = ex.kc_ids[0] if ex.kc_ids else ""
        primary_rec = new_twin.kc_evidence_ledger.get(primary_kc) if primary_kc else None
        if is_ok:
            cleared_names = "、".join(
                misc_map[m].name for m in (ex.cleared_misconception_ids or []) if m in misc_map
            )
            clear_note = f"已排雷「{cleared_names}」。" if cleared_names else ""
            if primary_rec and primary_rec.gate_status == "verified_mastered":
                next_kcs = [c for c in children_map.get(primary_kc, []) if c in kc_map]
                next_hint = (
                    f"这个知识点已经连续 2 次独立过关！接下来我们可以顺着知识图谱进阶到「{kc_map[next_kcs[0]].name}」，或者你也可以直接发下一道想练的题。"
                    if next_kcs
                    else "这个知识点已经连续 2 次独立过关，确认掌握！你可以直接发下一道想攻克的题。"
                )
                fb = f"答对了！标准答案是 **{ex.correct_answer}**。{clear_note}{ex.explanation}\n\n{next_hint}"
            else:
                fb = (
                    f"答对了！标准答案是 **{ex.correct_answer}**。{clear_note}{ex.explanation}\n\n"
                    "你已经无提示独立做对 1 次，我们稍后再用 1 道不同形式的变式题确认一次，就可以彻底标为已掌握。"
                )
        else:
            trap_note = ""
            if triggered and triggered[0] in misc_map:
                m_obj = misc_map[triggered[0]]
                trap_note = f"你的答案 **{norm_ans}** 刚好踩中了经典误区「{m_obj.name}」（{m_obj.root_cause}）。"
            weak_prereq = next(
                (
                    p
                    for p in parents_map.get(primary_kc, [])
                    if p in kc_map
                    and new_twin.kc_evidence_ledger.get(p)
                    and new_twin.kc_evidence_ledger[p].gate_status == "struggling"
                ),
                None,
            )
            prereq_note = (
                f"\n\n另外我看前置知识点「{kc_map[weak_prereq].name}」也还不算稳，要不要先花 1 分钟把前置理顺再回来重做变式？"
                if weak_prereq
                else "\n\n你能说说刚才第一步是怎么想的吗？我们顺着你的思路把卡点拆开。"
            )
            fb = f"这道题的答案 **{norm_ans}** 稍微差了一点，正确答案是 **{ex.correct_answer}**。{trap_note}{ex.explanation}{prereq_note}"

        sess.messages.append(
            ChatMessage(
                turn=stu_turn,
                role="teacher",
                content=fb,
                target_kcs=ex.kc_ids,
                twin_update_summary=new_twin.summary,
                pedagogical_actions=["随堂检验反馈：" + ("独立答对" if is_ok else "错因纠偏")],
            )
        )
        self._persist_session(sess)
        return sess

    async def submit_micro_exercise_stream(
        self,
        session_id: str,
        exercise_id: str,
        *,
        answer: str,
        teacher_llm: UnifiedLLMClient,
    ) -> AsyncIterator[dict[str, Any]]:
        """Grade probe objectively (SymPy / choice) then stream clinical TeacherAgent feedback."""
        sess = self.get(session_id)
        ex, is_ok, triggered, _norm_ans, already_answered = self._grade_and_record_exercise(
            sess, exercise_id, answer
        )
        if already_answered:
            yield {"event": "turn_complete", "turn": sess.twin.turn, "session": sess.to_public_dict()}
            return

        # Emit instant objective grading + updated cognitive state BEFORE streaming teacher explanation
        self._persist_session(sess)
        yield {"event": "probe_graded", "turn": sess.twin.turn, "session": sess.to_public_dict()}

        reply = ""
        mat_refs: list[str] = []
        async for ev_type, payload in self.teacher.stream_probe_followup(
            exercise=ex,
            twin=sess.twin,
            material_id=sess.material_id,
            llm=teacher_llm,
        ):
            if ev_type == "token":
                yield {"event": "teacher_token", "turn": sess.twin.turn, "delta": payload}
            elif ev_type == "done":
                reply, mat_refs = payload

        action_tag = "随堂检验反馈：" + (
            "排雷通过" if (is_ok and ex.cleared_misconception_ids) else ("独立答对" if is_ok else "错因纠偏")
        )
        sess.messages.append(
            ChatMessage(
                turn=sess.twin.turn,
                role="teacher",
                content=reply,
                target_kcs=ex.kc_ids,
                twin_update_summary=sess.twin.summary,
                material_refs=mat_refs,
                pedagogical_actions=[action_tag],
            )
        )
        self._persist_session(sess)
        yield {"event": "turn_complete", "turn": sess.twin.turn, "session": sess.to_public_dict()}


session_manager = SessionManager()
