from __future__ import annotations

from abc import ABC, abstractmethod

from app.calculus.models import (
    CalculusOntology,
    ChatMessage,
    ExamAttempt,
    ItemExamResult,
    MicroExercise,
    SimulatedStudentArchetype,
    TrueStudentState,
)
from app.calculus.ontology import grade_exam_answer
from app.llm.client import UnifiedLLMClient


def _clamp(v: float, lo: float = 0.05, hi: float = 0.98) -> float:
    return round(max(lo, min(hi, float(v))), 4)


class StudentInterface(ABC):
    """Unified student interface supporting both SimulatedStudent and HumanStudent."""

    mode: str = "simulated"

    @abstractmethod
    async def next_utterance(
        self, history: list[ChatMessage], ontology: CalculusOntology, llm: UnifiedLLMClient
    ) -> str:
        raise NotImplementedError


class HumanStudentAdapter(StudentInterface):
    mode: str = "human"

    async def next_utterance(
        self, history: list[ChatMessage], ontology: CalculusOntology, llm: UnifiedLLMClient
    ) -> str:
        raise RuntimeError("HumanStudent provides utterances directly via UI.")


class SimulatedStudentAgent(StudentInterface):
    """Simulated calculus student holding hidden state P*_t that dynamically co-evolves."""

    mode: str = "simulated"

    def __init__(self, archetype: SimulatedStudentArchetype, state: TrueStudentState | None = None) -> None:
        self.archetype = archetype
        self.state: TrueStudentState = (state or archetype.initial_state).model_copy(deep=True)

    def _state_brief(self, ontology: CalculusOntology) -> str:
        kc_map = ontology.kc_map()
        misc_map = ontology.misconception_map()
        weak = sorted(self.state.mastery.items(), key=lambda x: x[1])[:5]
        strong = sorted(self.state.mastery.items(), key=lambda x: x[1], reverse=True)[:4]
        active_m = [
            f"{misc_map[mid].name}(强度={val:.2f}, 典型错误:{misc_map[mid].error_manifestation})"
            for mid, val in self.state.misconceptions.items()
            if val >= 0.40 and mid in misc_map
        ]
        notes_line = (
            f"\n最近听课真正记住的笔记：{'；'.join(self.state.learned_notes[-4:])}"
            if self.state.learned_notes
            else ""
        )
        return (
            f"学生背景：{self.archetype.name}；{self.archetype.learning_style}\n"
            f"薄弱知识点：{'；'.join(f'{kc_map[k].name}({v:.2f})' for k, v in weak if k in kc_map)}\n"
            f"较好知识点：{'；'.join(f'{kc_map[k].name}({v:.2f})' for k, v in strong if k in kc_map)}\n"
            f"当前仍存在的真实误解：{'；'.join(active_m) if active_m else '主要误解已基本纠正'}{notes_line}"
        )

    async def next_utterance(
        self,
        history: list[ChatMessage],
        ontology: CalculusOntology,
        llm: UnifiedLLMClient,
        focus_module: str | None = None,
    ) -> str:
        turn_idx = len([m for m in history if m.role == "student"]) + 1
        if turn_idx == 1 and llm.is_mock:
            if focus_module:
                return f"老师，我最近一直在死磕「{focus_module}」这一章的题目，但还是经常搞混公式和条件，能结合典型例题带我梳理一下吗？"
            if self.archetype.opening_topics:
                return self.archetype.opening_topics[0]

        recent = "\n".join(f"{'我' if m.role == 'student' else '老师'}: {m.content[:360]}" for m in history[-4:])
        kc_map = ontology.kc_map()
        next_weak = [
            f"{kc_map[k].name}（{kc_map[k].module}）"
            for k, v in sorted(self.state.mastery.items(), key=lambda x: x[1])
            if k in kc_map and v < 0.65 and (not focus_module or focus_module in kc_map[k].module)
        ][:4]
        focus_rule = (
            f"4. 【局部主题聚焦约束】你今天来找老师只打算专注攻克「{focus_module}」这一章（如换元/分部/变上限等），"
            "如果老师主动追问其他章节你可以按真实掌握度简短回应，但随后应自然把话题拉回本章节继续深挖。\n"
            if focus_module
            else ""
        )
        progress_hint = (
            f"你目前尚未彻底学透、后续还想请教的薄弱方向：{'、'.join(next_weak)}"
            if next_weak
            else "你的主要薄弱点已基本攻克，可以向老师请教更深的边界反例或综合题。"
        )
        prompt = (
            "你正在扮演一名学习微积分的真实大学生，与老师进行一对一自然课堂对话。\n"
            "【真实学生扮演原则】\n"
            "1. 【先回应老师追问】如果老师上一轮末尾向你提了小问题、反例追问或新知识点摸底，你必须先认真尝试作答（按你的真实掌握度来答：会的就说清思路，不会或半懂不懂的就真实卡壳、猜错一步或暴露误解），不要无视老师的提问。\n"
            "2. 【真实消化与推进】如果老师把你刚才的卡点讲透了，用自己的话简短复述确认理解，然后自然切入你尚未攻克的下一个薄弱知识点或误区，不要在同一道旧题上反复兜圈子。\n"
            "3. 严格忠实于你的隐藏认知状态，发言自然口语化（70-150字），绝不要提及“认知状态、掌握度数值、误解ID”等系统词汇。\n"
            f"{focus_rule}\n"
            f"【当前轮次】TURN_INDEX: {turn_idx}\n"
            f"【你的隐藏真实状态】\n{self._state_brief(ontology)}\n"
            f"【待攻克薄弱清单】{progress_hint}\n\n"
            f"【开场关注话题参考】{'；'.join(self.archetype.opening_topics)}\n\n"
            f"【近期对话】\n{recent or '（第一轮开场，请向老师提出你最困惑的微积分问题）'}"
        )
        resp = await llm.complete(
            [{"role": "system", "content": "扮演真实微积分学生，自然中文口语化交流。"}, {"role": "user", "content": prompt}],
            temperature=0.5,
            max_tokens=400,
            purpose="calculus_student_turn",
        )
        return resp.content.strip() or (
            self.archetype.opening_topics[0]
            if self.archetype.opening_topics
            else "老师，我对等价无穷小替换和复合函数求导还是有点晕，能举个例子讲讲吗？"
        )

    async def evolve_after_teacher_reply(
        self,
        *,
        student_message: str,
        teacher_reply: str,
        ontology: CalculusOntology,
        llm: UnifiedLLMClient,
    ) -> TrueStudentState:
        """Dynamically evolve hidden true state P*_t -> P*_{t+1} strictly from actual teacher reply quality."""
        kc_ids = ", ".join(k.id for k in ontology.kcs)
        active_miscs = [f"{mid}({v:.2f})" for mid, v in self.state.misconceptions.items() if v >= 0.25]
        prompt = (
            "你是模拟学生内部的真实学习演化模块。请严格依据老师刚才实际讲出的内容，客观评估对这位学生的真实认知提升效果。\n"
            "注意：只有当老师明确讲清了某个知识点原理、针对性纠偏了对应误解或给出了清晰反例/步骤时，该知识点掌握度才应上升、误解强度才应下降；"
            "若老师讲得笼统、跳步或未触及某知识点，则保持不变（不要给虚高增量）。\n"
            "【严格输出JSON】：\n"
            '{"kc_deltas":{"kc_id":0.05~0.22},"misconception_reductions":{"misconception_id":0.10~0.45},"delta_note":"一句话记录学生真实听懂了什么"}\n\n'
            f"可用 kc_id: {kc_ids}\n"
            f"学生当前活跃误解: {', '.join(active_miscs) or '无'}\n"
            f"学生固有学习吸收率: {self.state.learning_rate}\n"
            f"学生提问: {student_message}\n老师实际讲解: {teacher_reply[:1000]}"
        )
        data, _ = await llm.complete_json(
            [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=600,
            purpose="student_evolution",
        )
        next_state = self.state.model_copy(deep=True)
        next_state.turn = self.state.turn + 1

        parents_map = ontology.parents_map()
        for kc_id, raw_d in (data.get("kc_deltas") or {}).items():
            if kc_id in next_state.mastery:
                # Realistic prerequisite gating: weak prerequisites dampen absorption of advanced topics
                prereqs = parents_map.get(kc_id, [])
                if prereqs:
                    prereq_avg = sum(next_state.mastery.get(p, 0.5) for p in prereqs) / len(prereqs)
                    prereq_mult = 0.68 if prereq_avg < 0.50 else (1.10 if prereq_avg >= 0.72 else 1.0)
                else:
                    prereq_mult = 1.0
                d = max(0.0, min(0.25, float(raw_d))) * (0.75 + next_state.learning_rate) * prereq_mult
                next_state.mastery[kc_id] = _clamp(next_state.mastery[kc_id] + d, 0.05, 0.98)

        for mid, raw_r in (data.get("misconception_reductions") or {}).items():
            if mid in next_state.misconceptions:
                r = max(0.0, min(0.50, float(raw_r))) * (0.85 + 0.5 * next_state.learning_rate)
                next_state.misconceptions[mid] = _clamp(next_state.misconceptions[mid] - r, 0.02, 0.98)

        note = str(data.get("delta_note") or "完成了本轮微积分课堂互动与吸收。").strip()
        next_state.delta_note = note
        if note and note not in next_state.learned_notes and (data.get("kc_deltas") or data.get("misconception_reductions")):
            next_state.learned_notes = (next_state.learned_notes + [note[:80]])[-6:]
        self.state = next_state
        return next_state

    async def answer_micro_exercise(
        self,
        exercise: MicroExercise,
        ontology: CalculusOntology,
        llm: UnifiedLLMClient,
    ) -> str:
        """Simulated student answers an in-dialogue micro-exercise faithfully from hidden state P*_t."""
        if llm.is_mock:
            readiness = sum(self.state.mastery.get(k, 0.5) for k in exercise.kc_ids) / max(1, len(exercise.kc_ids))
            trig = next((m for m in exercise.misconception_ids if self.state.misconceptions.get(m, 0.0) >= 0.48), None)
            if trig is None and readiness >= 0.54 + 0.12 * exercise.difficulty:
                return exercise.correct_answer
            trap_opt = next((opt for opt, mid in exercise.trap_option_map.items() if mid == trig), None)
            return trap_opt or next((k for k in exercise.options if k != exercise.correct_answer), "A")

        opts_txt = "\n".join(f"{k}. {v}" for k, v in exercise.options.items())
        prompt = (
            "你正在扮演一名具有特定认知状态的微积分学生，回答老师刚在课堂上发来的一道随堂选择题。\n"
            "请严格忠实于你的隐藏认知状态（薄弱或存在对应误解时容易选错陷阱项，熟练时才稳定答对），不要用大模型满分本能作弊。\n"
            '【严格输出JSON】：{"answer":"A/B/C/D"}\n\n'
            f"【你的隐藏真实状态】\n{self._state_brief(ontology)}\n\n"
            f"【随堂小题】\n{exercise.stem}\n{opts_txt}"
        )
        try:
            data, _ = await llm.complete_json(
                [{"role": "system", "content": "输出合法 JSON。"}, {"role": "user", "content": prompt}],
                temperature=0.1,
                max_tokens=120,
                purpose="sim_micro_exercise",
            )
            ans = str(data.get("answer") or "").strip().upper()[:1]
            if ans in {"A", "B", "C", "D"}:
                return ans
        except Exception:
            pass
        return "A"


async def run_agent_exam(
    *,
    taker_type: str,
    state_turn: int,
    mastery: dict[str, float],
    misconceptions: dict[str, float],
    ontology: CalculusOntology,
    llm: UnifiedLLMClient,
    purpose: str = "true_student_exam",
    learned_notes: list[str] | None = None,
) -> ExamAttempt:
    """Shared exam-taking engine for BOTH True Student (P*_T) and Surrogate Digital Twin (P_hat_T)."""
    kc_map = ontology.kc_map()
    misc_map = ontology.misconception_map()
    q_lines = []
    for q in ontology.exam_questions:
        opts = " ".join(f"{k}.{v}" for k, v in q.options.items()) if q.options else "（填空/写出关于x的表达式或数值）"
        q_lines.append(f"{q.id} [{q.question_type}] {q.stem} {opts}")

    profile_txt = (
        "知识点掌握度：\n"
        + "\n".join(f"- {kc_map[k].name}({k}): {v:.2f}" for k, v in mastery.items() if k in kc_map)
        + "\n活跃误解（强度>0.45时极易踩坑）：\n"
        + (
            "\n".join(
                f"- {misc_map[m].name}({m}): 强度={v:.2f}, 错误表现={misc_map[m].error_manifestation}"
                for m, v in misconceptions.items()
                if v >= 0.40 and m in misc_map
            )
            or "无明显强误解"
        )
    )

    weak_kcs = [f"{kc_map[k].name}({v:.2f})" for k, v in mastery.items() if k in kc_map and v < 0.45]
    mid_kcs = [f"{kc_map[k].name}({v:.2f})" for k, v in mastery.items() if k in kc_map and 0.45 <= v < 0.68]
    strong_bugs = [
        f"{misc_map[m].name}(强度={v:.2f} -> 典型错误：{misc_map[m].error_manifestation})"
        for m, v in misconceptions.items()
        if v >= 0.48 and m in misc_map
    ]
    behavior_rules = (
        "【真实考生认知忠实度约束（请克服大模型自带的满分学霸本能）】\n"
        f"- 薄弱知识点（<0.45，容易概念混淆、漏关键步骤或凭直觉选错）：{', '.join(weak_kcs) or '无'}\n"
        f"- 半生不熟知识点（0.45~0.68，基础直觉题可做对，但遇多步推导、隐蔽前提或边界陷阱题容易疏漏选错）：{', '.join(mid_kcs[:10]) or '无'}\n"
        f"- 高风险误解（>=0.48，遇到对应陷阱题必须真实复现下列错误表现）：{'; '.join(strong_bugs) or '无'}\n"
        "- 仅当掌握度 >=0.72 且无对应高风险误解时，才能像熟练考生一样稳定严谨地答对。\n"
    )

    notes_block = (
        "\n【你上课时真正消化记住的课堂要点（可用来指导解题）】\n"
        + "\n".join(f"- {n}" for n in learned_notes[-6:])
        + "\n"
        if learned_notes
        else ""
    )

    prompt = (
        "你正在扮演一名处于特定认知画像的微积分考生参加标准化闭卷选择题考试。\n"
        "请克制你作为大模型的数学先验能力，严格忠实于下方认知画像与行为约束独立思考作答每一题：\n"
        "【严格输出JSON】：{\"answers\":[{\"question_id\":\"Q01\",\"answer\":\"B\",\"reasoning\":\"简短作答思路\"}]}\n\n"
        f"{behavior_rules}{notes_block}\n"
        f"【完整认知画像】\n{profile_txt}\n\n【考题列表】\n" + "\n".join(q_lines)
    )
    data, _ = await llm.complete_json(
        [{"role": "system", "content": "严格按照给定考生认知画像作答，输出合法JSON。"}, {"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=2200,
        purpose=purpose,
    )
    ans_map = {str(a.get("question_id")): a for a in (data.get("answers") or [])}

    items: list[ItemExamResult] = []
    earned_sum = 0.0
    max_sum = 0.0
    correct_cnt = 0
    for q in ontology.exam_questions:
        rec = ans_map.get(q.id, {})
        raw_ans = str(rec.get("answer") or "").strip()
        is_ok, method, triggered = grade_exam_answer(q, raw_ans)
        pts = q.points if is_ok else 0.0
        earned_sum += pts
        max_sum += q.points
        if is_ok:
            correct_cnt += 1
        items.append(
            ItemExamResult(
                question_id=q.id,
                module=q.module,
                title=q.title,
                student_answer=raw_ans or "（未作答）",
                correct_answer=q.correct_answer,
                is_correct=is_ok,
                points_earned=pts,
                points_possible=q.points,
                grading_method=method,
                triggered_misconception_ids=triggered,
                reasoning=str(rec.get("reasoning") or ""),
            )
        )

    return ExamAttempt(
        taker_type=taker_type,  # type: ignore[arg-type]
        state_turn=state_turn,
        total_score=round(earned_sum, 2),
        max_score=round(max_sum, 2),
        accuracy=round(correct_cnt / max(1, len(ontology.exam_questions)), 4),
        items=items,
    )
