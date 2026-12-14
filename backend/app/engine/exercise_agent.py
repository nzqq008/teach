from __future__ import annotations

import uuid
from typing import Any, Literal

from app.calculus.models import (
    CalculusOntology,
    ChatMessage,
    CognitiveTwinState,
    MicroExercise,
)
from app.llm.client import UnifiedLLMClient


# Curated in-dialogue micro-exercise bank (strictly disjoint from hold-out exam_questions)
_FALLBACK_EXERCISES: list[dict[str, Any]] = [
    {
        "kc_ids": ["infinitesimal_equiv"],
        "misconception_ids": ["M03_equiv_infinitesimal_in_sum"],
        "difficulty": 0.2,
        "stem": r"当 $x \to 0$ 时，计算 $\lim_{x \to 0} \frac{\sin x - x}{x^3}$。下列哪项正确？",
        "options": {
            "A": r"$0$（直接将 $\sin x$ 替换为 $x$ 得 $x-x=0$）",
            "B": r"$-\frac{1}{6}$",
            "C": r"$\frac{1}{6}$",
            "D": r"极限不存在",
        },
        "correct_answer": "B",
        "trap_option_map": {"A": "M03_equiv_infinitesimal_in_sum"},
        "explanation": r"加减项中 $\sin x$ 与 $x$ 一阶主部抵消，需展开到三阶：$\sin x = x - \frac{x^3}{6} + o(x^3)$，故极限为 $-\frac{1}{6}$。",
    },
    {
        "kc_ids": ["chain_product_rule"],
        "misconception_ids": ["M07_chain_rule_drop_inner"],
        "difficulty": -0.1,
        "stem": r"设 $f(x) = e^{3x^2}$，则 $f'(x) =$ ？",
        "options": {
            "A": r"$e^{3x^2}$",
            "B": r"$3x^2 e^{3x^2}$",
            "C": r"$6x e^{3x^2}$",
            "D": r"$6x e^{6x}$",
        },
        "correct_answer": "C",
        "trap_option_map": {"A": "M07_chain_rule_drop_inner"},
        "explanation": r"由链式法则，外层导数为 $e^{3x^2}$，必须乘以内层 $3x^2$ 的导数 $6x$，得 $6x e^{3x^2}$。",
    },
    {
        "kc_ids": ["lhopital_rule"],
        "misconception_ids": ["M13_lhopital_non_indeterminate"],
        "difficulty": 0.1,
        "stem": r"计算 $\lim_{x \to 1} \frac{x^2 + 3}{x + 1}$，正确的做法与结果是？",
        "options": {
            "A": r"直接分子分母求导得 $\lim_{x\to 1}\frac{2x}{1}=2$（结果碰巧相同但方法合理）",
            "B": r"不是未定式，不能用洛必达法则；直接代入得 $\frac{1+3}{1+1}=2$",
            "C": r"是 $\frac{0}{0}$ 型未定式，用洛必达得 $1$",
            "D": r"极限为 $\infty$",
        },
        "correct_answer": "B",
        "trap_option_map": {"A": "M13_lhopital_non_indeterminate", "C": "M13_lhopital_non_indeterminate"},
        "explanation": r"$x \to 1$ 时分子趋于 $4$、分母趋于 $2$，并非 $\frac{0}{0}$ 或 $\frac{\infty}{\infty}$ 未定式，严禁套用洛必达法则，直接代入即得 $2$。",
    },
    {
        "kc_ids": ["monotonicity_extrema"],
        "misconception_ids": ["M15_stationary_is_extremum"],
        "difficulty": 0.0,
        "stem": r"关于函数 $f(x) = (x - 1)^3$ 在 $x = 1$ 处的性质，下列说法正确的是？",
        "options": {
            "A": r"$f'(1)=0$，因此 $x=1$ 必是极值点",
            "B": r"$f'(1)=0$，但导数在 $x=1$ 两侧均大于 $0$，故 $x=1$ 不是极值点",
            "C": r"$f(x)$ 在 $x=1$ 处不可导",
            "D": r"$x=1$ 是极大值点",
        },
        "correct_answer": "B",
        "trap_option_map": {"A": "M15_stationary_is_extremum", "D": "M15_stationary_is_extremum"},
        "explanation": r"$f'(x)=3(x-1)^2 \ge 0$，在 $x=1$ 两侧不变号，因此 $x=1$ 只是驻点而非极值点。",
    },
    {
        "kc_ids": ["ftc_definite_integral", "chain_product_rule"],
        "misconception_ids": ["M24_ftc_var_limit_drop_chain"],
        "difficulty": 0.3,
        "stem": r"设 $F(x) = \int_0^{3x} \cos(t^2)\,dt$，则 $F'(x) =$ ？",
        "options": {
            "A": r"$\cos(9x^2)$",
            "B": r"$3\cos(9x^2)$",
            "C": r"$6x\cos(9x^2)$",
            "D": r"$\sin(9x^2)$",
        },
        "correct_answer": "B",
        "trap_option_map": {"A": "M24_ftc_var_limit_drop_chain"},
        "explanation": r"变上限积分求导需将上限 $3x$ 代入被积函数得 $\cos((3x)^2)$，再乘以上限导数 $(3x)'=3$，得 $3\cos(9x^2)$。",
    },
    {
        "kc_ids": ["substitution_method"],
        "misconception_ids": ["M21_sub_forget_du_factor", "M22_def_integral_no_bound_change"],
        "difficulty": 0.2,
        "stem": r"计算定积分 $\int_0^1 e^{2x}\,dx$，令 $u=2x$ 换元后，正确的化简形式是？",
        "options": {
            "A": r"$\int_0^1 e^u\,du$",
            "B": r"$\frac{1}{2}\int_0^1 e^u\,du$",
            "C": r"$\int_0^2 e^u\,du$",
            "D": r"$\frac{1}{2}\int_0^2 e^u\,du$",
        },
        "correct_answer": "D",
        "trap_option_map": {
            "A": "M22_def_integral_no_bound_change",
            "B": "M22_def_integral_no_bound_change",
            "C": "M21_sub_forget_du_factor",
        },
        "explanation": r"换元 $u=2x$ 时既要换微分 $dx=\frac{1}{2}du$，也要换上下限 $x\in[0,1] \Rightarrow u\in[0,2]$。",
    },
    {
        "kc_ids": ["series_convergence"],
        "misconception_ids": ["M34_series_nth_term_zero_converges"],
        "difficulty": 0.1,
        "stem": r"已知正项级数 $\sum_{n=1}^{\infty} \frac{1}{\sqrt{n}}$，下列判断正确的是？",
        "options": {
            "A": r"因为 $\lim_{n\to\infty}\frac{1}{\sqrt{n}}=0$，所以该级数收敛",
            "B": r"该级数是 $p=\frac{1}{2} \le 1$ 的 $p$-级数，发散",
            "C": r"该级数条件收敛",
            "D": r"无法判断敛散性",
        },
        "correct_answer": "B",
        "trap_option_map": {"A": "M34_series_nth_term_zero_converges"},
        "explanation": r"通项趋于 $0$ 只是级数收敛的必要非充分条件；$p$-级数当 $p \le 1$ 时发散。",
    },
]


class MicroExerciseAgent:
    """Dedicated Question-Generator Agent for in-dialogue micro-exercises.

    Strictly isolated from the hold-out blind exam (`ontology.exam_questions`).
    Targets either:
      1) Closed-loop verification of recently taught KCs (`verify_taught`)
      2) Remediation check of an active misconception (`remediate_misconception`)
      3) Non-intrusive diagnostic probing of an adjacent high-uncertainty KC (`probe_adjacent`)
    """

    def __init__(self, ontology: CalculusOntology) -> None:
        self.ontology = ontology
        self._exam_stems = {q.stem.strip() for q in ontology.exam_questions}

    def should_auto_trigger(
        self,
        twin: CognitiveTwinState,
        history: list[ChatMessage],
        policy_actions: list[str],
    ) -> tuple[bool, Literal["auto", "verify", "probe"]]:
        """Decide whether to naturally attach an in-dialogue micro-exercise on this turn."""
        if twin.turn < 2:
            return False, "auto"
        # Cooldown: never attach if an exercise appeared in the last 2 turns or is still unanswered
        for m in reversed(history[-4:]):
            if m.exercise is not None:
                if m.exercise.student_answer is None:
                    return False, "auto"
                if (twin.turn - m.turn) < 2:
                    return False, "auto"

        # 1) Misconception disambiguation or closed-loop verification after teaching
        has_active_misc = any(
            ev.status in {"suspected", "confirmed"} and ev.probability >= 0.45
            for ev in twin.misconceptions.values()
        )
        if has_active_misc or twin.pending_verify_kcs:
            return True, "verify"

        # 2) Adjacent-chapter diagnostic probe when EVI triggers
        if any("EVI主动探测" in a for a in policy_actions):
            return True, "probe"

        return False, "auto"

    def select_target(
        self,
        twin: CognitiveTwinState,
        history: list[ChatMessage],
        mode: Literal["auto", "verify", "probe"] = "auto",
    ) -> tuple[Literal["verify_taught", "remediate_misconception", "probe_adjacent"], list[str], list[str]]:
        kc_map = self.ontology.kc_map()
        parents_map = self.ontology.parents_map()
        children_map = self.ontology.children_map()

        # Recent KCs discussed in the classroom
        recent_kcs: list[str] = []
        for m in reversed(history[-6:]):
            for k in m.target_kcs:
                if k in kc_map and k not in recent_kcs:
                    recent_kcs.append(k)

        # 1) Active misconception remediation check
        active_miscs = sorted(
            [
                ev for ev in twin.misconceptions.values()
                if ev.status in {"suspected", "confirmed"} and ev.probability >= 0.45 and ev.kc_id in kc_map
            ],
            key=lambda e: e.probability,
            reverse=True,
        )
        if mode in {"auto", "verify"} and active_miscs:
            top_m = active_miscs[0]
            return "remediate_misconception", [top_m.kc_id], [top_m.misconception_id]

        # 2) Pending closed-loop verification of taught KCs
        pending = [k for k in twin.pending_verify_kcs if k in kc_map]
        if mode in {"auto", "verify"} and (pending or recent_kcs):
            tgt = (pending or recent_kcs)[0]
            rel_miscs = [m.id for m in self.ontology.misconceptions if m.kc_id == tgt][:2]
            return "verify_taught", [tgt], rel_miscs

        # 3) Adjacent-chapter high-uncertainty diagnostic probe
        mod_order = {m: idx for idx, m in enumerate(self.ontology.modules)}
        anchor_kcs = recent_kcs or list(twin.observed_kcs[-2:]) or [self.ontology.kcs[0].id]
        anchor_mods = {mod_order[kc_map[k].module] for k in anchor_kcs if k in kc_map and kc_map[k].module in mod_order}
        nearby_mods = {
            m for m, idx in mod_order.items()
            if not anchor_mods or any(abs(idx - a) <= 1 for a in anchor_mods)
        }
        neighbors: set[str] = set()
        for k in anchor_kcs:
            neighbors.update(parents_map.get(k, []))
            neighbors.update(children_map.get(k, []))
        cands = [
            k for k in neighbors
            if k in kc_map and kc_map[k].module in nearby_mods and twin.uncertainty.get(k, 0.9) >= 0.55
        ]
        if not cands:
            cands = [
                k for k in kc_map
                if kc_map[k].module in nearby_mods and twin.uncertainty.get(k, 0.9) >= 0.60
            ]
        if not cands:
            cands = list(kc_map.keys())
        best_kc = max(
            cands,
            key=lambda k: twin.uncertainty.get(k, 0.9) * (1.0 + 0.2 * (len(parents_map.get(k, [])) + len(children_map.get(k, [])))),
        )
        rel_miscs = [m.id for m in self.ontology.misconceptions if m.kc_id == best_kc][:2]
        return "probe_adjacent", [best_kc], rel_miscs

    def _pick_fallback(
        self,
        purpose: Literal["verify_taught", "remediate_misconception", "probe_adjacent"],
        kc_ids: list[str],
        used_stems: set[str],
    ) -> MicroExercise:
        # Try matching KC first, avoiding already-asked stems
        for item in _FALLBACK_EXERCISES:
            if item["stem"] not in used_stems and any(k in item["kc_ids"] for k in kc_ids):
                return MicroExercise(exercise_id=f"ex_{uuid.uuid4().hex[:8]}", purpose=purpose, **item)
        for item in _FALLBACK_EXERCISES:
            if item["stem"] not in used_stems:
                return MicroExercise(exercise_id=f"ex_{uuid.uuid4().hex[:8]}", purpose=purpose, **item)
        base = _FALLBACK_EXERCISES[0]
        return MicroExercise(exercise_id=f"ex_{uuid.uuid4().hex[:8]}", purpose=purpose, **base)

    async def generate_exercise(
        self,
        *,
        twin: CognitiveTwinState,
        history: list[ChatMessage],
        llm: UnifiedLLMClient,
        mode: Literal["auto", "verify", "probe"] = "auto",
    ) -> MicroExercise:
        purpose, target_kcs, target_miscs = self.select_target(twin, history, mode=mode)
        used_stems = {m.exercise.stem.strip() for m in history if m.exercise is not None} | self._exam_stems

        if llm.is_mock:
            return self._pick_fallback(purpose, target_kcs, used_stems)

        kc_map = self.ontology.kc_map()
        misc_map = self.ontology.misconception_map()
        kc_desc = "\n".join(
            f"- {k}: {kc_map[k].name}（{kc_map[k].module}）| 定义：{kc_map[k].description}"
            for k in target_kcs if k in kc_map
        )
        misc_desc = "\n".join(
            f"- {mid}: {misc_map[mid].name} | 典型错因：{misc_map[mid].error_manifestation}"
            for mid in target_miscs if mid in misc_map
        ) or "无特定指定误解"
        recent_txt = "\n".join(
            f"{'学生' if m.role == 'student' else '老师'}: {m.content[:180]}" for m in history[-4:]
        ) or "刚开场"
        avg_m = sum(twin.mastery.get(k, 0.5) for k in target_kcs) / max(1, len(target_kcs))
        target_diff = round((avg_m - 0.5) * 1.4, 2)  # ZPD-matched difficulty

        purpose_label = {
            "verify_taught": "闭环验证（检验刚讲过的知识点是否真正掌握）",
            "remediate_misconception": "误解纠偏验证（检验学生是否避开了指定陷阱）",
            "probe_adjacent": "相邻盲区轻探测（快速评估相邻高不确定度知识点）",
        }[purpose]

        prompt = (
            "你是大学微积分随堂【出题智能体】。请为当前教学对话设计 **1 道精炼的 4 选 1 随堂微练习题**（10~20 秒可作答）。\n"
            "【硬性要求】\n"
            "1. 数学 100% 严谨、唯一正确答案，所有公式规范使用 LaTeX（$...$）。\n"
            "2. 至少 1 个干扰项必须精准对应下方【目标误解】，并在 trap_option_map 中标注该选项字母对应的 misconception_id。\n"
            "3. 必须是全新原创变式题，切勿照抄常见期末原题。\n"
            "【严格输出JSON】：\n"
            '{"stem":"题干(含LaTeX)","options":{"A":"...","B":"...","C":"...","D":"..."},'
            '"correct_answer":"B","trap_option_map":{"A":"misconception_id"},'
            '"difficulty":0.1,"explanation":"2句清晰解析"}\n\n'
            f"【出题目的】{purpose_label}\n"
            f"【目标知识点】\n{kc_desc}\n"
            f"【目标误解（请设计对应干扰项）】\n{misc_desc}\n"
            f"【推荐 IRT 难度（ZPD 匹配）】{target_diff:+.2f}\n"
            f"【近期课堂对话】\n{recent_txt}"
        )
        try:
            data, _ = await llm.complete_json(
                [{"role": "system", "content": "你是严谨的微积分出题专家，输出合法 JSON。"}, {"role": "user", "content": prompt}],
                temperature=0.35,
                max_tokens=900,
                purpose="generate_micro_exercise",
            )
            stem = str(data.get("stem") or "").strip()
            opts = data.get("options") or {}
            corr = str(data.get("correct_answer") or "").strip().upper()[:1]
            if (
                stem
                and stem not in used_stems
                and isinstance(opts, dict)
                and all(k in opts and str(opts[k]).strip() for k in ("A", "B", "C", "D"))
                and corr in {"A", "B", "C", "D"}
            ):
                raw_traps = data.get("trap_option_map") or {}
                valid_traps = {
                    str(k).upper()[:1]: str(v)
                    for k, v in raw_traps.items()
                    if str(k).upper()[:1] in {"A", "B", "C", "D"}
                    and str(k).upper()[:1] != corr
                    and str(v) in misc_map
                }
                return MicroExercise(
                    exercise_id=f"ex_{uuid.uuid4().hex[:8]}",
                    purpose=purpose,
                    kc_ids=target_kcs,
                    misconception_ids=list(dict.fromkeys(target_miscs + list(valid_traps.values()))),
                    difficulty=max(-1.5, min(1.5, float(data.get("difficulty", target_diff)))),
                    stem=stem,
                    options={k: str(opts[k]).strip() for k in ("A", "B", "C", "D")},
                    correct_answer=corr,
                    trap_option_map=valid_traps,
                    explanation=str(data.get("explanation") or "").strip(),
                )
        except Exception:
            pass
        return self._pick_fallback(purpose, target_kcs, used_stems)
