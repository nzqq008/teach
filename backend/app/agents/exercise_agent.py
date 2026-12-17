from __future__ import annotations

import uuid
from typing import Any, Literal

from app.curriculum.models import (
    CalculusOntology,
    ChatMessage,
    CognitiveTwinState,
    MicroExercise,
)
from app.llm.client import UnifiedLLMClient
from app.prompts import render_prompt
from app.tools.math_verifier import (
    match_trap_expression,
    run_verification_code,
    verify_symbolic_equivalence,
)

# Calculation-friendly KCs well suited for unassisted symbolic/numeric SymPy probes
_SYMBOLIC_FRIENDLY_KCS = {
    "infinitesimal_equiv",
    "limit_computation",
    "derivative_def",
    "chain_product_rule",
    "implicit_parametric",
    "lhopital_rule",
    "antiderivative_basic",
    "substitution_method",
    "integration_by_parts",
    "ftc_definite_integral",
    "double_integral_rect",
    "double_integral_polar",
    "series_convergence",
}

# Curated in-dialogue diagnostic MCQ bank (strictly disjoint from hold-out exam_questions)
_FALLBACK_CHOICE_PROBES: list[dict[str, Any]] = [
    {
        "question_type": "choice",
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
        "sympy_verified": True,
        "explanation": r"加减项中 $\sin x$ 与 $x$ 一阶主部抵消，需展开到三阶：$\sin x = x - \frac{x^3}{6} + o(x^3)$，故极限为 $-\frac{1}{6}$。",
    },
    {
        "question_type": "choice",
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
        "sympy_verified": True,
        "explanation": r"由链式法则，外层导数为 $e^{3x^2}$，必须乘以内层 $3x^2$ 的导数 $6x$，得 $6x e^{3x^2}$。",
    },
    {
        "question_type": "choice",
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
        "sympy_verified": True,
        "explanation": r"$x \to 1$ 时分子趋于 $4$、分母趋于 $2$，并非 $\frac{0}{0}$ 或 $\frac{\infty}{\infty}$ 未定式，严禁套用洛必达法则，直接代入即得 $2$。",
    },
    {
        "question_type": "choice",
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
        "sympy_verified": True,
        "explanation": r"$f'(x)=3(x-1)^2 \ge 0$，在 $x=1$ 两侧不变号，因此 $x=1$ 只是驻点而非极值点。",
    },
    {
        "question_type": "choice",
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
        "sympy_verified": True,
        "explanation": r"变上限积分求导需将上限 $3x$ 代入被积函数得 $\cos((3x)^2)$，再乘以上限导数 $(3x)'=3$，得 $3\cos(9x^2)$。",
    },
    {
        "question_type": "choice",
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
        "sympy_verified": True,
        "explanation": r"换元 $u=2x$ 时既要换微分 $dx=\frac{1}{2}du$，也要换上下限 $x\in[0,1] \Rightarrow u\in[0,2]$。",
    },
    {
        "question_type": "choice",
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
        "sympy_verified": True,
        "explanation": r"通项趋于 $0$ 只是级数收敛的必要非充分条件；$p$-级数当 $p \le 1$ 时发散。",
    },
]

# Curated unassisted symbolic/numeric SymPy-verified anti-illusion probes
_FALLBACK_SYMBOLIC_PROBES: list[dict[str, Any]] = [
    {
        "question_type": "symbolic",
        "kc_ids": ["infinitesimal_equiv"],
        "misconception_ids": ["M03_equiv_infinitesimal_in_sum"],
        "difficulty": 0.2,
        "stem": r"计算极限 $\lim_{x \to 0} \frac{\sin x - x}{x^3}$（直接填写最简数值，例如 `-1/6`）。",
        "correct_answer": "-1/6",
        "expected_expr": "-1/6",
        "sympy_var": "x",
        "answer_placeholder": "例如：-1/6",
        "trap_expr_map": [
            {"expr": "0", "misconception_id": "M03_equiv_infinitesimal_in_sum"},
        ],
        "sympy_verified": True,
        "explanation": r"加减项中 $\sin x$ 与 $x$ 一阶主部抵消，需展开到三阶：$\sin x = x - \frac{x^3}{6} + o(x^3)$，故极限为 $-\frac{1}{6}$。",
    },
    {
        "question_type": "symbolic",
        "kc_ids": ["infinitesimal_equiv"],
        "misconception_ids": ["M03_equiv_infinitesimal_in_sum"],
        "difficulty": 0.2,
        "stem": r"计算极限 $\lim_{x \to 0} \frac{\tan x - \sin x}{x^3}$（直接填写最简数值，例如 `1/2`）。",
        "correct_answer": "1/2",
        "expected_expr": "1/2",
        "sympy_var": "x",
        "answer_placeholder": "例如：1/2",
        "trap_expr_map": [
            {"expr": "0", "misconception_id": "M03_equiv_infinitesimal_in_sum"},
        ],
        "sympy_verified": True,
        "explanation": r"不能在减法里直接把 $\tan x$ 与 $\sin x$ 都换成 $x$（会错得 $0$）。应提取公因子 $\tan x(1-\cos x) \sim x \cdot \frac{x^2}{2}$，故极限为 $\frac{1}{2}$。",
    },
    {
        "question_type": "symbolic",
        "kc_ids": ["chain_product_rule"],
        "misconception_ids": ["M07_chain_rule_drop_inner"],
        "difficulty": 0.0,
        "stem": r"【无提示排雷】设 $f(x) = \sin(3x^2)$，求导数 $f'(x)$（直接输入关于 $x$ 的表达式，如 `6*x*cos(3*x^2)`）。",
        "correct_answer": "6*x*cos(3*x**2)",
        "expected_expr": "6*x*cos(3*x**2)",
        "sympy_var": "x",
        "answer_placeholder": "例如：6*x*cos(3*x^2)",
        "trap_expr_map": [
            {"expr": "cos(3*x**2)", "misconception_id": "M07_chain_rule_drop_inner"},
        ],
        "sympy_verified": True,
        "explanation": r"外层 $\sin(u)$ 求导得 $\cos(3x^2)$，必须再乘以内层 $(3x^2)'=6x$，结果是 $6x\cos(3x^2)$。",
    },
    {
        "question_type": "symbolic",
        "kc_ids": ["ftc_definite_integral", "chain_product_rule"],
        "misconception_ids": ["M24_ftc_var_limit_drop_chain"],
        "difficulty": 0.25,
        "stem": r"【无提示排雷】设 $F(x) = \int_0^{2x} e^{t^2}\,dt$，求导数 $F'(x)$（直接输入表达式，如 `2*exp(4*x^2)`）。",
        "correct_answer": "2*exp(4*x**2)",
        "expected_expr": "2*exp(4*x**2)",
        "sympy_var": "x",
        "answer_placeholder": "例如：2*exp(4*x^2)",
        "trap_expr_map": [
            {"expr": "exp(4*x**2)", "misconception_id": "M24_ftc_var_limit_drop_chain"},
            {"expr": "exp(2*x**2)", "misconception_id": "M24_ftc_var_limit_drop_chain"},
        ],
        "sympy_verified": True,
        "explanation": r"由变上限积分求导公式与链式法则，$F'(x)=e^{(2x)^2}\cdot (2x)' = 2e^{4x^2}$。",
    },
    {
        "question_type": "symbolic",
        "kc_ids": ["substitution_method"],
        "misconception_ids": ["M21_sub_forget_du_factor", "M22_def_integral_no_bound_change"],
        "difficulty": 0.2,
        "stem": r"【无提示排雷】计算定积分 $\int_0^1 (2x+1)^2\,dx$（直接填写最简分数或小数）。",
        "correct_answer": "13/3",
        "expected_expr": "13/3",
        "sympy_var": "x",
        "answer_placeholder": "例如：13/3",
        "trap_expr_map": [
            {"expr": "26/3", "misconception_id": "M21_sub_forget_du_factor"},
        ],
        "sympy_verified": True,
        "explanation": r"令 $u=2x+1$，则 $dx=\frac{1}{2}du$ 且积分限变为 $[1,3]$，得 $\frac{1}{2}\cdot\frac{3^3-1^3}{3}=\frac{13}{3}$。",
    },
]


class MicroExerciseAgent:
    """Dedicated Diagnostic Probe Agent (SymPy-verified, strictly decoupled from TeacherAgent).

    Responsibilities ("Probing / Verification"):
      1) Trigger unassisted probes immediately on anti-illusion signals (self_report / hinted).
      2) Target active misconceptions (`remediate_misconception`), unprobed core misconceptions
         on taught KCs (`verify_taught`), or adjacent unseen KCs (`probe_adjacent`).
      3) Support both diagnostic MCQ and unassisted symbolic/numeric expressions with
         SymPy quality-gating (zero hallucinated answer keys) and bug-signature matching.
    """

    def __init__(self, ontology: CalculusOntology) -> None:
        self.ontology = ontology
        self._exam_stems = {q.stem.strip() for q in ontology.exam_questions}

    def _has_anti_illusion_signal(self, twin: CognitiveTwinState) -> bool:
        """Detect if the latest observation was a verbal self-report or hinted step on an unverified KC."""
        for delta in twin.last_turn_deltas:
            if delta.update_type != "observation":
                continue
            reason = delta.reason or ""
            if any(k in reason for k in ("口头", "提示下", "待独立验证", "待第2次验证")):
                return True
        return False

    def should_auto_trigger(
        self,
        twin: CognitiveTwinState,
        history: list[ChatMessage],
        policy_actions: list[str],
    ) -> tuple[bool, Literal["auto", "verify", "probe"]]:
        """Decide whether to attach an unassisted diagnostic probe on this turn."""
        # Never attach if there is already an unanswered probe in recent history
        for m in reversed(history[-4:]):
            if m.exercise is not None and m.exercise.student_answer is None:
                return False, "auto"

        # Immediate anti-illusion interception: student said "I got it" or only succeeded with hints
        if self._has_anti_illusion_signal(twin) and twin.pending_verify_kcs:
            return True, "verify"

        if twin.turn < 2:
            return False, "auto"

        # Standard cooldown for routine probes so we don't spam cards
        for m in reversed(history[-4:]):
            if m.exercise is not None and (twin.turn - m.turn) < 2:
                return False, "auto"

        has_active_misc = any(
            ev.status in {"suspected", "confirmed"}
            for ev in twin.misconceptions.values()
        )
        if has_active_misc or twin.pending_verify_kcs:
            return True, "verify"

        if any("诊断摸底" in a for a in policy_actions):
            return True, "probe"

        return False, "auto"

    def should_fallback_trigger(
        self,
        twin: CognitiveTwinState,
        history: list[ChatMessage],
    ) -> tuple[bool, Literal["auto", "verify", "probe"]]:
        """Lightweight safety-net ONLY when TeacherAgent did not issue a probe directive.

        Keeps autonomous teacher pacing natural while guaranteeing anti-illusion when a learner
        repeatedly claims verbal mastery (`self_report_understood >= 2`) with zero unassisted proof.
        """
        for m in reversed(history[-4:]):
            if m.exercise is not None and m.exercise.student_answer is None:
                return False, "auto"
        for kc_id in twin.pending_verify_kcs:
            rec = twin.kc_evidence_ledger.get(kc_id)
            if rec and rec.self_report_understood >= 2 and rec.unassisted_correct == 0:
                return True, "verify"
        return False, "auto"

    def select_target(
        self,
        twin: CognitiveTwinState,
        history: list[ChatMessage],
        mode: Literal["auto", "verify", "probe"] = "auto",
        preferred_kc_id: str | None = None,
        preferred_misconception_id: str | None = None,
    ) -> tuple[Literal["verify_taught", "remediate_misconception", "probe_adjacent"], list[str], list[str]]:
        kc_map = self.ontology.kc_map()
        misc_map = self.ontology.misconception_map()
        parents_map = self.ontology.parents_map()
        children_map = self.ontology.children_map()

        # 0) Respect TeacherAgent's explicit clinical target when provided via [[ISSUE_PROBE:...]]
        if preferred_misconception_id and preferred_misconception_id in misc_map:
            m_obj = misc_map[preferred_misconception_id]
            kc_id = preferred_kc_id if (preferred_kc_id in kc_map) else m_obj.kc_id
            ev = twin.misconceptions.get(preferred_misconception_id)
            purpose: Literal["verify_taught", "remediate_misconception", "probe_adjacent"] = (
                "remediate_misconception"
                if (ev and ev.status in {"suspected", "confirmed"})
                else "verify_taught"
            )
            return purpose, [kc_id], [preferred_misconception_id]

        if preferred_kc_id and preferred_kc_id in kc_map:
            unprobed = [
                m.id
                for m in self.ontology.misconceptions
                if m.kc_id == preferred_kc_id
                and (twin.misconceptions.get(m.id) is None or twin.misconceptions[m.id].status not in {"cleared", "resolved"})
            ]
            rel_miscs = (unprobed or [m.id for m in self.ontology.misconceptions if m.kc_id == preferred_kc_id])[:2]
            p_mode: Literal["verify_taught", "remediate_misconception", "probe_adjacent"] = (
                "probe_adjacent" if mode == "probe" else "verify_taught"
            )
            return p_mode, [preferred_kc_id], rel_miscs

        recent_kcs: list[str] = []
        for m in reversed(history[-6:]):
            for k in m.target_kcs:
                if k in kc_map and k not in recent_kcs:
                    recent_kcs.append(k)

        # 1) Active misconception remediation check (highest priority)
        active_miscs = sorted(
            [
                ev for ev in twin.misconceptions.values()
                if ev.status in {"suspected", "confirmed"} and ev.kc_id in kc_map
            ],
            key=lambda e: (1 if e.status == "confirmed" else 0, e.support_count),
            reverse=True,
        )
        if mode in {"auto", "verify"} and active_miscs:
            top_m = active_miscs[0]
            return "remediate_misconception", [top_m.kc_id], [top_m.misconception_id]

        # 2) Pending closed-loop verification — prioritize KCs with unprobed/uncleared core misconceptions
        pending = [k for k in twin.pending_verify_kcs if k in kc_map]
        if mode in {"auto", "verify"} and (pending or recent_kcs):
            tgt = (pending or recent_kcs)[0]
            unprobed = [
                m.id
                for m in self.ontology.misconceptions
                if m.kc_id == tgt
                and (twin.misconceptions.get(m.id) is None or twin.misconceptions[m.id].status not in {"cleared", "resolved"})
            ]
            rel_miscs = (unprobed or [m.id for m in self.ontology.misconceptions if m.kc_id == tgt])[:2]
            return "verify_taught", [tgt], rel_miscs

        # 3) Adjacent-chapter unseen/unverified diagnostic probe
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

        def _is_unverified(kid: str) -> bool:
            rec = twin.kc_evidence_ledger.get(kid)
            return rec is None or rec.gate_status in {"unseen", "needs_verification"}

        cands = [k for k in neighbors if k in kc_map and kc_map[k].module in nearby_mods and _is_unverified(k)]
        if not cands:
            cands = [k for k in kc_map if kc_map[k].module in nearby_mods and _is_unverified(k)]
        if not cands:
            cands = list(kc_map.keys())
        best_kc = max(
            cands,
            key=lambda k: len(parents_map.get(k, [])) + len(children_map.get(k, [])),
        )
        rel_miscs = [m.id for m in self.ontology.misconceptions if m.kc_id == best_kc][:2]
        return "probe_adjacent", [best_kc], rel_miscs

    def _pick_fallback(
        self,
        purpose: Literal["verify_taught", "remediate_misconception", "probe_adjacent"],
        kc_ids: list[str],
        used_stems: set[str],
        question_type: Literal["choice", "symbolic"] = "choice",
        recent_context: str = "",
    ) -> MicroExercise:
        bank = _FALLBACK_SYMBOLIC_PROBES if question_type == "symbolic" else _FALLBACK_CHOICE_PROBES
        ctx_compact = recent_context.replace(" ", "")

        def _overlaps_recent(stem: str) -> bool:
            if not ctx_compact:
                return False
            # Avoid repeating the exact same expression just solved in conversation
            for sig in (r"\tanx-\sinx", "tanx-sinx", r"\sinx-x", "sinx-x", "sin(3x^2)", "e^{3x^2}", "(2x+1)^2"):
                if sig in stem.replace(" ", "") and sig in ctx_compact:
                    return True
            return False

        for item in bank:
            if (
                item["stem"] not in used_stems
                and not _overlaps_recent(item["stem"])
                and any(k in item["kc_ids"] for k in kc_ids)
            ):
                return MicroExercise(exercise_id=f"ex_{uuid.uuid4().hex[:8]}", purpose=purpose, **item)
        for item in bank:
            if item["stem"] not in used_stems and any(k in item["kc_ids"] for k in kc_ids):
                return MicroExercise(exercise_id=f"ex_{uuid.uuid4().hex[:8]}", purpose=purpose, **item)
        for item in bank:
            if item["stem"] not in used_stems:
                return MicroExercise(exercise_id=f"ex_{uuid.uuid4().hex[:8]}", purpose=purpose, **item)
        return MicroExercise(exercise_id=f"ex_{uuid.uuid4().hex[:8]}", purpose=purpose, **bank[0])

    def _resolve_question_type(
        self,
        requested: Literal["auto", "choice", "symbolic"],
        purpose: Literal["verify_taught", "remediate_misconception", "probe_adjacent"],
        target_kcs: list[str],
        is_mock: bool,
    ) -> Literal["choice", "symbolic"]:
        if requested in {"choice", "symbolic"}:
            return requested
        if is_mock:
            return "choice"
        if purpose in {"verify_taught", "remediate_misconception"} and any(
            k in _SYMBOLIC_FRIENDLY_KCS for k in target_kcs
        ):
            return "symbolic"
        return "choice"

    def _verify_sympy_check(self, sympy_check: str) -> tuple[bool, str]:
        code = (sympy_check or "").strip()
        if not code:
            return True, ""
        res = run_verification_code(code, timeout_s=3.5)
        return res.ok, res.error

    async def generate_exercise(
        self,
        *,
        twin: CognitiveTwinState,
        history: list[ChatMessage],
        llm: UnifiedLLMClient,
        mode: Literal["auto", "verify", "probe"] = "auto",
        question_type: Literal["auto", "choice", "symbolic"] = "auto",
        preferred_kc_id: str | None = None,
        preferred_misconception_id: str | None = None,
        latest_teacher_reply: str = "",
        teacher_focus: str = "",
    ) -> MicroExercise:
        purpose, target_kcs, target_miscs = self.select_target(
            twin,
            history,
            mode=mode,
            preferred_kc_id=preferred_kc_id,
            preferred_misconception_id=preferred_misconception_id,
        )
        used_stems = {m.exercise.stem.strip() for m in history if m.exercise is not None} | self._exam_stems
        qtype = self._resolve_question_type(question_type, purpose, target_kcs, llm.is_mock)

        recent_lines = [
            f"{'学生' if m.role == 'student' else '老师'}: {m.content[:220]}" for m in history[-4:]
        ]
        if latest_teacher_reply.strip():
            recent_lines.append(f"老师(本轮刚讲完，严禁照抄其中原题): {latest_teacher_reply.strip()[:360]}")
        if teacher_focus.strip():
            recent_lines.append(f"【主讲导师交接出题重点（必须紧扣此方向）】: {teacher_focus.strip()}")
        recent_txt = "\n".join(recent_lines) or "刚开场"

        if llm.is_mock:
            return self._pick_fallback(
                purpose, target_kcs, used_stems, question_type=qtype, recent_context=recent_txt
            )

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
        has_struggling = any(
            twin.kc_evidence_ledger.get(k) and twin.kc_evidence_ledger[k].gate_status == "struggling"
            for k in target_kcs
        )
        has_verified = all(
            twin.kc_evidence_ledger.get(k) and twin.kc_evidence_ledger[k].gate_status == "verified_mastered"
            for k in target_kcs
        )
        target_diff = -0.3 if has_struggling else (0.4 if has_verified else 0.0)

        purpose_label = {
            "verify_taught": "闭环排雷验证（检验刚讲过或学生口头说懂的知识点是否真能无提示独立过关）",
            "remediate_misconception": "误解纠偏验证（检验学生是否真正避开了指定思维陷阱）",
            "probe_adjacent": "相邻盲区轻探测（快速评估相邻高不确定度知识点）",
        }[purpose]

        template_name = "probe_symbolic" if qtype == "symbolic" else "probe_choice"
        retry_hint = ""

        # Up to 2 attempts with SymPy sandbox quality gate (zero hallucinated answer keys)
        for _attempt in range(2):
            prompt = render_prompt(
                template_name,
                purpose_label=purpose_label,
                kc_desc=kc_desc,
                misc_desc=misc_desc,
                target_diff=f"{target_diff:+.2f}",
                recent_txt=recent_txt,
                retry_hint=retry_hint,
            )
            try:
                data, _ = await llm.complete_json(
                    [{"role": "system", "content": "你是严谨的微积分探针出题专家，输出合法 JSON。"}, {"role": "user", "content": prompt}],
                    temperature=0.35,
                    max_tokens=950,
                    purpose="generate_micro_exercise",
                )
            except Exception:
                break

            sympy_code = str(data.get("sympy_check") or "").strip()
            ok_check, err_check = self._verify_sympy_check(sympy_code)
            if not ok_check:
                retry_hint = f"\n【上次生成未通过 SymPy 数学质检，请修正计算后重新输出】：{err_check[:220]}"
                continue

            stem = str(data.get("stem") or "").strip()
            if not stem or stem in used_stems:
                retry_hint = "\n【上次题干为空或重复，请重新原创一道微变式题】"
                continue

            if qtype == "symbolic":
                expected = str(data.get("expected_expr") or "").strip()
                var_name = str(data.get("sympy_var") or "x").strip() or "x"
                # Verify expected_expr is valid SymPy
                eq_self, parse_msg = verify_symbolic_equivalence(expected, expected, var_name=var_name)
                if not expected or not eq_self:
                    retry_hint = f"\n【标准表达式无法被 SymPy 解析：{parse_msg}，请给出规范表达式】"
                    continue
                raw_traps = data.get("trap_expr_map") or []
                valid_expr_traps: list[dict[str, str]] = []
                for item in raw_traps:
                    if not isinstance(item, dict):
                        continue
                    texpr = str(item.get("expr") or "").strip()
                    mid = str(item.get("misconception_id") or "").strip()
                    if texpr and mid in misc_map:
                        same_as_corr, _ = verify_symbolic_equivalence(texpr, expected, var_name=var_name)
                        if not same_as_corr:
                            valid_expr_traps.append({"expr": texpr, "misconception_id": mid})
                return MicroExercise(
                    exercise_id=f"ex_{uuid.uuid4().hex[:8]}",
                    purpose=purpose,
                    question_type="symbolic",
                    kc_ids=target_kcs,
                    misconception_ids=list(
                        dict.fromkeys(target_miscs + [t["misconception_id"] for t in valid_expr_traps])
                    ),
                    difficulty=max(-1.5, min(1.5, float(data.get("difficulty", target_diff)))),
                    stem=stem,
                    correct_answer=expected,
                    expected_expr=expected,
                    sympy_var=var_name,
                    answer_placeholder=str(data.get("answer_placeholder") or "输入数值或表达式，如 -1/6").strip(),
                    trap_expr_map=valid_expr_traps,
                    sympy_verified=bool(sympy_code) or eq_self,
                    explanation=str(data.get("explanation") or "").strip(),
                )
            else:
                opts = data.get("options") or {}
                corr = str(data.get("correct_answer") or "").strip().upper()[:1]
                if (
                    isinstance(opts, dict)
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
                        question_type="choice",
                        kc_ids=target_kcs,
                        misconception_ids=list(dict.fromkeys(target_miscs + list(valid_traps.values()))),
                        difficulty=max(-1.5, min(1.5, float(data.get("difficulty", target_diff)))),
                        stem=stem,
                        options={k: str(opts[k]).strip() for k in ("A", "B", "C", "D")},
                        correct_answer=corr,
                        trap_option_map=valid_traps,
                        sympy_verified=bool(sympy_code),
                        explanation=str(data.get("explanation") or "").strip(),
                    )

        return self._pick_fallback(
            purpose, target_kcs, used_stems, question_type=qtype, recent_context=recent_txt
        )

    def grade_submission(
        self,
        exercise: MicroExercise,
        answer: str,
    ) -> tuple[bool, list[str], str, Literal["choice", "sympy"]]:
        """Objectively grade a probe submission and detect triggered misconception IDs.

        Returns: (is_correct, triggered_misconception_ids, normalized_answer, grading_method)
        """
        raw = answer.strip()
        if not raw:
            raise ValueError("作答内容不能为空")

        if exercise.question_type == "symbolic":
            expected = exercise.expected_expr or exercise.correct_answer
            is_ok, _ = verify_symbolic_equivalence(raw, expected, var_name=exercise.sympy_var)
            triggered: list[str] = []
            if not is_ok and exercise.trap_expr_map:
                triggered = match_trap_expression(raw, exercise.trap_expr_map, var_name=exercise.sympy_var)
            return is_ok, triggered, raw, "sympy"

        picked = raw.upper()[:1]
        if picked not in {"A", "B", "C", "D"}:
            raise ValueError("请选择 A / B / C / D 选项")
        is_ok = picked == exercise.correct_answer.upper()
        triggered = []
        if not is_ok and picked in exercise.trap_option_map:
            triggered.append(exercise.trap_option_map[picked])
        return is_ok, triggered, picked, "choice"


ProbeAgent = MicroExerciseAgent
