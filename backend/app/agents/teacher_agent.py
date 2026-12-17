from __future__ import annotations

import json
import re
from typing import Any, AsyncIterator, Literal

from app.curriculum.materials import TeachingMaterialStore
from app.curriculum.models import (
    CalculusOntology,
    ChatMessage,
    CognitiveTwinState,
    MicroExercise,
    TeachingMaterial,
)
from app.memory.cognitive_model import CalculusCognitiveTwinEstimator, TwinEstimatorInterface
from app.llm.client import UnifiedLLMClient
from app.prompts import render_prompt


_PROBE_DIRECTIVE_RE = re.compile(r"\[\[\s*ISSUE_PROBE\s*:\s*(\{.*?\})\s*\]\]", re.DOTALL)


def _reply_ends_with_question(clean_reply: str) -> bool:
    """Return True if the teacher's closing paragraph already asks the student a question."""
    text = clean_reply.strip()
    if not text:
        return False
    last_para = [p.strip() for p in text.splitlines() if p.strip()][-1]
    tail = last_para[-120:]
    return ("？" in tail) or ("?" in tail)


def extract_probe_directive(reply: str) -> tuple[str, dict[str, Any] | None]:
    """Strip silent [[ISSUE_PROBE: {...}]] handoff directive emitted autonomously by TeacherAgent.

    Defense-in-depth anti-clash guard: if the teacher prose ALREADY ends with a question,
    suppress the probe card so the student never receives two competing questions at once.
    """
    if not reply or "ISSUE_PROBE" not in reply:
        return reply, None
    match = _PROBE_DIRECTIVE_RE.search(reply)
    if not match:
        return reply, None
    clean = _PROBE_DIRECTIVE_RE.sub("", reply).strip()
    if _reply_ends_with_question(clean):
        return clean, None
    try:
        raw = json.loads(match.group(1))
        if not isinstance(raw, dict):
            return clean, None
        mode = str(raw.get("mode") or "verify").strip().lower()
        if mode not in {"auto", "verify", "probe"}:
            mode = "verify"
        qtype = str(raw.get("question_type") or "auto").strip().lower()
        if qtype not in {"auto", "choice", "symbolic"}:
            qtype = "auto"
        return clean, {
            "mode": mode,
            "question_type": qtype,
            "kc_id": str(raw.get("kc_id") or "").strip() or None,
            "misconception_id": str(raw.get("misconception_id") or "").strip() or None,
            "focus": str(raw.get("focus") or "").strip()[:120] or None,
        }
    except Exception:
        return clean, None


CASE_TYPE_LABELS = {
    "theorem_anchor": "定理前提锚点",
    "worked_example": "经典例题",
    "counterexample": "纠偏反例",
    "intuition": "直觉类比",
    "general": "讲义片段",
}


def _audit_source_anchors(reply: str, allowed_anchors: set[str]) -> str:
    """Strip hallucinated [§...] / [p....] citations not present in retrieved sections."""
    if not reply:
        return reply

    def _repl(match: re.Match[str]) -> str:
        anchor = match.group(1).strip()
        return match.group(0) if anchor in allowed_anchors else ""

    return re.sub(r"\[((?:§|p\.|同济[上下]·)[^\]]{1,24})\]", _repl, reply)


def _detect_topic_kcs(text: str, ontology: CalculusOntology) -> list[str]:
    """Lightweight keyword heuristic to retrieve relevant teaching material sections."""
    low = text.lower()
    rules = [
        ("infinitesimal_equiv", ["无穷小", "等价", "tan", "sin", "1-cos", "加减"]),
        ("limit_computation", ["极限", "lim", "重要极限", "∞", "四则"]),
        ("limit_concept", ["左右极限", "去心", "邻域", "函数值"]),
        ("continuity_ivp", ["连续", "间断", "介值", "零点"]),
        ("derivative_def", ["导数定义", "可导", "差商", "步长", "|x|", "尖点"]),
        ("chain_product_rule", ["链式", "复合", "乘积求导", "内层", "sin(x^2)"]),
        ("implicit_parametric", ["隐函数", "参数方程", "幂指", "x^x", "对数求导"]),
        ("differential_approx", ["微分", "dy", "Δy", "近似"]),
        ("mvt_rolle_lagrange", ["中值定理", "罗尔", "拉格朗日"]),
        ("lhopital_rule", ["洛必达", "0/0", "未定式"]),
        ("monotonicity_extrema", ["极值", "驻点", "单调", "最值", "端点"]),
        ("concavity_taylor", ["拐点", "凹凸", "二阶导"]),
        ("taylor_formula", ["泰勒", "麦克劳林", "佩亚诺", "拉格朗日余项", "展开到"]),
        ("antiderivative_basic", ["原函数", "不定积分", "+c", "乘积积分"]),
        ("substitution_method", ["换元", "凑微分", "换限", "du"]),
        ("integration_by_parts", ["分部积分", "反对幂指三", "xe^x"]),
        ("ftc_definite_integral", ["变上限", "牛顿", "莱布尼茨", "定积分求导"]),
        ("ode_separable_linear", ["可分离变量", "一阶线性", "微分方程", "齐次方程"]),
        ("ode_second_const", ["二阶常系数", "特征方程", "重根", "通解", "特解"]),
        ("ode_modeling", ["初值问题", "微分方程建模"]),
        ("multi_limit_cont", ["多元极限", "二元函数", "路径", "y=kx"]),
        ("multi_partial_diff", ["偏导", "全微分", "可微", "切平面"]),
        ("multi_chain_implicit", ["多元复合", "全导数", "隐函数偏导"]),
        ("multi_extrema_lagrange", ["多元极值", "条件极值", "拉格朗日乘数", "hessian"]),
        ("double_integral_rect", ["二重积分", "累次积分", "交换积分次序"]),
        ("double_integral_polar", ["极坐标", "雅可比", "圆域"]),
        ("triple_integral", ["三重积分", "柱面坐标", "球面坐标"]),
        ("line_integral_green", ["曲线积分", "格林公式", "路径无关", "奇点"]),
        ("surface_integral_gauss", ["曲面积分", "高斯公式", "散度定理", "补面"]),
        ("stokes_vector_field", ["斯托克斯", "旋度", "梯度", "散度"]),
        ("series_convergence", ["级数", "调和级数", "比值审敛", "比较审敛", "通项"]),
        ("series_abs_cond", ["交错级数", "绝对收敛", "条件收敛", "莱布尼茨"]),
        ("power_fourier_series", ["幂级数", "收敛半径", "收敛域", "傅里叶"]),
    ]
    matched = [kc for kc, kws in rules if any(k in low for k in kws)]
    # Also match any KC in the active CoursePack by name/description keywords (supports all 55+ KCs & multi-subject)
    kc_map = ontology.kc_map()
    for kc in ontology.kcs:
        if kc.id in matched:
            continue
        tokens = [t for t in re.split(r"[、，,（）()\s：:与及和的]+", kc.name.lower()) if len(t) >= 2]
        if any(t in low for t in tokens):
            matched.append(kc.id)
    matched = [k for k in dict.fromkeys(matched) if k in kc_map]
    if not matched:
        return [ontology.kcs[0].id]
    return matched[:3]


class CalculusTeacherAgent:
    """Natural single-variable calculus teacher strictly blind to student's true state P*_t."""

    def __init__(
        self,
        ontology: CalculusOntology,
        materials: TeachingMaterialStore,
        estimator: TwinEstimatorInterface | None = None,
        probing_mode: Literal["evi", "prompt_only", "none"] = "evi",
    ) -> None:
        self.ontology = ontology
        self.materials = materials
        self.estimator = estimator or CalculusCognitiveTwinEstimator()
        self.probing_mode = probing_mode

    def init_twin(self) -> CognitiveTwinState:
        return self.estimator.create_initial_twin(self.ontology)

    def _gate_badge(self, twin: CognitiveTwinState, kc_id: str) -> str:
        rec = twin.kc_evidence_ledger.get(kc_id)
        if rec is None:
            return "未涉及"
        return {
            "verified_mastered": "已独立掌握",
            "needs_verification": "待独立验证",
            "struggling": "存在薄弱/误区",
            "unseen": "未涉及",
        }.get(rec.gate_status, "未涉及")

    def _format_dag_zpd_context(self, twin: CognitiveTwinState, topic_kcs: list[str]) -> str:
        kc_map = self.ontology.kc_map()
        parents_map = self.ontology.parents_map()
        children_map = self.ontology.children_map()
        lines: list[str] = []
        for kid in topic_kcs:
            if kid not in kc_map:
                continue
            rec = twin.kc_evidence_ledger.get(kid)
            rec_info = (
                f"独立{rec.unassisted_correct}对/{rec.unassisted_wrong}错, 提示对{rec.hinted_correct}, 口头懂{rec.self_report_understood}, 已讲{rec.explain_count}次"
                if rec
                else "尚无记录"
            )
            prereqs = parents_map.get(kid, [])
            prereq_str = (
                "、".join(f"{kc_map[p].name}({self._gate_badge(twin, p)})" for p in prereqs if p in kc_map)
                or "无（基础起点）"
            )
            nexts = children_map.get(kid, [])[:3]
            next_str = (
                "、".join(f"{kc_map[c].name}({self._gate_badge(twin, c)})" for c in nexts if c in kc_map)
                or "无（模块终局）"
            )
            lines.append(
                f"- 当前点「{kc_map[kid].name}」(id: {kid}) [{self._gate_badge(twin, kid)} | {rec_info}]\n"
                f"  · 权威前置(卡壳时可回退): {prereq_str}\n"
                f"  · 权威后继(独立过关后可推进): {next_str}"
            )
        return "\n".join(lines) or "当前主题尚未匹配到具体先修节点。"

    def _format_twin_brief(self, twin: CognitiveTwinState, topic_kcs: list[str] | None = None) -> str:
        kc_map = self.ontology.kc_map()
        # 1. Yellow verification gate queue (anti-illusion core)
        yellow_items: list[str] = []
        for kid in twin.pending_verify_kcs[:5]:
            if kid not in kc_map:
                continue
            rec = twin.kc_evidence_ledger.get(kid)
            if rec:
                detail = f"已讲{rec.explain_count}次/提示对{rec.hinted_correct}/口头懂{rec.self_report_understood}/独立对{rec.unassisted_correct}"
            else:
                detail = "尚无独立作答"
            yellow_items.append(f"{kc_map[kid].name}({detail})")
        yellow_str = "；".join(yellow_items) if yellow_items else "无"

        # 2. Struggling & repeated-explanation alerts (trigger strategy switching)
        struggling_items: list[str] = []
        switch_alerts: list[str] = []
        for kid in twin.observed_kcs:
            if kid not in kc_map:
                continue
            rec = twin.kc_evidence_ledger.get(kid)
            if not rec:
                continue
            if rec.gate_status == "struggling":
                struggling_items.append(
                    f"{kc_map[kid].name}(独立{rec.unassisted_correct}对/{rec.unassisted_wrong}错, 提示错{rec.hinted_wrong}, 已讲{rec.explain_count}次)"
                )
            if rec.explain_count >= 2 and rec.gate_status in {"struggling", "needs_verification"}:
                switch_alerts.append(f"{kc_map[kid].name}(已讲{rec.explain_count}次仍未独立过关)")

        # 3. Active misconceptions (static + dynamic)
        misc_lookup = {m.id: m for m in self.ontology.misconceptions}
        active_misc = []
        for m in twin.misconceptions.values():
            if m.status in {"suspected", "confirmed"}:
                hint = misc_lookup[m.misconception_id].remediation_hint if m.misconception_id in misc_lookup else ""
                active_misc.append(f"{m.name}({m.status}, 出现{m.support_count}次" + (f", 反例思路:{hint[:36]}" if hint else "") + ")")
        active_dyn = [
            f"[个性错因]{d.name}({d.status}, 模式:{d.error_pattern[:30]})"
            for d in twin.dynamic_misconceptions
            if d.status in {"suspected", "confirmed"}
        ][:3]
        misc_str = "；".join(active_misc[:4] + active_dyn) if (active_misc or active_dyn) else "暂未发现活跃误解"

        # 4. Verified green strengths
        green_items = [
            f"{kc_map[k].name}(独立{twin.kc_evidence_ledger[k].unassisted_correct}对)"
            for k in twin.observed_kcs
            if k in kc_map
            and k in twin.kc_evidence_ledger
            and twin.kc_evidence_ledger[k].gate_status == "verified_mastered"
        ][:4]
        green_str = "；".join(green_items) if green_items else "尚待通过无提示作答确认"

        # 4.5 Unprobed core misconceptions for current topic (so TeacherAgent knows which traps haven't been cleared yet)
        unprobed_line = ""
        if topic_kcs:
            unprobed_items: list[str] = []
            for m in self.ontology.misconceptions:
                if m.kc_id not in topic_kcs:
                    continue
                ev = twin.misconceptions.get(m.id)
                if ev is None or ev.status == "unobserved":
                    unprobed_items.append(f"[{m.id}]{m.name}")
            if unprobed_items:
                unprobed_line = f"\n当前主题尚未排雷的高频陷阱：{'；'.join(unprobed_items[:4])}"

        switch_line = (
            f"\n⚠️ 策略切换警报（禁止重复同一讲法，请改用图像/反例/特值拆步）：{'；'.join(switch_alerts[:3])}"
            if switch_alerts
            else ""
        )
        style_line = f"\n学生思考习惯：{twin.inferred_style}" if twin.inferred_style else ""
        cues_line = f"\n已验证有效的讲法：{'；'.join(twin.effective_cues)}" if twin.effective_cues else ""
        ms_line = (
            f"\n教学里程碑：{' | '.join(twin.lesson_milestones[-5:])}"
            if twin.lesson_milestones
            else ""
        )
        dag_block = f"\n【当前主题权威 DAG 地图】\n{self._format_dag_zpd_context(twin, topic_kcs)}" if topic_kcs else ""
        return (
            f"诊断摘要：{twin.summary}\n"
            f"待独立验证：{yellow_str}\n"
            f"薄弱点：{'；'.join(struggling_items[:4]) if struggling_items else '无'}\n"
            f"活跃误解：{misc_str}\n"
            f"已独立掌握优势点：{green_str}"
            f"{unprobed_line}{switch_line}{style_line}{cues_line}{ms_line}{dag_block}"
        )

    def _plan_pedagogical_policy(
        self,
        twin: CognitiveTwinState,
        topic_kcs: list[str],
        recently_probed_names: set[str] | None = None,
    ) -> tuple[str, list[str], list[str]]:
        """Derive concise, non-rigid cognitive cues & UI action tags from the evidence ledger and DAG map."""
        kc_map = self.ontology.kc_map()
        parents_map = self.ontology.parents_map()
        children_map = self.ontology.children_map()
        actions: list[str] = []
        cues: list[str] = []
        extra_kcs: list[str] = []

        # 1) Active misconception remediation cue (highest priority: break cognitive conflict first)
        misc_lookup = {m.id: m for m in self.ontology.misconceptions}
        active_miscs: list[tuple[int, int, str, str, bool]] = []
        for m in twin.misconceptions.values():
            if m.kc_id in topic_kcs and m.status in {"suspected", "confirmed"}:
                hint = misc_lookup[m.misconception_id].remediation_hint if m.misconception_id in misc_lookup else ""
                active_miscs.append((1 if m.status == "confirmed" else 0, m.support_count, m.name, hint, False))
        for d in twin.dynamic_misconceptions:
            if d.kc_id in topic_kcs and d.status in {"suspected", "confirmed"}:
                active_miscs.append((1 if d.status == "confirmed" else 0, d.occurrences, d.name, d.remediation_hint or d.error_pattern, True))
        active_miscs.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if active_miscs:
            _, _, top_name, top_hint, is_dyn = active_miscs[0]
            tag = "定向纠偏(个性错因)" if is_dyn else "定向纠偏"
            actions.append(f"{tag}：{top_name}")
            hint_clause = f"可参考切入点：{top_hint}" if top_hint else "建议用具体反例制造认知冲突。"
            cues.append(f"• 优先处理活跃误解「{top_name}」：{hint_clause}")

        # 2) Repeated-explanation strategy switch cue
        for kid in topic_kcs:
            rec = twin.kc_evidence_ledger.get(kid)
            if rec and rec.explain_count >= 2 and rec.gate_status in {"struggling", "needs_verification"} and kid in kc_map:
                actions.append(f"策略换法：{kc_map[kid].name}")
                cues.append(
                    f"• 「{kc_map[kid].name}」已讲解 {rec.explain_count} 次但仍未独立过关，本轮请主动更换表征（如几何图像 plot / 特值反例 / 拆小步），切勿重复旧讲法。"
                )
                break

        # 3) Pending verification cue (2-consecutive unassisted transfer gate & anti-illusion timing)
        just_self_reported = any(
            d.update_type == "observation" and ("口头" in d.reason or "提示下" in d.reason)
            for d in twin.last_turn_deltas
        )
        yellow_on_topic = [k for k in topic_kcs if k in twin.pending_verify_kcs and k in kc_map]
        yellow_carryover = [k for k in twin.pending_verify_kcs if k in kc_map and k not in topic_kcs]
        if yellow_on_topic and not active_miscs:
            yk = yellow_on_topic[0]
            y_rec = twin.kc_evidence_ledger.get(yk)
            if y_rec and y_rec.recent_independent_outcomes[-1:] == [1]:
                # Already passed 1st independent check -> suggest 2nd transfer check using an adjacent DAG node
                adj = [nb for nb in children_map.get(yk, []) + parents_map.get(yk, []) if nb in kc_map]
                adj_clause = f"，可结合相邻知识点「{kc_map[adj[0]].name}」出一道轻度综合迁移题" if adj else ""
                actions.append(f"迁移验证：{kc_map[yk].name}")
                cues.append(
                    f"• 「{kc_map[yk].name}」已无提示独立做对 1 次，还差第 2 次独立验证即可确认掌握{adj_clause}；若节奏合适可在末尾调用 [[ISSUE_PROBE:...]]。"
                )
            elif just_self_reported:
                actions.append(f"反假懂排雷：{kc_map[yk].name}")
                cues.append(
                    f"• 学生刚口头表示听懂或在提示下完成「{kc_map[yk].name}」——这是极佳的“反假懂排雷”时机！请温和肯定后，在末尾通过 [[ISSUE_PROBE:...]] 挂载 1 道无提示微变式卡片检验（正文勿剧透题目）。"
                )
            else:
                actions.append(f"无提示验证：{kc_map[yk].name}")
                cues.append(
                    f"• 「{kc_map[yk].name}」处于待独立验证状态（尚未获无提示独立作答），可根据对话节奏选择口头轻追问，或在合适时机调用 [[ISSUE_PROBE:...]] 验真。"
                )
        elif yellow_carryover and not active_miscs:
            pk = yellow_carryover[0]
            actions.append(f"闭环复核：{kc_map[pk].name}")
            cues.append(
                f"• 提醒：前序知识点「{kc_map[pk].name}」仍处于待独立验证状态，待当前问题解决后，若节奏合适可顺势用 1 道简短无提示小问复核。"
            )

        # 4) Authoritative DAG prerequisite backtrack cue (only when prerequisite is actually struggling)
        weak_prereqs: list[tuple[str, int]] = []
        for kc in topic_kcs:
            for p in parents_map.get(kc, []):
                p_rec = twin.kc_evidence_ledger.get(p)
                if p_rec and p_rec.gate_status == "struggling":
                    weak_prereqs.append((p, p_rec.unassisted_wrong + p_rec.hinted_wrong))
        weak_prereqs.sort(key=lambda x: x[1], reverse=True)
        if weak_prereqs:
            p_id, _ = weak_prereqs[0]
            extra_kcs.append(p_id)
            actions.append(f"先修回退：{kc_map[p_id].name}")
            cues.append(
                f"• 权威 DAG 显示先修点「{kc_map[p_id].name}」目前薄弱，建议先用 1-2 句把该前置概念垫稳，再回到当前题。"
            )

        # 5) Student-led focus vs DAG-guided next-step transition after passing current topic
        all_green = bool(topic_kcs) and all(
            twin.kc_evidence_ledger.get(k) and twin.kc_evidence_ledger[k].gate_status == "verified_mastered"
            for k in topic_kcs
        )
        if all_green and not active_miscs:
            next_candidates: list[str] = []
            for k in topic_kcs:
                for c in children_map.get(k, []):
                    c_rec = twin.kc_evidence_ledger.get(c)
                    if c not in kc_map or (c_rec and c_rec.gate_status == "verified_mastered"):
                        continue
                    prereqs_ok = all(
                        not (twin.kc_evidence_ledger.get(p) and twin.kc_evidence_ledger[p].gate_status == "struggling")
                        for p in parents_map.get(c, [])
                    )
                    if prereqs_ok and c not in next_candidates:
                        next_candidates.append(c)
            if next_candidates:
                fk = next_candidates[0]
                alt = f"或「{kc_map[next_candidates[1]].name}」" if len(next_candidates) > 1 else ""
                actions.append(f"ZPD进阶：{kc_map[fk].name}")
                cues.append(
                    f"• 当前问题已连续 2 次独立通过！请先肯定学生，再依据权威 DAG 在对话里自然提议下一站：推荐接着学习「{kc_map[fk].name}」{alt}（同时询问学生是否还有其他想问的题）。"
                )
        elif topic_kcs:
            cues.append("• 当前仍以彻底解决学生正在讨论的问题为主，不要强行切换到无关章节。")

        # 6) Lightweight diagnostic probe when nothing urgent is pending
        if not actions and self.probing_mode != "none":
            cooled = recently_probed_names or set()
            neighbors: list[str] = []
            for kc in topic_kcs:
                for nb in parents_map.get(kc, []) + children_map.get(kc, []):
                    nb_rec = twin.kc_evidence_ledger.get(nb)
                    if (
                        nb in kc_map
                        and nb not in topic_kcs
                        and kc_map[nb].name not in cooled
                        and (not nb_rec or nb_rec.gate_status == "unseen")
                    ):
                        neighbors.append(nb)
            if neighbors:
                probe_id = neighbors[0]
                actions.append(f"诊断摸底：{kc_map[probe_id].name}")
                cues.append(
                    f"• 若本轮讲解已收尾且无需学生继续补算当前题，可顺势用 1 个小问摸底相邻未测点「{kc_map[probe_id].name}」。"
                )

        if not cues:
            cues.append("• 请结合上方认知体检仪表盘自主决定最佳教学步：先诊断病因，再短步引导，最后用无提示小问验真。")

        return "\n".join(cues), actions, extra_kcs

    def _build_teach_messages(
        self,
        *,
        student_message: str,
        history: list[ChatMessage],
        twin: CognitiveTwinState,
        material_id: str,
        compacted_summary: str = "",
        compacted_up_to: int = 0,
    ) -> tuple[list[dict[str, str]], list[str], list[str], list[str], set[str]]:
        mat: TeachingMaterial = self.materials.get(material_id)
        diag_kcs = [d.kc_id for d in twin.last_turn_deltas if d.update_type == "observation"]
        kw_kcs = _detect_topic_kcs(student_message, self.ontology)
        topic_kcs = list(dict.fromkeys(diag_kcs + kw_kcs))[:3]
        recently_probed: set[str] = set()
        used_anchors: set[str] = set()
        for msg in [m for m in history if m.role == "teacher"]:
            for ref in msg.material_refs:
                m_anc = re.match(r"\[([^\]]+)\]", ref.strip())
                if m_anc:
                    used_anchors.add(m_anc.group(1).strip())
        for msg in [m for m in history if m.role == "teacher"][-3:]:
            for act in msg.pedagogical_actions:
                if act.startswith("诊断摸底：") or act.startswith("EVI主动探测："):
                    recently_probed.add(act.split("：", 1)[1].strip())
        policy_text, policy_actions, extra_kcs = self._plan_pedagogical_policy(
            twin, topic_kcs, recently_probed_names=recently_probed
        )
        retrieval_kcs = list(dict.fromkeys(topic_kcs + extra_kcs))[:4]
        active_misc_ids = [
            m.misconception_id
            for m in twin.misconceptions.values()
            if m.status in {"suspected", "confirmed"}
        ]
        has_struggling = any(
            twin.kc_evidence_ledger.get(k) and twin.kc_evidence_ledger[k].gate_status == "struggling"
            for k in topic_kcs
        )
        all_verified = bool(topic_kcs) and all(
            twin.kc_evidence_ledger.get(k) and twin.kc_evidence_ledger[k].gate_status == "verified_mastered"
            for k in topic_kcs
        )
        zpd_level = "low" if has_struggling else ("high" if all_verified else "mid")

        sections = self.materials.retrieve_for_diagnosis(
            material_id,
            target_kcs=topic_kcs,
            active_misconception_ids=active_misc_ids,
            weak_prereq_kcs=extra_kcs,
            exclude_anchors=used_anchors,
            zpd_level=zpd_level,
            query_text=student_message,
            top_k=3,
        )
        allowed_anchors = {s.source_anchor for s in sections if s.source_anchor}
        mat_text = "\n\n".join(
            f"【[{s.source_anchor or '§'}] {CASE_TYPE_LABELS.get(s.case_type, '讲义片段')} · {s.title}】\n{s.content}"
            for s in sections
        )
        mat_refs = [f"[{s.source_anchor}] {s.title}" if s.source_anchor else s.title for s in sections]

        relevant_misc = [
            f"- [{m.id}] {m.name}（根因：{m.root_cause}；反例/纠偏思路：{m.remediation_hint}）"
            for m in self.ontology.misconceptions
            if m.kc_id in retrieval_kcs
        ][:4]
        misc_prior = "\n".join(relevant_misc) or "结合微积分常见易错点自然启发学生。"

        compacted_block = (
            f"\n【本节课早期板书笔记（已自动压缩；掌握度与误解状态以上方体检仪表盘为准）】\n{compacted_summary.strip()}\n"
            if compacted_summary.strip()
            else ""
        )

        sys_prompt = render_prompt(
            "teacher_system",
            material_name=mat.name,
            material_style=mat.style,
            pedagogical_focus=mat.pedagogical_focus,
            allowed_anchors_str=", ".join(f"[{a}]" for a in sorted(allowed_anchors)) or "无",
            mat_text=mat_text,
            misc_prior=misc_prior,
            twin_brief=self._format_twin_brief(twin, topic_kcs=topic_kcs),
            compacted_blackboard=compacted_block,
            policy_text=policy_text,
        )

        messages = [{"role": "system", "content": sys_prompt}]
        start_idx = max(0, min(compacted_up_to, len(history)))
        active_history = history[start_idx:]
        for msg in active_history[-30:]:
            messages.append(
                {"role": "user" if msg.role == "student" else "assistant", "content": msg.content}
            )
        messages.append({"role": "user", "content": student_message})
        return messages, topic_kcs, mat_refs, policy_actions, allowed_anchors

    async def teach_turn(
        self,
        *,
        student_message: str,
        history: list[ChatMessage],
        twin: CognitiveTwinState,
        material_id: str,
        llm: UnifiedLLMClient,
        fast_llm: UnifiedLLMClient | None = None,
        compacted_summary: str = "",
        compacted_up_to: int = 0,
    ) -> tuple[str, CognitiveTwinState, list[str], list[str], list[str], dict[str, Any] | None]:
        """Two-stage POMDP turn: pre-teaching diagnosis -> autonomous teaching -> post-teaching transition."""
        sensor_llm = fast_llm or llm
        # 1) Pre-teaching diagnosis: P_hat_{t-1} -> P_hat_t(diag)
        diag_twin = await self.estimator.update_from_observation(
            twin=twin,
            ontology=self.ontology,
            history=history,
            student_message=student_message,
            llm=sensor_llm,
        )

        # 2) Policy & material retrieval grounded on fresh P_hat_t(diag) + autonomous teaching prompt
        messages, topic_kcs, mat_refs, policy_actions, allowed_anchors = self._build_teach_messages(
            student_message=student_message,
            history=history,
            twin=diag_twin,
            material_id=material_id,
            compacted_summary=compacted_summary,
            compacted_up_to=compacted_up_to,
        )
        resp = await llm.complete(messages, temperature=0.4, max_tokens=2400, purpose="calculus_teach")
        clean_reply, probe_request = extract_probe_directive(resp.content.strip())
        teacher_reply = _audit_source_anchors(clean_reply, allowed_anchors)
        if not teacher_reply:
            teacher_reply = "这个问题抓得很准！我们先把题目对应的微积分前提条件核对清楚，再一步步看关键推导。你能先说说你刚才第一步是怎么想的吗？"

        # 3) Post-teaching transition prediction: P_hat_t(diag) -> P_hat_t
        updated_twin = await self.estimator.predict_after_teaching(
            diag_twin=diag_twin,
            ontology=self.ontology,
            target_kcs=topic_kcs,
            teacher_reply=teacher_reply,
            policy_actions=policy_actions,
            llm=sensor_llm,
        )
        final_kcs = list(dict.fromkeys([d.kc_id for d in updated_twin.last_turn_deltas] + topic_kcs))[:4]
        return teacher_reply, updated_twin, final_kcs, mat_refs, policy_actions, probe_request

    async def teach_turn_stream(
        self,
        *,
        student_message: str,
        history: list[ChatMessage],
        twin: CognitiveTwinState,
        material_id: str,
        llm: UnifiedLLMClient,
        fast_llm: UnifiedLLMClient | None = None,
        compacted_summary: str = "",
        compacted_up_to: int = 0,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Two-stage POMDP streaming turn with silent [[ISSUE_PROBE:...]] directive stripping."""
        sensor_llm = fast_llm or llm
        # 1) Pre-teaching diagnosis: P_hat_{t-1} -> P_hat_t(diag)
        diag_twin = await self.estimator.update_from_observation(
            twin=twin,
            ontology=self.ontology,
            history=history,
            student_message=student_message,
            llm=sensor_llm,
        )

        # 2) Policy & material retrieval grounded on fresh P_hat_t(diag), then stream natural reply
        messages, topic_kcs, mat_refs, policy_actions, allowed_anchors = self._build_teach_messages(
            student_message=student_message,
            history=history,
            twin=diag_twin,
            material_id=material_id,
            compacted_summary=compacted_summary,
            compacted_up_to=compacted_up_to,
        )
        parts: list[str] = []
        pending_buf = ""
        holding_directive = False

        async for chunk in llm.stream(messages, temperature=0.4, max_tokens=2400, purpose="calculus_teach"):
            parts.append(chunk)
            if holding_directive:
                pending_buf += chunk
                continue
            pending_buf += chunk
            idx = pending_buf.find("[[")
            if idx != -1:
                if idx > 0:
                    yield ("token", pending_buf[:idx])
                pending_buf = pending_buf[idx:]
                holding_directive = True
            elif pending_buf.endswith("["):
                if len(pending_buf) > 1:
                    yield ("token", pending_buf[:-1])
                pending_buf = "["
            else:
                if pending_buf:
                    yield ("token", pending_buf)
                    pending_buf = ""

        # Flush any trailing buffered text that turned out NOT to be a probe directive
        if pending_buf:
            flushed, _ = extract_probe_directive(pending_buf)
            if flushed:
                yield ("token", flushed)

        clean_reply, probe_request = extract_probe_directive("".join(parts).strip())
        teacher_reply = _audit_source_anchors(clean_reply, allowed_anchors)
        if not teacher_reply:
            teacher_reply = "这个问题抓得很准！我们先把题目对应的微积分前提条件核对清楚，再一步步看关键推导。你能先说说你刚才第一步是怎么想的吗？"
            yield ("token", teacher_reply)

        # 3) Post-teaching transition prediction: P_hat_t(diag) -> P_hat_t
        updated_twin = await self.estimator.predict_after_teaching(
            diag_twin=diag_twin,
            ontology=self.ontology,
            target_kcs=topic_kcs,
            teacher_reply=teacher_reply,
            policy_actions=policy_actions,
            llm=sensor_llm,
        )
        final_kcs = list(dict.fromkeys([d.kc_id for d in updated_twin.last_turn_deltas] + topic_kcs))[:4]
        yield ("done", (teacher_reply, updated_twin, final_kcs, mat_refs, policy_actions, probe_request))

    async def stream_probe_followup(
        self,
        *,
        exercise: MicroExercise,
        twin: CognitiveTwinState,
        material_id: str,
        llm: UnifiedLLMClient,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Stream concise, clinical remediation or advancement right after objective probe grading."""
        misc_map = self.ontology.misconception_map()
        kc_map = self.ontology.kc_map()
        children_map = self.ontology.children_map()
        parents_map = self.ontology.parents_map()

        primary_kc = exercise.kc_ids[0] if exercise.kc_ids else ""
        primary_rec = twin.kc_evidence_ledger.get(primary_kc) if primary_kc else None
        is_ok = bool(exercise.is_correct)
        triggered = exercise.triggered_misconception_ids or []
        cleared = exercise.cleared_misconception_ids or []

        # Build concise next-step cue based on updated evidence gate & DAG
        if is_ok and primary_rec and primary_rec.gate_status == "verified_mastered":
            next_cands = [
                c
                for c in children_map.get(primary_kc, [])
                if c in kc_map
                and not (twin.kc_evidence_ledger.get(c) and twin.kc_evidence_ledger[c].gate_status == "verified_mastered")
                and all(
                    not (twin.kc_evidence_ledger.get(p) and twin.kc_evidence_ledger[p].gate_status == "struggling")
                    for p in parents_map.get(c, [])
                )
            ]
            if next_cands:
                next_step_cue = (
                    f"「{kc_map[primary_kc].name}」已连续独立过关并确认掌握！请肯定学生，"
                    f"并顺势提议下一站学习「{kc_map[next_cands[0]].name}」（同时询问是否还有其他想问的题）。"
                )
            else:
                next_step_cue = f"「{kc_map[primary_kc].name}」已确认独立掌握，请肯定学生并询问下一道想攻克的题目。"
        elif is_ok:
            next_step_cue = "本次独立作答通过（已完成 1 次验证/排雷），温和肯定后说明再独立过关 1 道变式即可彻底确认掌握。"
        else:
            next_step_cue = "不要长篇大论，直击错因给出 1 个关键反例或纠偏点，末尾留 1 个极短确认小问。"

        # Deterministic fast path in offline mock mode
        if llm.is_mock:
            if is_ok:
                cleared_names = "、".join(misc_map[m].name for m in cleared if m in misc_map)
                clear_clause = f"，并成功避开了易错雷区「{cleared_names}」" if cleared_names else ""
                text = f"答对了{clear_clause}！\n\n{exercise.explanation}\n\n"
                if primary_rec and primary_rec.gate_status == "verified_mastered" and primary_kc in kc_map:
                    text += f"「{kc_map[primary_kc].name}」已连续独立通过，确认掌握！你还有其他想攻克的题，还是继续沿着微积分知识图谱往下一站推进？"
                else:
                    text += "这次无提示独立完成得很稳！我们再过 1 道轻微变式题就能彻底锁定掌握，随时可以继续提问。"
            else:
                if triggered:
                    hit_lines = "\n".join(
                        f"- 命中经典误解 **{misc_map[m].name}**：{misc_map[m].remediation_hint}"
                        for m in triggered
                        if m in misc_map
                    )
                    text = f"这题踩中了一个非常经典的思维陷阱（正确答案：`{exercise.correct_answer}`）：\n\n{hit_lines}\n\n{exercise.explanation}\n\n你能用一句话说说刚才那一步为什么不能直接那样代换吗？"
                else:
                    text = f"这一步还差一点（正确答案：`{exercise.correct_answer}`）。\n\n{exercise.explanation}\n\n我们把刚才卡住的那一步再核对一下，你觉得是哪一步符号或公式用偏了？"
            yield ("token", text)
            yield ("done", (text, []))
            return

        sections = self.materials.retrieve_for_diagnosis(
            material_id,
            target_kcs=exercise.kc_ids,
            active_misconception_ids=triggered or exercise.misconception_ids,
            weak_prereq_kcs=[],
            zpd_level="low" if not is_ok else "mid",
            query_text=exercise.stem,
            top_k=2,
        )
        allowed_anchors = {s.source_anchor for s in sections if s.source_anchor}
        mat_text = "\n\n".join(
            f"【[{s.source_anchor or '§'}] {CASE_TYPE_LABELS.get(s.case_type, '讲义片段')} · {s.title}】\n{s.content}"
            for s in sections
        ) or "无额外讲义片段"
        mat_refs = [f"[{s.source_anchor}] {s.title}" if s.source_anchor else s.title for s in sections]

        if is_ok:
            misc_ctx = (
                "\n".join(f"- 已排雷/免疫：{misc_map[m].name}" for m in cleared if m in misc_map)
                or "本次无提示独立答对"
            )
            grade_summary = f"正确（判题方式：{'SymPy 符号等价验算' if exercise.grading_method == 'sympy' else '诊断选择题'}）"
        else:
            misc_ctx = (
                "\n".join(
                    f"- 命中误解：{misc_map[m].name} | 根因：{misc_map[m].root_cause} | 纠偏反例：{misc_map[m].remediation_hint}"
                    for m in triggered
                    if m in misc_map
                )
                or "未命中预设陷阱，属于一般推导或计算失误"
            )
            grade_summary = f"错误（判题方式：{'SymPy 符号等价验算' if exercise.grading_method == 'sympy' else '诊断选择题'}）"

        prompt = render_prompt(
            "teacher_probe_followup",
            allowed_anchors_str=", ".join(f"[{a}]" for a in sorted(allowed_anchors)) or "无",
            stem=exercise.stem,
            student_answer=exercise.student_answer or "",
            correct_answer=exercise.correct_answer,
            grade_summary=grade_summary,
            misconception_context=misc_ctx,
            explanation=exercise.explanation,
            mat_text=mat_text,
            next_step_cue=next_step_cue,
        )
        parts: list[str] = []
        async for chunk in llm.stream(
            [{"role": "system", "content": prompt}, {"role": "user", "content": "请给出针对性临床反馈。"}],
            temperature=0.35,
            max_tokens=900,
            purpose="probe_followup",
        ):
            parts.append(chunk)
            yield ("token", chunk)

        reply = _audit_source_anchors("".join(parts).strip(), allowed_anchors)
        if not reply:
            reply = exercise.explanation or "我们把这道探针题的关键一步再核对一下。"
            yield ("token", reply)
        yield ("done", (reply, mat_refs))
