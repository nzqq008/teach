from __future__ import annotations

import re
from typing import Any, AsyncIterator, Literal

from app.calculus.materials import TeachingMaterialStore
from app.calculus.models import (
    CalculusOntology,
    ChatMessage,
    CognitiveTwinState,
    TeachingMaterial,
)
from app.engine.twin_estimator import CalculusCognitiveTwinEstimator, TwinEstimatorInterface
from app.llm.client import UnifiedLLMClient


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
        ("concavity_taylor", ["拐点", "凹凸", "泰勒", "二阶导"]),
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

    def _format_twin_brief(self, twin: CognitiveTwinState) -> str:
        kc_map = self.ontology.kc_map()
        weak = sorted(
            [(kc_id, twin.mastery[kc_id], twin.uncertainty[kc_id]) for kc_id in twin.observed_kcs],
            key=lambda x: x[1],
        )[:4]
        weak_str = (
            "；".join(f"{kc_map[k].name}(掌握度≈{int(m*100)}%, 不确定度{int(u*100)}%)" for k, m, u in weak)
            if weak
            else "尚处于初次摸底阶段"
        )
        active_misc = [
            f"{m.name}({m.status}, p={m.probability:.2f})"
            for m in twin.misconceptions.values()
            if m.status in {"suspected", "confirmed"} and m.probability >= 0.45
        ][:4]
        active_dyn = [
            f"[个性错因]{d.name}({d.status}, p={d.probability:.2f}, 模式:{d.error_pattern[:32]})"
            for d in twin.dynamic_misconceptions
            if d.status in {"suspected", "confirmed"} and d.probability >= 0.45
        ][:3]
        misc_str = "；".join(active_misc + active_dyn) if (active_misc or active_dyn) else "暂未确认明显误解"
        strong = sorted(
            [(kc_id, twin.mastery[kc_id]) for kc_id in twin.observed_kcs if twin.mastery.get(kc_id, 0.5) >= 0.70],
            key=lambda x: x[1],
            reverse=True,
        )[:3]
        strong_str = "；".join(f"{kc_map[k].name}(≈{int(m*100)}%)" for k, m in strong) if strong else "尚待发掘"
        style_line = f"\n推断学习风格与习惯：{twin.inferred_style}" if twin.inferred_style else ""
        cues_line = f"\n已验证有效的讲法：{'；'.join(twin.effective_cues)}" if twin.effective_cues else ""
        ms_line = (
            f"\n长程教学里程碑（避免重复讲已掌握内容）：{' | '.join(twin.lesson_milestones[-6:])}"
            if twin.lesson_milestones
            else ""
        )
        return (
            f"当前判断摘要：{twin.summary}\n"
            f"已观测薄弱点：{weak_str}\n"
            f"已观测优势点（可用于类比迁移）：{strong_str}\n"
            f"疑似/已确认误解：{misc_str}{style_line}{cues_line}{ms_line}"
        )

    def _plan_pedagogical_policy(
        self,
        twin: CognitiveTwinState,
        topic_kcs: list[str],
        recently_probed_names: set[str] | None = None,
    ) -> tuple[str, list[str], list[str]]:
        """Translate inferred twin P_hat_t into explicit ZPD, prerequisite, remediation & probing actions."""
        kc_map = self.ontology.kc_map()
        parents_map = self.ontology.parents_map()
        children_map = self.ontology.children_map()
        actions: list[str] = []
        directives: list[str] = []
        extra_kcs: list[str] = []

        # 1) Closed-loop retention verification for previous turn's taught KCs
        pending_check = [k for k in twin.pending_verify_kcs if k in kc_map and k not in topic_kcs]
        if pending_check:
            pk = pending_check[0]
            actions.append(f"闭环复核：{kc_map[pk].name}")
            directives.append(
                f"【闭环复核】上一轮刚讲解过「{kc_map[pk].name}」，若上下文允许，可顺口确认学生是否真正避开了之前的易错点。"
            )

        # 2) Active misconception remediation priority (static catalog + open-world dynamic misconceptions)
        active_miscs: list[tuple[float, str, str, bool]] = [
            (m.probability, m.name, "", False)
            for m in twin.misconceptions.values()
            if m.kc_id in topic_kcs and m.status in {"suspected", "confirmed"} and m.probability >= 0.40
        ]
        for d in twin.dynamic_misconceptions:
            if d.kc_id in topic_kcs and d.status in {"suspected", "confirmed"} and d.probability >= 0.40:
                active_miscs.append((d.probability, d.name, d.remediation_hint or d.error_pattern, True))
        active_miscs.sort(key=lambda x: x[0], reverse=True)
        if active_miscs:
            top_p, top_name, top_hint, is_dyn = active_miscs[0]
            tag = "定向纠偏(个性错因)" if is_dyn else "定向纠偏"
            actions.append(f"{tag}：{top_name}")
            hint_clause = f"建议切入点：{top_hint}。" if top_hint else ""
            directives.append(
                f"【优先纠偏】学生疑似存在「{top_name}」(p={top_p:.2f})，务必用具体反例或对比自然戳破该误区，再引出正确条件。{hint_clause}"
            )

        # 3) Prerequisite gap scaffolding (DAG parent check)
        weak_prereqs = []
        for kc in topic_kcs:
            for p in parents_map.get(kc, []):
                if twin.mastery.get(p, 0.5) < 0.46:
                    weak_prereqs.append((p, twin.mastery[p]))
        weak_prereqs.sort(key=lambda x: x[1])
        if weak_prereqs:
            p_id, p_val = weak_prereqs[0]
            extra_kcs.append(p_id)
            actions.append(f"先修铺垫：{kc_map[p_id].name}")
            directives.append(
                f"【先修铺垫】推断先修知识点「{kc_map[p_id].name}」偏弱(≈{int(p_val*100)}%)，讲解前先用1-2句把前置概念垫稳，避免跳步。"
            )

        # 4) ZPD adaptive scaffolding depth based on topic mastery
        avg_m = sum(twin.mastery.get(k, 0.5) for k in topic_kcs) / max(1, len(topic_kcs))
        if avg_m < 0.45:
            actions.append("ZPD策略：拆步直觉引导")
            directives.append("【节奏控制-低掌握】拆细推理步骤，优先给具体数值/几何直觉例子，末尾提一个低门槛引导小问。")
            strong_anchors = [
                (k, twin.mastery[k])
                for k in twin.observed_kcs
                if k not in topic_kcs and k in kc_map and twin.mastery.get(k, 0.5) >= 0.70
            ]
            if strong_anchors:
                strong_anchors.sort(key=lambda x: x[1], reverse=True)
                sk = strong_anchors[0][0]
                actions.append(f"优势迁移：{kc_map[sk].name}")
                directives.append(
                    f"【个性化优势迁移】学生已较好掌握「{kc_map[sk].name}」，讲解当前薄弱点时可自然借用它的思路作类比桥接。"
                )
        elif avg_m <= 0.72:
            actions.append("ZPD策略：半提示启发追问")
            directives.append("【节奏控制-中掌握】直击关键转折步，给半提示让学生自己补全核心步骤，避免从头复述基础定义。")
        else:
            actions.append("ZPD策略：边界反例深化")
            directives.append("【节奏控制-高掌握】跳过基础铺垫，直接抛出边界条件反例或进阶变式检验其稳固度。")
            # 6) DAG Curriculum Frontier Navigator: advance smoothly once prerequisites are ready
            if not active_miscs:
                frontiers = []
                for kid, kc_obj in kc_map.items():
                    if kid in topic_kcs or twin.mastery.get(kid, 0.5) >= 0.68:
                        continue
                    prereqs = parents_map.get(kid, [])
                    if prereqs and all(twin.mastery.get(p, 0.5) >= 0.62 for p in prereqs):
                        is_child = any(p in topic_kcs for p in prereqs)
                        frontiers.append((1 if is_child else 0, twin.uncertainty.get(kid, 0.9), kid))
                if frontiers:
                    frontiers.sort(reverse=True)
                    fk = frontiers[0][2]
                    actions.append(f"进阶导航：{kc_map[fk].name}")
                    directives.append(
                        f"【课程进阶导航】当前点已较稳固且先修达标，可在收尾时自然引出下一进阶主题「{kc_map[fk].name}（{kc_map[fk].module}）」，保持长期学习连贯性。"
                    )

        # 5) Active Probing Policy: Extrapolation-First & Non-Intrusive EVI | prompt_only | none
        if self.probing_mode == "prompt_only":
            actions.append("纯Prompt探测：关联追问")
            directives.append(
                "【关联探索】在回复结尾自然顺口提一个与当前主题相关的微积分关联小问，顺便了解一下学生的掌握情况。"
            )
        elif self.probing_mode == "evi":
            # Pedagogical guardrail: never interrupt when current topic has an urgent active misconception or very low mastery
            if active_miscs or avg_m < 0.42:
                actions.append("教学优先：暂缓主动探测")
            else:
                misc_per_kc: dict[str, int] = {}
                for m in self.ontology.misconceptions:
                    misc_per_kc[m.kc_id] = misc_per_kc.get(m.kc_id, 0) + 1

                neighbors: set[str] = set()
                for kc in topic_kcs:
                    neighbors.update(parents_map.get(kc, []))
                    neighbors.update(children_map.get(kc, []))

                # Restrict candidates to current or adjacent (+/-1) chapter to prevent abrupt cross-chapter jumps
                mod_order = {m: idx for idx, m in enumerate(self.ontology.modules)}
                topic_mod_idxs = {mod_order[kc_map[k].module] for k in topic_kcs if k in kc_map and kc_map[k].module in mod_order}
                nearby_modules = {
                    m for m, idx in mod_order.items()
                    if not topic_mod_idxs or any(abs(idx - t_idx) <= 1 for t_idx in topic_mod_idxs)
                }

                # Prefer direct prerequisites (parents) and same/adjacent-chapter neighbors
                cooled = recently_probed_names or set()
                pool = [
                    nb for nb in neighbors
                    if nb not in topic_kcs and nb in kc_map
                    and kc_map[nb].module in nearby_modules
                    and twin.uncertainty.get(nb, 0.9) >= 0.65
                    and kc_map[nb].name not in cooled
                ]
                if not pool:
                    pool = [
                        k for k in kc_map
                        if k not in topic_kcs
                        and kc_map[k].module in nearby_modules
                        and twin.uncertainty.get(k, 0.9) >= 0.68
                        and kc_map[k].name not in cooled
                    ]

                def _unobserved_ancestors(kc_id: str) -> int:
                    seen: set[str] = {kc_id}
                    stack = list(parents_map.get(kc_id, []))
                    cnt = 0
                    while stack:
                        cur = stack.pop()
                        if cur in seen:
                            continue
                        seen.add(cur)
                        if twin.uncertainty.get(cur, 0.9) >= 0.65:
                            cnt += 1
                        stack.extend(parents_map.get(cur, []))
                    return min(cnt, 6)

                def _evi(kc_id: str) -> float:
                    u = twin.uncertainty.get(kc_id, 0.9)
                    deg = len(parents_map.get(kc_id, [])) + len(children_map.get(kc_id, []))
                    m_cnt = misc_per_kc.get(kc_id, 0)
                    anc_leverage = _unobserved_ancestors(kc_id)
                    return u * (1.0 + 0.18 * deg + 0.22 * m_cnt + 0.35 * anc_leverage)

                if pool:
                    probe_id = max(pool, key=_evi)
                    probe_u = twin.uncertainty.get(probe_id, 0.9)
                    actions.append(f"EVI主动探测：{kc_map[probe_id].name}")
                    directives.append(
                        f"【高信息增益摸底（仅限收尾且单问题）】若本轮已经把当前问题讲完且不需要学生继续补完当前算式，可将结尾【唯一 1 个问题】自然过渡到相邻知识点「{kc_map[probe_id].name}」(不确定度{int(probe_u*100)}%)；"
                        "若你本轮已经留了当前题的动手算式让学生补完，则【不要】再附加第二个问题，严禁生硬写“顺便探一句”。"
                    )

        return "\n".join(directives), actions, extra_kcs

    def _build_teach_messages(
        self,
        *,
        student_message: str,
        history: list[ChatMessage],
        twin: CognitiveTwinState,
        material_id: str,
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
                if act.startswith("EVI主动探测："):
                    recently_probed.add(act.split("：", 1)[1].strip())
        policy_text, policy_actions, extra_kcs = self._plan_pedagogical_policy(
            twin, topic_kcs, recently_probed_names=recently_probed
        )
        retrieval_kcs = list(dict.fromkeys(topic_kcs + extra_kcs))[:4]
        active_misc_ids = [
            m.misconception_id
            for m in twin.misconceptions.values()
            if m.status in {"suspected", "confirmed"} and m.probability >= 0.40
        ]
        avg_m = sum(twin.mastery.get(k, 0.5) for k in topic_kcs) / max(1, len(topic_kcs))
        zpd_level = "low" if avg_m < 0.45 else ("high" if avg_m >= 0.72 else "mid")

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

        # Relevant misconception prior for teacher expertise (domain prior, NOT student truth)
        relevant_misc = [
            f"- {m.name}（根因：{m.root_cause}；纠偏思路：{m.remediation_hint}）"
            for m in self.ontology.misconceptions
            if m.kc_id in retrieval_kcs
        ][:4]
        misc_prior = "\n".join(relevant_misc) or "结合一元微积分常见易错点自然启发学生。"

        sys_prompt = (
            "你是一位精通大学微积分（一元与多元）的优秀一线教师，正在与学生进行一对一自然课堂对话。\n"
            "【真实课堂教学要求】\n"
            "1. 像真人好老师一样短步互动、直击痛点：先肯定学生思路中合理的部分，再精准点破卡点或误区，用具体例子/反例讲清“为什么”，不要一口气写成千字教材说教。\n"
            "2. 严禁使用生硬的“1.定向诊断 2.对比表 3.推导 4.清单 5.微自测”这类固定模板小标题，要自然连贯；【单问题铁律】每次回复末尾【最多只提 1 个】简短、具体的动手小问或反例追问，绝不可以在留完当前计算小问后再硬拼第二段“顺便探一句/顺便考考你”去切换无关话题。\n"
            "3. 【参照名师教学示范施教与严谨自检】下方【本轮调取的名师教学示范卡片】是针对目标知识点与学生病症匹配出的真实课堂示范（含切入视角、分步典例与反例）。请将其作为你的备课示范，自然融入对话中：基础弱时借鉴其中的几何直观与第一步拆解，踩坑时直接借其中的反例戳破，并在引用处自然标注出处（如 [同济上·§3.2 注] 或 [§1]）；严禁生硬照念，严禁编造不在可用出处列表中的编号。落笔前暗中核验定理前提与关键因子 100% 准确。\n"
            "4. 所有数学公式与函数必须规范使用 LaTeX（行内用 $...$，独立公式用 $$...$$）。当需要直观展示函数图像或几何反例（如 $y=|x|$、$y=x^3$、$\\tan x - \\sin x$）时，可附带一个 ```plot 代码块输出标准 JSON 绘图配置，格式如：{\"title\":\"标题\",\"xMin\":-3,\"xMax\":3,\"yMin\":-3,\"yMax\":3,\"functions\":[{\"label\":\"y=x^3\",\"expr\":\"x^3\"}]}。\n"
            "5. 必须严格落实下方【基于认知孪生体的本轮教学决策】，自然融入对话中（不要生硬念出系统术语或百分比）。\n\n"
            f"【当前选用教学材料】{mat.name}（风格：{mat.style}）\n"
            f"教学侧重：{mat.pedagogical_focus}\n"
            f"【本轮调取的名师教学示范卡片（可用出处：{', '.join(f'[{a}]' for a in sorted(allowed_anchors)) or '无'}）】\n{mat_text}\n\n"
            f"【学科常见误解先验（供备课参考）】\n{misc_prior}\n\n"
            f"【你目前对这位学生的认知推断】\n{self._format_twin_brief(twin)}\n\n"
            f"【基于认知孪生体的本轮教学决策（请自然执行）】\n{policy_text}"
        )

        messages = [{"role": "system", "content": sys_prompt}]
        for msg in history[-6:]:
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
    ) -> tuple[str, CognitiveTwinState, list[str], list[str], list[str]]:
        """Two-stage POMDP turn: pre-teaching diagnosis -> adaptive teaching -> post-teaching transition."""
        # 1) Pre-teaching diagnosis: P_hat_{t-1} -> P_hat_t(diag)
        diag_twin = await self.estimator.update_from_observation(
            twin=twin,
            ontology=self.ontology,
            history=history,
            student_message=student_message,
            llm=llm,
        )
        # 2) Policy & material retrieval grounded on fresh P_hat_t(diag) + natural teaching prompt
        messages, topic_kcs, mat_refs, policy_actions, allowed_anchors = self._build_teach_messages(
            student_message=student_message, history=history, twin=diag_twin, material_id=material_id
        )
        resp = await llm.complete(messages, temperature=0.4, max_tokens=2400, purpose="calculus_teach")
        teacher_reply = _audit_source_anchors(resp.content.strip(), allowed_anchors)
        if not teacher_reply:
            teacher_reply = "这个问题抓得很准！我们先把题目对应的微积分前提条件核对清楚，再一步步看关键推导。你能先说说你刚才第一步是怎么想的吗？"

        # 3) Post-teaching transition prediction: P_hat_t(diag) -> P_hat_t
        updated_twin = await self.estimator.predict_after_teaching(
            diag_twin=diag_twin,
            ontology=self.ontology,
            target_kcs=topic_kcs,
            teacher_reply=teacher_reply,
            policy_actions=policy_actions,
            llm=llm,
        )
        final_kcs = list(dict.fromkeys([d.kc_id for d in updated_twin.last_turn_deltas] + topic_kcs))[:4]
        return teacher_reply, updated_twin, final_kcs, mat_refs, policy_actions

    async def teach_turn_stream(
        self,
        *,
        student_message: str,
        history: list[ChatMessage],
        twin: CognitiveTwinState,
        material_id: str,
        llm: UnifiedLLMClient,
    ) -> AsyncIterator[tuple[str, Any]]:
        """Two-stage POMDP streaming turn: pre-teaching diagnosis -> stream reply -> post-teaching transition."""
        # 1) Pre-teaching diagnosis: P_hat_{t-1} -> P_hat_t(diag)
        diag_twin = await self.estimator.update_from_observation(
            twin=twin,
            ontology=self.ontology,
            history=history,
            student_message=student_message,
            llm=llm,
        )
        # 2) Policy & material retrieval grounded on fresh P_hat_t(diag), then stream natural reply
        messages, topic_kcs, mat_refs, policy_actions, allowed_anchors = self._build_teach_messages(
            student_message=student_message, history=history, twin=diag_twin, material_id=material_id
        )
        parts: list[str] = []
        async for chunk in llm.stream(messages, temperature=0.4, max_tokens=2400, purpose="calculus_teach"):
            parts.append(chunk)
            yield ("token", chunk)

        teacher_reply = _audit_source_anchors("".join(parts).strip(), allowed_anchors)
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
            llm=llm,
        )
        final_kcs = list(dict.fromkeys([d.kc_id for d in updated_twin.last_turn_deltas] + topic_kcs))[:4]
        yield ("done", (teacher_reply, updated_twin, final_kcs, mat_refs, policy_actions))
