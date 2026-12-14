from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from typing import Any

from app.calculus.models import (
    CalculusOntology,
    ChatMessage,
    CognitiveTwinState,
    DynamicMisconception,
    MicroExercise,
    MisconceptionEvidence,
    TwinDeltaItem,
)
from app.llm.client import UnifiedLLMClient

# Psychometric parameters (Hierarchical Beta-BKT + DINA Slip/Guess)
PRIOR_ALPHA, PRIOR_BETA = 2.0, 2.0
SLIP_RATE, GUESS_RATE = 0.12, 0.18
STRENGTH_WEIGHT = {"weak": 0.9, "medium": 1.8, "strong": 3.0}
EVIDENCE_LIKELIHOOD = {
    "mastered": 1.0 - GUESS_RATE,
    "partial": 0.56,
    "struggling": 0.28,
    "error": SLIP_RATE,
}
BKT_BASE_TRANSITION = {"none": 0.0, "mild": 0.08, "strong": 0.16}
MISC_LIKELIHOOD_RATIO = {"triggered": 4.5, "suspected": 2.2, "corrected": 0.26}


def _clamp(v: float, lo: float = 0.05, hi: float = 0.97) -> float:
    return round(max(lo, min(hi, float(v))), 4)


def _beta_stats(alpha: float, beta: float) -> tuple[float, float]:
    n = max(1.0, alpha + beta)
    mean = _clamp(alpha / n, 0.05, 0.97)
    uncertainty = _clamp(4.0 / (n + 0.44), 0.10, 0.90)
    return mean, uncertainty


class TwinEstimatorInterface(ABC):
    """Clean abstraction so a DeepTutor free-text memory baseline can be plugged in later."""

    @abstractmethod
    def create_initial_twin(self, ontology: CalculusOntology) -> CognitiveTwinState:
        raise NotImplementedError

    @abstractmethod
    async def update_after_turn(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        history: list[ChatMessage],
        student_message: str,
        teacher_reply: str,
        llm: UnifiedLLMClient,
    ) -> CognitiveTwinState:
        raise NotImplementedError

    async def update_from_observation(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        history: list[ChatMessage],
        student_message: str,
        llm: UnifiedLLMClient,
    ) -> CognitiveTwinState:
        """Pre-teaching cognitive diagnosis: filter student utterance into P_hat_t(diag)."""
        return await self.update_after_turn(
            twin=twin,
            ontology=ontology,
            history=history,
            student_message=student_message,
            teacher_reply="",
            llm=llm,
        )

    async def predict_after_teaching(
        self,
        diag_twin: CognitiveTwinState,
        ontology: CalculusOntology,
        target_kcs: list[str],
        teacher_reply: str,
        policy_actions: list[str] | None = None,
        llm: UnifiedLLMClient | None = None,
    ) -> CognitiveTwinState:
        """Post-teaching transition prediction: project P_hat_t(diag) -> P_hat_t after teacher's reply."""
        return diag_twin


@dataclass
class EstimatorConfig:
    """Ablation switches for controlled cognitive twin experiments (defaults match full model)."""

    enable_dag_propagation: bool = True
    enable_hierarchical_shrinkage: bool = True
    enable_post_teach_transition: bool = True


class CalculusCognitiveTwinEstimator(TwinEstimatorInterface):
    """Hierarchical Beta-BKT + 2-Hop Asymmetric DAG + Closed-Loop Verification Cognitive Twin."""

    def __init__(self, config: EstimatorConfig | None = None) -> None:
        self.config = config or EstimatorConfig()

    def create_initial_twin(self, ontology: CalculusOntology) -> CognitiveTwinState:
        m0, u0 = _beta_stats(PRIOR_ALPHA, PRIOR_BETA)
        modules = list(dict.fromkeys(kc.module for kc in ontology.kcs))
        return CognitiveTwinState(
            turn=0,
            mastery={kc.id: m0 for kc in ontology.kcs},
            uncertainty={kc.id: u0 for kc in ontology.kcs},
            beta_alpha={kc.id: PRIOR_ALPHA for kc in ontology.kcs},
            beta_beta={kc.id: PRIOR_BETA for kc in ontology.kcs},
            latent_theta=0.50,
            module_theta={mod: 0.50 for mod in modules},
            inferred_learning_rate=0.18,
            pending_verify_kcs=[],
            misconceptions={
                m.id: MisconceptionEvidence(
                    misconception_id=m.id, name=m.name, kc_id=m.kc_id, probability=0.20, status="unobserved"
                )
                for m in ontology.misconceptions
            },
            observed_kcs=[],
            summary="刚进入微积分课堂，各知识点处于分层 Beta(2,2) 先验状态，尚待通过对话证据收敛。",
            last_turn_deltas=[],
        )

    async def update_after_turn(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        history: list[ChatMessage],
        student_message: str,
        teacher_reply: str,
        llm: UnifiedLLMClient,
    ) -> CognitiveTwinState:
        kc_list = "\n".join(f"- {k.id}: {k.name}（{k.module}）" for k in ontology.kcs)
        misc_list = "\n".join(f"- {m.id} [{m.kc_id}]: {m.name} | 表现:{m.error_manifestation}" for m in ontology.misconceptions)
        recent = "\n".join(f"{'学生' if m.role == 'student' else '教师'}: {m.content[:220]}" for m in history[-4:])
        pending_str = "、".join(twin.pending_verify_kcs) if twin.pending_verify_kcs else "无"

        prompt = (
            "你是微积分教师后台的认知证据提取器。请严格依据对话提取【离散认知证据】，不要编造未出现的知识点。\n"
            f"【上轮待验证知识点】：{pending_str}（若学生本轮正确运用则记 mastered/partial，若重复犯错则记 error）\n"
            "【严格输出JSON】：\n"
            '{"kc_observations":[{"kc_id":"...","evidence_type":"mastered|partial|struggling|error",'
            '"evidence_strength":"weak|medium|strong","teaching_effectiveness":"none|mild|strong","reason":"..."}],'
            '"misconception_updates":[{"misconception_id":"...","signal":"triggered|suspected|corrected","evidence":"..."}],'
            '"summary":"用1-2句自然中文总结老师目前对学生微积分掌握状态的认识"}\n\n'
            f"【知识点列表】\n{kc_list}\n\n【经典误解列表】\n{misc_list}\n\n"
            f"【近期对话】\n{recent}\n\n【本轮学生发言】\n{student_message}\n\n【本轮教师讲解】\n{teacher_reply}"
        )
        data, _ = await llm.complete_json(
            [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1100,
            purpose="twin_update",
        )
        return self._apply_bayesian_update(twin, ontology, data, apply_transition=True)

    def _route_candidate_kcs_and_miscs(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        history: list[ChatMessage],
        student_message: str,
        max_kcs: int = 18,
    ) -> tuple[list[Any], list[Any]]:
        """Coarse-to-fine router: keeps full list when <=20 KCs, scales cleanly to 100+ full-calculus KCs."""
        if len(ontology.kcs) <= 20:
            return ontology.kcs, ontology.misconceptions

        ctx = (student_message + " " + " ".join(m.content[:160] for m in history[-2:])).lower()
        parents_map = ontology.parents_map()
        scored: list[tuple[float, Any]] = []
        for kc in ontology.kcs:
            sc = 0.0
            if kc.id in twin.pending_verify_kcs:
                sc += 6.0
            if kc.name.lower() in ctx or kc.module.lower() in ctx:
                sc += 4.0
            for ch in set(kc.name):
                if len(ch.strip()) == 1 and ch in ctx:
                    sc += 0.35
            scored.append((sc, kc))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked_ids = {kc.id for _, kc in scored[: max(8, max_kcs - 6)]}
        # Expand 1-hop prerequisites for DAG continuity
        for kid in list(picked_ids):
            for p in parents_map.get(kid, []):
                if len(picked_ids) < max_kcs:
                    picked_ids.add(p)
        cand_kcs = [k for k in ontology.kcs if k.id in picked_ids]
        cand_miscs = [m for m in ontology.misconceptions if m.kc_id in picked_ids]
        return cand_kcs, cand_miscs

    async def update_from_observation(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        history: list[ChatMessage],
        student_message: str,
        llm: UnifiedLLMClient,
    ) -> CognitiveTwinState:
        """Stage A (Pre-teaching): Diagnose student's current cognitive state from their utterance."""
        cand_kcs, cand_miscs = self._route_candidate_kcs_and_miscs(twin, ontology, history, student_message)
        kc_list = "\n".join(f"- {k.id}: {k.name}（{k.module}）" for k in cand_kcs)
        misc_list = "\n".join(f"- {m.id} [{m.kc_id}]: {m.name} | 表现:{m.error_manifestation}" for m in cand_miscs)
        dyn_active = [d for d in twin.dynamic_misconceptions if d.status != "resolved"]
        dyn_list = (
            "\n".join(f"- {d.id} [{d.kc_id}]: {d.name} | 模式:{d.error_pattern}" for d in dyn_active[:8])
            if dyn_active
            else "无"
        )
        recent = "\n".join(f"{'学生' if m.role == 'student' else '教师'}: {m.content[:220]}" for m in history[-4:])
        pending_str = "、".join(twin.pending_verify_kcs) if twin.pending_verify_kcs else "无"

        prompt = (
            "你是教师的【课前即时诊断器】。老师尚未回复，请仅依据学生刚刚的发言与近期对话，提取【离散观测证据】。\n"
            f"【上轮待验证知识点】：{pending_str}（若学生本轮正确运用则记 mastered/partial，若重复犯错则记 error）\n"
            "【严格输出JSON】：\n"
            '{"kc_observations":[{"kc_id":"...","evidence_type":"mastered|partial|struggling|error",'
            '"evidence_strength":"weak|medium|strong","reason":"..."}],'
            '"misconception_updates":[{"misconception_id":"经典误解ID或已有动态误区ID(如DYN_01)","signal":"triggered|suspected|corrected","evidence":"..."}],'
            '"new_misconceptions":[{"kc_id":"...","name":"8-18字概括新错因","error_pattern":"具体错误模式","root_cause":"根因","remediation_hint":"纠偏切入点","evidence":"学生原话摘录"}],'
            '"inferred_style":"可选：用10-25字概括观察到的学生学习偏好或思考习惯（如偏好几何直觉/容易跳前提/喜欢具体反例）",'
            '"effective_cue":"可选：若学生明确听懂了上轮某类讲法，简记一句有效的引导切入点，否则留空",'
            '"summary":"用1-2句自然中文总结老师此刻对学生当前掌握状态的诊断"}\n'
            "注意：new_misconceptions 仅在学生暴露出【经典误解列表和已有动态误区均未覆盖】的明确新错误观念时才填写，否则输出空数组 []，切勿重复。\n\n"
            f"【知识点列表】\n{kc_list}\n\n【经典误解列表】\n{misc_list}\n\n【该生已有动态误区】\n{dyn_list}\n\n"
            f"【近期对话】\n{recent}\n\n【学生刚刚的发言】\n{student_message}"
        )
        data, _ = await llm.complete_json(
            [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1000,
            purpose="twin_update",
        )
        return self._apply_bayesian_update(twin, ontology, data, apply_transition=False)

    def _propagate_prerequisite_mastery(
        self,
        nt: CognitiveTwinState,
        ontology: CalculusOntology,
        mastered_kcs: list[str],
        deltas: list[TwinDeltaItem],
    ) -> set[str]:
        """KST Transitive Prerequisite Mastery Implication: strong mastery of an advanced KC
        implies mastery of its upstream prerequisite DAG ancestors (unless contradicted by confirmed bugs)."""
        kc_map = ontology.kc_map()
        parents_map = ontology.parents_map()
        confirmed_bug_kcs = {
            m.kc_id for m in nt.misconceptions.values() if m.status == "confirmed"
        } | {
            d.kc_id for d in nt.dynamic_misconceptions if d.status == "confirmed"
        }
        updated_ancestors: set[str] = set()

        for src_kc in mastered_kcs:
            src_m = nt.mastery.get(src_kc, 0.5)
            if src_kc not in kc_map or src_m < 0.62:
                continue
            queue: deque[tuple[str, int]] = deque((p, 1) for p in parents_map.get(src_kc, []))
            visited: set[str] = {src_kc}
            while queue:
                anc, dist = queue.popleft()
                if anc in visited or anc not in kc_map or dist > 4:
                    continue
                visited.add(anc)
                for gp in parents_map.get(anc, []):
                    if gp not in visited:
                        queue.append((gp, dist + 1))

                # Safeguard: never overwrite a prerequisite that has confirmed misconceptions or verified weakness
                if anc in confirmed_bug_kcs:
                    continue
                if anc in nt.observed_kcs and nt.mastery.get(anc, 0.5) < 0.48 and nt.uncertainty.get(anc, 0.9) < 0.60:
                    continue

                decay = 0.84 ** (dist - 1)
                p_pos = _clamp(0.50 + (0.84 - 0.50) * decay, 0.62, 0.84)
                w_imp = 3.2 * (0.76 ** (dist - 1))
                prev_m, prev_u = nt.mastery.get(anc, 0.5), nt.uncertainty.get(anc, 0.9)
                if prev_m >= p_pos and prev_u <= 0.55:
                    continue

                nt.beta_alpha.setdefault(anc, PRIOR_ALPHA)
                nt.beta_beta.setdefault(anc, PRIOR_BETA)
                nt.beta_alpha[anc] = round(nt.beta_alpha[anc] + w_imp * p_pos, 4)
                nt.beta_beta[anc] = round(nt.beta_beta[anc] + w_imp * (1.0 - p_pos), 4)
                new_m, new_u = _beta_stats(nt.beta_alpha[anc], nt.beta_beta[anc])
                nt.mastery[anc], nt.uncertainty[anc] = new_m, new_u
                updated_ancestors.add(anc)

                if dist <= 3 and new_m >= 0.56 and new_u <= 0.68 and anc not in nt.observed_kcs:
                    nt.observed_kcs.append(anc)

                if abs(new_m - prev_m) >= 0.02 or (prev_u - new_u) >= 0.12:
                    deltas.append(
                        TwinDeltaItem(
                            kc_id=anc,
                            kc_name=kc_map[anc].name,
                            prev_mastery=prev_m,
                            new_mastery=new_m,
                            prev_uncertainty=prev_u,
                            new_uncertainty=new_u,
                            reason=f"由进阶知识点「{kc_map[src_kc].name}」掌握良好，沿先修图谱推断前置已掌握({dist}跳)",
                            update_type="dag_propagation",
                        )
                    )
        return updated_ancestors

    async def predict_after_teaching(
        self,
        diag_twin: CognitiveTwinState,
        ontology: CalculusOntology,
        target_kcs: list[str],
        teacher_reply: str,
        policy_actions: list[str] | None = None,
        llm: UnifiedLLMClient | None = None,
    ) -> CognitiveTwinState:
        """Stage B (Post-teaching): Lightweight LLM instructional audit -> precise BKT + symmetric misconception decay."""
        nt = diag_twin.model_copy(deep=True)
        kc_map = ontology.kc_map()
        reply_clean = teacher_reply.strip()
        if len(reply_clean) < 35:
            return nt

        covered = [k for k in dict.fromkeys(target_kcs) if k in kc_map][:4]
        if not self.config.enable_post_teach_transition:
            nt.pending_verify_kcs = covered[:3]
            return nt
        active_miscs = [
            (ev.misconception_id, ev.name)
            for ev in nt.misconceptions.values()
            if ev.status in {"suspected", "confirmed"} and ev.probability >= 0.35
        ]
        dyn_map = {d.id: d for d in nt.dynamic_misconceptions}
        for d in nt.dynamic_misconceptions:
            if d.status in {"suspected", "confirmed"} and d.probability >= 0.35:
                active_miscs.append((d.id, d.name))

        taught_eval: dict[str, tuple[str, str]] = {}
        misc_eval: dict[str, str] = {}

        if llm is not None and covered:
            kc_desc = "\n".join(f"- {k}: {kc_map[k].name}" for k in covered)
            misc_desc = "\n".join(f"- {mid}: {mname}" for mid, mname in active_miscs[:8]) or "无"
            audit_prompt = (
                "你是教学督导，请严格依据【教师实际讲解内容】，客观评估本轮讲解对各知识点的实际教学有效度，以及是否清晰纠偏了学生误解。\n"
                "注意：没讲到或只一笔带过的必须标 none，绝不虚报。\n"
                "【严格输出JSON】：\n"
                '{"taught_kcs":[{"kc_id":"...","effectiveness":"none|mild|strong","reason":"15字内说明"}],'
                '"addressed_misconceptions":[{"misconception_id":"...","remediation_quality":"none|partial|clear"}]}\n\n'
                f"【本轮候选知识点】\n{kc_desc}\n\n【学生当前活跃误解】\n{misc_desc}\n\n"
                f"【教师实际讲解内容】\n{reply_clean[:1000]}"
            )
            try:
                audit_data, _ = await llm.complete_json(
                    [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": audit_prompt}],
                    temperature=0.1,
                    max_tokens=450,
                    purpose="post_teach_predict",
                )
                for item in audit_data.get("taught_kcs") or []:
                    kid = str(item.get("kc_id") or "")
                    eff = str(item.get("effectiveness") or "none")
                    if kid in kc_map and eff in BKT_BASE_TRANSITION:
                        taught_eval[kid] = (eff, str(item.get("reason") or ""))
                for item in audit_data.get("addressed_misconceptions") or []:
                    mid = str(item.get("misconception_id") or "")
                    qual = str(item.get("remediation_quality") or "none")
                    if (mid in nt.misconceptions or mid in dyn_map) and qual in {"none", "partial", "clear"}:
                        misc_eval[mid] = qual
            except Exception:
                taught_eval = {}

        # Fallback if LLM audit was skipped or returned empty
        if not taught_eval:
            has_rem = any("定向纠偏" in a for a in (policy_actions or []))
            default_eff = "strong" if (len(reply_clean) >= 180 and has_rem) else "mild"
            for kid in covered[:3]:
                taught_eval[kid] = (default_eff, "基于本轮讲解做 BKT 教学后预期转移（待下轮闭环验证）")

        deltas = list(nt.last_turn_deltas)
        next_pending: list[str] = []

        for kc_id, (eff, reason) in taught_eval.items():
            base_pt = BKT_BASE_TRANSITION.get(eff, 0.0)
            if base_pt <= 0.0:
                continue
            scaled_pt = base_pt * (nt.inferred_learning_rate / 0.18)
            nt.beta_alpha.setdefault(kc_id, PRIOR_ALPHA)
            nt.beta_beta.setdefault(kc_id, PRIOR_BETA)
            prev_m, prev_u = nt.mastery[kc_id], nt.uncertainty[kc_id]
            a, b = nt.beta_alpha[kc_id], nt.beta_beta[kc_id]
            n_eff = max(2.2, (a + b) * 0.94)
            m_post = a / max(1.0, a + b)
            m_next = _clamp(m_post + scaled_pt * (1.0 - m_post), 0.05, 0.97)
            a, b = round(n_eff * m_next, 4), round(n_eff * (1.0 - m_next), 4)
            nt.beta_alpha[kc_id], nt.beta_beta[kc_id] = a, b
            new_m, new_u = _beta_stats(a, b)
            nt.mastery[kc_id], nt.uncertainty[kc_id] = new_m, new_u
            if kc_id not in nt.observed_kcs:
                nt.observed_kcs.append(kc_id)
            next_pending.append(kc_id)
            if abs(new_m - prev_m) >= 0.01:
                deltas.append(
                    TwinDeltaItem(
                        kc_id=kc_id, kc_name=kc_map[kc_id].name,
                        prev_mastery=prev_m, new_mastery=new_m,
                        prev_uncertainty=prev_u, new_uncertainty=new_u,
                        reason=reason or "基于本轮教学督导评估做精准 BKT 预期转移（待下轮闭环验证）",
                        update_type="instructional_transition",
                    )
                )

        # Precise Bayesian misconception decay driven by actual remediation quality (both static & dynamic)
        rem_lr = {"clear": 0.42, "partial": 0.70}
        for mid, qual in misc_eval.items():
            lr = rem_lr.get(qual)
            if lr is None:
                continue
            target_ev = nt.misconceptions.get(mid) or dyn_map.get(mid)
            if target_ev is not None and target_ev.status in {"suspected", "confirmed"} and target_ev.probability > 0.25:
                p = max(0.02, min(0.98, target_ev.probability))
                post_p = _clamp(((p / (1.0 - p)) * lr) / (1.0 + (p / (1.0 - p)) * lr), 0.06, 0.96)
                target_ev.probability = post_p
                target_ev.status = "confirmed" if post_p >= 0.60 else ("resolved" if post_p <= 0.28 else "suspected")

        # Also propagate upward mastery implication when post-teaching pushes a KC into strong mastery
        strong_post = [k for k in next_pending if nt.mastery.get(k, 0.5) >= 0.72]
        if strong_post:
            self._propagate_prerequisite_mastery(nt, ontology, strong_post, deltas)

        nt.pending_verify_kcs = next_pending[:3]
        if next_pending:
            taught_names = "、".join(kc_map[k].name for k in next_pending[:2] if k in kc_map)
            first_reason = taught_eval.get(next_pending[0], ("", ""))[1]
            ms = f"T{nt.turn} 讲解「{taught_names}」" + (f"（{first_reason[:24]}）" if first_reason else "")
            nt.lesson_milestones = (nt.lesson_milestones + [ms])[-12:]
        nt.last_turn_deltas = deltas[:6]
        return nt

    def _apply_bayesian_update(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        data: dict[str, Any],
        *,
        apply_transition: bool = True,
    ) -> CognitiveTwinState:
        nt = twin.model_copy(deep=True)
        nt.turn = twin.turn + 1
        kc_map, parents_map, children_map = ontology.kc_map(), ontology.parents_map(), ontology.children_map()
        for k in kc_map:
            nt.beta_alpha.setdefault(k, PRIOR_ALPHA)
            nt.beta_beta.setdefault(k, PRIOR_BETA)
        deltas: list[TwinDeltaItem] = []
        direct_shifts: dict[str, float] = {}
        next_pending: list[str] = []

        # Stage 1 & 2: Beta-Binomial Observation (Slip/Guess) + Closed-Loop Verify + Adaptive BKT Transition
        for obs in data.get("kc_observations") or []:
            kc_id = str(obs.get("kc_id") or "")
            if kc_id not in kc_map:
                continue
            prev_m, prev_u = nt.mastery[kc_id], nt.uncertainty[kc_id]
            ev_type = str(obs.get("evidence_type") or "partial")
            w = STRENGTH_WEIGHT.get(str(obs.get("evidence_strength") or "medium"), 1.8)
            p_obs = EVIDENCE_LIKELIHOOD.get(ev_type, 0.56)

            # Closed-loop check against previous turn's pending_verify_kcs -> adapt inferred learning rate
            if kc_id in twin.pending_verify_kcs:
                if ev_type in {"mastered", "partial"}:
                    nt.inferred_learning_rate = _clamp(nt.inferred_learning_rate * 0.75 + 0.25 * 0.28, 0.08, 0.32)
                    w *= 1.15
                elif ev_type == "error":
                    nt.inferred_learning_rate = _clamp(nt.inferred_learning_rate * 0.75 + 0.25 * 0.10, 0.08, 0.32)

            a = nt.beta_alpha[kc_id] + w * p_obs
            b = nt.beta_beta[kc_id] + w * (1.0 - p_obs)

            eff = str(obs.get("teaching_effectiveness") or "none") if apply_transition else "none"
            base_pt = BKT_BASE_TRANSITION.get(eff, 0.0)
            if base_pt > 0.0:
                scaled_pt = base_pt * (nt.inferred_learning_rate / 0.18)
                n_eff = max(2.2, (a + b) * 0.94)
                m_post = a / (a + b)
                m_next = m_post + scaled_pt * (1.0 - m_post)
                a, b = n_eff * m_next, n_eff * (1.0 - m_next)
                next_pending.append(kc_id)

            nt.beta_alpha[kc_id], nt.beta_beta[kc_id] = round(a, 4), round(b, 4)
            new_m, new_u = _beta_stats(a, b)
            nt.mastery[kc_id], nt.uncertainty[kc_id] = new_m, new_u
            if kc_id not in nt.observed_kcs:
                nt.observed_kcs.append(kc_id)
            direct_shifts[kc_id] = new_m - prev_m
            deltas.append(
                TwinDeltaItem(
                    kc_id=kc_id, kc_name=kc_map[kc_id].name, prev_mastery=prev_m, new_mastery=new_m,
                    prev_uncertainty=prev_u, new_uncertainty=new_u,
                    reason=str(obs.get("reason") or "基于本轮离散认知证据完成 Beta-BKT 后验更新"),
                    update_type="instructional_transition" if base_pt > 0 else "observation",
                )
            )
        if apply_transition:
            nt.pending_verify_kcs = list(dict.fromkeys(next_pending))[:3]
        else:
            # Keep unverified items for pre-teaching policy; Stage B will refresh pending_verify_kcs
            nt.pending_verify_kcs = [k for k in twin.pending_verify_kcs if k not in direct_shifts][:3]

        # Stage 3A & 3B: Prerequisite DAG Propagation (controllable for ablation)
        propagated: set[str] = set()
        if self.config.enable_dag_propagation:
            strong_mastered = [
                k for k, sh in direct_shifts.items()
                if sh > 0 and nt.mastery.get(k, 0.5) >= 0.62
            ]
            propagated = self._propagate_prerequisite_mastery(nt, ontology, strong_mastered, deltas)

            # Stage 3B: 2-Hop Asymmetric Directed DAG Belief Propagation (for moderate shifts & downward weakness)
            confirmed_bug_kcs = {
                m.kc_id for m in nt.misconceptions.values() if m.status == "confirmed"
            } | {
                d.kc_id for d in nt.dynamic_misconceptions if d.status == "confirmed"
            }
            for kc_id, shift in direct_shifts.items():
                if abs(shift) < 0.03:
                    continue
                is_pos = shift > 0
                hop1 = (
                    [(p, 0.30) for p in parents_map.get(kc_id, [])] + [(c, 0.14) for c in children_map.get(kc_id, [])]
                    if is_pos
                    else [(c, 0.32) for c in children_map.get(kc_id, [])] + [(p, 0.08) for p in parents_map.get(kc_id, [])]
                )
                hop2: list[tuple[str, float]] = []
                for nb, coef in hop1:
                    next_nbs = parents_map.get(nb, []) if is_pos else children_map.get(nb, [])
                    for nb2 in next_nbs:
                        hop2.append((nb2, coef * 0.42))
                for nb, coef in hop1 + hop2:
                    if nb in direct_shifts or nb in propagated or nb not in kc_map:
                        continue
                    if is_pos and nb in confirmed_bug_kcs:
                        continue
                    propagated.add(nb)
                    prev_m, prev_u = nt.mastery[nb], nt.uncertainty[nb]
                    pw = abs(shift) * coef * 3.6
                    if is_pos:
                        nt.beta_alpha[nb] = round(nt.beta_alpha[nb] + pw, 4)
                    else:
                        nt.beta_beta[nb] = round(nt.beta_beta[nb] + pw, 4)
                    new_m, new_u = _beta_stats(nt.beta_alpha[nb], nt.beta_beta[nb])
                    nt.mastery[nb], nt.uncertainty[nb] = new_m, new_u
                    if abs(new_m - prev_m) >= 0.015:
                        deltas.append(
                            TwinDeltaItem(
                                kc_id=nb, kc_name=kc_map[nb].name, prev_mastery=prev_m, new_mastery=new_m,
                                prev_uncertainty=prev_u, new_uncertainty=new_u,
                                reason=f"由「{kc_map[kc_id].name}」沿微积分先修图谱非对称传播推断",
                                update_type="dag_propagation",
                            )
                        )

        # Stage 4: 3-Level Hierarchical Empirical Bayes (Global theta -> Module/Chapter theta_c -> Unobserved KCs)
        if nt.observed_kcs and self.config.enable_hierarchical_shrinkage:
            w_sum = sum(max(0.1, 1.0 - nt.uncertainty[k]) for k in nt.observed_kcs)
            theta = sum(nt.mastery[k] * max(0.1, 1.0 - nt.uncertainty[k]) for k in nt.observed_kcs) / max(0.1, w_sum)
            nt.latent_theta = _clamp(0.50 * 0.25 + theta * 0.75, 0.15, 0.90)

            # Compute chapter/module-level latent ability theta_c
            mod_kcs: dict[str, list[str]] = {}
            for kid, kc_obj in kc_map.items():
                mod_kcs.setdefault(kc_obj.module, []).append(kid)
            for mod, kids in mod_kcs.items():
                obs_in_mod = [k for k in kids if k in nt.observed_kcs]
                if obs_in_mod:
                    mw = sum(max(0.1, 1.0 - nt.uncertainty[k]) for k in obs_in_mod)
                    m_avg = sum(nt.mastery[k] * max(0.1, 1.0 - nt.uncertainty[k]) for k in obs_in_mod) / max(0.1, mw)
                    nt.module_theta[mod] = _clamp(0.30 * nt.latent_theta + 0.70 * m_avg, 0.15, 0.90)
                else:
                    nt.module_theta[mod] = nt.latent_theta

            confirmed_bug_kcs = {
                m.kc_id for m in nt.misconceptions.values() if m.status == "confirmed"
            } | {
                d.kc_id for d in nt.dynamic_misconceptions if d.status == "confirmed"
            }
            global_shrink = min(0.45, 0.10 * len(nt.observed_kcs))
            for k, kc_obj in kc_map.items():
                if k not in nt.observed_kcs and k not in propagated and k not in confirmed_bug_kcs:
                    has_mod_obs = any(ok in nt.observed_kcs for ok in mod_kcs.get(kc_obj.module, []))
                    target_theta = nt.module_theta.get(kc_obj.module, nt.latent_theta)
                    shrink = min(0.55, global_shrink + 0.12) if has_mod_obs else global_shrink
                    blended_m = 0.50 * (1.0 - shrink) + target_theta * shrink
                    n_cur = nt.beta_alpha[k] + nt.beta_beta[k]
                    nt.beta_alpha[k] = round(n_cur * blended_m, 4)
                    nt.beta_beta[k] = round(n_cur * (1.0 - blended_m), 4)
                    nt.mastery[k], nt.uncertainty[k] = _beta_stats(nt.beta_alpha[k], nt.beta_beta[k])

        # Stage 5: Bayesian Misconception Odds Update + Open-World Dynamic Discovery + CDM Ceiling Coupling
        dyn_by_id = {d.id: d for d in nt.dynamic_misconceptions}
        for mu in data.get("misconception_updates") or []:
            mid = str(mu.get("misconception_id") or "")
            sig = str(mu.get("signal") or "suspected")
            lr = MISC_LIKELIHOOD_RATIO.get(sig, 1.5)
            ev_text = str(mu.get("evidence") or "").strip()

            if mid in nt.misconceptions:
                ev = nt.misconceptions[mid]
                prior_p = max(0.02, min(0.98, ev.probability))
                post_p = _clamp(((prior_p / (1.0 - prior_p)) * lr) / (1.0 + (prior_p / (1.0 - prior_p)) * lr), 0.03, 0.96)
                ev.probability = post_p
                ev.status = "resolved" if (sig == "corrected" and post_p <= 0.30) else ("confirmed" if post_p >= 0.60 else "suspected")
                ev.evidence = ev_text or ev.evidence
                if ev.status == "confirmed" and ev.kc_id in nt.mastery:
                    ceiling = _clamp(1.0 - 0.35 * post_p, 0.30, 0.90)
                    if nt.mastery[ev.kc_id] > ceiling:
                        nt.mastery[ev.kc_id] = ceiling
            elif mid in dyn_by_id:
                dev = dyn_by_id[mid]
                prior_p = max(0.02, min(0.98, dev.probability))
                post_p = _clamp(((prior_p / (1.0 - prior_p)) * lr) / (1.0 + (prior_p / (1.0 - prior_p)) * lr), 0.03, 0.96)
                dev.probability = post_p
                dev.status = "resolved" if (sig == "corrected" and post_p <= 0.30) else ("confirmed" if post_p >= 0.60 else "suspected")
                dev.last_seen_turn = nt.turn
                if sig in {"triggered", "suspected"}:
                    dev.occurrences += 1
                if ev_text and ev_text not in dev.evidence_quotes:
                    dev.evidence_quotes = (dev.evidence_quotes + [ev_text[:120]])[-4:]
                if dev.status == "confirmed" and dev.kc_id in nt.mastery:
                    ceiling = _clamp(1.0 - 0.30 * post_p, 0.32, 0.90)
                    if nt.mastery[dev.kc_id] > ceiling:
                        nt.mastery[dev.kc_id] = ceiling

        # Open-world new misconception discovery with character-overlap deduplication
        for raw_nm in (data.get("new_misconceptions") or [])[:2]:
            kc_id = str(raw_nm.get("kc_id") or "").strip()
            name = str(raw_nm.get("name") or "").strip()[:48]
            pattern = str(raw_nm.get("error_pattern") or "").strip()[:140]
            if kc_id not in kc_map or not name or not pattern:
                continue
            ev_quote = str(raw_nm.get("evidence") or "").strip()[:120]

            # Deduplicate against existing dynamic misconceptions under the same KC
            matched: DynamicMisconception | None = None
            name_chars = {c for c in name if c.isalnum()}
            for existing in nt.dynamic_misconceptions:
                if existing.kc_id != kc_id:
                    continue
                ex_chars = {c for c in existing.name if c.isalnum()}
                overlap = len(name_chars & ex_chars) / max(1, min(len(name_chars), len(ex_chars)))
                if overlap >= 0.65:
                    matched = existing
                    break

            if matched is not None:
                prior_p = max(0.02, min(0.98, matched.probability))
                lr = MISC_LIKELIHOOD_RATIO["triggered"]
                post_p = _clamp(((prior_p / (1.0 - prior_p)) * lr) / (1.0 + (prior_p / (1.0 - prior_p)) * lr), 0.05, 0.96)
                matched.probability = post_p
                matched.status = "confirmed" if post_p >= 0.60 else "suspected"
                matched.last_seen_turn = nt.turn
                matched.occurrences += 1
                if ev_quote and ev_quote not in matched.evidence_quotes:
                    matched.evidence_quotes = (matched.evidence_quotes + [ev_quote])[-4:]
            else:
                next_idx = len(nt.dynamic_misconceptions) + 1
                new_id = f"DYN_{next_idx:02d}"
                while new_id in dyn_by_id:
                    next_idx += 1
                    new_id = f"DYN_{next_idx:02d}"
                dev = DynamicMisconception(
                    id=new_id,
                    kc_id=kc_id,
                    name=name,
                    error_pattern=pattern,
                    root_cause=str(raw_nm.get("root_cause") or "").strip()[:140],
                    remediation_hint=str(raw_nm.get("remediation_hint") or "").strip()[:160],
                    probability=0.68,
                    status="confirmed",
                    first_seen_turn=nt.turn,
                    last_seen_turn=nt.turn,
                    occurrences=1,
                    evidence_quotes=[ev_quote] if ev_quote else [],
                )
                nt.dynamic_misconceptions.append(dev)
                dyn_by_id[new_id] = dev
                if len(nt.dynamic_misconceptions) > 20:
                    nt.dynamic_misconceptions = nt.dynamic_misconceptions[-20:]
                if kc_id in nt.mastery:
                    ceiling = _clamp(1.0 - 0.30 * dev.probability, 0.32, 0.90)
                    if nt.mastery[kc_id] > ceiling:
                        nt.mastery[kc_id] = ceiling

        if data.get("inferred_style"):
            nt.inferred_style = str(data["inferred_style"]).strip()[:80]
        cue = str(data.get("effective_cue") or "").strip()
        if cue and cue not in nt.effective_cues:
            nt.effective_cues = (nt.effective_cues + [cue[:60]])[-4:]
        if data.get("summary"):
            nt.summary = str(data["summary"]).strip()
        nt.last_turn_deltas = deltas[:6]
        return nt

    def update_from_exercise(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        exercise: MicroExercise,
        is_correct: bool,
        triggered_misconception_ids: list[str],
    ) -> CognitiveTwinState:
        """Hard-evidence Bayesian update from an objective in-dialogue micro-exercise."""
        kc_obs = [
            {
                "kc_id": kc_id,
                "evidence_type": "mastered" if is_correct else "error",
                "evidence_strength": "strong",
                "teaching_effectiveness": "none",
                "reason": (
                    f"随堂微练习（{exercise.exercise_id}）客观作答正确（硬证据，难度 {exercise.difficulty:+.2f}）"
                    if is_correct
                    else f"随堂微练习（{exercise.exercise_id}）客观作答失误（硬证据，难度 {exercise.difficulty:+.2f}）"
                ),
            }
            for kc_id in exercise.kc_ids
        ]
        misc_updates = []
        if is_correct:
            for mid in exercise.misconception_ids:
                misc_updates.append(
                    {
                        "misconception_id": mid,
                        "signal": "corrected",
                        "evidence": f"在随堂微练习 {exercise.exercise_id} 中成功避开该陷阱选项",
                    }
                )
        else:
            for mid in triggered_misconception_ids:
                misc_updates.append(
                    {
                        "misconception_id": mid,
                        "signal": "triggered",
                        "evidence": f"在随堂微练习 {exercise.exercise_id} 中选中了对应误解陷阱选项",
                    }
                )
        summary = (
            f"学生刚完成随堂微练习并答对，已用客观硬证据强化相关知识点掌握度并更新先修图谱。"
            if is_correct
            else f"学生刚在随堂微练习中作答失误，已用客观硬证据定位薄弱点与陷阱误解，准备定向纠偏。"
        )
        return self._apply_bayesian_update(
            twin,
            ontology,
            {"kc_observations": kc_obs, "misconception_updates": misc_updates, "summary": summary},
            apply_transition=False,
        )
