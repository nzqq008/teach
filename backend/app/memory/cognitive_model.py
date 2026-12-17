from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from app.curriculum.models import (
    CalculusOntology,
    ChatMessage,
    CognitiveTwinState,
    DynamicMisconception,
    KCEvidenceRecord,
    MicroExercise,
    MisconceptionEvidence,
    TwinDeltaItem,
)
from app.llm.client import UnifiedLLMClient
from app.prompts import render_prompt

INDEPENDENT_WINDOW_K = 4


def _infer_prior_hint_signal(history: list[ChatMessage]) -> str:
    """Heuristically summarize whether the last teacher turn gave scaffolding/hints."""
    last_teacher = next((m for m in reversed(history) if m.role == "teacher"), None)
    if last_teacher is None:
        return "无上一轮教师发言（开场首问）"
    if last_teacher.exercise is not None and last_teacher.exercise.student_answer is None:
        return "上一轮发出了无提示随堂探针题（若学生独立作答，应判 help_level='none'）"
    txt = last_teacher.content
    hint_markers = ("步骤", "提示", "公式", "首先", "第一步", "令 u", "代入", "套用", "注意要乘")
    if any(k in txt for k in hint_markers) and len(txt) >= 120:
        return "上一轮教师刚给出了分步拆解或公式提示（若学生顺着补对，应判 help_level='hinted'）"
    return "上一轮教师以启发或独立提问为主（未直接给出完整公式步骤）"


def _parse_help_and_outcome(obs: dict[str, Any]) -> tuple[str, str]:
    """Parse assistance-aware (help_level, outcome) with fallback for legacy evidence_type."""
    help_level = str(obs.get("help_level") or "").strip().lower()
    outcome = str(obs.get("outcome") or "").strip().lower()
    if help_level in {"none", "hinted", "self_report"} and outcome in {"correct", "partial", "incorrect", "none"}:
        return help_level, outcome

    ev_type = str(obs.get("evidence_type") or "partial").strip().lower()
    if ev_type == "mastered":
        return "none", "correct"
    if ev_type in {"error", "struggling"}:
        return "none", "incorrect"
    if ev_type == "self_report":
        return "self_report", "none"
    return "hinted", "partial"


class TwinEstimatorInterface(ABC):
    """Abstract interface for student cognitive state estimators."""

    @abstractmethod
    def create_initial_twin(self, ontology: CalculusOntology) -> CognitiveTwinState:
        raise NotImplementedError

    @abstractmethod
    async def update_from_observation(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        history: list[ChatMessage],
        student_message: str,
        llm: UnifiedLLMClient,
    ) -> CognitiveTwinState:
        raise NotImplementedError

    async def predict_after_teaching(
        self,
        diag_twin: CognitiveTwinState,
        ontology: CalculusOntology,
        target_kcs: list[str],
        teacher_reply: str,
        policy_actions: list[str] | None = None,
        llm: UnifiedLLMClient | None = None,
    ) -> CognitiveTwinState:
        return diag_twin


class CalculusCognitiveTwinEstimator(TwinEstimatorInterface):
    """Pure Evidence-Gated Student Cognitive Model (zero magic numbers, zero fake probabilities).

    Core rules:
    1. Strictly separates unassisted independent answers (`help_level="none"`), hinted answers
       (`help_level="hinted"`), and verbal self-reports (`help_level="self_report"`).
    2. Teacher explanations, hinted answers, and verbal "I got it" NEVER mark a KC as mastered;
       they keep it in `needs_verification` (`pending_verify_kcs`) across topic switches.
    3. A KC becomes `verified_mastered` ONLY when it has NO active confirmed misconception AND
       the learner achieves 2 consecutive unassisted independent successes (`[1, 1]`).
    4. Misconceptions (static + open-world dynamic) are tracked via deterministic support/refute counts.
    """

    def create_initial_twin(self, ontology: CalculusOntology) -> CognitiveTwinState:
        return CognitiveTwinState(
            turn=0,
            pending_verify_kcs=[],
            kc_evidence_ledger={kc.id: KCEvidenceRecord() for kc in ontology.kcs},
            misconceptions={
                m.id: MisconceptionEvidence(
                    misconception_id=m.id, name=m.name, kc_id=m.kc_id, status="unobserved"
                )
                for m in ontology.misconceptions
            },
            observed_kcs=[],
            summary="刚进入微积分课堂，尚无独立作答记录；所有知识点处于未涉及状态，将在互动中逐步诊断并验证掌握情况。",
            last_turn_deltas=[],
        )

    def _route_candidate_kcs_and_miscs(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        history: list[ChatMessage],
        student_message: str,
        max_kcs: int = 18,
    ) -> tuple[list[Any], list[Any]]:
        """Coarse-to-fine router scaling cleanly across 70+ full-calculus KCs."""
        if len(ontology.kcs) <= 20:
            return ontology.kcs, ontology.misconceptions

        import re

        stu_low = student_message.lower()
        ctx = (student_message + " " + " ".join(m.content[:200] for m in history[-2:])).lower()
        parents_map = ontology.parents_map()
        misc_by_kc: dict[str, list[Any]] = {}
        for m in ontology.misconceptions:
            misc_by_kc.setdefault(m.kc_id, []).append(m)

        scored: list[tuple[float, Any]] = []
        for kc in ontology.kcs:
            sc = 0.0
            if kc.id in twin.pending_verify_kcs:
                sc += 3.5
            # Multi-character semantic token match (e.g. "麦克劳林", "泰勒", "洛必达", "格林")
            name_tokens = [
                t for t in re.split(r"[、，,（）()/\s：:与及和的]+", kc.name.lower()) if len(t) >= 2
            ]
            for tok in name_tokens:
                if tok in stu_low:
                    sc += 6.0
                elif tok in ctx:
                    sc += 3.0
                # Also match 2-4 char sub-keywords like "麦克劳林" inside "麦克劳林展开"
                for sub in ("麦克劳林", "泰勒", "佩亚诺", "拉格朗日", "洛必达", "格林", "高斯", "斯托克斯", "傅里叶", "级数", "换元", "分部", "变上限", "极值", "拐点", "无穷小", "链式", "曲率", "欧拉"):
                    if sub in tok and sub in stu_low:
                        sc += 6.0
                    elif sub in tok and sub in ctx:
                        sc += 3.0
            if kc.module.lower() in ctx:
                sc += 2.0
            for m in misc_by_kc.get(kc.id, []):
                m_tokens = [
                    t for t in re.split(r"[、，,（）()/\s：:与及和的]+", m.name.lower()) if len(t) >= 2
                ]
                for tok in m_tokens:
                    if tok in stu_low:
                        sc += 3.0
            for ch in set(kc.name):
                if len(ch.strip()) == 1 and ch in ctx:
                    sc += 0.25
            scored.append((sc, kc))
        scored.sort(key=lambda x: x[0], reverse=True)
        picked_ids = {kc.id for _, kc in scored[: max(10, max_kcs - 5)]}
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
        """Stage A (Pre-teaching): Extract objective, assistance-aware evidence from student utterance."""
        cand_kcs, cand_miscs = self._route_candidate_kcs_and_miscs(twin, ontology, history, student_message)
        kc_list = "\n".join(f"- {k.id}: {k.name}（{k.module}）" for k in cand_kcs)
        misc_list = "\n".join(f"- {m.id} [{m.kc_id}]: {m.name} | 表现:{m.error_manifestation}" for m in cand_miscs)
        dyn_active = [d for d in twin.dynamic_misconceptions if d.status != "resolved"]
        dyn_list = (
            "\n".join(f"- {d.id} [{d.kc_id}]: {d.name} | 模式:{d.error_pattern}" for d in dyn_active[:8])
            if dyn_active
            else "无"
        )
        recent = "\n".join(f"{'学生' if m.role == 'student' else '教师'}: {m.content[:240]}" for m in history[-4:])
        pending_str = "、".join(twin.pending_verify_kcs) if twin.pending_verify_kcs else "无"

        prompt = render_prompt(
            "extractor",
            pending_str=pending_str,
            prior_hint_signal=_infer_prior_hint_signal(history),
            kc_list=kc_list,
            misc_list=misc_list,
            dyn_list=dyn_list,
            recent=recent or "无（首轮对话）",
            student_message=student_message,
        )
        data, _ = await llm.complete_json(
            [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1000,
            purpose="twin_update",
        )
        return self._apply_evidence_update(twin, ontology, data)

    async def predict_after_teaching(
        self,
        diag_twin: CognitiveTwinState,
        ontology: CalculusOntology,
        target_kcs: list[str],
        teacher_reply: str,
        policy_actions: list[str] | None = None,
        llm: UnifiedLLMClient | None = None,
    ) -> CognitiveTwinState:
        """Stage B (Post-teaching): Record explanation counts and keep pending verification flags."""
        nt = diag_twin.model_copy(deep=True)
        kc_map = ontology.kc_map()
        reply_clean = teacher_reply.strip()
        if len(reply_clean) < 25:
            return nt

        covered = [k for k in dict.fromkeys(target_kcs) if k in kc_map][:4]
        taught_kcs: dict[str, str] = {}

        if llm is not None and covered:
            kc_desc = "\n".join(f"- {k}: {kc_map[k].name}" for k in covered)
            audit_prompt = render_prompt(
                "post_teach_audit",
                kc_desc=kc_desc,
                reply_clean=reply_clean[:1000],
            )
            try:
                audit_data, _ = await llm.complete_json(
                    [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": audit_prompt}],
                    temperature=0.1,
                    max_tokens=360,
                    purpose="post_teach_predict",
                )
                for item in audit_data.get("taught_kcs") or []:
                    kid = str(item.get("kc_id") or "")
                    eff = str(item.get("effectiveness") or "none")
                    if kid in kc_map and eff in {"mild", "strong"}:
                        taught_kcs[kid] = str(item.get("reason") or "已讲解，待学生无提示独立验证")
            except Exception:
                taught_kcs = {}

        if not taught_kcs:
            for kid in covered[:2]:
                taught_kcs[kid] = "已讲解，待学生无提示独立验证"

        merged_pending: list[str] = list(nt.pending_verify_kcs)
        for kc_id, reason in taught_kcs.items():
            rec = nt.kc_evidence_ledger.setdefault(kc_id, KCEvidenceRecord())
            rec.explain_count += 1
            if kc_id not in nt.observed_kcs:
                nt.observed_kcs.append(kc_id)
            if rec.gate_status != "verified_mastered":
                if rec.gate_status == "unseen":
                    rec.gate_status = "needs_verification"
                if kc_id not in merged_pending:
                    merged_pending.insert(0, kc_id)
            if reason:
                rec.recent_reasons = (rec.recent_reasons + [f"讲解: {reason[:32]}"])[-4:]

        nt.pending_verify_kcs = list(dict.fromkeys(merged_pending))[:6]
        if taught_kcs:
            taught_names = "、".join(kc_map[k].name for k in list(taught_kcs.keys())[:2] if k in kc_map)
            first_reason = next(iter(taught_kcs.values()), "")
            ms = f"T{nt.turn} 讲解「{taught_names}」" + (f"（{first_reason[:24]}）" if first_reason else "")
            nt.lesson_milestones = (nt.lesson_milestones + [ms])[-12:]
        return nt

    def _has_active_misconception(self, nt: CognitiveTwinState, kc_id: str) -> bool:
        for ev in nt.misconceptions.values():
            if ev.kc_id == kc_id and ev.status == "confirmed":
                return True
        for d in nt.dynamic_misconceptions:
            if d.kc_id == kc_id and d.status == "confirmed":
                return True
        return False

    def _apply_evidence_update(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        data: dict[str, Any],
    ) -> CognitiveTwinState:
        nt = twin.model_copy(deep=True)
        nt.turn = twin.turn + 1
        kc_map = ontology.kc_map()
        for k in kc_map:
            nt.kc_evidence_ledger.setdefault(k, KCEvidenceRecord())

        deltas: list[TwinDeltaItem] = []
        pending_set = list(twin.pending_verify_kcs)

        # Step 1: Deterministic misconception evidence update (support_count / refute_count)
        dyn_by_id = {d.id: d for d in nt.dynamic_misconceptions}
        for mu in data.get("misconception_updates") or []:
            mid = str(mu.get("misconception_id") or "")
            sig = str(mu.get("signal") or "suspected")
            ev_text = str(mu.get("evidence") or "").strip()

            if mid in nt.misconceptions:
                ev = nt.misconceptions[mid]
                if sig == "triggered":
                    ev.support_count += 1
                    ev.probed_count += 1
                    ev.status = "confirmed"
                    if ev.kc_id in nt.kc_evidence_ledger:
                        rec_c = nt.kc_evidence_ledger[ev.kc_id]
                        rec_c.cleared_misconception_ids = [
                            x for x in rec_c.cleared_misconception_ids if x != mid
                        ]
                elif sig == "suspected":
                    ev.support_count += 1
                    ev.status = "confirmed" if ev.support_count >= 2 else "suspected"
                elif sig == "cleared":
                    ev.probed_count += 1
                    ev.refute_count += 1
                    if ev.status in {"unobserved", "cleared"}:
                        ev.status = "cleared"
                    elif ev.status == "suspected" or ev.refute_count >= 2:
                        ev.status = "resolved"
                    else:
                        ev.status = "suspected"
                    if ev.status in {"cleared", "resolved"} and ev.kc_id in nt.kc_evidence_ledger:
                        rec_c = nt.kc_evidence_ledger[ev.kc_id]
                        if mid not in rec_c.cleared_misconception_ids:
                            rec_c.cleared_misconception_ids.append(mid)
                elif sig == "corrected":
                    ev.refute_count += 1
                    if ev.status == "unobserved":
                        ev.probed_count += 1
                        ev.status = "cleared"
                    elif ev.status == "suspected" or ev.refute_count >= 2:
                        ev.status = "resolved"
                    else:
                        ev.status = "suspected"
                    if ev.status in {"cleared", "resolved"} and ev.kc_id in nt.kc_evidence_ledger:
                        rec_c = nt.kc_evidence_ledger[ev.kc_id]
                        if mid not in rec_c.cleared_misconception_ids:
                            rec_c.cleared_misconception_ids.append(mid)
                ev.evidence = ev_text or ev.evidence
                if ev.status == "confirmed" and ev.kc_id in kc_map:
                    nt.kc_evidence_ledger[ev.kc_id].gate_status = "struggling"
                    if ev.kc_id not in pending_set:
                        pending_set.insert(0, ev.kc_id)
            elif mid in dyn_by_id:
                dev = dyn_by_id[mid]
                dev.last_seen_turn = nt.turn
                if sig == "triggered":
                    dev.occurrences += 1
                    dev.status = "confirmed"
                elif sig == "suspected":
                    dev.occurrences += 1
                    dev.status = "confirmed" if dev.occurrences >= 2 else "suspected"
                elif sig == "corrected":
                    dev.refute_count += 1
                    if dev.status == "suspected" or dev.refute_count >= 2:
                        dev.status = "resolved"
                    else:
                        dev.status = "suspected"
                if ev_text and ev_text not in dev.evidence_quotes:
                    dev.evidence_quotes = (dev.evidence_quotes + [ev_text[:120]])[-4:]
                if dev.status == "confirmed" and dev.kc_id in kc_map:
                    nt.kc_evidence_ledger[dev.kc_id].gate_status = "struggling"
                    if dev.kc_id not in pending_set:
                        pending_set.insert(0, dev.kc_id)

        # Open-world new misconception discovery with character-overlap deduplication
        for raw_nm in (data.get("new_misconceptions") or [])[:2]:
            kc_id = str(raw_nm.get("kc_id") or "").strip()
            name = str(raw_nm.get("name") or "").strip()[:48]
            pattern = str(raw_nm.get("error_pattern") or "").strip()[:140]
            if kc_id not in kc_map or not name or not pattern:
                continue
            ev_quote = str(raw_nm.get("evidence") or "").strip()[:120]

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
                matched.status = "confirmed"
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
            nt.kc_evidence_ledger[kc_id].gate_status = "struggling"
            if kc_id not in pending_set:
                pending_set.insert(0, kc_id)

        # Step 2: Assistance-Aware Evidence Ledger & 2-Consecutive-Unassisted Mastery Gate
        for obs in data.get("kc_observations") or []:
            kc_id = str(obs.get("kc_id") or "")
            if kc_id not in kc_map:
                continue
            help_level, outcome = _parse_help_and_outcome(obs)
            reason = str(obs.get("reason") or "").strip()
            rec = nt.kc_evidence_ledger[kc_id]
            prev_status = rec.gate_status
            rec.last_evidence_turn = nt.turn
            has_bug = self._has_active_misconception(nt, kc_id)

            if kc_id not in nt.observed_kcs:
                nt.observed_kcs.append(kc_id)

            if help_level == "none" and outcome == "correct":
                rec.unassisted_correct += 1
                rec.recent_independent_outcomes = (rec.recent_independent_outcomes + [1])[-INDEPENDENT_WINDOW_K:]
                consecutive_two = (
                    len(rec.recent_independent_outcomes) >= 2
                    and rec.recent_independent_outcomes[-2:] == [1, 1]
                )
                if not has_bug and consecutive_two:
                    pending_set = [k for k in pending_set if k != kc_id]
                    rec.gate_status = "verified_mastered"
                    tag = "连续2次独立正确(已掌握)"
                    delta_reason = reason or "连续 2 次无提示独立作答正确，确认已独立掌握"
                elif not has_bug:
                    rec.gate_status = "needs_verification"
                    if kc_id not in pending_set:
                        pending_set.insert(0, kc_id)
                    tag = "独立正确1次(待第2次验证)"
                    delta_reason = reason or "无提示独立做对 1 次，再连续独立做对 1 次即可确认掌握"
                else:
                    rec.gate_status = "struggling"
                    if kc_id not in pending_set:
                        pending_set.insert(0, kc_id)
                    tag = "独立正确(仍有活跃误解)"
                    delta_reason = reason or "本次无提示作答正确，但仍存在未消除的典型误解"

            elif outcome == "incorrect":
                if help_level == "hinted":
                    rec.hinted_wrong += 1
                    tag = "提示下仍出错"
                else:
                    rec.unassisted_wrong += 1
                    tag = "独立作答出错"
                rec.recent_independent_outcomes = (rec.recent_independent_outcomes + [0])[-INDEPENDENT_WINDOW_K:]
                rec.gate_status = "struggling"
                if kc_id not in pending_set:
                    pending_set.insert(0, kc_id)
                delta_reason = reason or f"{tag}，标记为薄弱待纠偏"

            elif help_level == "hinted" and outcome in {"correct", "partial"}:
                rec.hinted_correct += 1
                if rec.gate_status != "verified_mastered":
                    rec.gate_status = "struggling" if has_bug else "needs_verification"
                    if kc_id not in pending_set:
                        pending_set.insert(0, kc_id)
                tag = "提示下做对(待独立验证)"
                delta_reason = reason or "提示下完成，暂不计为已掌握，待无提示独立变式验证"

            elif help_level == "self_report":
                rec.self_report_understood += 1
                if rec.gate_status != "verified_mastered":
                    rec.gate_status = "struggling" if has_bug else "needs_verification"
                    if kc_id not in pending_set:
                        pending_set.insert(0, kc_id)
                tag = "口头表示懂(待独立验证)"
                delta_reason = reason or "仅口头表示理解，暂不计为已掌握，待独立作答验证"

            else:
                if rec.gate_status != "verified_mastered":
                    rec.gate_status = "struggling" if has_bug else "needs_verification"
                    if kc_id not in pending_set:
                        pending_set.insert(0, kc_id)
                tag = "部分完成(待验证)"
                delta_reason = reason or "仅部分完成，保持待独立完整作答状态"

            if reason:
                rec.recent_reasons = (rec.recent_reasons + [f"T{nt.turn}[{tag}]: {reason[:32]}"])[-4:]
            else:
                rec.recent_reasons = (rec.recent_reasons + [f"T{nt.turn}[{tag}]"])[-4:]

            deltas.append(
                TwinDeltaItem(
                    kc_id=kc_id,
                    kc_name=kc_map[kc_id].name,
                    prev_status=prev_status,
                    new_status=rec.gate_status,
                    reason=delta_reason,
                    update_type="observation",
                )
            )

        nt.pending_verify_kcs = list(dict.fromkeys(pending_set))[:6]

        if data.get("inferred_style"):
            nt.inferred_style = str(data["inferred_style"]).strip()[:80]
        cue = str(data.get("effective_cue") or "").strip()
        if cue and cue not in nt.effective_cues:
            nt.effective_cues = (nt.effective_cues + [cue[:60]])[-4:]
        if data.get("summary"):
            nt.summary = str(data["summary"]).strip()
        nt.last_turn_deltas = deltas[:6]
        return nt

    def unprobed_misconceptions_for_kc(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        kc_id: str,
    ) -> list[str]:
        """Return classic misconception IDs under `kc_id` that have not yet been cleared/resolved."""
        out: list[str] = []
        for m in ontology.misconceptions:
            if m.kc_id != kc_id:
                continue
            ev = twin.misconceptions.get(m.id)
            if ev is None or ev.status not in {"cleared", "resolved"}:
                out.append(m.id)
        return out

    def update_from_exercise(
        self,
        twin: CognitiveTwinState,
        ontology: CalculusOntology,
        exercise: MicroExercise,
        is_correct: bool,
        triggered_misconception_ids: list[str],
    ) -> CognitiveTwinState:
        """Objective in-dialogue probe counts as unassisted (`help_level='none'`) hard evidence."""
        grade_tag = "无提示算式" if exercise.grading_method == "sympy" else "随堂检验"
        kc_obs = [
            {
                "kc_id": kc_id,
                "help_level": "none",
                "outcome": "correct" if is_correct else "incorrect",
                "reason": (
                    f"{grade_tag}（{exercise.exercise_id}）无提示独立答对"
                    if is_correct
                    else f"{grade_tag}（{exercise.exercise_id}）无提示独立答错"
                ),
            }
            for kc_id in exercise.kc_ids
        ]
        misc_updates = []
        cleared_ids: list[str] = []
        if is_correct:
            for mid in exercise.misconception_ids:
                cur = twin.misconceptions.get(mid)
                sig = "cleared" if (cur is None or cur.status in {"unobserved", "cleared"}) else "corrected"
                misc_updates.append(
                    {
                        "misconception_id": mid,
                        "signal": sig,
                        "evidence": f"在无提示探针 {exercise.exercise_id} 中独立避开陷阱（排雷通过）",
                    }
                )
                cleared_ids.append(mid)
            exercise.cleared_misconception_ids = list(dict.fromkeys(cleared_ids))
        else:
            for mid in triggered_misconception_ids:
                misc_updates.append(
                    {
                        "misconception_id": mid,
                        "signal": "triggered",
                        "evidence": f"在无提示探针 {exercise.exercise_id} 中踩中典型误解陷阱",
                    }
                )
        summary = (
            "学生刚无提示独立通过随堂探针，已完成对应误解排雷并更新独立作答记录。"
            if is_correct
            else "学生在无提示探针中作答失误，已锁定薄弱点与对应误解，准备针对性反例纠偏。"
        )
        return self._apply_evidence_update(
            twin,
            ontology,
            {"kc_observations": kc_obs, "misconception_updates": misc_updates, "summary": summary},
        )
