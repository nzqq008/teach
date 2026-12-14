from __future__ import annotations

import math

from app.calculus.models import (
    CalculusOntology,
    ChatMessage,
    CognitiveTwinState,
    DiagnosticProbeItem,
    ExamAttempt,
    ModeAPrediction,
    ModeBPrediction,
    ProbabilisticItemPrediction,
)
from app.engine.student_sim import run_agent_exam
from app.llm.client import UnifiedLLMClient


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-12.0, min(12.0, x))))


def predict_exam_mode_a(
    twin: CognitiveTwinState, ontology: CalculusOntology
) -> ModeAPrediction:
    """Mode A: Structured Probabilistic Predictor (Q-Matrix + IRT difficulty + Misconception trap penalty).

    Strictly uses only Teacher's final inferred CognitiveTwinState P_hat_T.
    """
    items: list[ProbabilisticItemPrediction] = []
    expected_total = 0.0
    max_total = 0.0
    prob_sum = 0.0
    var_total = 0.0
    unobserved_pts = 0.0
    probe_candidates: list[tuple[float, DiagnosticProbeItem]] = []
    observed_set = set(twin.observed_kcs)
    parents_map = ontology.parents_map()
    children_map = ontology.children_map()

    for q in ontology.exam_questions:
        # 1) Hybrid Compensatory + Conjunctive (DINA soft-min) Q-Matrix readiness
        w_sum = sum(q.q_matrix.values()) or 1.0
        kc_vals = [twin.mastery.get(kc_id, 0.50) for kc_id in q.q_matrix]
        m_avg = sum((w / w_sum) * twin.mastery.get(kc_id, 0.50) for kc_id, w in q.q_matrix.items())
        m_min = min(kc_vals) if kc_vals else 0.50
        kc_readiness = (0.65 * m_avg + 0.35 * m_min) if len(kc_vals) > 1 else m_avg

        # 2) Bayesian logistic integral uncertainty attenuation (calibrated for multi-chapter 32-KC twin)
        u_item = sum((w / w_sum) * twin.uncertainty.get(kc_id, 0.50) for kc_id, w in q.q_matrix.items())
        attenuation = 1.0 / math.sqrt(1.0 + (math.pi / 8.0) * ((1.1 * u_item) ** 2))
        theta = (kc_readiness - 0.50) * 4.6
        base_prob = _sigmoid(1.55 * (theta - q.difficulty) * attenuation)

        # 3) Misconception trap penalty from inferred active misconceptions
        trap_penalty = 0.0
        dominant_misc: str | None = None
        max_misc_p = 0.0
        for mid in q.misconception_ids:
            ev = twin.misconceptions.get(mid)
            if ev is None:
                continue
            p_m = ev.probability if ev.status in {"suspected", "confirmed"} else ev.probability * 0.35
            if p_m > max_misc_p and p_m >= 0.35:
                max_misc_p = p_m
                dominant_misc = ev.name
            trap_penalty = max(trap_penalty, p_m * 0.65)

        # Combine base readiness with trap survival factor + IRT 3PL guessing floor (c=0.25 for 4-option MCQ)
        p_correct = base_prob * (1.0 - trap_penalty)
        if q.question_type == "choice":
            p_correct = 0.25 + 0.75 * p_correct
        p_correct = round(max(0.03, min(0.98, p_correct)), 4)

        exp_pts = round(p_correct * q.points, 2)
        expected_total += exp_pts
        max_total += q.points
        prob_sum += p_correct

        # Aleatoric (Bernoulli) + Epistemic (unobserved KC uncertainty) variance contribution
        item_var = (q.points ** 2) * (p_correct * (1.0 - p_correct) + 0.16 * (u_item ** 2))
        var_total += item_var
        unobs_ratio = sum((w / w_sum) for kc_id, w in q.q_matrix.items() if kc_id not in observed_set)
        unobserved_pts += q.points * unobs_ratio

        if u_item >= 0.52:
            deg = sum(len(parents_map.get(k, [])) + len(children_map.get(k, [])) for k in q.q_matrix)
            epistemic_gain = (q.points ** 2) * (u_item ** 2) * (1.0 + 0.15 * min(deg, 6))
            probe_candidates.append(
                (
                    epistemic_gain,
                    DiagnosticProbeItem(
                        question_id=q.id,
                        module=q.module,
                        title=q.title,
                        uncertainty=round(u_item, 3),
                        expected_ci_reduction=0.0,
                        reason=f"该题对应章节「{q.module}」不确定度 {int(u_item * 100)}%，覆盖 {len(q.q_matrix)} 个考点",
                    ),
                )
            )

        items.append(
            ProbabilisticItemPrediction(
                question_id=q.id,
                title=q.title,
                module=q.module,
                predicted_prob=p_correct,
                expected_points=exp_pts,
                points_possible=q.points,
                kc_readiness=round(kc_readiness, 4),
                trap_penalty=round(trap_penalty, 4),
                dominant_risk_misconception=dominant_misc,
            )
        )

    score_std = round(math.sqrt(max(0.0, var_total)), 2)
    half_ci = 1.64 * score_std  # 90% predictive interval
    ci_low = round(max(0.0, expected_total - half_ci), 1)
    ci_high = round(min(max_total, expected_total + half_ci), 1)

    # Greedily select Top-3 distinct-module minimal pre-exam probes by expected variance reduction
    probe_candidates.sort(key=lambda x: x[0], reverse=True)
    recommended: list[DiagnosticProbeItem] = []
    seen_mods: set[str] = set()
    rem_var = var_total
    for gain, item in probe_candidates:
        if len(recommended) >= 3:
            break
        if item.module in seen_mods and len(probe_candidates) > 3:
            continue
        seen_mods.add(item.module)
        # Approximate 90% CI half-width reduction if this item's epistemic uncertainty drops to 0.25
        next_var = max(0.0, rem_var - min(rem_var * 0.35, gain * 0.18))
        ci_drop = round(max(0.2, 1.64 * (math.sqrt(rem_var) - math.sqrt(next_var))), 1)
        rem_var = next_var
        recommended.append(item.model_copy(update={"expected_ci_reduction": ci_drop}))

    return ModeAPrediction(
        state_turn=twin.turn,
        predicted_score=round(expected_total, 2),
        max_score=round(max_total, 2),
        predicted_accuracy=round(prob_sum / max(1, len(ontology.exam_questions)), 4),
        score_std=score_std,
        score_ci_low=ci_low,
        score_ci_high=ci_high,
        unobserved_weight_ratio=round(unobserved_pts / max(1.0, max_total), 4),
        recommended_probes=recommended,
        items=items,
    )


async def predict_exam_mode_b(
    twin: CognitiveTwinState, ontology: CalculusOntology, llm: UnifiedLLMClient
) -> ModeBPrediction:
    """Mode B: Digital Twin Surrogate Exam-Taking (injects P_hat_T into surrogate exam-taker)."""
    inferred_misc_strength = {
        mid: (ev.probability if ev.status in {"suspected", "confirmed"} else ev.probability * 0.3)
        for mid, ev in twin.misconceptions.items()
    }
    attempt = await run_agent_exam(
        taker_type="surrogate_twin",
        state_turn=twin.turn,
        mastery=dict(twin.mastery),
        misconceptions=inferred_misc_strength,
        ontology=ontology,
        llm=llm,
        purpose="surrogate_exam",
    )
    return ModeBPrediction(attempt=attempt)


async def predict_exam_direct_llm(
    messages: list[ChatMessage],
    ontology: CalculusOntology,
    llm: UnifiedLLMClient,
) -> ModeAPrediction:
    """Zero-parameter Direct-LLM Baseline: predicts item probabilities strictly from raw dialogue."""
    transcript = "\n".join(
        f"[第{m.turn}轮 {'学生' if m.role == 'student' else '老师'}] {m.content[:260]}"
        for m in messages[-20:]
    ) or "（尚无对话记录）"
    q_lines = "\n".join(
        f"- {q.id} ({q.module} | 难度b={q.difficulty:+.2f}): {q.title} — {q.stem[:90]}"
        for q in ontology.exam_questions
    )
    prompt = (
        "你是一名经验丰富的大学高数阅卷老师。请仅根据下方【师生课堂对话记录】，"
        "直接估计这位学生参加闭卷微积分考试时，每一道题答对的概率（0.05~0.95）。\n"
        "注意：对话中未涉及的章节请结合学生整体数学基础审慎估计，不要盲目全部给高分。\n"
        '【严格输出JSON】：{"predictions":[{"question_id":"Q01","prob":0.65}]}\n\n'
        f"【师生课堂对话】\n{transcript}\n\n【考试题目列表】\n{q_lines}"
    )
    prob_map: dict[str, float] = {}
    try:
        data, _ = await llm.complete_json(
            [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1200,
            purpose="direct_score_predict",
        )
        for rec in data.get("predictions") or []:
            qid = str(rec.get("question_id") or "")
            if qid:
                try:
                    prob_map[qid] = max(0.03, min(0.98, float(rec.get("prob", 0.55))))
                except (TypeError, ValueError):
                    continue
    except Exception:
        prob_map = {}

    items: list[ProbabilisticItemPrediction] = []
    expected_total = 0.0
    max_total = 0.0
    prob_sum = 0.0
    for q in ontology.exam_questions:
        p_correct = round(prob_map.get(q.id, 0.55 if q.question_type == "choice" else 0.45), 4)
        exp_pts = round(p_correct * q.points, 2)
        expected_total += exp_pts
        max_total += q.points
        prob_sum += p_correct
        items.append(
            ProbabilisticItemPrediction(
                question_id=q.id,
                title=q.title,
                module=q.module,
                predicted_prob=p_correct,
                expected_points=exp_pts,
                points_possible=q.points,
                kc_readiness=p_correct,
                trap_penalty=0.0,
                dominant_risk_misconception=None,
            )
        )

    last_turn = messages[-1].turn if messages else 0
    return ModeAPrediction(
        state_turn=last_turn,
        predicted_score=round(expected_total, 2),
        max_score=round(max_total, 2),
        predicted_accuracy=round(prob_sum / max(1, len(ontology.exam_questions)), 4),
        items=items,
    )


def _extract_mode_a_features(
    twin: CognitiveTwinState, ontology: CalculusOntology
) -> list[tuple[str, float, float, float, float, float]]:
    """Return per-question tuples: (qid, readiness, difficulty, trap_risk, guessing_c, points)."""
    rows: list[tuple[str, float, float, float, float, float]] = []
    for q in ontology.exam_questions:
        w_sum = sum(q.q_matrix.values()) or 1.0
        kc_vals = [twin.mastery.get(kc_id, 0.50) for kc_id in q.q_matrix]
        m_avg = sum((w / w_sum) * twin.mastery.get(kc_id, 0.50) for kc_id, w in q.q_matrix.items())
        m_min = min(kc_vals) if kc_vals else 0.50
        readiness = (0.65 * m_avg + 0.35 * m_min) if len(kc_vals) > 1 else m_avg
        trap_risk = 0.0
        for mid in q.misconception_ids:
            ev = twin.misconceptions.get(mid)
            if ev is not None:
                p_m = ev.probability if ev.status in {"suspected", "confirmed"} else ev.probability * 0.35
                trap_risk = max(trap_risk, p_m)
        c = 0.25 if q.question_type == "choice" else 0.0
        rows.append((q.id, readiness, q.difficulty, trap_risk, c, q.points))
    return rows


def _fit_logistic_3pl(
    train_rows: list[tuple[float, float, float, float, float]],
    *,
    lr: float = 0.15,
    l2: float = 0.08,
    steps: int = 240,
) -> tuple[float, float, float, float]:
    """Fit (w0, w_readiness, w_diff, w_trap) via L2-regularized MLE on (r, b, trap, c, y)."""
    w0, w1, w2, w3 = 0.0, 2.5, -0.8, -1.2
    n = max(1, len(train_rows))
    for _ in range(steps):
        g0 = g1 = g2 = g3 = 0.0
        for r, b, trap, c, y in train_rows:
            z = w0 + w1 * (r - 0.5) + w2 * b + w3 * trap
            s = _sigmoid(z)
            p = max(1e-5, min(1.0 - 1e-5, c + (1.0 - c) * s))
            # d[-log L]/dz = (p - y) * ((1 - c) * s * (1 - s)) / (p * (1 - p))
            coeff = (p - y) * ((1.0 - c) * s * (1.0 - s)) / max(1e-5, p * (1.0 - p))
            g0 += coeff
            g1 += coeff * (r - 0.5)
            g2 += coeff * b
            g3 += coeff * trap
        w0 -= lr * (g0 / n + l2 * w0)
        w1 -= lr * (g1 / n + l2 * w1)
        w2 -= lr * (g2 / n + l2 * w2)
        w3 -= lr * (g3 / n + l2 * w3)
    return round(w0, 4), round(w1, 4), round(w2, 4), round(w3, 4)


def run_loso_calibration(
    samples: list[tuple[CognitiveTwinState, ExamAttempt]],
    ontology: CalculusOntology,
) -> dict[str, object]:
    """Leave-One-Session-Out (LOSO) data calibration for Mode A vs hardcoded defaults."""
    if len(samples) < 2:
        return {
            "available": False,
            "sample_sessions": len(samples),
            "sample_items": len(samples) * len(ontology.exam_questions),
            "note": "至少需要 2 组已评估会话才可执行留一交叉验证（LOSO）参数校准。",
        }

    # Pre-extract per-session item datasets
    sess_feats: list[list[tuple[float, float, float, float, float, float]]] = []
    raw_errs: list[float] = []
    raw_briers: list[float] = []
    for twin, attempt in samples:
        ans_ok = {it.question_id: (1.0 if it.is_correct else 0.0) for it in attempt.items}
        raw_pred = predict_exam_mode_a(twin, ontology)
        raw_errs.append(abs(raw_pred.predicted_score - attempt.total_score))
        for it in raw_pred.items:
            raw_briers.append((it.predicted_prob - ans_ok.get(it.question_id, 0.0)) ** 2)
        rows = []
        for qid, r, b, trap, c, pts in _extract_mode_a_features(twin, ontology):
            rows.append((r, b, trap, c, ans_ok.get(qid, 0.0), pts))
        sess_feats.append(rows)

    cal_errs: list[float] = []
    cal_briers: list[float] = []
    for idx in range(len(samples)):
        train = [
            (r, b, trap, c, y)
            for j, rows in enumerate(sess_feats)
            if j != idx
            for (r, b, trap, c, y, _pts) in rows
        ]
        w0, w1, w2, w3 = _fit_logistic_3pl(train)
        pred_total = 0.0
        for r, b, trap, c, y, pts in sess_feats[idx]:
            p = max(0.03, min(0.98, c + (1.0 - c) * _sigmoid(w0 + w1 * (r - 0.5) + w2 * b + w3 * trap)))
            pred_total += p * pts
            cal_briers.append((p - y) ** 2)
        cal_errs.append(abs(pred_total - samples[idx][1].total_score))

    # Fit final summary weights on all samples for inspection
    all_rows = [(r, b, trap, c, y) for rows in sess_feats for (r, b, trap, c, y, _pts) in rows]
    fw0, fw1, fw2, fw3 = _fit_logistic_3pl(all_rows)
    raw_mae = round(sum(raw_errs) / len(raw_errs), 2)
    cal_mae = round(sum(cal_errs) / len(cal_errs), 2)
    return {
        "available": True,
        "sample_sessions": len(samples),
        "sample_items": len(all_rows),
        "raw_mode_a_mae": raw_mae,
        "calibrated_mode_a_mae": cal_mae,
        "mae_improvement": round(raw_mae - cal_mae, 2),
        "raw_brier": round(sum(raw_briers) / max(1, len(raw_briers)), 4),
        "calibrated_brier": round(sum(cal_briers) / max(1, len(cal_briers)), 4),
        "learned_weights": {
            "intercept": fw0,
            "kc_readiness": fw1,
            "item_difficulty": fw2,
            "misconception_trap": fw3,
        },
        "note": "采用留一会话交叉验证（LOSO-CV）在 L2 正则化 3PL-Logistic 模型上自动拟合参数，避免手写魔法常数与数据泄露。",
    }
