from __future__ import annotations

import math
from typing import Any

from app.calculus.models import (
    CalculusOntology,
    CognitiveTwinState,
    ExamAttempt,
    ModeAPrediction,
    ModeBPrediction,
    ProfileAlignmentMetrics,
    ScorePredictionComparison,
    TrajectoryPoint,
    TrueStudentState,
)


def _pearson(xs: list[float], ys: list[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx < 1e-9 or dy < 1e-9:
        return 0.0
    return round(num / (dx * dy), 4)


def compute_profile_alignment(
    true_state: TrueStudentState,
    twin: CognitiveTwinState,
    ontology: CalculusOntology,
) -> ProfileAlignmentMetrics:
    kc_ids = [k.id for k in ontology.kcs]
    kc_map = ontology.kc_map()
    true_vals = [true_state.mastery.get(k, 0.5) for k in kc_ids]
    inf_vals = [twin.mastery.get(k, 0.5) for k in kc_ids]
    errs = [abs(t - p) for t, p in zip(true_vals, inf_vals)]

    mae = round(sum(errs) / max(1, len(errs)), 4)
    rmse = round(math.sqrt(sum(e * e for e in errs) / max(1, len(errs))), 4)
    pearson = _pearson(true_vals, inf_vals)

    obs_errs = [abs(true_state.mastery.get(k, 0.5) - twin.mastery.get(k, 0.5)) for k in twin.observed_kcs if k in kc_map]
    obs_mae = round(sum(obs_errs) / len(obs_errs), 4) if obs_errs else mae

    kc_comp = [
        {
            "kc_id": k,
            "kc_name": kc_map[k].name,
            "module": kc_map[k].module,
            "true_mastery": round(true_state.mastery.get(k, 0.5), 4),
            "inferred_mastery": round(twin.mastery.get(k, 0.5), 4),
            "abs_error": round(abs(true_state.mastery.get(k, 0.5) - twin.mastery.get(k, 0.5)), 4),
            "uncertainty": round(twin.uncertainty.get(k, 0.9), 4),
            "observed": k in twin.observed_kcs,
        }
        for k in kc_ids
    ]

    # Misconception detection Precision / Recall / F1 (active threshold >= 0.45)
    true_active = {mid for mid, v in true_state.misconceptions.items() if v >= 0.45}
    pred_active = {
        mid
        for mid, ev in twin.misconceptions.items()
        if ev.status in {"suspected", "confirmed"} and ev.probability >= 0.45
    }
    tp = len(true_active & pred_active)
    prec = tp / len(pred_active) if pred_active else (1.0 if not true_active else 0.0)
    rec = tp / len(true_active) if true_active else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    misc_comp: list[dict[str, Any]] = []
    for m in ontology.misconceptions:
        t_val = round(true_state.misconceptions.get(m.id, 0.0), 4)
        ev = twin.misconceptions.get(m.id)
        p_val = round(ev.probability, 4) if ev else 0.0
        if t_val >= 0.25 or p_val >= 0.35 or (ev and ev.status != "unobserved"):
            misc_comp.append(
                {
                    "misconception_id": m.id,
                    "name": m.name,
                    "kc_id": m.kc_id,
                    "true_strength": t_val,
                    "inferred_prob": p_val,
                    "inferred_status": ev.status if ev else "unobserved",
                    "hit": (m.id in true_active) and (m.id in pred_active),
                }
            )

    return ProfileAlignmentMetrics(
        mastery_mae=mae,
        mastery_rmse=rmse,
        mastery_pearson=pearson,
        observed_kc_mae=obs_mae,
        misconception_precision=round(prec, 4),
        misconception_recall=round(rec, 4),
        misconception_f1=round(f1, 4),
        kc_comparison=kc_comp,
        misconception_comparison=misc_comp,
    )


def compute_trajectory(
    true_history: list[TrueStudentState],
    twin_history: list[CognitiveTwinState],
    ontology: CalculusOntology,
) -> list[TrajectoryPoint]:
    kc_ids = [k.id for k in ontology.kcs]
    points: list[TrajectoryPoint] = []
    n = min(len(true_history), len(twin_history))
    for i in range(n):
        ts = true_history[i]
        tw = twin_history[i]
        t_mean = sum(ts.mastery.get(k, 0.5) for k in kc_ids) / len(kc_ids)
        i_mean = sum(tw.mastery.get(k, 0.5) for k in kc_ids) / len(kc_ids)
        mae = sum(abs(ts.mastery.get(k, 0.5) - tw.mastery.get(k, 0.5)) for k in kc_ids) / len(kc_ids)
        u_mean = sum(tw.uncertainty.get(k, 0.9) for k in kc_ids) / len(kc_ids)
        points.append(
            TrajectoryPoint(
                turn=tw.turn,
                true_mean_mastery=round(t_mean, 4),
                inferred_mean_mastery=round(i_mean, 4),
                mastery_mae=round(mae, 4),
                mean_uncertainty=round(u_mean, 4),
                active_true_misconceptions=sum(1 for v in ts.misconceptions.values() if v >= 0.45),
                detected_misconceptions=sum(
                    1 for ev in tw.misconceptions.values() if ev.status in {"suspected", "confirmed"} and ev.probability >= 0.45
                ),
                true_mastery_by_kc=dict(ts.mastery),
                inferred_mastery_by_kc=dict(tw.mastery),
            )
        )
    return points


def compute_score_comparison(
    true_exam: ExamAttempt,
    mode_a: ModeAPrediction,
    mode_b: ModeBPrediction,
    pretest_score: float | None = None,
) -> ScorePredictionComparison:
    true_by_q = {it.question_id: it for it in true_exam.items}
    a_by_q = {it.question_id: it for it in mode_a.items}
    b_by_q = {it.question_id: it for it in mode_b.attempt.items}

    brier_terms: list[float] = []
    a_agree = 0
    b_agree = 0
    item_comp: list[dict[str, Any]] = []

    for qid, t_it in true_by_q.items():
        y_true = 1.0 if t_it.is_correct else 0.0
        a_it = a_by_q[qid]
        b_it = b_by_q[qid]
        brier_terms.append((a_it.predicted_prob - y_true) ** 2)
        if (a_it.predicted_prob >= 0.5) == t_it.is_correct:
            a_agree += 1
        if b_it.is_correct == t_it.is_correct:
            b_agree += 1
        item_comp.append(
            {
                "question_id": qid,
                "module": t_it.module,
                "title": t_it.title,
                "points_possible": t_it.points_possible,
                "true_answer": t_it.student_answer,
                "correct_answer": t_it.correct_answer,
                "true_correct": t_it.is_correct,
                "mode_a_prob": a_it.predicted_prob,
                "mode_a_expected_points": a_it.expected_points,
                "mode_b_answer": b_it.student_answer,
                "mode_b_correct": b_it.is_correct,
                "dominant_risk_misconception": a_it.dominant_risk_misconception,
            }
        )

    n = max(1, len(true_by_q))
    gain = round(true_exam.total_score - pretest_score, 2) if pretest_score is not None else None
    return ScorePredictionComparison(
        true_score=true_exam.total_score,
        max_score=true_exam.max_score,
        pretest_score=pretest_score,
        learning_gain=gain,
        mode_a_predicted_score=mode_a.predicted_score,
        mode_a_abs_error=round(abs(mode_a.predicted_score - true_exam.total_score), 2),
        mode_a_brier_score=round(sum(brier_terms) / n, 4),
        mode_a_item_agreement=round(a_agree / n, 4),
        mode_b_predicted_score=mode_b.attempt.total_score,
        mode_b_abs_error=round(abs(mode_b.attempt.total_score - true_exam.total_score), 2),
        mode_b_item_agreement=round(b_agree / n, 4),
        item_comparison=item_comp,
    )
