from __future__ import annotations

import re

import sympy as sp

from app.curriculum.course_registry import DEFAULT_COURSE_ID, get_course_registry
from app.curriculum.models import CalculusOntology, ExamQuestion


def get_calculus_ontology(course_id: str = DEFAULT_COURSE_ID) -> CalculusOntology:
    return get_course_registry().get_ontology(course_id)


def _normalize_expr(raw: str) -> str:
    s = raw.strip()
    s = s.replace("$", "").replace("^", "**").replace("·", "*").replace("×", "*")
    s = re.sub(r"\\(sin|cos|tan|ln|exp)", r"\1", s)
    s = re.sub(r"\bln\b", "log", s)
    s = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", s)
    s = re.sub(r"([a-zA-Z)])\s*\(", r"\1*(", s)
    # Restore function calls accidentally split like sin*(x) -> sin(x)
    s = re.sub(r"\b(sin|cos|tan|log|exp|sqrt)\*\(", r"\1(", s)
    return s.strip()


def grade_exam_answer(question: ExamQuestion, raw_answer: str) -> tuple[bool, str, list[str]]:
    """Objective grader: exact choice match or SymPy algebraic equivalence.

    Returns (is_correct, grading_method, triggered_misconception_ids).
    """
    ans = (raw_answer or "").strip()
    if not ans:
        return False, "empty", []

    if question.question_type == "choice":
        m = re.search(r"\b([A-D])\b", ans.upper())
        picked = m.group(1) if m else ans[:1].upper()
        is_ok = picked == question.correct_answer.upper()
        triggered: list[str] = []
        if not is_ok and picked in question.trap_option_map:
            triggered.append(question.trap_option_map[picked])
        return is_ok, "choice_exact", triggered

    # Symbolic question: fast string match first, then safe in-process SymPy algebraic equivalence
    norm_student = _normalize_expr(ans)
    norm_truth = _normalize_expr(question.sympy_expr or question.correct_answer)
    if norm_student.replace(" ", "") == norm_truth.replace(" ", ""):
        return True, "symbolic_exact", []

    sympy_ok = False
    try:
        var = sp.Symbol(question.sympy_var)
        safe_locals = {
            question.sympy_var: var,
            "sin": sp.sin,
            "cos": sp.cos,
            "tan": sp.tan,
            "log": sp.log,
            "ln": sp.log,
            "exp": sp.exp,
            "sqrt": sp.sqrt,
            "pi": sp.pi,
            "e": sp.E,
            "E": sp.E,
        }
        e_stu = sp.sympify(norm_student, locals=safe_locals)
        e_ref = sp.sympify(norm_truth, locals=safe_locals)
        sympy_ok = True
        if sp.simplify(e_stu - e_ref) == 0:
            return True, "sympy_equivalence", []
    except Exception:
        sympy_ok = False

    # Heuristic trap attribution for symbolic errors
    triggered = []
    if question.id == "Q03" and any(v in ans for v in ["3", "6"]):
        triggered.append("M05_diff_def_step_mismatch")
    elif question.id == "Q04" and "cos" in ans and "2*x" not in norm_student:
        triggered.append("M07_chain_rule_drop_inner")
    elif question.id == "Q09" and any(v in ans for v in ["2", "-2"]):
        triggered.append("M16_extrema_miss_endpoints")
    elif question.id == "Q12" and "sin" in ans and "2*x" not in norm_student:
        triggered.append("M24_ftc_var_limit_drop_chain")

    method = "sympy_equivalence" if sympy_ok else "symbolic_mismatch"
    return False, method, triggered
