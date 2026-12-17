from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import sympy as sp
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

ALLOWED_MODULES = {
    "math",
    "cmath",
    "statistics",
    "fractions",
    "decimal",
    "itertools",
    "functools",
    "collections",
    "random",
    "numpy",
    "sympy",
}

FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "input",
    "breakpoint",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "dir",
}


@dataclass
class SandboxResult:
    ok: bool
    stdout: str = ""
    result_value: Any = None
    error: str = ""
    duration_ms: float = 0.0
    code: str = ""
    assertions_passed: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "stdout": self.stdout,
            "result_value": self.result_value,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 1),
            "code": self.code,
            "assertions_passed": self.assertions_passed,
        }


def validate_code_safety(code: str) -> tuple[bool, str, int]:
    """Static AST security guard before running verification code."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}", 0

    assert_count = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert):
            assert_count += 1
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    return False, f"Disallowed import: {alias.name}", 0
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                return False, f"Disallowed import from: {node.module}", 0
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Disallowed call: {node.func.id}", 0
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return False, f"Disallowed dunder attribute access: {node.attr}", 0
        elif isinstance(node, ast.Name):
            if node.id.startswith("__"):
                return False, f"Disallowed dunder name: {node.id}", 0

    return True, "", assert_count


_RUNNER_WRAPPER = r"""
import io, json, math, contextlib
code = __CODE__
safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "complex": complex,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "frozenset": frozenset, "int": int, "isinstance": isinstance,
    "len": len, "list": list, "map": map, "max": max, "min": min, "pow": pow,
    "print": print, "range": range, "reversed": reversed, "round": round,
    "set": set, "slice": slice, "sorted": sorted, "str": str, "sum": sum,
    "tuple": tuple, "zip": zip, "Exception": Exception, "ValueError": ValueError,
    "AssertionError": AssertionError, "__import__": __import__,
}
ns = {"__builtins__": safe_builtins, "math": math}
buf = io.StringIO()
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<apextutor_sandbox>", "exec"), ns, ns)
    val = ns.get("RESULT", None)
    try:
        json.dumps(val)
    except TypeError:
        val = str(val)
    print(json.dumps({"ok": True, "stdout": buf.getvalue()[:1500], "result_value": val}))
except Exception as exc:
    print(json.dumps({"ok": False, "stdout": buf.getvalue()[:1500], "error": f"{type(exc).__name__}: {exc}"}))
"""


def run_verification_code(code: str, timeout_s: float = 3.5) -> SandboxResult:
    """Execute short mathematical/algorithmic verification code safely in an isolated subprocess."""
    cleaned = code.strip()
    if not cleaned:
        return SandboxResult(ok=True, stdout="", code="")

    safe, err, asserts = validate_code_safety(cleaned)
    if not safe:
        return SandboxResult(ok=False, error=err, code=cleaned)

    script = _RUNNER_WRAPPER.replace("__CODE__", json.dumps(cleaned))
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, "-s", "-E", "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return SandboxResult(
            ok=False,
            error=f"Verification code exceeded timeout ({timeout_s}s).",
            duration_ms=(time.perf_counter() - t0) * 1000,
            code=cleaned,
        )

    elapsed = (time.perf_counter() - t0) * 1000
    out = proc.stdout.strip()
    if not out:
        return SandboxResult(
            ok=False,
            error=(proc.stderr.strip() or "No output from verification subprocess.")[:500],
            duration_ms=elapsed,
            code=cleaned,
        )

    try:
        payload = json.loads(out.splitlines()[-1])
        return SandboxResult(
            ok=bool(payload.get("ok")),
            stdout=str(payload.get("stdout") or ""),
            result_value=payload.get("result_value"),
            error=str(payload.get("error") or ""),
            duration_ms=elapsed,
            code=cleaned,
            assertions_passed=asserts if payload.get("ok") else 0,
        )
    except json.JSONDecodeError:
        return SandboxResult(
            ok=False,
            error=f"Malformed sandbox payload: {out[:300]}",
            duration_ms=elapsed,
            code=cleaned,
        )


_SYMPY_TRANSFORMS = standard_transformations + (
    implicit_multiplication_application,
    convert_xor,
)


def _replace_latex_frac(s: str) -> str:
    """Convert simple LaTeX \\frac{a}{b} expressions to ((a)/(b))."""
    pattern = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    prev = None
    while prev != s:
        prev = s
        s = pattern.sub(r"((\1)/(\2))", s)
    return s


def normalize_math_expr(raw: str) -> str:
    """Normalize common student/LaTeX math input into SymPy-parseable expression text."""
    s = raw.strip()
    if not s:
        return ""
    # Strip surrounding $ or \( \)
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = s.replace(r"\left", "").replace(r"\right", "").replace(r"\,", "")
    s = s.replace("−", "-").replace("×", "*").replace("·", "*").replace("÷", "/")
    s = s.replace("（", "(").replace("）", ")").replace(" ", "")
    s = _replace_latex_frac(s)
    s = re.sub(r"\\sqrt\s*\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"e\^\{([^{}]+)\}", r"exp(\1)", s)
    s = re.sub(r"e\^\(([^()]+)\)", r"exp(\1)", s)
    s = re.sub(r"e\^([a-zA-Z0-9_]+)", r"exp(\1)", s)
    for latex_fn, py_fn in [
        (r"\sin", "sin"),
        (r"\cos", "cos"),
        (r"\tan", "tan"),
        (r"\ln", "log"),
        (r"\log", "log"),
        (r"\exp", "exp"),
        (r"\pi", "pi"),
        (r"\infty", "oo"),
        (r"\cdot", "*"),
    ]:
        s = s.replace(latex_fn, py_fn)
    # Strip optional "+C" or "+c" for antiderivative inputs when comparing core expression
    s = re.sub(r"\+[Cc]$", "", s)
    s = s.replace("{", "(").replace("}", ")")
    return s


def _safe_sympy_parse(expr_str: str, var_name: str = "x") -> sp.Expr:
    cleaned = normalize_math_expr(expr_str)
    if not cleaned:
        raise ValueError("Empty mathematical expression")
    var = sp.Symbol(var_name or "x", real=True)
    local_dict: dict[str, Any] = {
        var_name or "x": var,
        "x": sp.Symbol("x", real=True),
        "t": sp.Symbol("t", real=True),
        "u": sp.Symbol("u", real=True),
        "y": sp.Symbol("y", real=True),
        "n": sp.Symbol("n", integer=True),
        "e": sp.E,
        "E": sp.E,
        "pi": sp.pi,
        "oo": sp.oo,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "cot": sp.cot,
        "sec": sp.sec,
        "csc": sp.csc,
        "asin": sp.asin,
        "acos": sp.acos,
        "atan": sp.atan,
        "arcsin": sp.asin,
        "arccos": sp.acos,
        "arctan": sp.atan,
        "exp": sp.exp,
        "ln": sp.log,
        "log": sp.log,
        "sqrt": sp.sqrt,
        "Abs": sp.Abs,
        "abs": sp.Abs,
    }
    return parse_expr(cleaned, local_dict=local_dict, transformations=_SYMPY_TRANSFORMS, evaluate=True)


def verify_symbolic_equivalence(
    student_expr: str,
    expected_expr: str,
    var_name: str = "x",
    tol: float = 1e-6,
) -> tuple[bool, str]:
    """Objectively check if `student_expr` is mathematically equivalent to `expected_expr` via SymPy."""
    try:
        s_val = _safe_sympy_parse(student_expr, var_name=var_name)
    except Exception as exc:
        return False, f"表达式解析失败：{exc}"

    try:
        e_val = _safe_sympy_parse(expected_expr, var_name=var_name)
    except Exception as exc:
        return False, f"标准答案解析失败：{exc}"

    try:
        if s_val == e_val:
            return True, str(s_val)
        diff = sp.simplify(s_val - e_val)
        if diff == 0:
            return True, str(s_val)
        # Numeric spot-check fallback for transcendental identities
        free_syms = list(diff.free_symbols)
        if not free_syms:
            val = complex(diff.evalf())
            return abs(val) < tol, str(s_val)
        if len(free_syms) == 1:
            sym = free_syms[0]
            test_pts = [0.37, 0.83, 1.41, 2.17]
            matched = 0
            for pt in test_pts:
                try:
                    v = complex(diff.subs(sym, pt).evalf())
                    if abs(v) < tol:
                        matched += 1
                except Exception:
                    continue
            if matched >= 3:
                return True, str(s_val)
    except Exception:
        pass
    return False, str(s_val)


def match_trap_expression(
    student_expr: str,
    trap_expr_map: list[dict[str, str]],
    var_name: str = "x",
) -> list[str]:
    """Match a student's wrong symbolic answer against known misconception bug-signatures."""
    matched: list[str] = []
    for item in trap_expr_map:
        trap_expr = str(item.get("expr") or "").strip()
        mid = str(item.get("misconception_id") or "").strip()
        if not trap_expr or not mid:
            continue
        is_eq, _ = verify_symbolic_equivalence(student_expr, trap_expr, var_name=var_name)
        if is_eq and mid not in matched:
            matched.append(mid)
    return matched
