from __future__ import annotations

import ast
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Any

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
