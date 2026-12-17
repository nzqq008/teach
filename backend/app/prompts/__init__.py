from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path
from typing import Any

PROMPTS_DIR = Path(__file__).resolve().parent / "templates"
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*\}\}")


@lru_cache(maxsize=64)
def load_prompt_template(name: str) -> str:
    """Load a raw Markdown prompt template by logical name (without .md suffix)."""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")
    return path.read_text(encoding="utf-8").strip()


def render_prompt(name: str, **variables: Any) -> str:
    """Render a Markdown prompt template using {{var}} placeholders.

    Uses double-brace substitution so LaTeX formulas (`\\frac{1}{2}`) and JSON
    examples (`{"key": "value"}`) never need escaping.
    """
    raw = load_prompt_template(name)

    def _replace(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in variables:
            raise KeyError(f"Missing prompt variable '{key}' for template '{name}'")
        val = variables[key]
        return "" if val is None else str(val)

    return _PLACEHOLDER_RE.sub(_replace, raw)


__all__ = ["PROMPTS_DIR", "load_prompt_template", "render_prompt"]
