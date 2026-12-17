from __future__ import annotations

from dataclasses import dataclass

from app.curriculum.models import ChatMessage
from app.llm.client import UnifiedLLMClient
from app.prompts import render_prompt


@dataclass(frozen=True)
class ContextBudget:
    """Token-based sliding context window budget (Claude Code / Codex style L3 compaction)."""

    compact_trigger_tokens: int = 12000
    keep_recent_tokens: int = 4000
    max_summary_tokens: int = 1200
    min_messages_to_compact: int = 4


def estimate_tokens(text: str) -> int:
    """Fast, zero-dependency token estimator for mixed Chinese + English/LaTeX math text."""
    if not text:
        return 0
    cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    other = len(text) - cjk
    return max(1, int(cjk * 1.6 + other * 0.35))


def estimate_message_tokens(msg: ChatMessage) -> int:
    total = 8 + estimate_tokens(msg.content)
    if msg.exercise is not None:
        total += estimate_tokens(msg.exercise.stem)
        if msg.exercise.student_answer:
            total += estimate_tokens(msg.exercise.student_answer) + 12
    return total


def estimate_messages_tokens(messages: list[ChatMessage]) -> int:
    return sum(estimate_message_tokens(m) for m in messages)


def _format_chunk_for_compaction(messages: list[ChatMessage]) -> str:
    lines: list[str] = []
    for m in messages:
        role_label = "学生" if m.role == "student" else "导师"
        body = m.content.strip()
        if len(body) > 600:
            body = body[:600] + "…"
        lines.append(f"[T{m.turn} {role_label}] {body}")
        if m.exercise is not None:
            ex = m.exercise
            ans_part = (
                f" | 学生作答：{ex.student_answer}（{'正确' if ex.is_correct else '有误'}）"
                if ex.student_answer
                else " | 尚未作答"
            )
            lines.append(f"  ↳ 随堂题：{ex.stem[:200]}{ans_part}")
    return "\n".join(lines)


class SessionCompactor:
    """Token-budget L3 episodic memory compactor.

    Strictly orthogonal to `CognitiveTwinState`:
      - `CognitiveTwinState` is the Single Source of Truth for mastery gates & misconception states.
      - `SessionCompactor` ONLY compresses concrete worked problems, analogies, and open threads
        from earlier turns when the active raw message window exceeds `compact_trigger_tokens`.
    """

    def __init__(self, budget: ContextBudget | None = None) -> None:
        self.budget = budget or ContextBudget()

    def active_tokens(self, messages: list[ChatMessage], compacted_up_to: int) -> int:
        start = max(0, min(compacted_up_to, len(messages)))
        return estimate_messages_tokens(messages[start:])

    def needs_compaction(self, messages: list[ChatMessage], compacted_up_to: int) -> bool:
        start = max(0, min(compacted_up_to, len(messages)))
        active = messages[start:]
        if len(active) < self.budget.min_messages_to_compact:
            return False
        return estimate_messages_tokens(active) >= self.budget.compact_trigger_tokens

    def find_split_index(self, messages: list[ChatMessage], compacted_up_to: int, force: bool = False) -> int:
        """Choose a clean student-turn boundary that preserves ~keep_recent_tokens of raw tail."""
        start = max(0, min(compacted_up_to, len(messages)))
        n = len(messages)
        if n - start < 2:
            return start

        keep_budget = self.budget.keep_recent_tokens if not force else max(600, self.budget.keep_recent_tokens // 2)
        acc = 0
        split_idx = n
        for idx in range(n - 1, start - 1, -1):
            t = estimate_message_tokens(messages[idx])
            if acc > 0 and acc + t > keep_budget:
                break
            acc += t
            split_idx = idx

        # Snap backward to a clean student-turn boundary so we always preserve the latest Q&A pair intact
        while split_idx > start and split_idx < n and messages[split_idx].role != "student":
            split_idx -= 1

        # Guarantee at least the latest student-teacher exchange stays uncompressed
        if split_idx >= n and n - start >= 2:
            split_idx = n - 2
            while split_idx > start and messages[split_idx].role != "student":
                split_idx -= 1

        # When user explicitly triggers /compact (force=True) on a shorter session, keep the latest Q&A pair
        if force and split_idx <= start and n - start >= 4:
            split_idx = n - 2
            while split_idx > start and messages[split_idx].role != "student":
                split_idx -= 1

        if split_idx <= start:
            return start
        return split_idx

    async def compact(
        self,
        *,
        messages: list[ChatMessage],
        existing_summary: str,
        compacted_up_to: int,
        llm: UnifiedLLMClient,
        force: bool = False,
    ) -> tuple[str, int, bool]:
        """Incrementally compact messages[compacted_up_to:split_idx] into a rolling blackboard summary."""
        if not force and not self.needs_compaction(messages, compacted_up_to):
            return existing_summary, compacted_up_to, False

        split_idx = self.find_split_index(messages, compacted_up_to, force=force)
        if split_idx <= compacted_up_to:
            return existing_summary, compacted_up_to, False

        chunk = messages[compacted_up_to:split_idx]
        if not chunk:
            return existing_summary, compacted_up_to, False

        if llm.is_mock:
            stu_snippets = [
                f"T{m.turn}: {m.content.strip()[:60]}"
                for m in chunk
                if m.role == "student"
            ]
            ex_snippets = [
                f"T{m.turn} 随堂题: {m.exercise.stem.strip()[:60]}（答：{m.exercise.student_answer or '未答'}）"
                for m in chunk
                if m.exercise is not None
            ]
            new_lines = stu_snippets + ex_snippets
            merged = (existing_summary.strip() + "\n" if existing_summary.strip() else "") + "\n".join(
                f"- {line}" for line in new_lines[:8]
            )
            return merged.strip()[-1200:], split_idx, True

        prompt = render_prompt(
            "compactor",
            existing_summary=existing_summary.strip() or "无（首次压缩）",
            dialogue_chunk=_format_chunk_for_compaction(chunk),
        )
        try:
            resp = await llm.complete(
                [
                    {"role": "system", "content": "你是精炼的课堂早期板书整理员，只输出中文 Markdown 要点。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.15,
                max_tokens=self.budget.max_summary_tokens,
                purpose="context_compact",
            )
            summary = resp.content.strip()
            if summary:
                return summary, split_idx, True
        except Exception:
            pass

        # Safe fallback: keep existing state unchanged if LLM compaction fails
        return existing_summary, compacted_up_to, False
