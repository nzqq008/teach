from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

from app.config import EndpointConfig


@dataclass
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    calls: int = 0
    latency_ms: float = 0.0

    def add(self, other: "LLMUsage") -> None:
        self.prompt_tokens += other.prompt_tokens
        self.completion_tokens += other.completion_tokens
        self.total_tokens += other.total_tokens
        self.calls += other.calls
        self.latency_ms += other.latency_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "calls": self.calls,
            "latency_ms": round(self.latency_ms, 1),
        }


@dataclass
class LLMResponse:
    content: str
    usage: LLMUsage = field(default_factory=LLMUsage)
    model: str = ""
    is_mock: bool = False


def extract_json_object(text: str) -> dict[str, Any]:
    """Robustly extract the first JSON object from an LLM response."""
    raw = text.strip()
    # Try fenced JSON blocks first
    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", raw, flags=re.DOTALL | re.IGNORECASE)
    candidates = fenced + [raw]

    # Also locate balanced outermost {...}
    start = raw.find("{")
    end = raw.rfind("}")
    if start != -1 and end > start:
        candidates.append(raw[start : end + 1])

    for cand in candidates:
        try:
            parsed = json.loads(cand)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            # Repair common trailing commas
            cleaned = re.sub(r",\s*([}\]])", r"\1", cand)
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue
    raise ValueError(f"Failed to parse JSON object from LLM output: {raw[:240]!r}")


class UnifiedLLMClient:
    """Async multi-provider LLM client with retry, usage tracking, and deterministic mock fallback."""

    def __init__(self, config: EndpointConfig, timeout: float = 90.0) -> None:
        self.config = config
        self.timeout = timeout

    @property
    def is_mock(self) -> bool:
        return not self.config.is_live

    async def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        purpose: str = "general",
        mock_handler: Any | None = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        temp = self.config.temperature if temperature is None else temperature
        mtok = self.config.max_tokens if max_tokens is None else max_tokens

        if self.is_mock:
            content = (
                mock_handler(messages, purpose)
                if callable(mock_handler)
                else _default_mock_response(messages, purpose, json_mode)
            )
            elapsed = (time.perf_counter() - t0) * 1000
            pt = sum(len(m.get("content", "")) // 4 for m in messages)
            ct = len(content) // 4
            return LLMResponse(
                content=content,
                usage=LLMUsage(pt, ct, pt + ct, 1, elapsed),
                model="mock-deterministic-v1",
                is_mock=True,
            )

        last_err: Exception | None = None
        for attempt in range(3):
            try:
                if self.config.provider == "anthropic":
                    content, usage = await self._call_anthropic(messages, temp, mtok)
                else:
                    content, usage = await self._call_openai_compat(
                        messages, temp, mtok, json_mode, purpose=purpose
                    )
                usage.latency_ms = (time.perf_counter() - t0) * 1000
                return LLMResponse(
                    content=content,
                    usage=usage,
                    model=self.config.resolved_model,
                    is_mock=False,
                )
            except (httpx.TimeoutException, httpx.HTTPStatusError, httpx.NetworkError) as exc:
                last_err = exc
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status is not None and status < 500 and status != 429:
                    raise
                await asyncio.sleep(1.0 * (2**attempt))

        raise RuntimeError(f"LLM request failed after retries: {last_err}")

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        purpose: str = "general",
    ) -> AsyncIterator[str]:
        """Stream text chunks from live OpenAI-compatible SSE endpoints or smooth mock chunks."""
        temp = self.config.temperature if temperature is None else temperature
        mtok = self.config.max_tokens if max_tokens is None else max_tokens

        if self.is_mock:
            full = _default_mock_response(messages, purpose, False)
            step = 8
            for i in range(0, len(full), step):
                yield full[i : i + step]
                await asyncio.sleep(0.012)
            return

        if self.config.provider == "anthropic":
            resp = await self.complete(messages, temperature=temp, max_tokens=mtok, purpose=purpose)
            yield resp.content
            return

        url = f"{self.config.resolved_base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        is_deepseek = self.config.provider == "deepseek" or "deepseek" in self.config.resolved_model.lower()
        payload: dict[str, Any] = {
            "model": self.config.resolved_model,
            "messages": messages,
            "temperature": temp,
            "max_tokens": max(mtok, 4096) if is_deepseek else mtok,
            "stream": True,
        }
        if is_deepseek and purpose == "calculus_teach":
            payload["thinking"] = {"type": "disabled"}

        emitted = False
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async with client.stream("POST", url, headers=headers, json=payload) as res:
                if res.status_code == 400 and "thinking" in payload:
                    payload.pop("thinking", None)
                    async with client.stream("POST", url, headers=headers, json=payload) as res2:
                        res2.raise_for_status()
                        async for line in res2.aiter_lines():
                            chunk = _parse_sse_delta(line)
                            if chunk:
                                emitted = True
                                yield chunk
                else:
                    res.raise_for_status()
                    async for line in res.aiter_lines():
                        chunk = _parse_sse_delta(line)
                        if chunk:
                            emitted = True
                            yield chunk

        if not emitted:
            resp = await self.complete(messages, temperature=temp, max_tokens=mtok, purpose=purpose)
            if resp.content:
                yield resp.content

    async def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        purpose: str = "json",
        mock_handler: Any | None = None,
    ) -> tuple[dict[str, Any], LLMUsage]:
        resp = await self.complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
            purpose=purpose,
            mock_handler=mock_handler,
        )
        try:
            return extract_json_object(resp.content), resp.usage
        except ValueError:
            # One targeted repair pass if live model returned malformed JSON
            if self.is_mock:
                raise
            repair = await self.complete(
                [
                    {
                        "role": "system",
                        "content": "You are a strict JSON formatter. Convert the provided content into a single valid JSON object with no extra text.",
                    },
                    {"role": "user", "content": resp.content},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
                json_mode=True,
                purpose=f"{purpose}_repair",
            )
            resp.usage.add(repair.usage)
            return extract_json_object(repair.content), resp.usage

    async def _call_openai_compat(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        purpose: str = "general",
    ) -> tuple[str, LLMUsage]:
        url = f"{self.config.resolved_base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        if self.config.provider == "openrouter":
            headers["HTTP-Referer"] = "https://apextutor.local"
            headers["X-Title"] = "ApexTutor"

        is_deepseek = self.config.provider == "deepseek" or "deepseek" in self.config.resolved_model.lower()
        fast_purposes = {
            "health_check",
            "diagnosis",
            "solve_critic",
            "practice_critic",
            "blind_solver",
            "deeptutor_analysis",
            "deeptutor_validator",
            "twin_update",
            "student_evolution",
            "true_student_exam",
            "surrogate_exam",
        }
        disable_thinking = is_deepseek and (json_mode or purpose in fast_purposes)

        # Thinking models (e.g., deepseek-flash / deepseek-reasoner) share max_tokens between
        # reasoning_content and final content; guarantee ample headroom so content is never truncated empty.
        effective_max_tokens = max_tokens
        if is_deepseek and not disable_thinking:
            effective_max_tokens = max(max_tokens, 8192)
        elif not disable_thinking and purpose in {"apextutor_solve", "deeptutor_solve", "practice_generate"}:
            effective_max_tokens = max(max_tokens, 4096)

        payload: dict[str, Any] = {
            "model": self.config.resolved_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": effective_max_tokens,
        }
        if json_mode and self.config.provider in {"openai", "openrouter", "deepseek", "dashscope", "gemini"}:
            payload["response_format"] = {"type": "json_object"}
        if disable_thinking:
            payload["thinking"] = {"type": "disabled"}

        async def _post_with_compat(client: httpx.AsyncClient, body: dict[str, Any]) -> dict[str, Any]:
            res = await client.post(url, headers=headers, json=body)
            if res.status_code == 400 and ("thinking" in body or "response_format" in body):
                retry_body = dict(body)
                if "thinking" in retry_body:
                    retry_body.pop("thinking", None)
                    res = await client.post(url, headers=headers, json=retry_body)
                if res.status_code == 400 and "response_format" in retry_body:
                    retry_body.pop("response_format", None)
                    res = await client.post(url, headers=headers, json=retry_body)
            res.raise_for_status()
            return res.json()

        total_usage = LLMUsage()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            data = await _post_with_compat(client, payload)

            def _extract(resp_data: dict[str, Any]) -> tuple[str, str, LLMUsage]:
                chs = resp_data.get("choices") or []
                txt = ""
                reasoning = ""
                if chs:
                    m = chs[0].get("message") or {}
                    txt = (m.get("content") or "").strip()
                    reasoning = (m.get("reasoning_content") or "").strip()
                ru = resp_data.get("usage") or {}
                u = LLMUsage(
                    prompt_tokens=int(ru.get("prompt_tokens") or 0),
                    completion_tokens=int(ru.get("completion_tokens") or 0),
                    total_tokens=int(ru.get("total_tokens") or 0),
                    calls=1,
                )
                return txt, reasoning, u

            content, reasoning, u1 = _extract(data)
            total_usage.add(u1)

            # Fallback: if thinking exhausted max_tokens leaving content empty, retry once with thinking disabled
            if not content and (reasoning or is_deepseek):
                fallback_body = dict(payload)
                fallback_body["thinking"] = {"type": "disabled"}
                fallback_body["max_tokens"] = max(effective_max_tokens, 8192)
                data2 = await _post_with_compat(client, fallback_body)
                content2, _, u2 = _extract(data2)
                total_usage.add(u2)
                if content2:
                    content = content2

        return content, total_usage

    async def _call_anthropic(
        self,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> tuple[str, LLMUsage]:
        url = f"{self.config.resolved_base_url}/messages"
        system_parts = [m["content"] for m in messages if m.get("role") == "system"]
        chat_msgs = [
            {"role": m["role"], "content": m["content"]}
            for m in messages
            if m.get("role") in {"user", "assistant"}
        ]
        headers = {
            "Content-Type": "application/json",
            "x-api-key": self.config.api_key,
            "anthropic-version": "2023-06-01",
        }
        payload: dict[str, Any] = {
            "model": self.config.resolved_model,
            "messages": chat_msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            res = await client.post(url, headers=headers, json=payload)
            res.raise_for_status()
            data = res.json()

        blocks = data.get("content") or []
        content = "".join(b.get("text", "") for b in blocks if b.get("type") == "text")
        raw_usage = data.get("usage") or {}
        pt = int(raw_usage.get("input_tokens") or 0)
        ct = int(raw_usage.get("output_tokens") or 0)
        return content, LLMUsage(pt, ct, pt + ct, 1)

    async def health_check(self) -> dict[str, Any]:
        if self.is_mock:
            return {
                "ok": True,
                "mode": "mock",
                "model": "mock-deterministic-v1",
                "message": "Running in deterministic mock mode. Configure an API key to test live LLM connectivity.",
            }
        resp = await self.complete(
            [{"role": "user", "content": "Reply with exactly: OK"}],
            temperature=0.0,
            max_tokens=12,
            purpose="health_check",
        )
        return {
            "ok": True,
            "mode": "live",
            "provider": self.config.provider,
            "model": resp.model,
            "latency_ms": round(resp.usage.latency_ms, 1),
            "reply": resp.content.strip()[:40],
        }


def _parse_sse_delta(line: str) -> str:
    raw = line.strip()
    if not raw.startswith("data:"):
        return ""
    body = raw[5:].strip()
    if not body or body == "[DONE]":
        return ""
    try:
        obj = json.loads(body)
        choices = obj.get("choices") or []
        if not choices:
            return ""
        delta = choices[0].get("delta") or {}
        return str(delta.get("content") or "")
    except json.JSONDecodeError:
        return ""


def _default_mock_response(messages: list[dict[str, str]], purpose: str, json_mode: bool) -> str:
    """Structured deterministic responses for offline unit tests and UI preview (never used for real LLM benchmarks)."""
    from app.llm.calculus_mock import handle_calculus_mock

    calc_res = handle_calculus_mock(messages, purpose)
    if calc_res is not None:
        return calc_res

    joined = "\n".join(m.get("content", "") for m in messages)
    span_ids = re.findall(r"\[([A-Za-z0-9_:-]+#S\d+)\]", joined)
    cite1 = f"[{span_ids[0]}]" if span_ids else "[KB#S1]"
    cite2 = f"[{span_ids[1]}]" if len(span_ids) > 1 else cite1

    concept_matches = re.findall(r"CONCEPT_ID:\s*([a-zA-Z0-9_\-]+)", joined)
    target_concept = concept_matches[0] if concept_matches else "core_concept"
    bridge_concept = concept_matches[1] if len(concept_matches) > 1 else "prerequisite_concept"

    if purpose == "diagnosis":
        return json.dumps(
            {
                "diagnosed_concepts": [target_concept],
                "prerequisite_gaps": [bridge_concept],
                "detected_misconceptions": [
                    {
                        "concept_id": target_concept,
                        "description": "Conflates local intuition with the formal boundary condition stated in the source text.",
                        "error_type": "conceptual",
                        "severity": 0.72,
                    }
                ],
                "learner_stuck_point": "Connecting the prerequisite mechanism directly to the target formula's edge case.",
                "recommended_scaffolding": "guided_causal_chain",
                "recommended_analogy_anchor": "everyday engineering system from learner profile",
                "needs_code_verification": "formula" in joined.lower() or "calculate" in joined.lower() or "compute" in joined.lower(),
                "verification_python": "",
            },
            ensure_ascii=False,
        )

    if purpose == "solve_critic":
        has_cites = bool(re.search(r"\[[^\]]+#S\d+\]", joined))
        has_table = "|" in joined
        has_steps = "1." in joined and "2." in joined
        return json.dumps(
            {
                "scores": {
                    "SF": 4.8 if has_cites else 3.2,
                    "PER": 4.7,
                    "APP": 4.7 if has_steps else 3.5,
                    "VID": 4.6 if has_table else 3.4,
                    "LD": 4.8 if has_steps else 3.6,
                },
                "unsupported_claims": [] if has_cites else ["Missing explicit span citations."],
                "revision_instructions": "" if (has_cites and has_table and has_steps) else "Add explicit source span citations, numbered causal steps, and a contrast table.",
                "pass_threshold": bool(has_cites and has_table and has_steps),
            },
            ensure_ascii=False,
        )

    if purpose == "practice_generate":
        return json.dumps(
            {
                "question_type": "multiple_choice",
                "bloom_level": "Analyze",
                "format_style": "counterfactual_perturbation",
                "target_concept_id": target_concept,
                "bridge_concept_id": bridge_concept,
                "difficulty_irt": 0.35,
                "stem": (
                    f"Consider a scenario grounded in {cite1} and {cite2} where both `{target_concept}` "
                    f"and `{bridge_concept}` interact under a boundary perturbation. "
                    "If the governing constraint is tightened by a factor of two while holding the prerequisite invariant constant, "
                    "which mechanistic consequence follows directly from the source principles?"
                ),
                "options": [
                    "A. The system shifts along the causal boundary predicted by combining both source constraints.",
                    "B. The prerequisite invariant breaks immediately because local intuition overrides the formal relation.",
                    "C. Only the first-order term changes while cross-concept coupling remains zero.",
                    "D. The boundary condition becomes undefined regardless of the prerequisite state.",
                ],
                "correct_answer": "A",
                "worked_solution": (
                    f"1. **Premise from {cite1}**: Establish the governing mechanism of `{target_concept}`.\n"
                    f"2. **Cross-Concept Bridge from {cite2}**: Couple it with the invariant from `{bridge_concept}`.\n"
                    "3. **Causal Deduction**: Tightening the constraint shifts the equilibrium monotonically without violating the invariant, yielding option A."
                ),
                "distractor_diagnostics": {
                    "B": "Targets the common misconception of substituting surface intuition for formal boundary invariants.",
                    "C": "Reflects ignoring cross-concept coupling between the prerequisite and target concept.",
                    "D": "Reflects confusing boundary tightening with singularity/undefinability.",
                },
                "citations": [cite1.strip("[]"), cite2.strip("[]")],
                "verification_python": "",
            },
            ensure_ascii=False,
        )

    if purpose == "blind_solver":
        return json.dumps(
            {
                "solved_answer": "A",
                "reasoning": f"Applying the governing relation from {cite1} together with {cite2} confirms A unambiguously.",
                "ambiguity_issues": [],
                "is_cross_concept_necessary": True,
                "grounding_verified": True,
            },
            ensure_ascii=False,
        )

    if purpose == "practice_critic":
        return json.dumps(
            {
                "scores": {"FIT": 4.7, "GND": 4.8, "DIV": 4.7, "ANS": 4.8, "CC": 4.7},
                "pass_threshold": True,
                "revision_instructions": "",
            },
            ensure_ascii=False,
        )

    if purpose == "student_sim":
        turn_hint = "Turn 1" if "TURN_INDEX: 1" in joined else "Follow-up"
        if turn_hint == "Turn 1":
            return (
                "I read the course notes, and I'm trying to apply the main principle to a concrete problem, "
                "but I keep getting confused about why the boundary condition doesn't just behave linearly. "
                "Could you walk me through what I'm misunderstanding and how to apply it step by step?"
            )
        return (
            "That causal breakdown actually makes a lot more sense now—especially seeing where my previous assumption broke. "
            "If I change the prerequisite condition slightly, how would I check whether the same rule still holds?"
        )

    if purpose == "judge_solve":
        # Deterministic quality-sensitive rubric scoring for offline pipeline verification ONLY
        # Evaluate strictly the tutoring transcript portion, not the system prompt or KB reference block
        eval_text = joined.split("### Tutoring Transcript", 1)[-1]
        unique_cites = len(set(re.findall(r"\[[^\]]+#S\d+\]", eval_text)))
        has_table = "|" in eval_text and "---" in eval_text
        has_steps = len(re.findall(r"(?m)^\s*\d+\.", eval_text)) >= 3
        has_check = any(k in eval_text.lower() for k in ["checkpoint", "checklist", "micro-checkpoint", "自测", "清单"])
        has_misconception = any(k in eval_text.lower() for k in ["misconception", "trap", "误区"])
        sf = min(5.0, 3.1 + min(unique_cites, 4) * 0.45)
        per = min(5.0, 3.3 + (0.9 if has_misconception else 0.2) + (0.6 if has_check else 0.1))
        app = min(5.0, 3.2 + (0.8 if has_steps else 0.2) + (0.7 if has_check else 0.2))
        vid = min(5.0, 3.1 + (1.0 if has_table else 0.2) + (0.6 if "analogy" in eval_text.lower() or "类比" in eval_text else 0.2))
        ld = min(5.0, 3.2 + (0.9 if has_steps else 0.2) + (0.6 if "verify" in eval_text.lower() or "验证" in eval_text or "→" in eval_text else 0.2))
        return json.dumps(
            {
                "SF": round(sf, 2),
                "PER": round(per, 2),
                "APP": round(app, 2),
                "VID": round(vid, 2),
                "LD": round(ld, 2),
                "rationale": "Deterministic offline verification score based on structural grounding, personalization, scaffolding, contrast visuals, and causal depth.",
            }
        )

    if purpose == "judge_practice":
        eval_text = joined.split("### Generated Practice Set", 1)[-1]
        unique_cites = len(set(re.findall(r"\[[^\]]+#S\d+\]", eval_text)))
        has_diag = '"distractor_diagnostics": {"' in eval_text or "targets the common misconception" in eval_text.lower()
        has_bridge = '"bridge_concept": "' in eval_text and '"bridge_concept": null' not in eval_text
        has_bloom = any(k in eval_text.lower() for k in ["analyze", "evaluate", "counterfactual", "perturbation", "debug"])
        fit = min(5.0, 3.3 + (1.0 if has_diag else 0.3) + (0.4 if has_bloom else 0.1))
        gnd = min(5.0, 3.2 + min(unique_cites, 3) * 0.55)
        div = min(5.0, 3.2 + (1.1 if has_bloom else 0.3) + (0.4 if has_bridge else 0.1))
        ans = min(5.0, 3.4 + (0.8 if has_diag else 0.2) + (0.6 if unique_cites else 0.1))
        cc = min(5.0, 3.1 + (1.2 if has_bridge else 0.2) + (0.4 if unique_cites >= 2 else 0.1))
        return json.dumps(
            {
                "FIT": round(fit, 2),
                "GND": round(gnd, 2),
                "DIV": round(div, 2),
                "ANS": round(ans, 2),
                "CC": round(cc, 2),
                "rationale": "Deterministic offline verification score based on ZPD diagnostics, citation grounding, cognitive diversity, answer diagnostics, and cross-concept synthesis.",
            }
        )

    if purpose == "deeptutor_analysis":
        return json.dumps(
            {
                "intent": "Resolve student confusion on core principle",
                "knowledge_gaps": [target_concept],
                "plan": ["Retrieve course chunks", "Explain concept step by step"],
            }
        )

    if purpose == "deeptutor_validator":
        return json.dumps({"valid": True, "issues": [], "feedback": "Aligned with reference text."})

    if json_mode:
        return json.dumps({"status": "ok", "citations": [cite1.strip("[]")]})

    has_zh = bool(re.search(r"[\u4e00-\u9fff]", joined))

    # Rich structured response for ApexTutor vs simpler responses for baselines in mock preview
    if purpose == "apextutor_solve":
        if has_zh:
            return (
                f"### 1. 定向误区诊断（结合你的学习画像）\n"
                f"你的困惑来自一个非常典型的**认知误区陷阱**：在未检查先修边界条件的情况下，把局部直觉直接外推，忽略了教材 {cite1} 中 `{target_concept}` 与先修概念 `{bridge_concept}` {cite2} 的耦合约束。\n\n"
                f"### 2. 直觉类比与误区对比表\n"
                f"**专属类比**：可以把它想象成串联在一起的两个阀门——调节下游阀门时，上游压力也会联动变化，不能只看单个局部。\n\n"
                f"| 常见误区陷阱 | 教材核验机制（{cite1}） |\n"
                f"|---|---|\n"
                f"| 孤立看待 `{target_concept}`，套用单一线性直觉 | 将 `{target_concept}` 与先修概念 `{bridge_concept}`（{cite2}）联立分析 |\n"
                f"| 忽略边界适用条件直接代公式 | 先核验不变量 → 推导因果链 → 做极限边界检验 |\n\n"
                f"### 3. 分步因果推导与边界校验\n"
                f"1. **核心前提（{cite1}）**：明确教材给出的严格定义与适用条件。\n"
                f"2. **先修桥接（{cite2}）**：引入来自 `{bridge_concept}` 的关键不变量约束。\n"
                f"3. **因果演化**：追踪输入扰动如何通过耦合关系引起目标量的非线性变化。\n"
                f"4. **边界验证**：检查极端情形是否能平滑退化回已知基础结论。\n\n"
                f"### 4. 可复用解题决策清单\n"
                f"1. 先圈出题目中保持不变的先修不变量。\n"
                f"2. 对照原文 {cite1} 确认边界条件是否满足。\n"
                f"3. 联立两个概念写出方向性判断，再代入数值验算。\n\n"
                f"### 5. 苏格拉底微自测\n"
                f"在进入下一道跨概念练习前，你可以先试着思考：如果保持 {cite2} 中的不变量不变，把边界条件收紧一倍，最终结果会朝哪个方向移动？为什么？（当前为离线演示回复，填入 DeepSeek API Key 后将由真实模型深度生成）"
            )
        return (
            f"### 1. Targeted Diagnosis (Connecting to Your Profile)\n"
            f"Your confusion comes from a very common **misconception trap**: assuming local linear behavior holds even when the governing boundary condition from {cite1} couples with `{bridge_concept}` {cite2}.\n\n"
            f"### 2. Mental Model & Visual Contrast\n"
            f"**Intuitive Analogy**: Think of this like regulating flow through two coupled valves rather than one isolated faucet—changing the downstream valve simultaneously shifts upstream pressure.\n\n"
            f"| Common Trap (Misconception) | Verified Mechanism ({cite1}) |\n"
            f"|---|---|\n"
            f"| Treat `{target_concept}` in isolation as a flat linear rule | Couple `{target_concept}` with prerequisite `{bridge_concept}` ({cite2}) |\n"
            f"| Skip checking boundary validity before plugging numbers | Verify invariants first → derive causal consequence → boundary check |\n\n"
            f"### 3. Step-by-Step Causal Derivation\n"
            f"1. **Premise ({cite1})**: State the exact source definition and applicability condition.\n"
            f"2. **Prerequisite Link ({cite2})**: Substitute the constraint carried from `{bridge_concept}`.\n"
            f"3. **Mechanism & Consequence**: Trace how perturbing the input shifts the coupled output nonlinearly.\n"
            f"4. **Boundary Verification**: Confirm extreme limits reduce cleanly to the baseline case.\n\n"
            f"### 4. Actionable Decision Checklist (Use Next Time)\n"
            f"1. Identify which prerequisite invariant is held fixed.\n"
            f"2. Check the exact source domain condition ({cite1}).\n"
            f"3. Apply the coupled step rather than an isolated shortcut.\n\n"
            f"### 5. Quick Micro-Checkpoint\n"
            f"Before we move to a cross-concept practice problem: if we keep the invariant in {cite2} fixed but double the boundary constraint, which direction does the resulting term move—and why?"
        )

    if purpose == "deeptutor_solve":
        if has_zh:
            return (
                f"根据检索到的课程资料 {cite1}，我们一步一步来看这个问题：\n\n"
                f"1. 首先回顾教材 {cite1} 中关于 `{target_concept}` 的基本定义。\n"
                f"2. 其次注意该条件在具体问题中的作用方式。\n"
                f"3. 最后按公式逐步代入并检查计算假设即可。\n\n"
                f"如果你需要，我可以继续为你出一道练习题！"
            )
        return (
            f"Based on the retrieved course notes {cite1}, let's walk through this step by step.\n\n"
            f"1. First, review the core definition of `{target_concept}` in the textbook {cite1}.\n"
            f"2. Second, note how the condition interacts with the surrounding setup.\n"
            f"3. Finally, apply the formula carefully and double-check your assumptions.\n\n"
            f"Let me know if you'd like to try a practice question next!"
        )

    return (
        f"Here is an explanation of the topic: start by reviewing the main definition and applying it carefully to your problem. "
        f"Make sure to check each step in your reasoning."
    )
