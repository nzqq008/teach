from __future__ import annotations

from app.calculus.materials import TeachingMaterialStore
from app.calculus.models import CalculusOntology, ChatMessage, CognitiveTwinState, MisconceptionEvidence
from app.llm.client import UnifiedLLMClient


class DeepTutorCalculusBaseline:
    """Faithful DeepTutor baseline (Plain BM25 RAG + Free-Text Trace Memory, no Beta-BKT/DAG/POMDP).

    Used for strictly apples-to-apples head-to-head comparison on the exact same LLM,
    teaching material, simulated students, and 20-item blind calculus exam.
    """

    def __init__(self, ontology: CalculusOntology, materials: TeachingMaterialStore) -> None:
        self.ontology = ontology
        self.materials = materials
        self._trace_memory: dict[str, list[str]] = {}

    def init_twin(self) -> CognitiveTwinState:
        modules = list(dict.fromkeys(kc.module for kc in self.ontology.kcs))
        return CognitiveTwinState(
            turn=0,
            mastery={kc.id: 0.50 for kc in self.ontology.kcs},
            uncertainty={kc.id: 0.90 for kc in self.ontology.kcs},
            latent_theta=0.50,
            module_theta={mod: 0.50 for mod in modules},
            misconceptions={
                m.id: MisconceptionEvidence(
                    misconception_id=m.id, name=m.name, kc_id=m.kc_id, probability=0.20, status="unobserved"
                )
                for m in self.ontology.misconceptions
            },
            observed_kcs=[],
            summary="DeepTutor 基线：仅维护自由文本轨迹记忆（Trace Memory），无结构化认知孪生。",
            last_turn_deltas=[],
        )

    async def teach_turn(
        self,
        *,
        session_id: str,
        student_message: str,
        history: list[ChatMessage],
        twin: CognitiveTwinState,
        material_id: str,
        llm: UnifiedLLMClient,
    ) -> tuple[str, CognitiveTwinState, list[str], list[str], list[str]]:
        # 1) Plain surface BM25 RAG (no cognitive diagnosis reranking)
        mat = self.materials.get(material_id)
        sections = self.materials.retrieve_for_diagnosis(
            material_id,
            target_kcs=(),
            active_misconception_ids=(),
            weak_prereq_kcs=(),
            zpd_level="mid",
            query_text=student_message,
            top_k=3,
        )
        mat_text = "\n\n".join(f"[{s.source_anchor or '§'}] {s.title}\n{s.content}" for s in sections)
        mat_refs = [f"[{s.source_anchor}] {s.title}" if s.source_anchor else s.title for s in sections]
        traces = self._trace_memory.get(session_id, [])
        trace_block = "\n".join(f"- {t}" for t in traces[-5:]) or "暂无历史轨迹"

        sys_prompt = (
            "你是 DeepTutor 智能辅导系统，正在辅导一名大学生学习微积分。\n"
            "请结合下方检索到的参考教材片段与历史轨迹记忆，清晰分步地解答学生问题，并可标注出处如 [§1]。\n\n"
            f"【参考教材：{mat.name}】\n{mat_text}\n\n"
            f"【历史轨迹记忆（Trace Memory）】\n{trace_block}"
        )
        messages = [{"role": "system", "content": sys_prompt}]
        for msg in history[-6:]:
            messages.append({"role": "user" if msg.role == "student" else "assistant", "content": msg.content})
        messages.append({"role": "user", "content": student_message})

        resp = await llm.complete(messages, temperature=0.35, max_tokens=2000, purpose="calculus_teach")
        reply = resp.content.strip() or "我们来一步步分析这道微积分题的关键步骤。"

        # 2) Append free-text trace memory (no Beta-BKT/DAG; direct LLM guess of mastery for blind exam)
        traces.append(f"T{twin.turn + 1}: 学生问「{student_message[:50]}」；已讲解「{reply[:60]}」")
        self._trace_memory[session_id] = traces[-8:]

        kc_names = ", ".join(f"{k.id}({k.name})" for k in self.ontology.kcs[:16])
        est_prompt = (
            "你是 DeepTutor 的自由文本记忆总结器。请仅依据下方轨迹记忆，直接估计涉及到的知识点掌握度(0~1)与总结。\n"
            '严格输出JSON：{"mastery_estimates":{"kc_id":0.6},"summary":"一句话总结"}\n'
            f"候选知识点：{kc_names}\n轨迹记忆：\n" + "\n".join(traces[-5:])
        )
        nt = twin.model_copy(deep=True)
        nt.turn = twin.turn + 1
        try:
            data, _ = await llm.complete_json(
                [{"role": "system", "content": "输出合法 JSON。"}, {"role": "user", "content": est_prompt}],
                temperature=0.1,
                max_tokens=400,
                purpose="twin_update",
            )
            for kid, val in (data.get("mastery_estimates") or {}).items():
                if kid in nt.mastery:
                    nt.mastery[kid] = round(max(0.05, min(0.95, float(val))), 4)
                    nt.uncertainty[kid] = 0.55
                    if kid not in nt.observed_kcs:
                        nt.observed_kcs.append(kid)
            if data.get("summary"):
                nt.summary = str(data["summary"]).strip()
        except Exception:
            nt.summary = f"DeepTutor 自由文本记忆已记录第 {nt.turn} 轮交互。"

        return reply, nt, list(nt.observed_kcs[-3:]), mat_refs, ["DeepTutor基线：Plain RAG + Trace Memory"]
