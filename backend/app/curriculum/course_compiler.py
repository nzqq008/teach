from __future__ import annotations

import asyncio
import re
from typing import Any

from app.curriculum.course_registry import get_course_registry
from app.curriculum.models import (
    CalculusKC,
    CalculusMisconception,
    CalculusOntology,
    CoursePack,
    CoursePackMeta,
    KCEdge,
    TeachingMaterial,
)
from app.llm.client import UnifiedLLMClient


def _slugify_id(raw: str, prefix: str, idx: int) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", (raw or "").strip().lower()).strip("_")
    if not cleaned or not cleaned[0].isalpha():
        return f"{prefix}_{idx:02d}"
    return cleaned[:40]


def _acyclic_edges(kc_ids: list[str], raw_edges: list[tuple[str, str]]) -> list[KCEdge]:
    """Keep valid unique edges while breaking any cycle via order-preserving DFS check."""
    valid_set = set(kc_ids)
    adj: dict[str, set[str]] = {k: set() for k in kc_ids}
    kept: list[KCEdge] = []
    seen: set[tuple[str, str]] = set()

    def _has_path(start: str, target: str) -> bool:
        stack = [start]
        visited: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur == target:
                return True
            if cur in visited:
                continue
            visited.add(cur)
            stack.extend(adj.get(cur, ()))
        return False

    for src, dst in raw_edges:
        if src not in valid_set or dst not in valid_set or src == dst:
            continue
        if (src, dst) in seen:
            continue
        if _has_path(dst, src):
            continue  # Skip back-edge that would introduce a cycle
        adj[src].add(dst)
        seen.add((src, dst))
        kept.append(KCEdge(source=src, target=dst, relation="prerequisite"))
    return kept


async def compile_material_to_course_pack(
    material: TeachingMaterial,
    *,
    course_id: str,
    course_name: str,
    subject: str,
    llm: UnifiedLLMClient,
    max_batches: int = 8,
) -> CoursePack:
    """Compile any uploaded textbook/notes material into a validated open-source JSON CoursePack."""
    sections = material.sections
    if not sections:
        raise ValueError("Material has no sections to compile")

    # Group sections into balanced batches covering the entire book evenly
    stride = max(1, len(sections) // max_batches)
    batches: list[list[Any]] = []
    for i in range(0, len(sections), stride):
        batches.append(sections[i : i + max(1, min(3, stride))])
        if len(batches) >= max_batches:
            break

    sem = asyncio.Semaphore(3)

    async def _extract_batch(batch_idx: int, sec_group: list[Any]) -> dict[str, Any]:
        joined = "\n\n".join(
            f"[{s.source_anchor or s.id}] {s.title}\n{s.content[:700]}" for s in sec_group
        )
        prompt = (
            f"你是学科课程本体工程师。请从以下《{subject}》教材片段中提取结构化知识点(KC)与学生常见误区。\n"
            "【严格输出JSON】：\n"
            '{"module":"本章/模块名称(4-14字)",'
            '"kcs":[{"id":"snake_case英文id","name":"知识点名称","description":"一句话定义与核心要求",'
            '"prerequisites":["前置kc的id，没有则空数组"],"key_formulas":["核心公式(LaTeX)"]}],'
            '"misconceptions":[{"kc_id":"所属kc的id","name":"8-20字误区名称",'
            '"trigger_condition":"触发题型/场景","error_manifestation":"典型错误表现",'
            '"root_cause":"认知根因","remediation_hint":"纠偏切入点"}]}\n'
            "要求：每批提取 2-5 个最核心原子知识点与 1-4 条高频真实误区，切勿编造教材无关内容。\n\n"
            f"【教材片段 #{batch_idx + 1}】\n{joined[:2400]}"
        )
        async with sem:
            data, _ = await llm.complete_json(
                [{"role": "system", "content": "输出合法 JSON，不附加解释。"}, {"role": "user", "content": prompt}],
                temperature=0.15,
                max_tokens=1100,
                purpose="course_compile",
            )
            return data if isinstance(data, dict) else {}

    results = await asyncio.gather(*(_extract_batch(i, grp) for i, grp in enumerate(batches)))

    modules: list[str] = []
    kcs_by_id: dict[str, CalculusKC] = {}
    raw_edges: list[tuple[str, str]] = []
    misconceptions: list[CalculusMisconception] = []
    seen_misc_names: set[str] = set()

    for b_idx, res in enumerate(results):
        mod = str(res.get("module") or f"第{b_idx + 1}模块").strip()[:28]
        if mod not in modules:
            modules.append(mod)
        local_id_map: dict[str, str] = {}
        for k_idx, rk in enumerate(res.get("kcs") or []):
            name = str(rk.get("name") or "").strip()
            if not name:
                continue
            raw_id = str(rk.get("id") or "")
            kid = _slugify_id(raw_id, f"kc_b{b_idx + 1}", k_idx + 1)
            local_id_map[raw_id] = kid
            if kid in kcs_by_id:
                continue
            kcs_by_id[kid] = CalculusKC(
                id=kid,
                name=name[:40],
                module=mod,
                description=str(rk.get("description") or name).strip()[:200],
                prerequisites=[],
                key_formulas=[str(f).strip()[:120] for f in (rk.get("key_formulas") or [])[:3] if str(f).strip()],
            )
        for rk in res.get("kcs") or []:
            dst = local_id_map.get(str(rk.get("id") or ""))
            if not dst:
                continue
            for p in rk.get("prerequisites") or []:
                ps = str(p).strip()
                src = local_id_map.get(ps) or (ps if ps in kcs_by_id else "")
                if src:
                    raw_edges.append((src, dst))

        for rm in res.get("misconceptions") or []:
            m_name = str(rm.get("name") or "").strip()
            raw_kc = str(rm.get("kc_id") or "").strip()
            kc_id = local_id_map.get(raw_kc) or (raw_kc if raw_kc in kcs_by_id else "")
            if not m_name or not kc_id or m_name in seen_misc_names:
                continue
            seen_misc_names.add(m_name)
            mid = f"M{len(misconceptions) + 1:02d}_{_slugify_id(kc_id, 'misc', len(misconceptions) + 1)[:24]}"
            misconceptions.append(
                CalculusMisconception(
                    id=mid,
                    kc_id=kc_id,
                    name=m_name[:48],
                    trigger_condition=str(rm.get("trigger_condition") or "解题或概念辨析时").strip()[:120],
                    error_manifestation=str(rm.get("error_manifestation") or m_name).strip()[:160],
                    root_cause=str(rm.get("root_cause") or "概念边界或前提条件理解不清晰").strip()[:160],
                    remediation_hint=str(rm.get("remediation_hint") or "结合教材反例进行对比辨析").strip()[:160],
                )
            )

    if not kcs_by_id:
        raise ValueError("Failed to extract any valid KCs from material")

    kc_list = list(kcs_by_id.values())
    edges = _acyclic_edges([k.id for k in kc_list], raw_edges)
    # Sync KC.prerequisites from validated acyclic edges
    prereq_map: dict[str, list[str]] = {k.id: [] for k in kc_list}
    for e in edges:
        prereq_map[e.target].append(e.source)
    for k in kc_list:
        k.prerequisites = prereq_map[k.id]

    safe_course_id = _slugify_id(course_id, "course", 1)
    ontology = CalculusOntology(
        course_id=safe_course_id,
        version="1.0.0",
        subject=subject or course_name,
        modules=modules,
        kcs=kc_list,
        edges=edges,
        misconceptions=misconceptions,
        exam_questions=[],
    )
    meta = CoursePackMeta(
        id=safe_course_id,
        name=course_name or f"{material.name} · 自动编译课程包",
        subject=subject or material.name,
        version="1.0.0",
        description=f"由教材《{material.name}》自动编译生成的结构化知识点 DAG 与误区库。",
        textbook_reference=material.name,
        author="ApexTutor Auto-Compiler",
        tags=["auto-compiled", "custom-course"],
        is_builtin=False,
    )
    pack = CoursePack(meta=meta, ontology=ontology)
    get_course_registry().save_course(pack)
    return pack
