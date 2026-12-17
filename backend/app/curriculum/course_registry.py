from __future__ import annotations

import json
from collections import deque
from pathlib import Path

from app.curriculum.exam_data import EXAM_QUESTIONS
from app.curriculum.kcs_data import EDGES, KCS, MODULES
from app.curriculum.misconceptions_data import MISCONCEPTIONS
from app.curriculum.models import (
    CalculusOntology,
    CoursePack,
    CoursePackMeta,
    utc_now_iso,
)

DEFAULT_COURSE_ID = "calculus_tongji_v1"
COURSES_DIR = Path(__file__).resolve().parents[2] / "courses"


def validate_course_pack(pack: CoursePack) -> list[str]:
    """Validate structural integrity of an open-source CoursePack (DAG acyclicity, FK references)."""
    errors: list[str] = []
    ont = pack.ontology

    kc_ids: list[str] = []
    seen_kc: set[str] = set()
    for kc in ont.kcs:
        if not kc.id.strip():
            errors.append("Found KC with empty id")
            continue
        if kc.id in seen_kc:
            errors.append(f"Duplicate KC id: {kc.id}")
        seen_kc.add(kc.id)
        kc_ids.append(kc.id)

    # Validate DAG edges & check acyclicity via Kahn's algorithm
    indegree: dict[str, int] = {kid: 0 for kid in kc_ids}
    adj: dict[str, list[str]] = {kid: [] for kid in kc_ids}
    for edge in ont.edges:
        if edge.source not in seen_kc:
            errors.append(f"Edge source KC not found: {edge.source}")
            continue
        if edge.target not in seen_kc:
            errors.append(f"Edge target KC not found: {edge.target}")
            continue
        if edge.source == edge.target:
            errors.append(f"Self-loop edge on KC: {edge.source}")
            continue
        adj[edge.source].append(edge.target)
        indegree[edge.target] += 1

    queue = deque([kid for kid, deg in indegree.items() if deg == 0])
    visited = 0
    while queue:
        cur = queue.popleft()
        visited += 1
        for nxt in adj[cur]:
            indegree[nxt] -= 1
            if indegree[nxt] == 0:
                queue.append(nxt)
    if visited < len(kc_ids):
        errors.append("Prerequisite graph contains a cycle (must be a DAG)")

    # Validate misconceptions
    seen_misc: set[str] = set()
    for m in ont.misconceptions:
        if m.id in seen_misc:
            errors.append(f"Duplicate misconception id: {m.id}")
        seen_misc.add(m.id)
        if m.kc_id not in seen_kc:
            errors.append(f"Misconception {m.id} references unknown kc_id: {m.kc_id}")

    # Validate exam questions
    seen_q: set[str] = set()
    for q in ont.exam_questions:
        if q.id in seen_q:
            errors.append(f"Duplicate exam question id: {q.id}")
        seen_q.add(q.id)
        for q_kc in q.q_matrix:
            if q_kc not in seen_kc:
                errors.append(f"Exam question {q.id} references unknown kc_id: {q_kc}")
        for m_id in q.misconception_ids:
            if m_id not in seen_misc:
                errors.append(f"Exam question {q.id} references unknown misconception_id: {m_id}")

    return errors


BUILTIN_COURSE_VERSION = "2.1.0"


def _build_builtin_calculus_pack() -> CoursePack:
    ont = CalculusOntology(
        course_id=DEFAULT_COURSE_ID,
        version=BUILTIN_COURSE_VERSION,
        subject="高等数学（权威多源认证完整图谱 · 12模块70知识点）",
        modules=list(MODULES),
        kcs=list(KCS),
        edges=list(EDGES),
        misconceptions=list(MISCONCEPTIONS),
        exam_questions=list(EXAM_QUESTIONS),
    )
    meta = CoursePackMeta(
        id=DEFAULT_COURSE_ID,
        name="高等数学（权威认证完整版 · 70节点先修图谱）",
        subject=ont.subject,
        version=ont.version,
        language="zh-CN",
        description="基于同济《高等数学》、OpenStax Calculus Vol.1-3、AP Calculus CED 与 Lean4/Mathlib4 四源交叉认证的 70 节点微积分先修 DAG，区分强/弱先修并经传递约简。",
        textbook_reference="同济《高等数学》第7/8版 + OpenStax Calculus Vol.1-3 + College Board AP-CED + Lean4/Mathlib4",
        author="ApexTutor",
        tags=["calculus", "higher-math", "tongji", "openstax", "ap-ced", "mathlib4", "builtin"],
        is_builtin=True,
        module_count=len(ont.modules),
        kc_count=len(ont.kcs),
        misconception_count=len(ont.misconceptions),
        exam_count=len(ont.exam_questions),
    )
    return CoursePack(meta=meta, ontology=ont)


def _sync_meta_counts(pack: CoursePack) -> CoursePack:
    pack.ontology.course_id = pack.meta.id
    pack.meta.module_count = len(pack.ontology.modules)
    pack.meta.kc_count = len(pack.ontology.kcs)
    pack.meta.misconception_count = len(pack.ontology.misconceptions)
    pack.meta.exam_count = len(pack.ontology.exam_questions)
    return pack


class CourseRegistry:
    """File-backed open-source CoursePack registry under backend/courses/."""

    def __init__(self, courses_dir: Path | None = None) -> None:
        self.courses_dir = courses_dir or COURSES_DIR
        self._cache: dict[str, CoursePack] = {}
        self._ensure_default_pack()

    def _ensure_default_pack(self) -> None:
        self.courses_dir.mkdir(parents=True, exist_ok=True)
        default_path = self.courses_dir / f"{DEFAULT_COURSE_ID}.json"
        needs_write = not default_path.exists()
        if not needs_write:
            try:
                cur = json.loads(default_path.read_text(encoding="utf-8"))
                if cur.get("meta", {}).get("version") != BUILTIN_COURSE_VERSION:
                    needs_write = True
            except Exception:
                needs_write = True
        if needs_write:
            pack = _build_builtin_calculus_pack()
            default_path.write_text(
                json.dumps(pack.model_dump(mode="json"), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

    def _discover_pack_files(self) -> list[Path]:
        if not self.courses_dir.exists():
            return []
        files: list[Path] = []
        for p in sorted(self.courses_dir.iterdir()):
            if p.is_file() and p.suffix.lower() == ".json":
                files.append(p)
            elif p.is_dir():
                nested = p / "course.json"
                if nested.exists():
                    files.append(nested)
        return files

    def reload(self) -> None:
        self._cache.clear()
        self._ensure_default_pack()
        for path in self._discover_pack_files():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                pack = _sync_meta_counts(CoursePack.model_validate(raw))
                self._cache[pack.meta.id] = pack
            except Exception:
                continue
        if DEFAULT_COURSE_ID not in self._cache:
            self._cache[DEFAULT_COURSE_ID] = _build_builtin_calculus_pack()

    def list_courses(self) -> list[CoursePackMeta]:
        if not self._cache:
            self.reload()
        return [
            p.meta
            for p in sorted(
                self._cache.values(),
                key=lambda x: (not x.meta.is_builtin, x.meta.id),
            )
        ]

    def get_course(self, course_id: str = DEFAULT_COURSE_ID) -> CoursePack:
        if not self._cache:
            self.reload()
        if course_id not in self._cache:
            raise KeyError(f"Unknown course pack: {course_id}")
        return self._cache[course_id]

    def get_ontology(self, course_id: str = DEFAULT_COURSE_ID) -> CalculusOntology:
        return self.get_course(course_id).ontology

    def save_course(self, pack: CoursePack) -> CoursePackMeta:
        pack = _sync_meta_counts(pack)
        errors = validate_course_pack(pack)
        if errors:
            raise ValueError("Invalid course pack: " + "; ".join(errors[:5]))
        pack.meta.updated_at = utc_now_iso()
        self.courses_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.courses_dir / f"{pack.meta.id}.json"
        out_path.write_text(
            json.dumps(pack.model_dump(mode="json"), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        self._cache[pack.meta.id] = pack
        return pack.meta


_REGISTRY: CourseRegistry | None = None


def get_course_registry() -> CourseRegistry:
    global _REGISTRY
    if _REGISTRY is None:
        _REGISTRY = CourseRegistry()
    return _REGISTRY
