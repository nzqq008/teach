from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.calculus.course_compiler import compile_material_to_course_pack
from app.calculus.course_registry import get_course_registry
from app.calculus.materials import material_store
from app.calculus.models import CoursePack
from app.calculus.ontology import get_calculus_ontology
from app.calculus.students import STUDENT_ARCHETYPES, add_custom_archetype
from app.config import ProviderName, config_manager
from app.engine.session_manager import session_manager
from app.llm.client import UnifiedLLMClient

router = APIRouter(prefix="/api")


def _teacher_llm() -> UnifiedLLMClient:
    return UnifiedLLMClient(config_manager.config.llm)


def _student_llm() -> UnifiedLLMClient:
    return UnifiedLLMClient(config_manager.config.effective_simulator())


class ConfigUpdatePayload(BaseModel):
    provider: ProviderName | None = None
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    persist_env: bool = False


class CreateSessionPayload(BaseModel):
    mode: Literal["simulated", "human"] = "simulated"
    archetype_id: str = "stu_lim_chain"
    human_name: str = "真人同学"
    material_id: str = "mat_tongji_structured"


class StepTurnPayload(BaseModel):
    human_message: str | None = None
    steps: int = Field(default=1, ge=1, le=30)


class EvaluateSessionPayload(BaseModel):
    human_answers: dict[str, str] | None = None
    include_pretest: bool = True


class CreateMaterialTextPayload(BaseModel):
    name: str
    style: str = "自定义教案"
    description: str = ""
    content: str


class CompareMaterialsPayload(BaseModel):
    material_ids: list[str] = Field(default_factory=lambda: ["mat_rigorous", "mat_intuition", "mat_concise"])
    archetype_ids: list[str] = Field(default_factory=lambda: ["stu_lim_chain", "stu_app_int"])
    turns: int = Field(default=4, ge=1, le=30)


class CompareDeepTutorPayload(BaseModel):
    material_id: str = "mat_intuition"
    archetype_ids: list[str] = Field(default_factory=lambda: ["stu_lim_chain", "stu_app_int"])
    turns: int = Field(default=6, ge=1, le=30)


class AblationExperimentPayload(BaseModel):
    material_id: str = "mat_intuition"
    archetype_ids: list[str] = Field(default_factory=lambda: ["stu_lim_chain", "stu_app_int"])
    turns: int = Field(default=6, ge=1, le=30)
    variants: list[str] = Field(
        default_factory=lambda: ["full_evi", "prompt_probe", "no_probe", "no_dag", "no_post_teach"]
    )
    focus_module: str | None = None


@router.get("/health")
async def health() -> dict:
    return {
        "ok": True,
        "system": "ApexTutor · 认知数字孪生教学与盲测评测系统",
        "llm_mode": "live" if config_manager.config.llm.is_live else "mock",
        "model": config_manager.config.llm.resolved_model,
    }


@router.get("/courses")
async def list_courses() -> list[dict]:
    return [c.model_dump(mode="json") for c in get_course_registry().list_courses()]


@router.get("/courses/{course_id}")
async def get_course(course_id: str) -> dict:
    try:
        return get_course_registry().get_course(course_id).model_dump(mode="json")
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@router.post("/courses")
async def save_course(pack: CoursePack) -> dict:
    try:
        meta = get_course_registry().save_course(pack)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    return meta.model_dump(mode="json")


@router.get("/config")
async def get_config() -> dict:
    return config_manager.public_summary()


@router.put("/config")
async def update_config(payload: ConfigUpdatePayload) -> dict:
    config_manager.update(
        provider=payload.provider,
        api_key=payload.api_key,
        base_url=payload.base_url,
        model=payload.model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        persist_env=payload.persist_env,
    )
    return config_manager.public_summary()


@router.post("/config/test")
async def test_config() -> dict:
    return await _teacher_llm().health_check()


@router.get("/calculus/ontology")
async def get_ontology() -> dict:
    return get_calculus_ontology().model_dump()


class CreateStudentArchetypePayload(BaseModel):
    name: str
    tagline: str = ""
    background: str = ""
    learning_style: str = ""
    learning_rate: float = Field(default=0.26, ge=0.08, le=0.50)
    mastery: dict[str, float] = Field(default_factory=dict)
    misconceptions: dict[str, float] = Field(default_factory=dict)
    opening_topics: list[str] = Field(default_factory=list)
    persona_note: str = ""


@router.get("/students/archetypes")
async def list_archetypes() -> list[dict]:
    # Public listing describes background/tagline without leaking exact hidden vectors to teacher UI
    return [
        {
            "id": a.id,
            "name": a.name,
            "tagline": a.tagline,
            "background": a.background,
            "learning_style": a.learning_style,
            "opening_topics": a.opening_topics,
        }
        for a in STUDENT_ARCHETYPES
    ]


@router.post("/students/archetypes")
async def create_archetype(payload: CreateStudentArchetypePayload) -> dict:
    ont = get_calculus_ontology()
    full_mastery = {kc.id: float(payload.mastery.get(kc.id, 0.50)) for kc in ont.kcs}
    arch = add_custom_archetype(
        name=payload.name,
        tagline=payload.tagline,
        background=payload.background,
        learning_style=payload.learning_style,
        learning_rate=payload.learning_rate,
        mastery=full_mastery,
        misconceptions=payload.misconceptions,
        opening_topics=payload.opening_topics,
        persona_note=payload.persona_note,
    )
    return {
        "id": arch.id,
        "name": arch.name,
        "tagline": arch.tagline,
        "background": arch.background,
        "learning_style": arch.learning_style,
        "opening_topics": arch.opening_topics,
    }


@router.get("/materials")
async def list_materials() -> list[dict]:
    return [m.model_dump() for m in material_store.list_materials()]


@router.post("/materials/text")
async def add_material_text(payload: CreateMaterialTextPayload) -> dict:
    mat = material_store.add_custom(payload.name, payload.style, payload.description, payload.content)
    return mat.model_dump()


class CompileCoursePayload(BaseModel):
    course_id: str = ""
    course_name: str = ""
    subject: str = ""
    max_batches: int = Field(default=6, ge=1, le=16)


@router.post("/materials/{material_id}/compile")
async def compile_material(material_id: str) -> dict:
    mat = await material_store.compile_with_llm(material_id, get_calculus_ontology(), _teacher_llm())
    return mat.model_dump()


@router.post("/materials/{material_id}/compile-course")
async def compile_material_to_course(material_id: str, payload: CompileCoursePayload) -> dict:
    mat = material_store.get(material_id)
    cid = payload.course_id.strip() or f"course_{material_id}"
    cname = payload.course_name.strip() or f"{mat.name} · 课程包"
    subj = payload.subject.strip() or mat.name
    pack = await compile_material_to_course_pack(
        mat,
        course_id=cid,
        course_name=cname,
        subject=subj,
        llm=_teacher_llm(),
        max_batches=payload.max_batches,
    )
    return pack.meta.model_dump(mode="json")


@router.post("/materials/upload")
async def upload_material_file(
    file: UploadFile = File(...),
    style: str = Form("自定义教案"),
) -> dict:
    raw = await file.read()
    mat = material_store.add_uploaded_file(file.filename or "custom.md", raw, style=style)
    return mat.model_dump()


@router.get("/sessions")
async def list_sessions() -> list[dict]:
    return session_manager.list_sessions()


@router.post("/sessions")
async def create_session(payload: CreateSessionPayload) -> dict:
    sess = session_manager.create_session(
        mode=payload.mode,
        archetype_id=payload.archetype_id,
        human_name=payload.human_name,
        material_id=payload.material_id,
    )
    return sess.to_public_dict()


@router.get("/sessions/{session_id}")
async def get_session(session_id: str) -> dict:
    try:
        return session_manager.get(session_id).to_public_dict()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/step")
async def step_session(session_id: str, payload: StepTurnPayload) -> dict:
    try:
        sess = session_manager.get(session_id)
        t_llm, s_llm = _teacher_llm(), _student_llm()
        count = 1 if sess.mode == "human" else payload.steps
        for _ in range(count):
            sess = await session_manager.step_turn(
                session_id,
                teacher_llm=t_llm,
                student_llm=s_llm,
                human_message=payload.human_message,
            )
        return sess.to_public_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/step/stream")
async def step_session_stream(session_id: str, payload: StepTurnPayload) -> StreamingResponse:
    try:
        sess = session_manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    t_llm, s_llm = _teacher_llm(), _student_llm()
    count = 1 if sess.mode == "human" else payload.steps

    async def event_gen():
        try:
            for _ in range(count):
                async for ev in session_manager.step_turn_stream(
                    session_id,
                    teacher_llm=t_llm,
                    student_llm=s_llm,
                    human_message=payload.human_message,
                ):
                    yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'event': 'done'}, ensure_ascii=False)}\n\n"
        except Exception as exc:
            yield f"data: {json.dumps({'event': 'error', 'message': str(exc)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


class GenerateExercisePayload(BaseModel):
    mode: Literal["auto", "verify", "probe"] = "auto"


class SubmitExercisePayload(BaseModel):
    answer: str | None = None


@router.post("/sessions/{session_id}/exercise/generate")
async def generate_exercise(session_id: str, payload: GenerateExercisePayload) -> dict:
    try:
        sess = await session_manager.generate_micro_exercise(
            session_id, teacher_llm=_teacher_llm(), mode=payload.mode
        )
        return sess.to_public_dict()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/exercise/{exercise_id}/submit")
async def submit_exercise(session_id: str, exercise_id: str, payload: SubmitExercisePayload) -> dict:
    try:
        sess = await session_manager.submit_micro_exercise(
            session_id,
            exercise_id,
            answer=payload.answer,
            teacher_llm=_teacher_llm(),
            student_llm=_student_llm(),
        )
        return sess.to_public_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/evaluate")
async def evaluate_session(session_id: str, payload: EvaluateSessionPayload) -> dict:
    try:
        rep = await session_manager.evaluate_session(
            session_id,
            teacher_llm=_teacher_llm(),
            student_llm=_student_llm(),
            human_answers=payload.human_answers,
            include_pretest=payload.include_pretest,
        )
        return rep.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/experiments/compare-materials")
async def compare_materials(payload: CompareMaterialsPayload) -> dict:
    rep = await session_manager.compare_materials(
        material_ids=payload.material_ids,
        archetype_ids=payload.archetype_ids,
        turns=payload.turns,
        teacher_llm=_teacher_llm(),
        student_llm=_student_llm(),
    )
    return rep.model_dump()


@router.post("/experiments/compare-deeptutor")
async def compare_deeptutor(payload: CompareDeepTutorPayload) -> dict:
    rep = await session_manager.compare_with_deeptutor(
        material_id=payload.material_id,
        archetype_ids=payload.archetype_ids,
        turns=payload.turns,
        teacher_llm=_teacher_llm(),
        student_llm=_student_llm(),
    )
    return rep.model_dump()


@router.post("/experiments/ablation")
async def run_ablation(payload: AblationExperimentPayload) -> dict:
    rep = await session_manager.run_ablation_experiment(
        material_id=payload.material_id,
        archetype_ids=payload.archetype_ids,
        turns=payload.turns,
        variants=payload.variants,
        teacher_llm=_teacher_llm(),
        student_llm=_student_llm(),
        focus_module=(payload.focus_module or "").strip() or None,
    )
    return rep.model_dump()


@router.get("/experiments")
async def list_experiments() -> list[dict]:
    return session_manager.list_experiments()


@router.get("/experiments/{run_id}")
async def get_experiment(run_id: str) -> dict:
    try:
        return session_manager.get_experiment(run_id).model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.delete("/experiments/{run_id}")
async def delete_experiment(run_id: str) -> dict:
    try:
        session_manager.delete_experiment(run_id)
        return {"ok": True, "run_id": run_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/experiments/{run_id}/reevaluate")
async def reevaluate_experiment(run_id: str) -> dict:
    try:
        rep = await session_manager.reevaluate_experiment(
            run_id,
            teacher_llm=_teacher_llm(),
            student_llm=_student_llm(),
        )
        return rep.model_dump()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
