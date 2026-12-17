from __future__ import annotations

import json
from typing import Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import ProviderName, config_manager
from app.curriculum.course_compiler import compile_material_to_course_pack
from app.curriculum.course_registry import get_course_registry
from app.curriculum.materials import material_store
from app.curriculum.models import CoursePack
from app.curriculum.ontology import get_calculus_ontology
from app.llm.client import UnifiedLLMClient
from app.memory.session_manager import session_manager

router = APIRouter(prefix="/api")


def _teacher_llm() -> UnifiedLLMClient:
    return UnifiedLLMClient(config_manager.config.llm)


def _fast_llm() -> UnifiedLLMClient:
    return UnifiedLLMClient(config_manager.config.llm.as_fast_endpoint())


class ConfigUpdatePayload(BaseModel):
    provider: ProviderName | None = None
    api_key: str | None = None
    base_url: str | None = None
    model: str | None = None
    fast_model: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    persist_env: bool = False


class CreateSessionPayload(BaseModel):
    human_name: str = "学习者"
    material_id: str = "mat_tongji_structured"


class RenameSessionPayload(BaseModel):
    title: str


class StepTurnPayload(BaseModel):
    human_message: str


class CreateMaterialTextPayload(BaseModel):
    name: str
    style: str = "自定义教案"
    description: str = ""
    content: str


class CompileCoursePayload(BaseModel):
    course_id: str = ""
    course_name: str = ""
    subject: str = ""
    max_batches: int = Field(default=6, ge=1, le=16)


class GenerateExercisePayload(BaseModel):
    mode: Literal["auto", "verify", "probe"] = "auto"
    question_type: Literal["auto", "choice", "symbolic"] = "auto"


class SubmitExercisePayload(BaseModel):
    answer: str


@router.get("/health")
async def health() -> dict:
    return {
        "ok": True,
        "system": "ApexTutor · 微积分一对一智能导师",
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
        fast_model=payload.fast_model,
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


@router.get("/materials")
async def list_materials() -> list[dict]:
    return [m.model_dump() for m in material_store.list_materials()]


@router.post("/materials/text")
async def add_material_text(payload: CreateMaterialTextPayload) -> dict:
    mat = material_store.add_custom(payload.name, payload.style, payload.description, payload.content)
    return mat.model_dump()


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


@router.patch("/sessions/{session_id}")
async def rename_session(session_id: str, payload: RenameSessionPayload) -> dict:
    try:
        return session_manager.rename_session(session_id, payload.title).to_public_dict()
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict:
    try:
        session_manager.delete_session(session_id)
        return {"ok": True, "session_id": session_id}
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/compact")
async def compact_session(session_id: str) -> dict:
    try:
        return await session_manager.compact_session(session_id, fast_llm=_fast_llm(), force=True)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/step")
async def step_session(session_id: str, payload: StepTurnPayload) -> dict:
    try:
        sess = await session_manager.step_turn(
            session_id,
            teacher_llm=_teacher_llm(),
            fast_llm=_fast_llm(),
            human_message=payload.human_message,
        )
        return sess.to_public_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/step/stream")
async def step_session_stream(session_id: str, payload: StepTurnPayload) -> StreamingResponse:
    try:
        session_manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    t_llm = _teacher_llm()
    f_llm = _fast_llm()

    async def event_gen():
        try:
            async for ev in session_manager.step_turn_stream(
                session_id,
                teacher_llm=t_llm,
                fast_llm=f_llm,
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


@router.post("/sessions/{session_id}/exercise/generate")
async def generate_exercise(session_id: str, payload: GenerateExercisePayload) -> dict:
    try:
        sess = await session_manager.generate_micro_exercise(
            session_id,
            teacher_llm=_teacher_llm(),
            mode=payload.mode,
            question_type=payload.question_type,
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
        )
        return sess.to_public_dict()
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post("/sessions/{session_id}/exercise/{exercise_id}/submit/stream")
async def submit_exercise_stream(
    session_id: str,
    exercise_id: str,
    payload: SubmitExercisePayload,
) -> StreamingResponse:
    try:
        session_manager.get(session_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    t_llm = _teacher_llm()

    async def event_gen():
        try:
            async for ev in session_manager.submit_micro_exercise_stream(
                session_id,
                exercise_id,
                answer=payload.answer,
                teacher_llm=t_llm,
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
