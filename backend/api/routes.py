"""Versioned product API routes."""

from __future__ import annotations

import math
import mimetypes
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.audio import persist_upload
from backend.config import Settings
from backend.db import get_session
from backend.errors import DuplicateAudioError, NotFoundError, BackendError
from backend.models import AudioRecording, IndexingJob, SearchHistory
from backend.schemas import (
    AudioDetail,
    AudioListResponse,
    AudioSummary,
    HealthResponse,
    IndexJobResponse,
    IndexJobUpdate,
    ModelReadinessResponse,
    PageInfo,
    SearchHistoryCreate,
    SearchHistoryResponse,
)
from backend.services.jobs import create_index_job, get_job, list_jobs, update_job


router = APIRouter()


def settings_from_request(request: Request) -> Settings:
    return request.app.state.settings


def session_from_request(request: Request):
    yield from get_session(settings_from_request(request))


SessionDependency = Annotated[Session, Depends(session_from_request)]


def _page(page: int, page_size: int, total: int) -> PageInfo:
    return PageInfo(page=page, page_size=page_size, total=total, pages=math.ceil(total / page_size) if total else 0)


@router.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request, session: SessionDependency) -> HealthResponse:
    settings = settings_from_request(request)
    try:
        session.execute(select(func.count()).select_from(AudioRecording)).scalar_one()
        database = "ok"
    except Exception:
        database = "unavailable"
    storage_ok = settings.storage_root.exists() and settings.storage_root.is_dir()
    return HealthResponse(status="ok" if database == "ok" and storage_ok else "degraded", environment=settings.environment, database=database, storage="ok" if storage_ok else "unavailable", research_data_isolated=True, version="0.1.0")


@router.get("/models/readiness", response_model=ModelReadinessResponse, tags=["system"])
def model_readiness(session: SessionDependency) -> ModelReadinessResponse:
    from backend.models import ModelConfiguration

    rows = list(session.scalars(select(ModelConfiguration).order_by(ModelConfiguration.name)))
    return ModelReadinessResponse(
        models=[{"name": row.name, "version": row.version, "status": row.status, "readiness_status": row.readiness_status, "config": row.config_json} for row in rows],
        research_inference_enabled=False,
        calibrated_evidence_available=False,
        note="Phase 8A.1 exposes readiness state only. TCSP, SC-P-TSAG and SES abstention behavior remain in the research implementations.",
    )


@router.post("/audio", response_model=AudioDetail, status_code=201, tags=["audio"])
async def upload_audio(request: Request, session: SessionDependency, file: Annotated[UploadFile, File(...)]) -> AudioDetail:
    settings = settings_from_request(request)
    final_path = None
    try:
        final_path, metadata, stored_filename = persist_upload(file, settings)
        duplicate = session.scalar(select(AudioRecording).where(AudioRecording.sha256 == metadata.sha256, AudioRecording.status != "deleted"))
        if duplicate is not None:
            final_path.unlink(missing_ok=True)
            raise DuplicateAudioError(duplicate.id, metadata.sha256)
        audio = AudioRecording(
            original_filename=Path(file.filename or stored_filename).name,
            stored_filename=stored_filename,
            storage_path=str(final_path.resolve()),
            extension=metadata.extension,
            media_type=metadata.media_type,
            file_size_bytes=metadata.file_size_bytes,
            sha256=metadata.sha256,
            sample_rate=metadata.sample_rate,
            channels=metadata.channels,
            duration_seconds=metadata.duration_seconds,
            decoder_backend=metadata.decoder_backend,
        )
        session.add(audio)
        session.commit()
        session.refresh(audio)
        return AudioDetail.model_validate(audio)
    except Exception:
        session.rollback()
        if final_path is not None and final_path.exists():
            final_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


@router.get("/audio", response_model=AudioListResponse, tags=["audio"])
def list_audio(request: Request, session: SessionDependency, page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=100), status: str = Query("active", pattern="^(active|deleted|all)$"), extension: str | None = Query(None)) -> AudioListResponse:
    settings = settings_from_request(request)
    conditions = [] if status == "all" else [AudioRecording.status == status]
    if extension:
        conditions.append(AudioRecording.extension == (extension if extension.startswith(".") else f".{extension}").lower())
    base = select(AudioRecording).where(*conditions).order_by(AudioRecording.created_at.desc())
    total = int(session.scalar(select(func.count()).select_from(AudioRecording).where(*conditions)) or 0)
    records = list(session.scalars(base.offset((page - 1) * page_size).limit(page_size)))
    return AudioListResponse(items=[AudioSummary.model_validate(record) for record in records], page=_page(page, page_size, total))


def get_audio_or_404(session: Session, audio_id: str) -> AudioRecording:
    audio = session.scalar(select(AudioRecording).options(selectinload(AudioRecording.events)).where(AudioRecording.id == audio_id, AudioRecording.status != "deleted"))
    if audio is None:
        raise NotFoundError("audio recording", audio_id)
    return audio


@router.get("/audio/{audio_id}", response_model=AudioDetail, tags=["audio"])
def get_audio(audio_id: str, session: SessionDependency) -> AudioDetail:
    return AudioDetail.model_validate(get_audio_or_404(session, audio_id))


@router.get("/audio/{audio_id}/content", tags=["audio"])
def stream_audio(audio_id: str, request: Request, session: SessionDependency):
    audio = get_audio_or_404(session, audio_id)
    path = Path(audio.storage_path).resolve()
    root = settings_from_request(request).storage_root.resolve()
    if root not in path.parents or not path.is_file():
        raise BackendError("storage_missing", "The audio object is not available in local storage.", status_code=410)
    total = path.stat().st_size
    range_header = request.headers.get("range")
    media_type = audio.media_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if not range_header:
        return FileResponse(path, media_type=media_type, headers={"Accept-Ranges": "bytes", "Content-Length": str(total)})
    if not range_header.startswith("bytes=") or "," in range_header:
        raise BackendError("invalid_range", "Only one byte range is supported.", status_code=416)
    raw = range_header.removeprefix("bytes=").strip()
    start_text, separator, end_text = raw.partition("-")
    if not separator:
        raise BackendError("invalid_range", "Invalid HTTP Range header.", status_code=416)
    try:
        if start_text:
            start = int(start_text)
            end = int(end_text) if end_text else total - 1
        else:
            suffix = int(end_text)
            start = max(0, total - suffix)
            end = total - 1
    except ValueError as exc:
        raise BackendError("invalid_range", "Invalid HTTP Range header.", status_code=416) from exc
    if start < 0 or start >= total or end < start:
        raise BackendError("invalid_range", "Requested byte range is not satisfiable.", status_code=416, details={"content_range": f"bytes */{total}"})
    end = min(end, total - 1)
    length = end - start + 1

    def iterator():
        with path.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining:
                chunk = handle.read(min(1024 * 1024, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(iterator(), status_code=206, media_type=media_type, headers={"Accept-Ranges": "bytes", "Content-Length": str(length), "Content-Range": f"bytes {start}-{end}/{total}"})


@router.delete("/audio/{audio_id}", status_code=204, tags=["audio"])
def delete_audio(audio_id: str, request: Request, session: SessionDependency) -> None:
    audio = get_audio_or_404(session, audio_id)
    path = Path(audio.storage_path).resolve()
    root = settings_from_request(request).storage_root.resolve()
    if path != root and root not in path.parents:
        raise BackendError("storage_path_invalid", "Stored path is outside the configured local storage root.", status_code=500)
    path.unlink(missing_ok=True)
    audio.status = "deleted"
    session.commit()


@router.post("/audio/{audio_id}/index", response_model=IndexJobResponse, status_code=202, tags=["jobs"])
def index_audio(audio_id: str, session: SessionDependency) -> IndexJobResponse:
    audio = get_audio_or_404(session, audio_id)
    return IndexJobResponse.model_validate(create_index_job(session, audio))


@router.get("/jobs", response_model=list[IndexJobResponse], tags=["jobs"])
def get_jobs(session: SessionDependency, page: int = Query(1, ge=1), page_size: int = Query(25, ge=1, le=100)) -> list[IndexJobResponse]:
    jobs, _ = list_jobs(session, page=page, page_size=page_size)
    return [IndexJobResponse.model_validate(job) for job in jobs]


@router.get("/jobs/{job_id}", response_model=IndexJobResponse, tags=["jobs"])
def get_job_status(job_id: str, session: SessionDependency) -> IndexJobResponse:
    job = get_job(session, job_id)
    if job is None:
        raise NotFoundError("indexing job", job_id)
    return IndexJobResponse.model_validate(job)


@router.patch("/jobs/{job_id}", response_model=IndexJobResponse, tags=["jobs"])
def update_job_status(job_id: str, payload: IndexJobUpdate, session: SessionDependency) -> IndexJobResponse:
    job = get_job(session, job_id)
    if job is None:
        raise NotFoundError("indexing job", job_id)
    if job.status in {"succeeded", "failed", "cancelled"} and payload.status not in {job.status}:
        raise BackendError("invalid_job_transition", "A terminal indexing job cannot transition to another status.", status_code=409)
    return IndexJobResponse.model_validate(update_job(session, job, status=payload.status, progress_percent=payload.progress_percent, message=payload.message, error_message=payload.error_message))


@router.post("/search-history", response_model=SearchHistoryResponse, status_code=201, tags=["search"])
def create_search_history(payload: SearchHistoryCreate, session: SessionDependency) -> SearchHistoryResponse:
    row = SearchHistory(query_text=payload.query_text, status=payload.status, result_count=payload.result_count, result_summary_json=payload.result_summary)
    session.add(row)
    session.commit()
    session.refresh(row)
    return SearchHistoryResponse.model_validate(row)


@router.get("/search-history", response_model=list[SearchHistoryResponse], tags=["search"])
def list_search_history(session: SessionDependency, limit: int = Query(25, ge=1, le=100)) -> list[SearchHistoryResponse]:
    rows = list(session.scalars(select(SearchHistory).order_by(SearchHistory.created_at.desc()).limit(limit)))
    return [SearchHistoryResponse.model_validate(row) for row in rows]
