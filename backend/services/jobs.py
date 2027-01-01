"""Indexing job lifecycle helpers; no model inference is started here."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import AudioRecording, IndexingJob


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def create_index_job(session: Session, audio: AudioRecording) -> IndexingJob:
    job = IndexingJob(audio_id=audio.id, status="queued", progress_percent=0, message="Queued for local-only product inference. Start the job when ready.")
    session.add(job)
    session.commit()
    session.refresh(job)
    return job


def get_job(session: Session, job_id: str) -> IndexingJob | None:
    return session.scalar(select(IndexingJob).where(IndexingJob.id == job_id))


def update_job(session: Session, job: IndexingJob, *, status: str, progress_percent: int, message: str | None, error_message: str | None) -> IndexingJob:
    now = utc_now()
    job.status = status
    job.progress_percent = progress_percent
    job.message = message
    job.error_message = error_message
    if status == "running" and job.started_at is None:
        job.started_at = now
    if status in {"succeeded", "failed", "cancelled"}:
        job.finished_at = now
    session.commit()
    session.refresh(job)
    return job


def list_jobs(session: Session, *, page: int, page_size: int) -> tuple[list[IndexingJob], int]:
    query = select(IndexingJob).order_by(IndexingJob.created_at.desc())
    from sqlalchemy import func

    total = int(session.scalar(select(func.count()).select_from(IndexingJob)) or 0)
    items = list(session.scalars(query.offset((page - 1) * page_size).limit(page_size)))
    return items, total
