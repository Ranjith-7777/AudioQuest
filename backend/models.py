"""Product backend persistence models.

Models store product state only. Research annotations, held-out qrels and
calibration review records have separate locations and are never imported.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.db import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_id() -> str:
    return str(uuid.uuid4())


class AudioRecording(Base):
    __tablename__ = "audio_recordings"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    stored_filename: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    storage_path: Mapped[str] = mapped_column(Text, nullable=False)
    extension: Mapped[str] = mapped_column(String(10), nullable=False)
    media_type: Mapped[str] = mapped_column(String(100), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False, unique=True, index=True)
    sample_rate: Mapped[int | None] = mapped_column(Integer)
    channels: Mapped[int | None] = mapped_column(Integer)
    duration_seconds: Mapped[float | None] = mapped_column(Float)
    decoder_backend: Mapped[str | None] = mapped_column(String(80))
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    events: Mapped[list["DetectedEvent"]] = relationship(back_populates="audio", cascade="all, delete-orphan")
    graphs: Mapped[list["AcousticGraph"]] = relationship(back_populates="audio", cascade="all, delete-orphan")
    indexing_jobs: Mapped[list["IndexingJob"]] = relationship(back_populates="audio", cascade="all, delete-orphan")
    evidence_signatures: Mapped[list["EvidenceSignature"]] = relationship(back_populates="audio", cascade="all, delete-orphan")


class DetectedEvent(Base):
    __tablename__ = "detected_events"
    __table_args__ = (UniqueConstraint("audio_id", "event_instance_id", name="uq_detected_events_audio_instance"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    audio_id: Mapped[str] = mapped_column(ForeignKey("audio_recordings.id", ondelete="CASCADE"), nullable=False, index=True)
    event_instance_id: Mapped[str] = mapped_column(String(128), nullable=False)
    event_class: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    start_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    end_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    raw_score: Mapped[float | None] = mapped_column(Float)
    confidence_status: Mapped[str] = mapped_column(String(64), nullable=False, default="unknown")
    detector_source: Mapped[str] = mapped_column(String(128), nullable=False, default="unknown")
    uncertainty_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    audio: Mapped[AudioRecording] = relationship(back_populates="events")


class AcousticGraph(Base):
    __tablename__ = "acoustic_graphs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    audio_id: Mapped[str] = mapped_column(ForeignKey("audio_recordings.id", ondelete="CASCADE"), nullable=False, index=True)
    schema_version: Mapped[str] = mapped_column(String(128), nullable=False)
    graph_kind: Mapped[str] = mapped_column(String(64), nullable=False, default="predicted_acoustic_graph")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="available")
    calibration_status: Mapped[str] = mapped_column(String(64), nullable=False, default="uncalibrated_abstention")
    graph_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    audio: Mapped[AudioRecording] = relationship(back_populates="graphs")


class AudioIndexEntry(Base):
    """Local product index metadata and paths to ignored embedding artifacts."""

    __tablename__ = "audio_index_entries"
    __table_args__ = (UniqueConstraint("audio_id", name="uq_audio_index_entries_audio"),)

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    audio_id: Mapped[str] = mapped_column(ForeignKey("audio_recordings.id", ondelete="CASCADE"), nullable=False, index=True)
    index_status: Mapped[str] = mapped_column(String(32), nullable=False, default="partial", index=True)
    description: Mapped[str] = mapped_column(Text, nullable=False, default="unlabelled audio recording")
    tags_json: Mapped[list[str]] = mapped_column(JSON, nullable=False, default=list)
    artifact_root: Mapped[str] = mapped_column(Text, nullable=False)
    clap_embedding_path: Mapped[str | None] = mapped_column(Text)
    clap_window_path: Mapped[str | None] = mapped_column(Text)
    window_spans_json: Mapped[list[dict[str, Any]] | None] = mapped_column(JSON)
    minilm_embedding_path: Mapped[str | None] = mapped_column(Text)
    model_versions_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)

    audio: Mapped[AudioRecording] = relationship()


class IndexingJob(Base):
    __tablename__ = "indexing_jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    audio_id: Mapped[str | None] = mapped_column(ForeignKey("audio_recordings.id", ondelete="SET NULL"), index=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False, default="audio_index")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="queued", index=True)
    progress_percent: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    message: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    audio: Mapped[AudioRecording | None] = relationship(back_populates="indexing_jobs")


class SearchHistory(Base):
    __tablename__ = "search_history"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="recorded")
    result_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    result_summary_json: Mapped[dict[str, Any] | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False, index=True)


class EvidenceSignature(Base):
    __tablename__ = "evidence_signatures"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    audio_id: Mapped[str] = mapped_column(ForeignKey("audio_recordings.id", ondelete="CASCADE"), nullable=False, index=True)
    query_text: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    calibration_status: Mapped[str] = mapped_column(String(64), nullable=False, default="uncalibrated_abstention")
    signature_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)

    audio: Mapped[AudioRecording] = relationship(back_populates="evidence_signatures")


class ModelConfiguration(Base):
    __tablename__ = "model_configurations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(128), nullable=False, unique=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="registered")
    readiness_status: Mapped[str] = mapped_column(String(64), nullable=False, default="not_ready")
    config_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False)
