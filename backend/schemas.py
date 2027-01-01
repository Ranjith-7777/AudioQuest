"""Pydantic API contracts."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ErrorResponse(BaseModel):
    code: str
    message: str
    request_id: str | None = None
    details: Any = None


class AudioEventResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    event_instance_id: str
    event_class: str
    start_seconds: float
    end_seconds: float
    raw_score: float | None
    confidence_status: str
    detector_source: str
    uncertainty_json: dict[str, Any] | None


class AudioSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    original_filename: str
    extension: str
    media_type: str
    file_size_bytes: int
    sha256: str
    sample_rate: int | None
    channels: int | None
    duration_seconds: float | None
    decoder_backend: str | None
    status: str
    created_at: datetime
    updated_at: datetime


class AudioDetail(AudioSummary):
    events: list[AudioEventResponse] = Field(default_factory=list)


class AudioIndexResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    audio_id: str
    index_status: str
    description: str
    tags_json: list[str]
    model_versions_json: dict[str, Any]
    error_message: str | None
    created_at: datetime
    updated_at: datetime


class PageInfo(BaseModel):
    page: int
    page_size: int
    total: int
    pages: int


class AudioListResponse(BaseModel):
    items: list[AudioSummary]
    page: PageInfo


class IndexJobResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    audio_id: str | None
    job_type: str
    status: str
    progress_percent: int
    message: str | None
    error_message: str | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None


class IndexJobUpdate(BaseModel):
    status: str = Field(pattern="^(queued|running|succeeded|failed|cancelled)$")
    progress_percent: int = Field(ge=0, le=100)
    message: str | None = Field(default=None, max_length=2000)
    error_message: str | None = Field(default=None, max_length=4000)


class SearchHistoryCreate(BaseModel):
    query_text: str = Field(min_length=1, max_length=10000)
    status: str = Field(default="recorded", max_length=32)
    result_count: int = Field(default=0, ge=0)
    result_summary: dict[str, Any] | None = None


class SearchHistoryResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    query_text: str
    status: str
    result_count: int
    result_summary_json: dict[str, Any] | None
    created_at: datetime


class HealthResponse(BaseModel):
    status: str
    environment: str
    database: str
    storage: str
    research_data_isolated: bool
    version: str


class ModelReadinessResponse(BaseModel):
    models: list[dict[str, Any]]
    research_inference_enabled: bool
    product_inference_enabled: bool = False
    calibrated_evidence_available: bool
    note: str


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=10000)
    page: int = Field(default=1, ge=1)
    page_size: int = Field(default=25, ge=1, le=100)


class SearchResponse(BaseModel):
    model_config = ConfigDict(extra="allow")

    schema_version: str
    status: str
    query: dict[str, Any]
    retrieval: dict[str, Any]
    ranking: dict[str, Any]
    results: list[dict[str, Any]]
    provenance: dict[str, Any]
