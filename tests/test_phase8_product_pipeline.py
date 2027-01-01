"""Product indexing/search tests using an isolated local-only model registry."""

from __future__ import annotations

import io
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app


def wav_bytes(seconds: float = 0.3, sample_rate: int = 16000) -> bytes:
    frames = b"\x00\x00" * int(seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(frames)
    return buffer.getvalue()


def make_app(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'product.sqlite3').as_posix()}",
        storage_root=tmp_path / "audio",
        index_root=tmp_path / "index",
        model_cache_root=tmp_path / "no-model-cache",
        frame_mn10_root=tmp_path / "no-frame-model",
        auto_create_schema=True,
    )
    return create_app(settings)


def test_readiness_reports_local_product_capability_without_enabling_research_inference(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    with TestClient(app) as api:
        response = api.get("/api/v1/models/readiness")
        assert response.status_code == 200
        payload = response.json()
        assert payload["research_inference_enabled"] is False
        assert payload["calibrated_evidence_available"] is False
        assert payload["product_inference_enabled"] is False
        assert {item["name"] for item in payload["models"]} == {"clap", "ast", "minilm", "frame_mn10"}


def test_upload_index_run_and_similarity_fallback_search_are_isolated(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    with TestClient(app) as api:
        uploaded = api.post("/api/v1/audio", files={"file": ("field.wav", wav_bytes(), "audio/wav")})
        assert uploaded.status_code == 201, uploaded.text
        audio_id = uploaded.json()["id"]
        created = api.post(f"/api/v1/audio/{audio_id}/index")
        assert created.status_code == 202
        job_id = created.json()["id"]

        # Execute synchronously in the test; production calls the same method
        # through the bounded background executor.
        app.state.indexing_service.run(job_id)
        job = api.get(f"/api/v1/jobs/{job_id}").json()
        assert job["status"] == "succeeded"
        index = api.get(f"/api/v1/audio/{audio_id}/index")
        assert index.status_code == 200
        assert index.json()["index_status"] == "partial"

        searched = api.post("/api/v1/search", json={"query": "find a field recording", "page": 1, "page_size": 10})
        assert searched.status_code == 200, searched.text
        payload = searched.json()
        assert payload["ranking"]["mode"] == "similarity_only_fallback"
        assert payload["ranking"]["combined_score"] is None
        assert payload["results"][0]["combined_score"] is None
        assert payload["provenance"]["acoustic_reference_annotations_used_as_input"] is False


def test_search_response_preserves_abstention_for_unsupported_query(tmp_path: Path) -> None:
    app = make_app(tmp_path)
    with TestClient(app) as api:
        response = api.post("/api/v1/search", json={"query": "find an unsupported sound class", "page": 1, "page_size": 10})
        assert response.status_code == 200
        assert response.json()["query"]["parser_status"] in {"UNSUPPORTED", "AMBIGUOUS"}
        assert response.json()["ranking"]["combined_score"] is None
