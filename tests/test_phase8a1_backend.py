"""Phase 8A.1 backend API and storage tests using isolated SQLite."""

from __future__ import annotations

import io
import wave
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app


def wav_bytes(seconds: float = 0.25, sample_rate: int = 8000) -> bytes:
    frames = b"\x00\x00" * int(seconds * sample_rate)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(frames)
    return buffer.getvalue()


def client(tmp_path: Path) -> TestClient:
    settings = Settings(database_url=f"sqlite:///{(tmp_path / 'backend.sqlite3').as_posix()}", storage_root=tmp_path / "audio", auto_create_schema=True)
    return TestClient(create_app(settings))


def test_health_openapi_and_model_readiness_are_explicitly_abstaining(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        health = api.get("/api/v1/health")
        assert health.status_code == 200
        assert health.json()["research_data_isolated"] is True
        readiness = api.get("/api/v1/models/readiness")
        assert readiness.status_code == 200
        assert readiness.json()["research_inference_enabled"] is False
        assert readiness.json()["calibrated_evidence_available"] is False
        assert api.get("/openapi.json").status_code == 200


def test_upload_metadata_duplicate_detection_library_and_range_playback(tmp_path: Path) -> None:
    payload = wav_bytes()
    with client(tmp_path) as api:
        uploaded = api.post("/api/v1/audio", files={"file": ("tone.wav", payload, "audio/wav")})
        assert uploaded.status_code == 201, uploaded.text
        audio = uploaded.json()
        assert audio["extension"] == ".wav"
        assert audio["sample_rate"] == 8000
        assert audio["channels"] == 1
        assert audio["duration_seconds"] > 0
        assert audio["decoder_backend"] == "wave"
        assert audio["sha256"]
        duplicate = api.post("/api/v1/audio", files={"file": ("again.wav", payload, "audio/wav")})
        assert duplicate.status_code == 409
        assert duplicate.json()["code"] == "duplicate_audio"
        listed = api.get("/api/v1/audio?page=1&page_size=10")
        assert listed.status_code == 200
        assert listed.json()["page"]["total"] == 1
        audio_id = audio["id"]
        full = api.get(f"/api/v1/audio/{audio_id}/content")
        assert full.status_code == 200
        assert full.content == payload
        ranged = api.get(f"/api/v1/audio/{audio_id}/content", headers={"Range": "bytes=0-9"})
        assert ranged.status_code == 206
        assert ranged.content == payload[:10]
        assert ranged.headers["content-range"].startswith("bytes 0-9/")


def test_upload_rejects_unknown_extension_and_invalid_wav(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        unsupported = api.post("/api/v1/audio", files={"file": ("audio.txt", b"not audio", "text/plain")})
        assert unsupported.status_code == 415
        assert unsupported.json()["code"] == "unsupported_format"
        invalid = api.post("/api/v1/audio", files={"file": ("bad.wav", b"not wav", "audio/wav")})
        assert invalid.status_code == 422
        assert invalid.json()["code"] == "invalid_audio"


def test_index_job_lifecycle_and_search_history(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        uploaded = api.post("/api/v1/audio", files={"file": ("tone.wav", wav_bytes(), "audio/wav")}).json()
        created = api.post(f"/api/v1/audio/{uploaded['id']}/index")
        assert created.status_code == 202
        job = created.json()
        assert job["status"] == "queued"
        running = api.patch(f"/api/v1/jobs/{job['id']}", json={"status": "running", "progress_percent": 40, "message": "registered", "error_message": None})
        assert running.status_code == 200
        assert running.json()["started_at"] is not None
        finished = api.patch(f"/api/v1/jobs/{job['id']}", json={"status": "succeeded", "progress_percent": 100, "message": "complete", "error_message": None})
        assert finished.status_code == 200
        assert finished.json()["finished_at"] is not None
        history = api.post("/api/v1/search-history", json={"query_text": "find a dog", "result_count": 0, "result_summary": {"status": "ABSTAINED"}})
        assert history.status_code == 201
        assert api.get("/api/v1/search-history").json()[0]["query_text"] == "find a dog"


def test_delete_removes_local_file_and_hides_record(tmp_path: Path) -> None:
    with client(tmp_path) as api:
        audio = api.post("/api/v1/audio", files={"file": ("tone.wav", wav_bytes(), "audio/wav")}).json()
        path = next((tmp_path / "audio").glob("*.wav"))
        assert path.exists()
        deleted = api.delete(f"/api/v1/audio/{audio['id']}")
        assert deleted.status_code == 204
        assert not path.exists()
        assert api.get(f"/api/v1/audio/{audio['id']}").status_code == 404
