# Phase 8A.1 — AudioQuest product backend foundation

Status: complete local backend foundation; frontend, live model inference, human review completion, final calibration and Phase 8A.2 are not started.

## Scope

The implementation adds a modular `backend/` package without rewriting the research implementations under `scripts/`, `schemas/`, `review/` or the Phase 6B artifacts. The sequencing decision is recorded separately in [PHASE_8A1_SEQUENCING_AMENDMENT.md](PHASE_8A1_SEQUENCING_AMENDMENT.md).

The product backend uses:

- FastAPI `0.130.0` and Pydantic `2.13.4`;
- SQLAlchemy `2.1.10` with SQLite local development and PostgreSQL URLs supported through `psycopg`;
- Alembic `1.20.1` migrations;
- Pytest and FastAPI `TestClient` integration tests;
- `wave` for WAV metadata and optional `soundfile/libsndfile` for FLAC/OGG/MP3 capability detection.

## Architecture

```text
backend/main.py             FastAPI factory, lifespan, errors, request IDs
backend/config.py           Pydantic environment configuration
backend/db.py               SQLAlchemy engine, metadata and sessions
backend/models.py           product persistence models
backend/schemas.py          versioned API contracts
backend/audio.py            extension checks, hashing, decoder metadata, storage
backend/api/routes.py       /api/v1 endpoints and range playback
backend/services/jobs.py    indexing job lifecycle helpers
backend/migrations/         Alembic environment and initial revision
```

Product uploads are stored under `backend_data/audio` by default. The backend never scans `datasets/`, `tmp/`, research annotations, qrels, review databases or model checkpoints. The local backend database defaults to `backend_data/audioquest_backend.sqlite3`; PostgreSQL is selected through `DATABASE_URL`.

## Database models

The initial migration defines:

- `audio_recordings` — safe stored filename, content hash, decoder metadata and lifecycle status;
- `detected_events` — event instances with raw score and explicit confidence status;
- `acoustic_graphs` — versioned graph JSON and calibration status;
- `indexing_jobs` — queued/running/succeeded/failed/cancelled status and progress;
- `search_history` — query history without assuming retrieval success;
- `evidence_signatures` — SES records with calibration status;
- `model_configurations` — model version and readiness metadata.

No calibrated evidence is inserted by the backend. Model readiness reports `calibrated_evidence_available=false` until a later approved integration provides it.

## API surface

All routes are under `/api/v1` and are documented automatically at `/docs` and `/openapi.json` when the server is running.

| Route | Purpose |
|---|---|
| `GET /health` | database, storage and research-isolation health |
| `GET /models/readiness` | model registry/readiness and calibration availability |
| `POST /audio` | WAV/MP3/FLAC/OGG upload, hashing, metadata and duplicate detection |
| `GET /audio` | filtered, paginated active/deleted audio library |
| `GET /audio/{id}` | recording metadata and stored detected events |
| `GET /audio/{id}/content` | playback with HTTP byte-range responses |
| `DELETE /audio/{id}` | local file deletion and soft-deleted record status |
| `POST /audio/{id}/index` | queue an indexing job; no inference is started |
| `GET /jobs`, `GET /jobs/{id}` | job list and progress |
| `PATCH /jobs/{id}` | controlled local job status/progress updates |
| `POST /search-history` and `GET /search-history` | frontend-safe search history persistence |

Upload validation uses a sanitized extension, a byte limit, streaming SHA-256 hashing and decoder metadata. A decoder-unavailable format returns a structured `415 unsupported_decoder` response. Duplicate content returns `409 duplicate_audio`; it is never silently stored twice.

## Validation performed

The following were run locally:

```powershell
python -m alembic -c backend/alembic.ini upgrade head
python -m pytest -q
```

The SQLite Alembic smoke migration reached revision `0001_initial_backend_schema`. The complete suite passed with 107 tests. Backend integration coverage includes upload metadata, duplicate detection, unsupported/invalid audio, byte-range playback, pagination, deletion, job lifecycle, search history, health/readiness, and research-isolation assertions.

PostgreSQL connectivity was not exercised against a live server in this phase; the SQLAlchemy URL and `psycopg` dependency are prepared for the next environment-specific deployment check.

## Security and research boundaries

- User filenames never become storage paths.
- Storage paths are checked against the configured backend root before playback or deletion.
- Uploads are streamed to a temporary file, bounded by `AUDIOQUEST_MAX_UPLOAD_BYTES`, hashed and atomically renamed.
- Research paths are not accepted as storage roots by default and are never enumerated.
- Error responses carry a request ID and stable error code.
- Local logging records method, path, status and request ID without file contents.
- Authentication, authorization, rate limiting and malware scanning are not yet implemented; this is a local foundation and must not be exposed publicly before those controls are added.
- The backend does not claim detector calibration, SES retrieval, benchmark validity or human verification.

## Run locally

```powershell
python -m pip install -r requirements-backend.txt
$env:AUDIOQUEST_AUTO_CREATE_SCHEMA="true"
python -m uvicorn backend.main:app --reload
```

For PostgreSQL, set `DATABASE_URL` to a SQLAlchemy PostgreSQL URL and run the Alembic migration before starting the application:

```powershell
$env:DATABASE_URL="postgresql+psycopg://user:password@localhost:5432/audioquest"
python -m alembic -c backend/alembic.ini upgrade head
python -m uvicorn backend.main:app --reload
```

Never point the backend storage root at the research dataset directories.
