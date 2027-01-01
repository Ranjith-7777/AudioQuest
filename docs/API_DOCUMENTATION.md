# AudioQuest Product API

Base URL: `http://127.0.0.1:8000/api/v1`

## Audio

| Method | Path | Purpose |
|---|---|---|
| POST | `/audio` | Validate, hash and store one WAV/MP3/FLAC/OGG upload |
| GET | `/audio` | Paginated active library listing |
| GET | `/audio/{id}` | Recording metadata and detected events |
| GET | `/audio/{id}/content` | Playback with optional single byte range |
| DELETE | `/audio/{id}` | Remove local file, index artifacts and predicted graph state |
| GET | `/audio/{id}/index` | Index readiness and model provenance |
| GET | `/audio/{id}/graph` | Predicted graph only; calibration status is explicit |

## Index jobs

| Method | Path | Purpose |
|---|---|---|
| POST | `/audio/{id}/index` | Create a queued index job |
| POST | `/jobs/{id}/run` | Start local background inference |
| GET | `/jobs/{id}` | Poll progress |
| GET | `/jobs` | List jobs |

## Search and system

| Method | Path | Purpose |
|---|---|---|
| POST | `/search` | Hybrid retrieval plus calibration-aware reasoning record |
| GET | `/search-history` | Local query history |
| GET | `/models/readiness` | Local checkpoint readiness and research guardrails |
| GET | `/health` | API, database, storage and isolation status |

`POST /search` accepts `{ "query": string, "page": integer, "page_size": integer }`. Results preserve `combined_score: null` when SES cannot produce comparable calibrated evidence. `retrieval_score` is a normalized similarity/RRF ranking input, not a calibrated probability.

OpenAPI is generated at `/openapi.json`; Swagger UI is available at `/docs`.
