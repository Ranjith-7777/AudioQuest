# Claude frontend integration guide — AudioQuest product backend

This guide targets the Phase 8 local product backend and the included React/Vite workspace.

## Start and discover the API

```powershell
python -m uvicorn backend.main:app --reload --port 8000
```

Base URL: `http://127.0.0.1:8000/api/v1`
OpenAPI: `http://127.0.0.1:8000/openapi.json`
Interactive docs: `http://127.0.0.1:8000/docs`

Every response may include `X-Request-ID`. Preserve it in frontend error reports.

## Upload flow

Send a multipart request with field name `file`:

```javascript
const body = new FormData();
body.append("file", file);

const response = await fetch(`${baseUrl}/audio`, {
  method: "POST",
  body,
});
const recording = await response.json();
```

Accepted extensions are `.wav`, `.mp3`, `.flac` and `.ogg`. The server verifies the decoder; an accepted extension does not guarantee that the installed local decoder can read the file. Handle:

- `201` — upload and metadata accepted;
- `409` with `code=duplicate_audio` — same SHA-256 already exists;
- `413` — upload exceeds the configured byte limit;
- `415` — unsupported extension or decoder;
- `422` with `code=invalid_audio` — decoder rejected the contents.

Do not display a file as indexed merely because upload succeeded.

## Library and playback

```text
GET /audio?page=1&page_size=25&status=active&extension=wav
GET /audio/{audio_id}
GET /audio/{audio_id}/content
DELETE /audio/{audio_id}
```

Playback supports a single HTTP byte range:

```javascript
fetch(`${baseUrl}/audio/${id}/content`, {
  headers: { Range: "bytes=0-1048575" },
});
```

The frontend should accept `206 Partial Content`, read `Content-Range`, and fall back to a normal `200` response when no range is sent. The backend rejects multi-range requests.

## Indexing jobs

Queue a job only after upload:

```text
POST /audio/{audio_id}/index
POST /jobs/{job_id}/run
GET /jobs/{job_id}
GET /jobs?page=1&page_size=25
```

`POST /audio/{audio_id}/index` creates a queued job. `POST /jobs/{job_id}/run` starts the bounded local worker and returns immediately; poll the job until it is `succeeded` or `failed`.

```text
PATCH /jobs/{job_id}
{
  "status": "running",
  "progress_percent": 40,
  "message": "preparing audio",
  "error_message": null
}
```

Valid statuses are `queued`, `running`, `succeeded`, `failed` and `cancelled`. Terminal jobs cannot be moved to another state.

## Search history

The foundation can persist a frontend search record:

```javascript
await fetch(`${baseUrl}/search-history`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({
    query_text: query,
    status: "ABSTAINED",
    result_count: 0,
    result_summary: { reason: "calibration_unavailable" },
  }),
});
```

The frontend must preserve `ABSTAINED`, `UNKNOWN`, `AMBIGUOUS` and `UNSUPPORTED` states. It must not convert missing calibrated evidence into a zero score or a negative result.

## Model readiness

`GET /models/readiness` returns local checkpoint descriptors and three explicit booleans:

- `research_inference_enabled`;
- `product_inference_enabled`;
- `calibrated_evidence_available`.

`product_inference_enabled` means at least one local product checkpoint is available. It does not mean structured evidence is calibrated. The frontend must preserve the calibration-unavailable state.

## Search

```javascript
const response = await fetch(`${baseUrl}/search`, {
  method: "POST",
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify({ query: "a dog barking before a cat meows", page: 1, page_size: 50 }),
});
```

The response uses cached per-recording views when available: `clap_whole`, `clap_window`, `bm25` and `minilm_dense`. RRF uses `k=60` with deterministic audio-ID tie-breaking. Real product acoustic graphs are predicted point graphs. SES is calibration-abstaining, so `ranking.combined_score` and each result's `combined_score` remain `null` unless a future approved calibration makes comparable joint evidence available.

Related inspection endpoints:

```text
GET /audio/{audio_id}/index
GET /audio/{audio_id}/graph
```

## Error contract

Errors follow this shape:

```json
{
  "code": "duplicate_audio",
  "message": "An audio recording with the same content hash already exists.",
  "request_id": "...",
  "details": {}
}
```

Use `code` for UI behavior and `message` for human-readable text. Do not surface filesystem paths or research dataset paths to users.

## Local-only security boundary

This local product has no authentication, authorization, rate limiting or malware scanning. Treat it as localhost-only and avoid exposing it through a public listener. The frontend must not add research dataset browsing, held-out qrel access, or any UI that presents uncalibrated detector scores as probabilities.
