# Claude frontend integration guide — AudioQuest backend

This guide targets the Phase 8A.1 local backend. It is an API contract guide only; no frontend is included in this phase.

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
GET /jobs/{job_id}
GET /jobs?page=1&page_size=25
```

The Phase 8A.1 job endpoint records lifecycle state and progress but does not start live model inference. A local worker integration can update the job with:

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

`GET /models/readiness` returns registered model configurations and two explicit booleans:

- `research_inference_enabled`;
- `calibrated_evidence_available`.

In Phase 8A.1 both are false by default. The frontend should show a disabled or explanatory state rather than implying that event graphs or SES scores are available.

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

This foundation has no authentication, authorization, rate limiting or malware scanning. Claude should treat it as localhost-only and avoid exposing it through a public listener. Frontend work must not add research dataset browsing, held-out qrel access, or any UI that presents uncalibrated detector scores as probabilities.
