# Phase 8A.4 — Backend Hardening

Status: `IMPLEMENTED_LOCAL_OPERATION`

Implemented hardening includes:

- strict extension and decoder validation for WAV, MP3, FLAC and OGG;
- SHA-256 content hashing and active-recording duplicate rejection;
- maximum upload bytes and duration settings;
- path containment checks for audio and index artifacts;
- single-range HTTP playback with `Accept-Ranges` and `Content-Range`;
- safe deletion of audio, index artifacts, predicted events and predicted graphs;
- deleted-record re-upload behavior without weakening active duplicate detection;
- request IDs, structured error responses and logged request metadata;
- bounded background index executor;
- local-only CORS allowlist for the Vite frontend;
- SQLite defaults with PostgreSQL URL configuration;
- OpenAPI contracts under `/openapi.json` and `/docs`.

Authentication, authorization, malware scanning, rate limiting and public deployment are intentionally not enabled. The service must remain localhost-only until those controls receive a separate approval.
