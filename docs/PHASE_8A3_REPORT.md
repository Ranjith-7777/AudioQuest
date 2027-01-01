# Phase 8A.3 — Intelligent Search and Reasoning APIs

Status: `IMPLEMENTED_CALIBRATION_ABSTAINING`

## API flow

1. Receive a new natural-language query.
2. Parse supported event entities and constraints through the existing Phase 4C TCSP interface.
3. Compute query-side CLAP and MiniLM representations when local checkpoints are ready.
4. Retrieve indexed recordings through CLAP whole-clip, CLAP window, AST-description BM25 and MiniLM dense views.
5. Fuse available views with deterministic RRF `k=60` and audio-ID tie-breaking.
6. Run point-graph SC-P-TSAG diagnostics against predicted frame_mn10 graphs only.
7. Emit SES-shaped evidence records with `ABSTAINED` calibration status.
8. Preserve similarity-only ordering and `combined_score: null` when comparable calibrated SES evidence is unavailable.

## Endpoints

- `POST /api/v1/search`
- `GET /api/v1/audio/{audio_id}/graph`
- `GET /api/v1/audio/{audio_id}/index`
- `GET /api/v1/models/readiness`

Search responses include parser state, canonical logical form when supported, available retrieval views, event/timestamp evidence, constraint-level diagnostic evidence, witness assignments, counterfactual-unavailable state and uncertainty provenance.

## Research boundary

The API does not use reference logical forms or gold acoustic annotations as live inputs. It does not expose held-out qrels. Uncalibrated detector scores are never rendered as probabilities and detector failure is never interpreted as absence. The benchmark remains provisional and human verification remains pending.

## Verification

The product pipeline test exercises the API with a model-empty isolated registry and confirms a safe similarity-only fallback. A real local synthetic smoke test exercised all cached retrieval views and completed without benchmark access.
