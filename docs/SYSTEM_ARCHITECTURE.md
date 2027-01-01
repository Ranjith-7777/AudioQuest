# AudioQuest System Architecture

## Product boundary

```text
Browser (React + TypeScript + Vite)
        │ same-origin /api proxy in development
FastAPI product API
        ├─ upload + metadata + range playback
        ├─ SQLite/PostgreSQL persistence through SQLAlchemy
        ├─ bounded indexing executor
        ├─ local model registry
        │    ├─ CLAP whole/window embeddings
        │    ├─ AST AudioSet tag description
        │    ├─ MiniLM description embedding
        │    └─ frame_mn10 predicted acoustic graph
        ├─ TCSP parser and SC-P-TSAG point diagnostic
        └─ SES-shaped abstaining evidence + similarity fallback
```

## Storage isolation

- `datasets/`: research datasets and detailed records; ignored or protected.
- `review/` and local review databases: research-only review state.
- `backend_data/audio/`: user-uploaded objects.
- `backend_data/index/`: user-specific local embeddings, descriptions and graph artifacts.
- `backend_data/audioquest_backend.sqlite3`: product state for local development.
- `tmp/`: existing local research checkpoints and experiment outputs.

The product backend never reads benchmark annotations, qrels, recipes or human-review records. Product indexing uses only the uploaded file selected by the user.

## State transitions

```text
upload → active recording → queued job → running → succeeded/failed
                                      │
                                      └─ index artifacts + predicted graph
query → TCSP parse → hybrid candidates → point diagnostic → SES abstention
                                              │
                                              └─ similarity-only ranking when calibration is unavailable
```

## Research integrity

The benchmark is provisional. D01/D05 calibration is not complete, so the product preserves unknown, ambiguous, unsupported and calibration-unavailable states.
