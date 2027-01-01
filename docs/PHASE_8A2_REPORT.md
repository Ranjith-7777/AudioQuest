# Phase 8A.2 — Live Model Inference and Audio Indexing

Status: `IMPLEMENTED_LOCAL_ONLY`

Phase 8A.2 converts the existing research checkpoint artifacts into lazy, local-only product inference services. The service never downloads missing checkpoints. It reports readiness and continues with a clearly labelled partial index when a model is unavailable.

## Implemented

- `backend/services/model_registry.py`: lazy registry for the locally cached LAION-CLAP HTSAT checkpoint, AST AudioSet classifier, all-MiniLM-L6-v2 and frame_mn10 ONNX.
- Model-specific audio preprocessing and resampling. CLAP is resampled to its cached 48 kHz processor contract; AST and frame_mn10 use their own declared input contract.
- Whole-clip CLAP embeddings, overlapping CLAP windows, AST tag descriptions, MiniLM description embeddings and frame_mn10 predicted graphs.
- Ignored per-recording artifacts under `backend_data/index/<audio_id>/` with manifest and model-version provenance.
- SQLAlchemy `audio_index_entries` records reference local artifact paths without putting embeddings in Git.
- Background indexing jobs with explicit `POST /jobs/{job_id}/run`, progress updates and terminal failure messages.

## Provenance and safeguards

Model descriptors include checkpoint version, local readiness, approximate binary size, licensing notes and provenance. `local_model_downloads_enabled` defaults to `false`. Product inference uses only uploaded audio and never imports benchmark annotations, recipes, qrels or review records.

Frame_mn10 graphs are `predicted_acoustic_graph` records with uncalibrated detector scores and deferred D01 presence state. Missed proposals are not converted into ABSENT evidence.

## Verification

- Existing Phase 8A.1 backend tests: passed.
- Product pipeline tests: passed.
- Real local synthetic upload smoke test: upload, index, graph creation, hybrid cache creation and search completed successfully in approximately 8.2 seconds on the development laptop. The synthetic file was deleted after the smoke test.
- The smoke test used no benchmark audio or protected split.

## Limitations

GPU selection and model batching are delegated to the local PyTorch/ONNX runtime. No production calibration or final threshold selection is performed. Public model redistribution is not enabled; checkpoint terms must be re-verified before any distribution.
