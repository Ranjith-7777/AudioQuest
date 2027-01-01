# AudioQuest Product User Guide

## Start locally

1. Start the backend: `python -m uvicorn backend.main:app --reload --port 8000`.
2. Start the frontend from `frontend/`: `npm run dev`.
3. Open `http://localhost:5173`.

## Upload and index

Open Audio Library, choose a supported audio file and wait for the indexing job to finish. A successful upload is not the same as an indexed recording. The job reports progress and any decoder/model failure.

## Search

Use natural language such as “a dog barking before a cat meows”. Results are deterministic for the indexed state. Similarity retrieval can use CLAP whole/window, AST tag BM25 and MiniLM dense views.

## Inspect evidence

The Audio Inspector displays the original audio, a browser waveform and predicted event intervals. The Reasoning Explorer shows TCSP parsing. The Evidence Explorer explains why structured evidence is unavailable when calibration has not been approved.

## Research notice

Raw detector confidence is not probability. A missing proposal is not proof of absence. Human review, D01/D05 calibration, benchmark freezing and final held-out evaluation remain pending.
