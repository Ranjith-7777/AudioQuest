# AudioQuest

AudioQuest is a research prototype for compositional text-to-audio retrieval. The project studies queries whose relevance depends on event identity, temporal relations, duration, negation and repeated-event binding rather than category similarity alone.

The normative research specification is [RRD v1.0](docs/RRD.pdf). The repository contains the research prototype through Phase 6B and a locally runnable Phase 8 product workspace: a FastAPI indexing/search backend and a React + TypeScript frontend for uploaded audio.

## Current status

The benchmark is provisional. Human verification and adjudication are pending, qrels are not frozen, and no final detector calibration, alpha or combined ranking policy has been selected. Phase 6B keeps real frame_mn10 searches in similarity-only fallback mode with `combined_score=null`; the calibrated re-ranking example is synthetic only. Phase 6C is paused while the 40-clip calibration review is prepared. Phase 8A.1 adds a separate local product backend foundation; it does not run live model inference or replace the research implementations.

Current pilot statistics:

- 200 ten-second AudioQuest-Comp clips.
- 40 clips each for ordering, overlap, duration, negation and mixed/binding reasoning.
- 600 grouped query-family records: original, paraphrase and counterfactual variants.
- 120,000 provisional qrels generated with the RRD reference semantics.
- Global source-group split: 100 development, 40 calibration, 20 validation and 40 test clips.
- Phase 2C full deterministic validation: 200/200 clips, 470 event instances, 600/600 logical forms and 120,000/120,000 qrels checked.

## Methodology

1. Acquire and validate ESC-50 and the available DESED material locally. Missing DESED source audio is reported; it is never fabricated and exact DCASE20 reproduction is not claimed.
2. Audit source-specific licenses and retain only approved source recordings for pilot composition. The generated pilot uses the ten-class DESED ontology; ESC-50 is an auxiliary reference and is not silently merged into DESED classes.
3. Assign global source groups to development/calibration/validation/test before composition using the 50/20/10/20 RRD target.
4. Generate deterministic 16 kHz mono PCM WAV mixtures from seeded recipes using the approved NumPy/SciPy Scaper-equivalent pipeline.
5. Store structured event instances, provenance, licenses, recipes, query families and provisional qrels locally. RRD R07 semantics use strict `BEFORE`, `AFTER`, `OVERLAP` and `LONGER`, plus `PRESENT`, `ABSENT`, explicit distinctness and shared-event variable binding.
6. Review audio and query records independently with two human reviewers and adjudication. Machine validation is advisory and cannot create human judgments or freeze the benchmark.

## Architecture

```text
datasets/              local-only raw, generated and review artifacts
configs/               deterministic pilot configuration
scripts/               source inventory, pilot generation and validation
schemas/               versioned Phase 2 and Phase 2C machine schemas
review/                SQLite backend for independent review/adjudication
streamlit_app.py       local review dashboard
tests/                 semantics, review and validation regression tests
docs/                  RRD, dataset card, phase reports and artifact policy
```

Phase 2C produces separate machine-only records under the ignored `datasets/metadata/phase2c_full/` directory, including the full automated report, proposed paraphrase corrections, split-safe qrel views and a blinded human-review queue. Detailed qrels, query files, annotations and review databases are intentionally not published. Product data lives under ignored `backend_data/` and is never mixed with research datasets.

## Installation

Python 3.11+ is recommended.

```powershell
git clone https://github.com/Ranjith-7777/AudioQuest.git
cd AudioQuest
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-backend.txt
```

The repository does not download datasets automatically. Obtain ESC-50 and DESED from their official sources, place them under the local paths documented in [DATASET_INVENTORY.md](docs/DATASET_INVENTORY.md), and review the license terms before use. Do not commit the downloads or extracted audio.

## Reproduction commands

Run the automated tests:

```powershell
python -m pytest -q tests
```

Rebuild the local Phase 2 source manifest and pilot:

```powershell
python scripts\phase2_generate_pilot.py build-manifest --config configs\phase2_pilot.json
python scripts\phase2_generate_pilot.py generate --config configs\phase2_pilot.json
python scripts\phase2_validate.py
```

Run full deterministic Phase 2C validation locally:

```powershell
python scripts\phase2c_validate.py --clips 200
```

Run the development-only Phase 6B integration using cached Phase 3 rankings:

```powershell
python scripts\phase6b_integration.py
python -m pytest -q tests
```

The integration reads only the 100 development clips and 300 development queries. It does not download models or rerun model inference. See [PHASE_6B_REPORT.md](docs/PHASE_6B_REPORT.md) for the measured fallback coverage and limitations.

Prepare the isolated D01/D05 calibration review queue:

```powershell
python scripts\phase6b_calibration_detector.py
python scripts\phase6b_calibration.py prepare --detector-proposals datasets\metadata\phase6b_calibration\detector_proposals\frame_mn10_calibration_raw_proposals.jsonl
streamlit run streamlit_app.py
```

Select `calibration reviewer` for each independent reviewer. Provisional targets and detector proposals remain hidden until two reviews are submitted; see [PHASE_6B_CALIBRATION_READINESS.md](docs/PHASE_6B_CALIBRATION_READINESS.md).

Run the Phase 8A.1 local backend:

```powershell
python -m pip install -r requirements-backend.txt
python -m alembic -c backend/alembic.ini upgrade head
python -m uvicorn backend.main:app --reload --port 8000
```

Start the premium local workspace in another PowerShell window:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`. The Vite development server proxies `/api` to the FastAPI backend. See [LOCAL_DEPLOYMENT_GUIDE.md](docs/LOCAL_DEPLOYMENT_GUIDE.md), [PRODUCT_USER_GUIDE.md](docs/PRODUCT_USER_GUIDE.md) and the [frontend API guide](docs/CLAUDE_FRONTEND_API_INTEGRATION.md). Product uploads and backend state are isolated from research datasets, review databases and held-out records.

Launch the local human-review dashboard:

```powershell
python -m streamlit run streamlit_app.py
```

Initial human judgments are intentionally blinded from machine recommendations. Do not expose the test holdout to development or calibration; use the generated split-safe qrel view only for approved tuning work.

## Product architecture

```text
React/Vite workspace
  ├─ Search · Library · Inspector · Reasoning · Evidence · Lab · Settings
  └─ typed fetch client → FastAPI /api/v1
                         ├─ SQLite locally / PostgreSQL configured
                         ├─ upload validation + SHA-256 duplicate control
                         ├─ background index jobs + ignored artifact cache
                         ├─ CLAP whole/window + AST tags + MiniLM dense
                         ├─ frame_mn10 predicted event graph
                         └─ TCSP → point-graph SC-P-TSAG diagnostic → SES abstention
```

The product uses local cached checkpoints only. Missing checkpoints do not trigger downloads. Structured evidence remains explicitly uncalibrated until D01/D05 calibration and human review are completed; `combined_score` stays `null` and similarity-only ordering is preserved.

## Research roadmap

- Phase 1 — dataset acquisition, license audit and validation: completed with documented source-availability limitations.
- Phase 2A — pilot generation, schemas, deterministic logical semantics and provisional qrels: completed.
- Phase 2B — independent human review, adjudication and benchmark freezing gates: dashboard implemented; human review pending.
- Phase 2C — deterministic automated validation and AI-assisted audit scaffolding: automated validation completed; no pretrained inference was run.
- Phase 3–6 — development-only retrieval, TCSP, SC-P-TSAG and SES foundations: implemented with provisional, calibration-gated results.
- Phase 8A.2 — local live inference and indexing: implemented.
- Phase 8A.3 — intelligent search and reasoning API: implemented with similarity-only fallback when SES cannot calibrate.
- Phase 8A.4 — backend hardening: implemented for local operation; authentication and public deployment remain out of scope.
- Phase 8B/8C — premium frontend, full-stack integration, tests and packaging: implemented for local use; final research benchmark remains unfrozen.

## License and data notice

AudioQuest source code and documentation are provided for research use. Dataset materials remain governed by their original licenses. See [REPOSITORY_ARTIFACT_POLICY.md](docs/REPOSITORY_ARTIFACT_POLICY.md), [DATASET_INVENTORY.md](docs/DATASET_INVENTORY.md) and [DATASET_CARD.md](docs/DATASET_CARD.md) before obtaining or redistributing any data.

## Product limitations

- Human verification and final acoustic calibration are pending.
- frame_mn10 scores are detector scores, not calibrated probabilities.
- Live structured reasoning is a point-graph diagnostic; it never treats a missed detector proposal as proof of absence.
- No user authentication, authorization or public deployment is enabled by default. Keep the service on localhost.
- Final benchmark metrics, qrels and held-out evaluation records are not exposed through the product API.
