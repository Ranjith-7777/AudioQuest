# AudioQuest Local Deployment Guide

## Prerequisites

- Python 3.11+; the current development machine uses Python 3.14.
- Node.js 22+ and npm.
- Optional local checkpoints already used by the research phases. The product never downloads them automatically.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -r requirements-backend.txt
cd frontend
npm install
```

## Run

Terminal 1:

```powershell
python -m alembic -c backend/alembic.ini upgrade head
python -m uvicorn backend.main:app --reload --port 8000
```

Terminal 2:

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173`. Keep Uvicorn bound to localhost. Do not use `--host 0.0.0.0` without a separate security review.

## Configuration

Copy `.env.example` to `.env` only for local settings. Important variables include `DATABASE_URL`, `AUDIOQUEST_STORAGE_ROOT`, `AUDIOQUEST_INDEX_ROOT`, `AUDIOQUEST_MODEL_CACHE_ROOT`, `AUDIOQUEST_FRAME_MN10_ROOT`, upload limits and `AUDIOQUEST_CORS_ORIGINS`. Model downloads remain disabled by default.

## Verify

```powershell
python -m pytest -q tests
cd frontend
npm run build
```
