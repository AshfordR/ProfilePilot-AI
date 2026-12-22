# Ashford AI Portfolio Assistant

Independent FastAPI service for a future professional-domain portfolio assistant. This service is separate from the React/Vite portfolio and does not contain frontend build dependencies.

## Phase 2 status

The API foundation, environment-based settings, restricted CORS, rate limits, and JWT-protected admin token flow are implemented. RAG ingestion and grounded chat are intentionally not implemented yet; their API routes return `503 Service Unavailable` until the later phases.

## Requirements

- Python 3.11 or newer

## Local setup

Create and activate a virtual environment, install the project and development dependencies, and create a local `.env` from the example:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Replace the example admin credentials and JWT signing secret in `.env` before using the admin token endpoint. Keep `.env` private; it is ignored by Git. Never reuse the example values in a deployment.

Run the API:

```powershell
uvicorn app.main:app --reload
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

## Current API

- `GET /health` — liveness check.
- `POST /api/auth/token` — exchange configured admin credentials for a short-lived JWT.
- `GET /api/knowledge/status` — reports that the RAG index is not ready in this phase.
- `POST /api/ingest` — protected by a bearer JWT; ingestion is not available until Phase 3.
- `POST /api/chat` — validates the request; grounded responses are not available until RAG and LLM integration are implemented.

The default CORS allowlist includes the GitHub Pages origin `https://ashfordr.github.io` and local Vite origin `http://localhost:5173`. Configure `CORS_ORIGINS` as a JSON array in `.env` to change it.

## Tests

```powershell
python -m pytest
```

## Configuration

See `.env.example` for local configuration names. Production credentials must be set as environment variables in the hosting platform, not committed to this repository. The RAG index and approved knowledge documents will be stored under `data/` and `knowledge/`; their contents are ignored by Git.
