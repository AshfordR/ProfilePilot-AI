# Ashford AI Portfolio Assistant

Independent FastAPI service for a professional-domain Ashford Rebelo portfolio assistant. This service is separate from the React/Vite portfolio and does not contain frontend build dependencies.

## Phase 4 status

The API foundation, JWT authentication, PDF/Markdown ingestion, chunking with source metadata, local embeddings, FAISS indexing, semantic retrieval, and grounded Gemini chat are implemented. Conversation follow-up state remains pending Phase 5.

## Requirements

- Python 3.11 or newer

## Local setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

Replace the example admin credentials and JWT signing secret in `.env` before using the admin token endpoint. Keep `.env` private.

Run the API:

```powershell
uvicorn app.main:app --reload
```

## Current API

- `GET /health`
- `POST /api/auth/token`
- `GET /api/knowledge/status`
- `POST /api/ingest` — JWT protected
- `POST /api/chat` — request validation implemented; grounded response remains pending Phase 4

## RAG implementation

- PDF text is extracted page-by-page with PyMuPDF.
- Markdown is decoded as UTF-8.
- Text is chunked with overlap and retains document, page, checksum, and chunk metadata.
- Embeddings use `sentence-transformers/all-MiniLM-L6-v2`.
- FAISS stores normalized vectors and persists atomically to `data/knowledge.faiss` and `data/knowledge.json`.
- Retrieval applies a configurable minimum relevance score.

## Tests

```powershell
python -m pytest
```

See `.env.example` for configuration names. Production credentials must be environment variables in the hosting platform.
