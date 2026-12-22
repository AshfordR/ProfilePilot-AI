# Ashford AI Portfolio Assistant

Independent FastAPI service for a professional-domain Ashford Rebelo portfolio assistant. This service is separate from the React/Vite portfolio and does not contain frontend build dependencies.

## Phase 6 status

The API foundation, JWT authentication, PDF/Markdown ingestion, chunking with source metadata, local embeddings, FAISS indexing, semantic retrieval, and grounded Gemini chat are implemented. Phase 5 adds bounded in-memory follow-up context and stable source chunk references.
Chat supports bounded in-memory follow-up context with configurable idle expiration, history length, and conversation count. Context is used only to resolve follow-up references; answers remain grounded in the currently retrieved knowledge, and responses identify their source chunks.
The test suite covers the API, authentication, CORS, ingestion authorization, RAG extraction/index persistence, grounded chat, and conversation limits. A Dockerfile is provided for independent deployment.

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
- `POST /api/chat` — returns a grounded answer, conversation ID, and source references

## RAG implementation

- PDF text is extracted page-by-page with PyMuPDF.
- Markdown is decoded as UTF-8.
- Text is chunked with overlap and retains document, page, checksum, and chunk metadata.
- Embeddings use `sentence-transformers/all-MiniLM-L6-v2`.
- FAISS stores normalized vectors and persists atomically to `data/knowledge.faiss` and `data/knowledge.json`.
- Retrieval applies a configurable minimum relevance score.
- Conversation context is process-local and is not shared across service instances or retained after restart.
- Context limits are configurable with `CONVERSATION_TTL_SECONDS`, `CONVERSATION_MAX_MESSAGES`, and `CONVERSATION_MAX_COUNT`.

## Tests

```powershell
python -m pytest
```

See `.env.example` for configuration names. Production credentials must be environment variables in the hosting platform.

## Container deployment preparation

Build and run locally:

```powershell
docker build -t ashford-ai-portfolio-assistant .
docker run --rm -p 8000:8000 --env-file .env `
  -v ashford-ai-data:/app/data `
  -v ashford-ai-knowledge:/app/knowledge `
  ashford-ai-portfolio-assistant
```

For a container-capable Python host:

1. Configure the repository root as the build context and use the included `Dockerfile`.
2. Set `GEMINI_API_KEY`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and a random `JWT_SECRET_KEY` of at least 32 bytes as hosting secrets. Set `CORS_ORIGINS` to the approved portfolio origin(s), without a path.
3. Configure the host's HTTP health check to `GET /health`, and expose the container's configured `PORT`.
4. Attach persistent storage at both `/app/data` and `/app/knowledge`. The FAISS index, uploaded documents, and local embedding-model cache use these paths.
5. After deployment, upload the CV PDF through the JWT-protected `POST /api/ingest` endpoint, then verify `GET /api/knowledge/status` reports indexed documents and chunks and perform a grounded chat check.

The image starts one Uvicorn worker deliberately: conversation context is process-local, and each worker would maintain a separate FAISS/model instance. Keep the service to one instance unless conversation storage and knowledge indexing are moved to shared infrastructure. The first embedding-model download can make initial ingestion slow and requires outbound access to the model host. Confirm the selected host's memory, disk, request-timeout, and persistent-volume limits before production use.
