# Ashford AI Portfolio Assistant

Independent FastAPI service for a professional-domain Ashford Rebelo portfolio assistant. This service is separate from the React/Vite portfolio and does not contain frontend build dependencies.

## Phase 6 status

The API foundation, JWT authentication, PDF/Markdown ingestion, chunking with source metadata, Gemini-hosted embeddings, FAISS indexing, semantic retrieval, and grounded Gemini chat are implemented. Phase 5 adds bounded in-memory follow-up context and stable source chunk references.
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
- Embeddings use Gemini's `gemini-embedding-001` model with `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types and 768 dimensions by default.
- Embedding vectors are normalized and stored in FAISS at `data/knowledge.faiss`; chunk metadata is stored in `data/knowledge.json`.
- Retrieval applies a configurable minimum relevance score.
- The embedding model is hosted; no local transformer model is loaded. Retrieval and ingestion call the Gemini API asynchronously.
- Conversation context is process-local and is not shared across service instances or retained after restart.
- Context limits are configurable with `CONVERSATION_TTL_SECONDS`, `CONVERSATION_MAX_MESSAGES`, and `CONVERSATION_MAX_COUNT`.

- `GEMINI_MODEL` controls response generation independently of `GEMINI_EMBEDDING_MODEL` (`gemini-embedding-001`). Changing `GEMINI_MODEL` does **not** require re-ingesting the FAISS index.

## Diagnosing and testing Gemini models

To verify that a generation model supports `generateContent` and responds quickly (bypassing RAG and FAISS), run:

```powershell
python scripts/gemini_check.py
python scripts/gemini_check.py --model gemini-3.5-flash-lite
```

The diagnostic checks `GET /models/<model>` for `generateContent` support, sends a minimal `"Reply only: ok"` prompt to `:generateContent`, and prints sanitized JSON with HTTP status codes, durations, `model_version`, and redacted error details (never API keys or prompts). It exits with code `0` on success and `1` on failure.

If `gemini-flash-latest` returns persistent HTTP `503 UNAVAILABLE` or `ReadTimeout`, set `GEMINI_MODEL` to another supported model (for example `gemini-3.5-flash-lite` or `gemini-flash-lite-latest`) in `.env` or your hosting platform's environment variables and redeploy.

## Tests

```powershell
python -m pytest
```

See `.env.example` for configuration names. Production credentials must be environment variables in the hosting platform.

## Container deployment preparation

Build and run locally:

```powershell
docker build -t ashford-ai-portfolio-assistant .
docker run --rm -p 8000:8000 --env-file .env ashford-ai-portfolio-assistant
```

For a container-capable Python host:

1. Configure the repository root as the build context and use the included `Dockerfile`.
2. Set `GEMINI_API_KEY`, `ADMIN_USERNAME`, `ADMIN_PASSWORD`, and a random `JWT_SECRET_KEY` of at least 32 bytes as hosting secrets. The Gemini key is used by both text embedding and response generation. Set `CORS_ORIGINS` to approved portfolio origins, without paths.
3. Configure the host's HTTP health check to `GET /health`, and expose the container's configured `PORT`.
4. No persistent disk is required. `DATA_DIR` and `KNOWLEDGE_DIR` default to ephemeral paths inside the container.
5. Mount `Ashford_Rebelo_CV.pdf` as a Render Secret File at `/etc/secrets/Ashford_Rebelo_CV.pdf`, or set `CV_PATH` to another private mounted location. Startup automatically detects a missing FAISS index, ingests the CV, rebuilds the index, and marks the knowledge base ready only on success.
6. Check `GET /api/knowledge/status` for the recovered document and chunk counts.

The CV text chunks and user queries are sent to Gemini for embeddings; retrieved evidence is also sent to Gemini for generation. The image starts one Uvicorn worker deliberately: conversation context and the FAISS index are process-local. Keep the service to one worker and instance unless those are moved to shared infrastructure. The CV and FAISS index are lost whenever the host resets ephemeral storage, but startup rebuilds them from the private mounted CV. Do not add the CV or generated index/metadata files to Docker or Git. Gemini embedding and generation requests require outbound access and are subject to the provider's quotas and terms.

Startup also ingests `app/knowledge/Ashford_Profile.md`, a tracked structured portfolio profile containing verified awards, experience, projects, technical skills, and education. It records `cv`, `structured_profile`, or `portfolio` source metadata for each chunk. Award queries retrieve all chunks in the structured awards section. `GET /api/knowledge/status` reports aggregate counts plus per-source document names and chunk counts.

On migration, an old FAISS index with a different embedding model or vector dimension is reported as `not_ready` and left untouched until the source documents are re-ingested.
