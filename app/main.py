import logging
import base64
import binascii
from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from app.api.routes import auth, chat, health, ingest, knowledge
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging
from app.rag.embeddings import EmbeddingProviderError, EmbeddingService
from app.rag.pipeline import RagPipeline
from app.rag.retriever import Retriever
from app.llm.gemini import GeminiProvider
from app.services.chat_service import ChatService
from app.services.conversation_store import ConversationStore

logger = logging.getLogger(__name__)

RENDER_SECRET_CV_PATH = Path("/etc/secrets/Ashford_Rebelo_CV.pdf")
LOCAL_CV_FILENAME = "Ashford_Rebelo_CV.pdf"
PROFILE_KNOWLEDGE_FILENAME = "Ashford_Profile.md"


def read_cv_bytes(cv_file: Path) -> bytes:
    data = cv_file.read_bytes()
    if data.startswith(b"%PDF"):
        return data

    compact = b"".join(data.split())
    if compact.startswith(b"data:application/pdf;base64,"):
        compact = compact.split(b",", 1)[1]
    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Configured CV is neither a PDF nor valid Base64") from exc
    if not decoded.startswith(b"%PDF"):
        raise ValueError("Decoded CV data is not a PDF")
    return decoded


def locate_configured_cv(
    *,
    cv_path: str | None,
    base_dir: Path,
    knowledge_dir: Path,
    data_dir: Path,
) -> Path | None:
    candidates: list[Path] = []
    if cv_path:
        candidates.append(Path(cv_path).expanduser())
    candidates.extend([
        RENDER_SECRET_CV_PATH,
        data_dir / LOCAL_CV_FILENAME,
        knowledge_dir / LOCAL_CV_FILENAME,
        base_dir / "data" / LOCAL_CV_FILENAME,
        base_dir / "knowledge" / LOCAL_CV_FILENAME,
    ])

    seen: set[Path] = set()
    for candidate in candidates:
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.is_file():
            return candidate
    return None


async def recover_knowledge_base(
    *,
    rag_pipeline: RagPipeline,
    cv_path: str | None,
    base_dir: Path,
) -> bool:
    if rag_pipeline.store.status["status"] == "ready":
        return True

    cv_file = locate_configured_cv(
        cv_path=cv_path,
        base_dir=base_dir,
        knowledge_dir=rag_pipeline.knowledge_dir,
        data_dir=rag_pipeline.store.data_dir,
    )
    if cv_file is None:
        recovery_files = [
            path
            for path in sorted(rag_pipeline.knowledge_dir.iterdir())
            if path.is_file() and path.suffix.lower() in {".pdf", ".md", ".markdown"}
        ] if rag_pipeline.knowledge_dir.exists() else []
        if not recovery_files:
            logger.warning(
                "Knowledge base is not ready and no configured CV was found; "
                "set CV_PATH or mount Ashford_Rebelo_CV.pdf at /etc/secrets/"
            )
            return False
    else:
        recovery_files = [cv_file]

    profile_candidates = [
        base_dir / "knowledge" / PROFILE_KNOWLEDGE_FILENAME,
        base_dir / "app" / "knowledge" / PROFILE_KNOWLEDGE_FILENAME,
    ]
    profile_file = next(
        (candidate for candidate in profile_candidates if candidate.is_file()),
        None,
    )
    if profile_file is not None and profile_file not in recovery_files:
        recovery_files.append(profile_file)

    result: list[dict[str, int | str]] | None = None
    try:
        documents: list[tuple[str, bytes]] = []
        for recovery_file in recovery_files:
            if recovery_file.suffix.lower() in {".md", ".markdown"}:
                documents.append((recovery_file.name, recovery_file.read_bytes()))
            else:
                documents.append((recovery_file.name, read_cv_bytes(recovery_file)))
        result = await rag_pipeline.ingest_documents(documents)
    except EmbeddingProviderError as exc:
        logger.error(
            "Automatic knowledge ingestion failed due to the embedding provider "
            "(documents=%s, error=%s)",
            ",".join(path.name for path in recovery_files),
            str(exc),
        )
        return False
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        logger.error(
            "Automatic knowledge ingestion failed "
            "(documents=%s, error_type=%s)",
            ",".join(path.name for path in recovery_files),
            type(exc).__name__,
        )
        return False
    except Exception as exc:
        logger.error(
            "Automatic knowledge ingestion failed unexpectedly "
            "(documents=%s, error_type=%s)",
            ",".join(path.name for path in recovery_files),
            type(exc).__name__,
        )
        return False

    if rag_pipeline.store.status["status"] != "ready":
        logger.error("Automatic CV ingestion completed but FAISS index is not ready")
        return False
    logger.info(
        "Knowledge base recovered successfully "
        "(documents_ingested=%s, documents=%d, chunks=%d)",
        ",".join(path.name for path in recovery_files),
        int(rag_pipeline.store.status["documents"]),
        int(rag_pipeline.store.status["chunks"]),
    )
    return bool(result)


def create_app(settings: Settings | None = None) -> FastAPI:
    configure_logging()
    app_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        if bool(app_settings.admin_username) != bool(app_settings.admin_password):
            raise RuntimeError("Set both ADMIN_USERNAME and ADMIN_PASSWORD, or neither")
        if app_settings.admin_username and not app_settings.jwt_secret_key:
            raise RuntimeError("JWT_SECRET_KEY is required when admin credentials are configured")
        base_dir = Path(__file__).resolve().parents[1]
        knowledge_dir = Path(app_settings.knowledge_dir)
        if not knowledge_dir.is_absolute():
            knowledge_dir = base_dir / knowledge_dir
        data_dir = Path(app_settings.data_dir)
        if not data_dir.is_absolute():
            data_dir = base_dir / data_dir
        embeddings = EmbeddingService(
            api_key=app_settings.gemini_api_key,
            model=app_settings.gemini_embedding_model,
            dimensions=app_settings.gemini_embedding_dimensions,
            base_url=app_settings.gemini_api_base_url,
        )
        rag_pipeline = RagPipeline(
            knowledge_dir=knowledge_dir,
            data_dir=data_dir,
            embeddings=embeddings,
            chunk_size=app_settings.chunk_size,
            chunk_overlap=app_settings.chunk_overlap,
            retrieval_top_k=app_settings.retrieval_top_k,
            retrieval_min_score=app_settings.retrieval_min_score,
        )
        await recover_knowledge_base(
            rag_pipeline=rag_pipeline,
            cv_path=app_settings.cv_path,
            base_dir=base_dir,
        )
        app_instance.state.rag_pipeline = rag_pipeline
        app_instance.state.retriever = Retriever(
            rag_pipeline.embeddings,
            rag_pipeline.store,
            app_settings.retrieval_top_k,
            app_settings.retrieval_min_score,
        )
        if app_settings.gemini_api_key:
            provider = GeminiProvider(
                api_key=app_settings.gemini_api_key,
                model=app_settings.gemini_model,
                base_url=app_settings.gemini_api_base_url,
            )
            app_instance.state.chat_service = ChatService(
                retriever=app_instance.state.retriever,
                llm=provider,
                conversations=ConversationStore(
                    ttl_seconds=app_settings.conversation_ttl_seconds,
                    max_messages=app_settings.conversation_max_messages,
                    max_conversations=app_settings.conversation_max_count,
                ),
            )
        yield

    app = FastAPI(
        title=app_settings.app_name,
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.settings = app_settings
    limiter = Limiter(
        key_func=get_remote_address,
        default_limits=[f"{app_settings.rate_limit_per_minute}/minute"],
    )
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=app_settings.cors_origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
    )

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled request error on %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error"},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        errors = [
            {"loc": error["loc"], "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": errors})

    app.include_router(health.router)
    app.include_router(auth.router)
    app.include_router(chat.router)
    app.include_router(knowledge.router)
    app.include_router(ingest.router)
    return app


app = create_app()
