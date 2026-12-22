import logging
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
from app.rag.embeddings import EmbeddingService
from app.rag.pipeline import RagPipeline
from app.rag.retriever import Retriever
from app.llm.gemini import GeminiProvider
from app.services.chat_service import ChatService
from app.services.conversation_store import ConversationStore

logger = logging.getLogger(__name__)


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
        if rag_pipeline.store.status["status"] == "not_ready":
            for knowledge_file in sorted(knowledge_dir.iterdir()):
                if knowledge_file.is_file() and knowledge_file.suffix.lower() in {
                    ".pdf",
                    ".md",
                    ".markdown",
                }:
                    await rag_pipeline.ingest_upload(
                        knowledge_file.name,
                        knowledge_file.read_bytes(),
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
