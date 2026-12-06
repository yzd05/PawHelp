import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager, suppress
import inspect
import logging
from pathlib import Path
import threading
import time

from fastapi import FastAPI, Response
from fastapi.staticfiles import StaticFiles
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.api import create_api_router
from app.api.evaluation import PROJECT_ROOT, RAG_EVAL_CASES_PATH, RAG_EVAL_REPORT_DIR, RagEvalRunner, evaluation_router
from app.api.operations import ScheduledOperations, operations_router
from app.api.pages import CHAT_PAGE_PATH, page_router
from app.config import Settings, get_settings
from app.database.session import create_async_engine_from_settings, create_session_factory
from app.evaluation.pipeline import EvaluationPipeline
from app.evaluation.runtime import DEFAULT_GENERATION_STRATEGIES
from app.flywheel import Flywheel
from app.knowledge.consistency import KnowledgeConsistencyChecker
from app.knowledge.embedding import BgeM3Embedder
from app.knowledge.fast_cache import CachedEmbedder, CachedKnowledgeSearch, CachedQueryPlanner, KnowledgeRevisionTracker
from app.knowledge.mining import ConversationKnowledgeExtractor
from app.knowledge.model_backends import ApiBgeM3Embedder, ApiBgeReranker, build_embedder, build_reranker
from app.knowledge.query_understanding import IdentityQueryUnderstanding, QueryUnderstandingService
from app.knowledge.reranking import BgeReranker
from app.knowledge.search import HybridKnowledgeSearch
from app.knowledge.vector_store import MilvusKnowledgeStore, milvus_call
from app.llm import create_chat_model, create_fast_chat_model
from app.services.knowledge_admin import KnowledgeAdminService
from app.services.tool_chat import ToolAwareChatService
from app.topics.api import topic_router
from app.workflow.context_logging import configure_context_logging
from app.workflow.graph import WorkflowChatService

KNOWLEDGE_DOCUMENTS_PATH = PROJECT_ROOT / "knowledge"
STRICT_CSP = (
    "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; "
    "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; form-action 'self'; frame-ancestors 'none'"
)
_CSP_EXEMPT_PATHS = frozenset({"/docs", "/redoc", "/openapi.json"})
logger = logging.getLogger(__name__)

class _SecurityHeadersMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        path = str(scope.get("path") or "")
        exempt = path in _CSP_EXEMPT_PATHS or path.startswith(("/docs/", "/redoc/"))

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                if not exempt:
                    headers.setdefault("Content-Security-Policy", STRICT_CSP)
                headers.setdefault("X-Content-Type-Options", "nosniff")
                headers.setdefault("X-Frame-Options", "DENY")
                headers.setdefault("Referrer-Policy", "same-origin")
            await send(message)

        await self.app(scope, receive, send_with_headers)

async def warm_knowledge_models(
    embedder: BgeM3Embedder | ApiBgeM3Embedder | CachedEmbedder, reranker: BgeReranker | ApiBgeReranker
) -> None:
    started = time.perf_counter()
    try:
        if isinstance(getattr(embedder, "_inner", embedder), ApiBgeM3Embedder) and isinstance(reranker, ApiBgeReranker):
            await asyncio.gather(asyncio.to_thread(embedder.warm), asyncio.to_thread(reranker.warm))
        else:
            await asyncio.to_thread(embedder.warm)
            await asyncio.to_thread(reranker.warm)
    except Exception:
        logger.exception("knowledge model warm-up failed; models load on first query")
        raise
    logger.info("knowledge models ready in %.1fs", time.perf_counter() - started)

async def _close_vector_store(vector_store: object) -> None:
    try:
        if callable(close := getattr(vector_store, "close", None)):
            await (close() if inspect.iscoroutinefunction(close) else milvus_call(close))
            return
        if getattr(vector_store, "_client", None) is not None:
            def _release() -> None:
                if (client := getattr(vector_store, "_client", None)) is not None:
                    if callable(cc := getattr(client, "close", None)):
                        cc()
                    setattr(vector_store, "_client", None)
                    setattr(vector_store, "_ensured", False)
            await milvus_call(_release)
    except Exception:
        logger.warning("failed to close vector store cleanly", exc_info=True)

def _evaluation_runner_kwargs(fn: Callable[..., object], resources: dict[str, object]) -> dict[str, object]:
    params = inspect.signature(fn).parameters
    var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return {name: val for name, val in resources.items() if var_kw or name in params}

def create_app(
    settings: Settings | None = None, model: object | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
    tool_chat_service: ToolAwareChatService | None = None,
    knowledge_admin_service: KnowledgeAdminService | None = None,
    rag_eval_runner: RagEvalRunner | None = None, preload_models: bool = False,
    runtime_root: Path | None = None, *, fast_model: object | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    active_model = model or create_chat_model(cfg)
    active_fast = fast_model if fast_model is not None else (model if model is not None else create_fast_chat_model(cfg))
    owned_engine = create_async_engine_from_settings(cfg) if session_factory is None else None
    sessions = create_session_factory(owned_engine) if owned_engine is not None else session_factory
    raw_embedder, vector_store, reranker = build_embedder(cfg), MilvusKnowledgeStore.from_settings(cfg), build_reranker(cfg)
    embedder = CachedEmbedder(raw_embedder) if cfg.fast_cache_enabled else raw_embedder
    revision_tracker = KnowledgeRevisionTracker()
    raw_planner = QueryUnderstandingService(active_fast, method=cfg.structured_output_method)
    planner = (
        CachedQueryPlanner(raw_planner, max_entries=max(512, cfg.fast_cache_max_entries), ttl_seconds=max(cfg.fast_cache_ttl_seconds, 1800.0))
        if cfg.fast_cache_enabled else raw_planner
    )

    def _build_search(p: object) -> HybridKnowledgeSearch:
        return HybridKnowledgeSearch(
            sessions, embedder, vector_store, reranker, p, confidence_threshold=cfg.knowledge_rerank_threshold,
            dense_limit=cfg.dense_recall_limit, bm25_limit=cfg.bm25_recall_limit, rerank_limit=cfg.rerank_limit,
        )

    raw_search = _build_search(planner)
    knowledge_search = (
        CachedKnowledgeSearch(raw_search, revision_tracker, max_entries=cfg.fast_cache_max_entries, ttl_seconds=cfg.fast_cache_ttl_seconds)
        if cfg.fast_cache_enabled else raw_search
    )
    active_chat = tool_chat_service or WorkflowChatService(
        settings=cfg, model=active_model, session_factory=sessions,
        knowledge_search=knowledge_search, fast_model=active_fast, revision_tracker=revision_tracker,
    )
    active_kb = knowledge_admin_service or KnowledgeAdminService(
        sessions, embedder, vector_store, knowledge_search, documents_root=KNOWLEDGE_DOCUMENTS_PATH,
        vectorize_batch_size=cfg.vectorize_batch_size,
        conversation_extractor=ConversationKnowledgeExtractor(active_fast, method=cfg.structured_output_method),
        conversation_batch_size=cfg.conversation_mining_batch_size, calibration_path=Path(cfg.evidence_calibration_path),
        consistency_checker=KnowledgeConsistencyChecker(_build_search(IdentityQueryUnderstanding()), active_fast, method=cfg.structured_output_method),
        on_knowledge_change=revision_tracker.bump,
    )

    async def default_rag_eval_runner(full_generation: bool) -> dict[str, object]:
        from app.evaluation import runtime as evaluation_runtime
        fn = evaluation_runtime.run_retrieval_evaluation
        kw = _evaluation_runner_kwargs(fn, {"embedder": embedder, "reranker": reranker, "vector_store": vector_store, "session_factory": sessions})
        report, _ = await fn(cfg, RAG_EVAL_CASES_PATH, RAG_EVAL_REPORT_DIR, generation_strategies=None if full_generation else DEFAULT_GENERATION_STRATEGIES, **kw)
        return report

    rag_eval_lock = asyncio.Lock()
    flywheel = Flywheel(cfg, sessions, model or create_chat_model(cfg, max_retries=0), active_kb)
    pipeline = EvaluationPipeline(
        cfg, sessions, PROJECT_ROOT, rag_eval_lock,
        **_evaluation_runner_kwargs(EvaluationPipeline, {"embedder": embedder, "reranker": reranker, "vector_store": vector_store}),
    )
    scheduled = ScheduledOperations(cfg, sessions, flywheel, pipeline)
    warmup: asyncio.Task[None] | None = None

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        nonlocal warmup
        if preload_models:
            warmup = asyncio.create_task(warm_knowledge_models(embedder, reranker))
        try:
            scheduled.start()
            if isinstance(active_chat, WorkflowChatService):
                async with AsyncExitStack() as runtime:
                    if runtime_root is not None:
                        runtime.callback(configure_context_logging(runtime_root))
                        cp_dir = runtime_root / ".runtime"
                        cp_dir.mkdir(exist_ok=True)
                        active_chat.set_checkpointer(
                            await runtime.enter_async_context(AsyncSqliteSaver.from_conn_string(str(cp_dir / "conversation-checkpoints.sqlite3")))
                        )
                    if hasattr(active_chat, "startup_check"):
                        active_chat.startup_check()
                    elif hasattr(active_chat, "_memory"):
                        active_chat._memory.startup_check()
                    try:
                        yield
                    finally:
                        await active_chat.close()
            else:
                yield
        finally:
            if warmup is not None:
                if not warmup.done():
                    warmup.cancel()
                with suppress(asyncio.CancelledError):
                    try:
                        await warmup
                    except Exception:
                        logger.debug("knowledge model warm-up ended with error during shutdown", exc_info=True)
            await scheduled.close()
            await _close_vector_store(vector_store)
            if owned_engine is not None:
                await owned_engine.dispose()

    application = FastAPI(title="PawHelp", version="0.3.0", lifespan=lifespan)
    application.add_middleware(_SecurityHeadersMiddleware)
    application.mount("/static", StaticFiles(directory=CHAT_PAGE_PATH.parent), name="static")
    for key, val in {
        "settings": cfg, "model": active_model, "fast_model": active_fast, "engine": owned_engine,
        "session_factory": sessions, "embedder": embedder, "reranker": reranker, "vector_store": vector_store,
        "tool_chat_service": active_chat, "knowledge_admin_service": active_kb, "flywheel": flywheel, "evaluation_pipeline": pipeline,
    }.items():
        setattr(application.state, key, val)

    topic_kw = {"settings": cfg} if "settings" in inspect.signature(topic_router).parameters else {}
    for sub in (
        operations_router(cfg, sessions, flywheel, pipeline),
        topic_router(sessions, PROJECT_ROOT, **topic_kw),
        create_api_router(cfg, active_model, sessions, active_chat, active_kb),
        page_router(runtime_root=runtime_root),
        evaluation_router(sessions, pipeline, rag_eval_lock, rag_eval_runner or default_rag_eval_runner, settings=cfg, runtime_root=runtime_root),
    ):
        application.include_router(sub)

    @application.get("/health")
    async def health() -> dict[str, str]:
        if warmup is None:
            return {"status": "ok"}
        if not warmup.done():
            return {"status": "ok", "knowledge_models": "loading"}
        return {"status": "ok", "knowledge_models": "failed" if warmup.cancelled() or warmup.exception() is not None else "ready"}

    @application.head("/health", include_in_schema=False)
    async def health_head() -> Response:
        return Response(status_code=200)

    return application

class LazyASGIApp:
    def __init__(self, factory: Callable[[], FastAPI]) -> None:
        self._factory, self._instance, self._lock = factory, None, threading.Lock()

    @property
    def is_initialized(self) -> bool:
        return self._instance is not None

    def _resolve(self) -> FastAPI:
        if self._instance is None:
            with self._lock:
                if self._instance is None:
                    self._instance = self._factory()
        return self._instance

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._resolve()(scope, receive, send)

    def __getattr__(self, name: str) -> object:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self._resolve(), name)

app = LazyASGIApp(lambda: create_app(preload_models=True, runtime_root=PROJECT_ROOT))
