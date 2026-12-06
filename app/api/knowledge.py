import asyncio
from typing import Annotated
from fastapi import APIRouter, Depends, Header, Query, Request
from pydantic import PositiveInt
from sqlalchemy.exc import SQLAlchemyError
from app.api.auth import authorize, bind_admin_settings, error_route_class, has_admin_credentials
from app.schemas import (
    KnowledgeChunkPage, KnowledgeChunkView, KnowledgeCitationView, KnowledgeDeleteResult, KnowledgeDraftView,
    KnowledgeMaterial, KnowledgeMiningRequest, KnowledgeMiningResult, KnowledgeMiningStats, KnowledgeOverview,
    KnowledgePreviewRequest, KnowledgeSearchMatch, KnowledgeSearchRequest, KnowledgeSearchResult, KnowledgeSyncResult,
    KnowledgeVectorizeResult, ManualKnowledgeRequest, MarkdownKnowledgeIngestResult,
    MarkdownKnowledgePreviewResult, MarkdownKnowledgeRequest, VectorizeStatus,
)
from app.services.knowledge_admin import (
    KnowledgeAdminService, KnowledgeCheckUnavailable, KnowledgeChunkNotFound,
    KnowledgeConflictError, KnowledgeDuplicateError, KnowledgeMaterialNotFound,
)

SAFE_KNOWLEDGE_ERROR = {"code": "knowledge_unavailable", "message": "知识库服务暂时不可用，请稍后重试"}
_KNOWLEDGE_ERRORS = (
    (KnowledgeMaterialNotFound, 404, {"code": "knowledge_material_not_found"}),
    (KnowledgeChunkNotFound, 404, {"code": "knowledge_not_found"}),
    (KnowledgeDuplicateError, 409, lambda e: {"code": "knowledge_duplicate", "message": str(e)}),
    (KnowledgeConflictError, 409, lambda e: {"code": "knowledge_conflict", "message": str(e)}),
    (KnowledgeCheckUnavailable, 503, lambda e: {"code": "knowledge_check_unavailable", "message": str(e)}),
)
_CatchAllRoute = error_route_class(_KNOWLEDGE_ERRORS, fallback_detail=SAFE_KNOWLEDGE_ERROR)
_DbOnlyRoute = error_route_class((*_KNOWLEDGE_ERRORS, (SQLAlchemyError, 503, SAFE_KNOWLEDGE_ERROR)))

def knowledge_router(knowledge_admin_service: KnowledgeAdminService, settings: object | None = None) -> APIRouter:
    bind = Depends(bind_admin_settings(settings))
    router = APIRouter(tags=["knowledge"], dependencies=[bind], route_class=_CatchAllRoute)
    admin = APIRouter(tags=["knowledge"], dependencies=[bind, Depends(authorize)], route_class=_CatchAllRoute)
    admin_db = APIRouter(tags=["knowledge"], dependencies=[bind, Depends(authorize)], route_class=_DbOnlyRoute)
    svc = knowledge_admin_service

    @admin_db.get("/v1/knowledge/materials", response_model=list[KnowledgeMaterial])
    async def knowledge_materials() -> list[KnowledgeMaterial]:
        return await asyncio.to_thread(svc.list_materials)
    @admin_db.get("/v1/knowledge/overview", response_model=KnowledgeOverview)
    async def knowledge_overview() -> KnowledgeOverview:
        return await svc.overview()
    @admin_db.post("/v1/knowledge/preview", response_model=list[KnowledgeDraftView])
    async def preview_knowledge(request: KnowledgePreviewRequest) -> list[KnowledgeDraftView]:
        return [KnowledgeDraftView.model_validate(r) for r in await asyncio.to_thread(svc.preview, request.path)]
    @admin.post("/v1/knowledge/preview-markdown", response_model=MarkdownKnowledgePreviewResult)
    async def preview_markdown(request: MarkdownKnowledgeRequest) -> MarkdownKnowledgePreviewResult:
        return await svc.preview_markdown(request)
    @admin.post("/v1/knowledge/ingest-markdown", response_model=MarkdownKnowledgeIngestResult)
    async def ingest_markdown(request: MarkdownKnowledgeRequest) -> MarkdownKnowledgeIngestResult:
        return await svc.ingest_markdown(request)
    @admin_db.get("/v1/knowledge/mining/stats", response_model=KnowledgeMiningStats)
    async def knowledge_mining_stats() -> KnowledgeMiningStats:
        return await svc.mining_stats()
    @admin.post("/v1/knowledge/mining/run", response_model=KnowledgeMiningResult)
    async def run_knowledge_mining(request: KnowledgeMiningRequest) -> KnowledgeMiningResult:
        return await svc.mine_conversations(vectorize_after=request.vectorize_after)

    @admin_db.get("/v1/knowledge/chunks", response_model=KnowledgeChunkPage)
    async def knowledge_chunks(
        status: VectorizeStatus | None = None, page: Annotated[int, Query(ge=1)] = 1, page_size: Annotated[int, Query(ge=1, le=100)] = 10
    ) -> KnowledgeChunkPage:
        rows, counts = await svc.list_chunks(status=status, page=page, page_size=page_size)
        all_total = sum(c for k, c in counts.items() if k != "deleting")
        total = all_total if status is None else counts.get(status, 0)
        return KnowledgeChunkPage(
            items=[KnowledgeChunkView.model_validate(r) for r in rows], page=page, page_size=page_size,
            total=total, total_pages=max(1, (total + page_size - 1) // page_size), all_total=all_total,
            pending_total=counts.get("pending", 0), done_total=counts.get("done", 0), failed_total=counts.get("failed", 0),
        )

    @router.get("/v1/knowledge/chunks/{chunk_id}", response_model=KnowledgeChunkView | KnowledgeCitationView)
    async def knowledge_chunk(
        chunk_id: PositiveInt, request: Request, x_admin_token: Annotated[str | None, Header()] = None
    ) -> KnowledgeChunkView | KnowledgeCitationView:
        is_admin = has_admin_credentials(request, x_admin_token)
        if is_admin:
            authorize(request, x_admin_token)
        return (KnowledgeChunkView if is_admin else KnowledgeCitationView).model_validate(await svc.get_chunk(int(chunk_id)))

    @admin_db.post("/v1/knowledge/chunks", response_model=KnowledgeChunkView, status_code=201)
    async def create_knowledge(request: ManualKnowledgeRequest) -> KnowledgeChunkView:
        return KnowledgeChunkView.model_validate(await svc.create_manual(request))
    @admin.put("/v1/knowledge/chunks/{chunk_id}", response_model=KnowledgeChunkView)
    async def update_knowledge(chunk_id: PositiveInt, request: ManualKnowledgeRequest) -> KnowledgeChunkView:
        return KnowledgeChunkView.model_validate(await svc.update_chunk(int(chunk_id), request))
    @admin.delete("/v1/knowledge/chunks/{chunk_id}", response_model=KnowledgeDeleteResult)
    async def delete_knowledge(chunk_id: PositiveInt) -> KnowledgeDeleteResult:
        await svc.delete_chunk(int(chunk_id))
        return KnowledgeDeleteResult(deleted=int(chunk_id))
    @admin.post("/v1/knowledge/sync-materials", response_model=KnowledgeSyncResult)
    async def sync_knowledge_materials() -> KnowledgeSyncResult:
        return await svc.sync_materials()
    @admin.post("/v1/knowledge/vectorize-pending", response_model=KnowledgeVectorizeResult)
    async def vectorize_pending_knowledge() -> KnowledgeVectorizeResult:
        return KnowledgeVectorizeResult(vectorized=await svc.vectorize_pending())

    @admin.post("/v1/knowledge/search", response_model=KnowledgeSearchResult)
    async def search_knowledge(request: KnowledgeSearchRequest) -> KnowledgeSearchResult:
        res = await svc.search(
            request.query, strategy=request.strategy, limit=request.top_k,
            categories=request.categories, content_types=list(request.content_types),
        )
        return KnowledgeSearchResult(
            matches=[KnowledgeSearchMatch(**KnowledgeChunkView.model_validate(m.chunk).model_dump(), score=m.score) for m in res.matches],
            strategy=res.strategy.value, confident=res.confident,
            normalized_query=res.query_plan.normalized_query, synonyms=list(res.query_plan.synonyms),
        )

    router.include_router(admin_db)
    router.include_router(admin)
    return router
