import os
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse
import httpx
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.api.auth import authorize, authorize_private_read, bind_admin_settings
from app.topics.data import redact
from app.topics.pool import TopicPool
from app.topics.reports import acceptance_reports
from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES, TOPICS

DEFAULT_TOPIC_SERVICE_URL = "http://127.0.0.1:8110"

def topic_router(sessions: async_sessionmaker[AsyncSession] | None, root: Path, settings: object | None = None) -> APIRouter:
    router, pool, page = APIRouter(), TopicPool(sessions), root / "app" / "static" / "topics.html"
    admin = APIRouter(dependencies=[Depends(bind_admin_settings(settings)), Depends(authorize)])

    def _active_settings(request: Request) -> object | None:
        if (found := settings or getattr(request.state, "admin_settings", None) or getattr(getattr(getattr(request, "app", None), "state", None), "settings", None)) is not None:
            return found
        try:
            from app.config import get_settings
            return get_settings()
        except Exception:
            return None

    async def console() -> FileResponse:
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    for path in ("/topics", "/topics/questions", "/acceptance", "/acceptance/eval", "/acceptance/data", "/acceptance/errors"):
        router.add_api_route(path, console, methods=["GET"], include_in_schema=False)

    @admin.get("/api/topics/distribution")
    async def distribution() -> dict[str, Any]:
        try:
            result = await pool.distribution()
        except SQLAlchemyError as exc:
            raise HTTPException(503, detail="主题数据暂不可用，请维护人员检查数据库连接与迁移状态") from exc
        result.update(taxonomy_hash=TAXONOMY_HASH, taxonomy=[{"label": t.name, "boundary": t.boundary} for t in TOPICS])
        return result

    @admin.get("/api/topics/questions", dependencies=[Depends(authorize_private_read)])
    async def questions(
        label: str, page: int = Query(1, ge=1), size: int = Query(10, ge=1, le=100), q: str = Query("", max_length=200),
        source: Literal["all", "retrieval_low_conf", "self_check", "user_feedback"] = "all",
        review_status: Literal["all", "待审", "通过", "驳回", "unmerged"] = "all",
    ) -> dict[str, Any]:
        if label not in TOPIC_NAMES:
            raise HTTPException(400, detail="未知主题类目")
        try:
            rows = await pool.questions()
        except SQLAlchemyError as exc:
            raise HTTPException(503, detail="主题表或数据库未就绪") from exc
        needle = redact(q.strip()).casefold()
        selected = [
            r for r in rows
            if r["labels"] and label in r["labels"]
            and (not needle or needle in redact(r["normalized_question"] or "").casefold() or needle in redact(r["raw_question"]).casefold())
            and (source == "all" or r["source"] == source)
            and (review_status == "all" or (r["review_status"] is None if review_status == "unmerged" else r["review_status"] == review_status))
        ]
        items = [{"question_id": r["id"], "text": redact(r["normalized_question"] or r["raw_question"]), "raw_text": redact(r["raw_question"]), "normalized": bool(r["normalized_question"]), "source": r["source"], "labels": r["labels"], "occurrence_count": r["occurrence_count"], "review_status": r["review_status"], "classified_at": r["classified_at"].isoformat() + "Z"} for r in selected[(page - 1) * size : page * size]]
        return {"label": label, "total": len(selected), "page": page, "size": size, "pages": (len(selected) + size - 1) // size, "items": items}

    @admin.get("/api/acceptance/reports")
    def reports() -> dict[str, Any]:
        return acceptance_reports(root)

    @admin.get("/api/acceptance/service")
    async def service(request: Request) -> dict[str, Any]:
        url = str(getattr(_active_settings(request), "topic_service_url", None) or os.getenv("TOPIC_SERVICE_URL", DEFAULT_TOPIC_SERVICE_URL)).rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=2, trust_env=False) as client:
                response = await client.get(f"{url}/healthz")
                response.raise_for_status()
                data = response.json()
            return {"online": data.get("status") == "ok" and data.get("taxonomy_hash") == TAXONOMY_HASH, "status": data.get("status"), "model_version": data.get("model_version"), "taxonomy_hash": data.get("taxonomy_hash")}
        except (httpx.HTTPError, ValueError, AttributeError):
            return {"online": False, "status": "unavailable"}

    router.include_router(admin)
    return router
