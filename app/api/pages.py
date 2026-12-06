import asyncio
from collections.abc import Awaitable, Callable
import json
from pathlib import Path
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from app.api.auth import local_page_request

STATIC_DIR = Path(__file__).resolve().parents[1] / "static"
CHAT_PAGE_PATH, KNOWLEDGE_PAGE_PATH, RAG_EVAL_PAGE_PATH = STATIC_DIR / "index.html", STATIC_DIR / "kb.html", STATIC_DIR / "rag-eval.html"
ALLOWED_MIGRATION_TARGETS = frozenset({"pawhelp.userId", "pawhelp.conversationId", "pawhelp.messageFeedback.server"})
ALLOWED_MIGRATION_KINDS = frozenset({"uuid", "positive_integer", "json_object"})
NO_MIGRATION_POLICY: dict[str, object] = {"needed": False, "id": None, "rules": []}
_NO_STORE = {"Cache-Control": "no-store"}
_HTML_ROUTES: tuple[tuple[str, str, Callable[[], Path]], ...] = (
    ("/", "chat_page", lambda: CHAT_PAGE_PATH),
    ("/kb", "knowledge_page", lambda: KNOWLEDGE_PAGE_PATH),
    ("/rag-eval", "rag_eval_page", lambda: RAG_EVAL_PAGE_PATH),
    ("/review", "review_page", lambda: CHAT_PAGE_PATH.parent / "review.html"),
    ("/observability", "observability_page", lambda: CHAT_PAGE_PATH.parent / "observability.html"),
)

def _read_migration_policy(path: Path) -> dict[str, object]:
    if path.stat().st_size > 4096:
        raise ValueError("policy too large")
    data = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict) or not isinstance(data.get("id"), str)
        or not isinstance(data.get("rules"), list) or len(data["rules"]) > 3
        or any(
            not isinstance(r, dict) or r.get("target") not in ALLOWED_MIGRATION_TARGETS
            or not isinstance(r.get("source"), str) or r.get("kind") not in ALLOWED_MIGRATION_KINDS
            for r in data["rules"]
        )
    ):
        raise ValueError("invalid migration policy")
    return {"needed": bool(data["rules"]), "id": data["id"], "rules": data["rules"]}

def _make_html_handler(resolve: Callable[[], Path]) -> Callable[[], Awaitable[FileResponse]]:
    async def serve() -> FileResponse:
        return FileResponse(resolve(), media_type="text/html", headers=_NO_STORE)
    return serve

def page_router(runtime_root: Path | None = None) -> APIRouter:
    router = APIRouter()
    base_root = runtime_root if runtime_root is not None else STATIC_DIR.parents[1]

    @router.get("/v1/client-storage-migration", include_in_schema=False)
    async def client_storage_migration(request: Request) -> JSONResponse:
        path = base_root / ".runtime" / "client-storage-migration.json"
        if not await asyncio.to_thread(path.exists):
            return JSONResponse(NO_MIGRATION_POLICY, headers=_NO_STORE)
        if not local_page_request(request):
            raise HTTPException(403, "本地会话迁移仅支持本机同源访问")
        try:
            data = await asyncio.to_thread(_read_migration_policy, path)
        except FileNotFoundError:
            data = NO_MIGRATION_POLICY
        except (OSError, UnicodeError, ValueError):
            raise HTTPException(503, "本地会话迁移配置无效，请联系维护人员") from None
        return JSONResponse(data, headers=_NO_STORE)

    @router.get("/admin", include_in_schema=False)
    async def admin_home() -> RedirectResponse:
        return RedirectResponse("/review", status_code=307)

    for route, name, resolve in _HTML_ROUTES:
        router.get(route, include_in_schema=False, response_class=FileResponse, name=name)(_make_html_handler(resolve))
    return router
