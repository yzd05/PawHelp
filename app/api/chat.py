from collections.abc import AsyncGenerator, AsyncIterable
import json
from random import Random
from typing import Annotated, Any
from uuid import UUID
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import PositiveInt
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from app.api.auth import authorize, bind_admin_settings, error_route_class
from app.api.rate_limit import ChatRateLimiter
from app.config import Settings
from app.context import ContextBudgetExceeded
from app.database.models import Message
from app.extraction import AfterSalesExtractor, StructuredOutputError
from app.repositories.conversations import ConversationNotFound, ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.orders import OrderNotFound, OrderRepository, utc_text
from app.repositories.refunds import RefundRequestConflict, RefundRequestRepository
from app.schemas import (
    AfterSalesExtraction, ChatRequest, ExtractionRequest, OrderSelectionRequest,
    PublicMessage, RefundRequestAction, TicketActionRequest, TicketConfirmationRequest,
)
from app.services.history import to_public_messages
from app.services.knowledge_admin import KnowledgeAdminService
from app.services.orders import OrderData
from app.services.tool_chat import ToolAwareChatService
from app.sse import SSE_HEADERS, encode_sse
from app.tools.business import ToolRuntime, build_business_tools
from app.tools.executor import ToolExecutionFailed, ToolExecutor
from app.tools.registry import ToolRegistry
from app.workflow.graph import PendingWorkflowAction, WorkflowChatService

SAFE_DB_ERROR = {"code": "persistence_unavailable", "message": "消息服务暂时不可用，请稍后重试"}
SAFE_NOT_FOUND = {"code": "conversation_not_found", "message": "会话不存在"}
_TICKET_FAIL = {"code": "ticket_creation_failed", "message": "工单暂时无法创建，请稍后重试"}
DemoUserId = Annotated[UUID, Header(alias="X-Demo-User-Id")]

_ChatRoute = error_route_class((
    (ConversationNotFound, 404, SAFE_NOT_FOUND),
    (OrderNotFound, 404, {"code": "order_not_found", "message": "没有找到您的这笔订单"}),
    (RefundRequestConflict, 409, {"code": "refund_request_already_submitted", "message": "该消息对应的退款申请已提交，请勿修改原因或说明重复提交"}),
    (PendingWorkflowAction, 409, {"code": "ticket_confirmation_pending", "message": "请先确认或取消当前工单预览"}),
    (ContextBudgetExceeded, 422, {"code": "context_budget_exceeded"}),
    (StructuredOutputError, 502, {"code": "structured_output_error", "message": "售后信息暂时无法解析，请稍后重试"}),
    (ToolExecutionFailed, 503, _TICKET_FAIL),
    (SQLAlchemyError, 503, SAFE_DB_ERROR),
))

def _sse_stream(events: AsyncIterable[Any], error_map: tuple[tuple[type[Exception], dict[str, str]], ...] = ()) -> StreamingResponse:
    async def event_bytes() -> AsyncGenerator[bytes, None]:
        try:
            async for event in events:
                yield encode_sse(event.name, event.data)
        except Exception as error:
            for exc_type, payload in error_map:
                if isinstance(error, exc_type):
                    yield encode_sse("error", payload)
                    return
            raise
    return StreamingResponse(event_bytes(), media_type="text/event-stream", headers=SSE_HEADERS)

async def _append_confirmation_once(
    session: AsyncSession, conversation_id: int, prefix: str, content: str, *, related_order_id: str | None = None
) -> None:
    if await session.scalar(
        select(Message.id).where(Message.conversation_id == conversation_id, Message.role == "assistant", Message.content.like(f"{prefix}%")).limit(1)
    ) is None:
        await MessageRepository(session).add_assistant(conversation_id, content, related_order_id=related_order_id)

def chat_router(
    settings: Settings, model: object, session_factory: async_sessionmaker[AsyncSession],
    tool_chat_service: ToolAwareChatService, knowledge_admin_service: KnowledgeAdminService,
) -> APIRouter:
    router = APIRouter(tags=["conversations"], route_class=_ChatRoute)
    rate_limiter = ChatRateLimiter(
        per_minute=getattr(settings, "chat_rate_limit_per_minute", 0),
        per_day=getattr(settings, "chat_rate_limit_per_day", 0),
        global_daily_limit=getattr(settings, "chat_global_daily_limit", 0),
        trust_proxy_headers=getattr(settings, "chat_trust_proxy_headers", False),
    )
    extractor = AfterSalesExtractor(model, method=settings.structured_output_method)

    async def _require_owned(conversation_id: int, user_id: UUID) -> None:
        async with session_factory() as session:
            await ConversationRepository(session).get_owned(conversation_id, str(user_id))

    def _workflow_or_409(code: str) -> WorkflowChatService:
        if not isinstance(tool_chat_service, WorkflowChatService):
            raise HTTPException(409, {"code": code})
        return tool_chat_service

    async def _require_offered(
        session: AsyncSession, conversation_id: int, user_id: UUID, message_id: int, action: str,
        *, order_id: str | None = None, detail: dict[str, str],
    ) -> Message:
        await ConversationRepository(session).get_owned(conversation_id, str(user_id))
        msg = await session.scalar(select(Message).where(Message.id == message_id, Message.conversation_id == conversation_id, Message.role == "assistant"))
        if msg is None or action not in (msg.suggested_actions or []) or (order_id is not None and msg.related_order_id != order_id):
            raise HTTPException(403, detail)
        return msg

    @router.post("/v1/after-sales/extract", response_model=AfterSalesExtraction, dependencies=[Depends(bind_admin_settings(settings)), Depends(authorize)])
    async def extract_after_sales(request: ExtractionRequest) -> AfterSalesExtraction:
        return await extractor.extract(request.description)

    @router.post("/v1/chat/stream")
    async def stream_chat(request: ChatRequest, http_request: Request) -> StreamingResponse:
        rate_limiter.check_and_consume(http_request)
        return _sse_stream(tool_chat_service.stream_turn(await tool_chat_service.prepare_turn(request)))

    @router.get("/api/conversations")
    async def list_conversations(user_id: DemoUserId) -> list[dict[str, object]]:
        async with session_factory() as session:
            return await ConversationRepository(session).list_owned(str(user_id))

    @router.get("/api/conversations/{conversation_id}/context-status")
    async def conversation_context_status(conversation_id: PositiveInt, user_id: DemoUserId, response: Response) -> dict[str, str]:
        await _require_owned(conversation_id, user_id)
        response.headers["Cache-Control"] = "no-store"
        running = isinstance(tool_chat_service, WorkflowChatService) and tool_chat_service.is_summarizing(conversation_id)
        return {"status": "summarizing" if running else "idle"}

    @router.get("/api/conversations/{conversation_id}/messages", response_model=list[PublicMessage])
    @router.get("/v1/conversations/{conversation_id}/messages", response_model=list[PublicMessage])
    async def conversation_messages(conversation_id: PositiveInt, user_id: DemoUserId) -> list[PublicMessage]:
        async with session_factory() as session:
            await ConversationRepository(session).get_owned(conversation_id, str(user_id))
            rows = await MessageRepository(session).list_ordered(conversation_id)
        runtime = ToolRuntime(conversation_id, session_factory, Random())
        registry = ToolRegistry(build_business_tools(runtime), runtime=runtime)
        return to_public_messages(rows, {name: registry.safe_label(name) for name in registry.names})

    @router.get("/v1/orders")
    async def owned_orders(user_id: DemoUserId) -> list[dict[str, object]]:
        return await OrderData(session_factory).list_orders(str(user_id))

    @router.get("/v1/conversations/{conversation_id}/pending-order")
    async def pending_order_selection(conversation_id: PositiveInt, user_id: DemoUserId) -> dict[str, object]:
        await _require_owned(conversation_id, user_id)
        if not isinstance(tool_chat_service, WorkflowChatService):
            return {"pending": False}
        payload = await tool_chat_service.pending_order(str(user_id), conversation_id)
        return {"pending": payload is not None, "selection": payload}

    @router.post("/v1/conversations/{conversation_id}/select-order")
    async def select_order(conversation_id: PositiveInt, request: OrderSelectionRequest, http_request: Request) -> StreamingResponse:
        await _require_owned(conversation_id, request.user_id)
        svc = _workflow_or_409("order_selection_unavailable")
        pending = await svc.pending_order(str(request.user_id), conversation_id)
        allowed = {str(i["order_id"]) for i in (pending.get("orders", []) if pending else []) if isinstance(i, dict) and "order_id" in i}
        if pending is None or pending.get("message_id") != request.message_id or request.order_id not in allowed:
            raise HTTPException(409, {"code": "order_selection_not_pending"})
        rate_limiter.check_and_consume(http_request)
        return _sse_stream(
            svc.resume_order(str(request.user_id), conversation_id, request.order_id, request.message_id),
            (
                (OrderNotFound, {"message": "没有找到您的这笔订单，请刷新重试。", "code": "order_not_found"}),
                (ValueError, {"message": "该订单选择已处理或已失效，请刷新。", "code": "order_selection_not_pending"}),
            ),
        )

    @router.post("/v1/conversations/{conversation_id}/tickets")
    async def create_explicit_ticket(conversation_id: PositiveInt, request: TicketActionRequest) -> dict[str, str]:
        async with session_factory() as session:
            await _require_offered(
                session, conversation_id, request.user_id, request.message_id, "建工单",
                detail={"code": "ticket_action_not_offered", "message": "当前消息未提供创建工单入口"},
            )
        key = f"ticket-click-{request.message_id}"
        runtime = ToolRuntime(conversation_id, session_factory, Random(), user_id=str(request.user_id), ticket_key=key)
        executor = ToolExecutor(
            ToolRegistry(build_business_tools(runtime), runtime=runtime),
            timeout_seconds=settings.tool_timeout_seconds, max_attempts=settings.tool_max_attempts,
        )
        result = await executor.execute(
            {"id": key, "name": "create_ticket", "args": {"description": request.description, "ticket_type": request.ticket_type}},
            write_requested=True, confirmed=True,
        )
        payload = json.loads(result.content)
        if not result.ok:
            raise HTTPException(503, _TICKET_FAIL)
        ticket_no, ticket_status, created_at = str(payload["ticket_no"]), str(payload["status"]), str(payload["created_at"])
        async with session_factory() as session, session.begin():
            await _append_confirmation_once(
                session, conversation_id, f"工单已创建：{ticket_no}",
                f"工单已创建：{ticket_no}（{ticket_status}），反馈类别：{request.ticket_type}。",
            )
        return {"ticket_no": ticket_no, "status": ticket_status, "created_at": created_at}

    @router.get("/v1/conversations/{conversation_id}/pending-ticket")
    async def pending_ticket(conversation_id: PositiveInt, user_id: DemoUserId) -> dict[str, Any]:
        await _require_owned(conversation_id, user_id)
        payload = await tool_chat_service.pending_ticket(str(user_id), conversation_id) if isinstance(tool_chat_service, WorkflowChatService) else None
        return {"pending": payload is not None, "confirmation": payload}

    @router.post("/v1/conversations/{conversation_id}/confirm-ticket")
    async def confirm_ticket(conversation_id: PositiveInt, request: TicketConfirmationRequest, http_request: Request) -> StreamingResponse:
        await _require_owned(conversation_id, request.user_id)
        svc = _workflow_or_409("ticket_confirmation_unavailable")
        pending = await svc.pending_ticket(str(request.user_id), conversation_id)
        if pending is None or pending.get("proposal_id") != request.proposal_id or pending.get("message_id") != request.message_id:
            raise HTTPException(409, {"code": "ticket_confirmation_not_pending"})
        return _sse_stream(
            svc.resume_ticket(str(request.user_id), conversation_id, request.proposal_id, request.message_id, request.confirmed),
            ((ValueError, {"message": "该工单预览已处理或已失效，请刷新。", "code": "ticket_confirmation_not_pending"}),),
        )

    @router.post("/v1/conversations/{conversation_id}/refund-requests")
    async def submit_refund_request(conversation_id: PositiveInt, request: RefundRequestAction) -> dict[str, str]:
        async with session_factory() as session, session.begin():
            await _require_offered(
                session, conversation_id, request.user_id, request.message_id, "申请退款", order_id=request.order_id,
                detail={"code": "refund_action_not_offered", "message": "当前消息未绑定该订单的退款申请入口"},
            )
            order = await OrderRepository(session).get_owned(str(request.user_id), request.order_id)
            if order["status"] == "pending_payment":
                raise HTTPException(409, {"code": "order_not_paid", "message": "订单尚未付款，无需申请退款"})
            row = await RefundRequestRepository(session).create_or_get(
                conversation_id=conversation_id, source_message_id=request.message_id, order_id=request.order_id,
                order_user_id=str(request.user_id), reason=request.reason, description=request.description,
            )
            await _append_confirmation_once(
                session, conversation_id, f"退款申请已提交：{row.request_no}",
                f"退款申请已提交：{row.request_no}（{row.status}），关联订单 {request.order_id}，退款原因：{request.reason}。",
                related_order_id=request.order_id,
            )
            return {"request_no": row.request_no, "status": row.status, "created_at": str(utc_text(row.created_at))}

    return router
