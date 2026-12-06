from collections.abc import Iterable
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, ToolMessage
import pytest
from sqlalchemy.exc import OperationalError
from app.database.models import Conversation, Message
from app.main import create_app
from app.schemas import ChatRequest
from app.services.history import to_langchain_messages, to_public_messages
from tests.fakes import AsyncCtx, FakeCombinedModel, no_admin_settings

OWNER_ID, OTHER_USER_ID, CONVERSATION_ID = "00000000-0000-0000-0000-000000000001", "00000000-0000-0000-0000-000000000002", 3


def _row(row_id: int, role: str, content: str, *, tool_calls=None, tool_call_id=None, suggested_actions=None, source_refs=None) -> Message:
    row = Message(id=row_id, conversation_id=CONVERSATION_ID, role=role, content=content, tool_calls=tool_calls, tool_call_id=tool_call_id)
    if suggested_actions is not None:
        row.suggested_actions = suggested_actions
    if source_refs is not None:
        row.source_refs = source_refs
    return row


class _FakeHistorySession(AsyncCtx):
    def __init__(self, conversation: Conversation | None, messages: Iterable[Message] = (), *, error: Exception | None = None) -> None:
        self.conversation, self.messages, self.error, self.scalar_reads = conversation, tuple(messages), error, 0

    async def get(self, model: object, identity: object) -> Conversation | None:
        if self.error is not None:
            raise self.error
        return self.conversation if self.conversation is not None and self.conversation.id == identity else None

    async def scalars(self, statement: object) -> tuple[Message, ...]:
        self.scalar_reads += 1
        return self.messages


class _Factory:
    def __init__(self, session: _FakeHistorySession) -> None:
        self.session, self.calls = session, 0

    def __call__(self) -> _FakeHistorySession:
        self.calls += 1
        return self.session


def _history_client(factory: _Factory) -> TestClient:
    return TestClient(create_app(settings=no_admin_settings(), model=FakeCombinedModel(), session_factory=factory, tool_chat_service=object()))


def test_langchain_reconstruction_chat_request_and_public_history_redaction() -> None:
    req = ChatRequest(user_id=OWNER_ID, message="  订单 1001 到哪了  ")
    assert req.message == "订单 1001 到哪了" and req.conversation_id is None
    lc = to_langchain_messages([_row(1, "assistant", "", tool_calls=[{"id": "call-1", "name": "query_logistics", "args": {"order_id": "1001"}}]), _row(2, "tool", '{"location": "Shanghai"}', tool_call_id="call-1")])
    assert isinstance(lc[0], AIMessage) and lc[0].tool_calls[0]["id"] == "call-1" and isinstance(lc[1], ToolMessage) and lc[1].tool_call_id == "call-1"

    multi = to_public_messages([
        _row(1, "user", "先查订单 1001，再查物流"),
        _row(2, "assistant", "", tool_calls=[{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}]), _row(3, "tool", '{"status":"shipped"}', tool_call_id="c1"),
        _row(4, "assistant", "", tool_calls=[{"id": "c2", "name": "query_logistics", "args": {"order_id": "1001"}}]), _row(5, "tool", '{"location":"配送中心"}', tool_call_id="c2"),
        _row(6, "assistant", "", tool_calls=[{"id": "c3", "name": "query_order", "args": {"order_id": "1001"}}]), _row(7, "tool", '{"status":"delivered"}', tool_call_id="c3"),
        _row(8, "assistant", "订单和物流均已查询。"),
    ], {"query_order": "查询订单", "query_logistics": "查询物流"})
    assert [i.label for i in multi[-1].tool_trace] == ["查询订单", "查询物流", "查询订单"] and [i.status for i in multi[-1].tool_trace] == ["succeeded"] * 3
    assert all(secret not in str(multi) for secret in ("shipped", "配送中心", "delivered"))

    hydrated = to_public_messages([_row(1, "user", "如何退货"), _row(2, "assistant", "可在签收后七天内申请[1]。", suggested_actions=["转人工", "建工单"], source_refs=[{"number": 1, "chunk_id": 41, "category": "退款退货", "section_path": "退货政策"}])], {})
    assert hydrated[-1].suggested_actions == ["转人工", "建工单"] and hydrated[-1].sources[0].chunk_id == 41

    unknown = to_public_messages([_row(1, "user", "问题"), _row(2, "assistant", "", tool_calls=[{"id": "cu", "name": "admin_export", "args": {}}]), _row(3, "tool", "private export", tool_call_id="cu"), _row(4, "assistant", "我无法处理该请求。")], {"query_logistics": "查询物流"})
    assert unknown[-1].tool_trace == []

    faq = to_public_messages([_row(1, "user", "邮费是多少"), _row(2, "assistant", "", tool_calls=[{"id": "cf", "name": "query_faq", "args": {}}]), _row(3, "tool", '{"matches":[{"citation":1,"chunk_id":7,"category":"配送服务","section_path":"配送 / 费用","answer":"private evidence"}]}', tool_call_id="cf"), _row(4, "assistant", "请参考配送费用说明 [1]。")], {"query_faq": "查询常见问题"})
    assert [s.model_dump() for s in faq[-1].sources] == [{"number": 1, "chunk_id": 7, "category": "配送服务", "section_path": "配送 / 费用"}] and "private evidence" not in str(faq)

    interrupted = to_public_messages([_row(1, "user", "查订单"), _row(2, "assistant", "", tool_calls=[{"id": "c1", "name": "query_logistics", "args": {}}]), _row(3, "tool", "private logistics result", tool_call_id="c1"), _row(4, "user", "换个问题"), _row(5, "assistant", "当然，请问。")], {"query_logistics": "查询物流"})
    assert [(m.role, m.content) for m in interrupted] == [("user", "查订单"), ("user", "换个问题"), ("assistant", "当然，请问。")] and interrupted[-1].tool_trace == []


def test_history_api_returns_safe_rows_and_handles_404_and_503() -> None:
    conv = Conversation(id=CONVERSATION_ID, user_id=OWNER_ID, status="进行中")
    factory = _Factory(_FakeHistorySession(conv, [
        _row(1, "user", "订单到哪了"), _row(2, "assistant", "", tool_calls=[{"id": "call-1", "name": "query_logistics", "args": {"order_id": "private-1001"}}]),
        _row(3, "tool", '{"internal_location":"warehouse-secret"}', tool_call_id="call-1"), _row(4, "assistant", "包裹正在配送中。"),
    ]))
    with _history_client(factory) as client:
        ok = client.get(f"/v1/conversations/{CONVERSATION_ID}/messages", headers={"X-Demo-User-Id": OWNER_ID})
    assert ok.status_code == 200 and factory.session.scalar_reads == 1 and "private-1001" not in ok.text and "warehouse-secret" not in ok.text
    assert ok.json() == [
        {"id": 1, "role": "user", "content": "订单到哪了", "tool_trace": [], "sources": [], "suggested_actions": [], "related_order_id": None, "feedback": None},
        {"id": 4, "role": "assistant", "content": "包裹正在配送中。", "tool_trace": [{"tool_call_id": "call-1", "name": "query_logistics", "label": "查询物流", "status": "succeeded", "source": "builtin", "mcp_server": None}], "sources": [], "suggested_actions": [], "related_order_id": None, "feedback": None},
    ]

    with _history_client(_Factory(_FakeHistorySession(conv))) as c1, _history_client(_Factory(_FakeHistorySession(None))) as c2:
        wrong = c1.get(f"/v1/conversations/{CONVERSATION_ID}/messages", headers={"X-Demo-User-Id": OTHER_USER_ID})
        missing = c2.get("/v1/conversations/4/messages", headers={"X-Demo-User-Id": OWNER_ID})
    assert wrong.status_code == missing.status_code == 404 and str(CONVERSATION_ID) not in wrong.text
    assert wrong.json() == missing.json() == {"detail": {"code": "conversation_not_found", "message": "会话不存在"}}

    err = OperationalError("SELECT password FROM private_table", {}, RuntimeError("database credential=secret"))
    with _history_client(_Factory(_FakeHistorySession(None, error=err))) as client:
        fail = client.get(f"/v1/conversations/{CONVERSATION_ID}/messages", headers={"X-Demo-User-Id": OWNER_ID})
    assert fail.status_code == 503 and "private_table" not in fail.text and "credential" not in fail.text
    assert fail.json() == {"detail": {"code": "persistence_unavailable", "message": "消息服务暂时不可用，请稍后重试"}}


@pytest.mark.parametrize("path,headers", [(f"/v1/conversations/{CONVERSATION_ID}/messages", {}), (f"/v1/conversations/{CONVERSATION_ID}/messages", {"X-Demo-User-Id": "not-a-uuid"}), ("/v1/conversations/not-a-uuid/messages", {"X-Demo-User-Id": OWNER_ID})])
def test_history_api_rejects_invalid_headers_and_path(path: str, headers: dict[str, str]) -> None:
    factory = _Factory(_FakeHistorySession(None))
    with _history_client(factory) as client:
        assert client.get(path, headers=headers).status_code == 422
    assert factory.calls == 0
