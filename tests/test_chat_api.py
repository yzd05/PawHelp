from contextlib import asynccontextmanager
from dataclasses import replace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
import pytest
from sqlalchemy.exc import OperationalError

from app.api import create_api_router
from app.chat import ChatEvent
from app.main import create_app
from app.repositories.conversations import ConversationNotFound, ConversationRepository
from app.repositories.orders import OrderNotFound
from tests.fakes import FakeCombinedModel
from tests.workflow_fakes import InMemoryWorkflow, KeywordModel, LabelledSearch, parse_sse, turn, wf_settings

USER_ID = "00000000-0000-0000-0000-000000000001"

class FakeToolChatService:
    def __init__(self, events=(), *, prepare_error: Exception | None = None) -> None:
        self.events, self.prepare_error, self.requests = tuple(events), prepare_error, []

    async def prepare_turn(self, request):
        self.requests.append(request)
        if self.prepare_error is not None:
            raise self.prepare_error
        return object()

    async def stream_turn(self, turn):
        for event in self.events:
            yield event

@asynccontextmanager
async def _owned_session():
    yield object()

async def _async_val(val):
    return val

def _post(service: FakeToolChatService, body: object):
    def _unused():
        raise AssertionError("the injected service owns this test boundary")
    app = create_app(settings=wf_settings(), model=FakeCombinedModel(), session_factory=_unused, tool_chat_service=service)
    with TestClient(app) as client:
        return client.post("/v1/chat/stream", json=body)

def _router_client(model, service):
    app = FastAPI()
    app.include_router(create_api_router(wf_settings(), model, _owned_session, service, None))
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")

def _sse_events(response):
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream") and response.headers["cache-control"] == "no-cache"
    return parse_sse(response.text)

@pytest.mark.parametrize("cid", [None, 42])
def test_chat_turn_accepts_new_and_existing_conversation_id(cid) -> None:
    events = [ChatEvent("conversation", {"conversation_id": 42})]
    if cid is None:
        events += [ChatEvent("token", {"content": "您好"}), ChatEvent("done", {"content": "您好", "conversation_id": 42, "message_id": 7, "input_tokens_estimate": 12, "trimmed_messages": 0, "tool_trace": []})]
    service = FakeToolChatService(events)
    resp = _post(service, {"user_id": USER_ID, "message": "你好" if cid is None else "继续说", **({"conversation_id": cid} if cid else {})})
    assert resp.status_code == 200 and parse_sse(resp.text)[0] == ("conversation", {"conversation_id": 42}) and service.requests[0].conversation_id == cid

def test_chat_stream_maps_not_found_and_db_errors_safely() -> None:
    r404 = _post(FakeToolChatService(prepare_error=ConversationNotFound(42)), {"user_id": USER_ID, "conversation_id": 42, "message": "继续说"})
    assert r404.status_code == 404 and r404.json()["detail"]["code"] == "conversation_not_found"
    err = OperationalError("SELECT password FROM private_table", {}, RuntimeError("database credential=secret"))
    r503 = _post(FakeToolChatService(prepare_error=err), {"user_id": USER_ID, "message": "你好"})
    assert r503.status_code == 503 and "secret" not in r503.text

async def test_missing_order_card_reaches_browser_and_click_resumes_workflow(monkeypatch):
    model, search = KeywordModel(), LabelledSearch()
    service = InMemoryWorkflow(model, search)
    monkeypatch.setattr(service, "prepare_turn", lambda req: _async_val(replace(turn(req.message), user_id=str(req.user_id))))
    monkeypatch.setattr(ConversationRepository, "get_owned", lambda self, cid, uid: _async_val(object()) if (cid == 1 and uid == USER_ID) else (_ for _ in ()).throw(AssertionError()))
    async with _router_client(model, service) as client:
        initial = _sse_events(await client.post("/v1/chat/stream", json={"user_id": USER_ID, "message": "这个能退吗"}))
        assert initial[0] == ("conversation", {"conversation_id": 1}) and initial[-1][0] == "order_selection"
        sel = initial[-1][1]
        assert "演示订单" in sel["message"] and [i["order_id"] for i in sel["orders"]] == ["1001", "1002", "1003", "1004"] and model.agent_calls == 0 and await service.pending_order(USER_ID, 1) is not None
        resumed = _sse_events(await client.post("/v1/conversations/1/select-order", json={"user_id": USER_ID, "message_id": sel["message_id"], "order_id": "1001"}))
        assert resumed[-1][0] == "done" and resumed[-1][1]["content"] and [i["name"] for i in resumed[-1][1]["tool_trace"]] == ["query_order"] and model.agent_calls == 1 and search.queries and await service.pending_order(USER_ID, 1) is None

@pytest.mark.parametrize(("raised", "expected_code"), [(ValueError("no matching pending order"), "order_selection_not_pending"), (OrderNotFound("missing"), "order_not_found")])
async def test_select_order_stream_converts_race_errors_to_sse_error_events(monkeypatch, raised, expected_code):
    model = KeywordModel()
    service = InMemoryWorkflow(model, LabelledSearch())

    async def failing_resume(user_id, conversation_id, order_id, message_id):
        raise raised
        yield

    monkeypatch.setattr(ConversationRepository, "get_owned", lambda self, cid, uid: _async_val(object()))
    monkeypatch.setattr(service, "pending_order", lambda uid, cid: _async_val({"message_id": 5, "orders": [{"order_id": "1001"}]}))
    monkeypatch.setattr(service, "resume_order", failing_resume)
    async with _router_client(model, service) as client:
        parsed = _sse_events(await client.post("/v1/conversations/1/select-order", json={"user_id": USER_ID, "message_id": 5, "order_id": "1001"}))
    assert parsed == [("error", {"code": expected_code, "message": parsed[0][1]["message"]})] and parsed[0][1]["message"]
