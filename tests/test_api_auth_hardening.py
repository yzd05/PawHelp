from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr, ValidationError
import pytest
import app.api.evaluation as evaluation_module
from app.api.operations import operations_router
from app.database.models import Conversation, Message, RefundRequest
from app.main import STRICT_CSP, create_app
from app.repositories.orders import OrderRepository
from app.repositories.refunds import RefundRequestConflict, RefundRequestRepository
from app.repositories.tickets import TicketRepository
from app.schemas import ChatRequest, ExtractionRequest, KnowledgeChunkView, ManualKnowledgeRequest, ReviewRequest
from tests.fakes import AsyncCtx, FakeCombinedModel, LOCAL_ADMIN_HEADERS, NeverCalledSessionFactory, local_admin_client, no_admin_settings

PROTECTED_ADMIN_ENDPOINTS = [
    ("GET", "/v1/knowledge/materials", None), ("GET", "/v1/knowledge/overview", None), ("POST", "/v1/knowledge/preview", {"path": "policies/refund.md"}),
    ("POST", "/v1/knowledge/preview-markdown", {"markdown": "# 标题\n\n内容"}), ("POST", "/v1/knowledge/ingest-markdown", {"markdown": "# 标题\n\n内容"}),
    ("GET", "/v1/knowledge/mining/stats", None), ("POST", "/v1/knowledge/mining/run", {"confirm_external_model_usage": True}), ("GET", "/v1/knowledge/chunks", None),
    ("POST", "/v1/knowledge/chunks", {"category": "售后", "questions": "怎么退", "answer": "七天内"}), ("PUT", "/v1/knowledge/chunks/12", {"category": "售后", "questions": "怎么退", "answer": "七天内"}),
    ("DELETE", "/v1/knowledge/chunks/12", None), ("POST", "/v1/knowledge/sync-materials", {}), ("POST", "/v1/knowledge/vectorize-pending", {}),
    ("POST", "/v1/knowledge/search", {"query": "退货"}), ("GET", "/v1/rag-eval/report", None), ("GET", "/v1/rag-eval/faith-cases", None),
    ("POST", "/v1/rag-eval/faith-cases/A01/status", {"status": "无需解决", "resolution": "误报", "expected_seen_count": 1, "expected_status": "未解决"}),
    ("POST", "/v1/rag-eval/run", {"confirm_external_model_usage": True}), ("POST", "/v1/after-sales/extract", {"description": "买错了想退货"}),
    ("GET", "/api/topics/distribution", None), ("GET", "/api/topics/questions?label=退换货", None), ("GET", "/api/acceptance/reports", None), ("GET", "/api/acceptance/service", None),
]
OPS_ENDPOINTS = [
    ("GET", "/api/review", None), ("GET", "/api/review/1", None), ("POST", "/api/review/process", None),
    ("POST", "/api/review/1/approve", {"approved_answer": "审核答案"}), ("POST", "/api/review/1/reject", None), ("POST", "/api/review/1/publish", None),
    ("GET", "/api/observability", None), ("POST", "/api/observability/evaluate", None), ("POST", "/api/observability/calibration/analyze", None),
]


def _chunk_row(chunk_id: int = 12, status: str = "done") -> SimpleNamespace:
    return SimpleNamespace(id=chunk_id, category="售后政策", questions="七天无理由退货条件是什么？", answer="签收次日起 7 天内且商品完好未拆封可申请。", section_path="售后政策 / 七天无理由", content_type="policy", is_key_clause=True, vector_id=str(chunk_id), vectorize_status=status, source_kind="markdown", source_path="policies/refund.md")


class _GuardedKnowledge:
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def get_chunk(self, chunk_id: int) -> SimpleNamespace:
        self.calls.append("get_chunk")
        return _chunk_row(chunk_id)

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **kw: (self.calls.append(name), (_ for _ in ()).throw(AssertionError(name)))[1]


@pytest.fixture
def operations(monkeypatch):
    settings = SimpleNamespace(admin_token=SecretStr(""), langfuse_base_url="http://localhost:3000", flywheel_interval_seconds=0, evaluation_interval_seconds=0, evaluation_sample_per_bucket=2, evaluation_max_model_calls=25)
    flywheel = SimpleNamespace(**{n: AsyncMock(return_value={"ok": True}) for n in ("list", "detail", "process", "review", "publish", "feedback")})
    pipeline = SimpleNamespace(history=AsyncMock(return_value=[]), run=AsyncMock(return_value={"ok": True}), last_error=None)
    monkeypatch.setattr("app.api.operations.cost_by_intent", AsyncMock(return_value={"items": []}))
    monkeypatch.setattr("app.api.operations.calibration_report", lambda *_: {"available": False})
    app = FastAPI()
    app.include_router(operations_router(settings, None, flywheel, pipeline))
    return app, settings, flywheel, pipeline


async def test_all_admin_and_paid_endpoints_enforce_unified_authorization(monkeypatch) -> None:
    knowledge, eval_calls = _GuardedKnowledge(), [0]

    async def fake_eval_runner(full_generation: bool) -> dict[str, object]:
        eval_calls[0] += 1
        return {"strategies": {}, "cases": []}

    monkeypatch.setattr(evaluation_module, "_read_rag_eval_report", lambda: {"cases": []})
    monkeypatch.setattr(evaluation_module, "report_dataset_alignment", lambda p, path: {"status": "current", "changed_cases": 0})
    monkeypatch.setenv("ADMIN_TOKEN", "env-bypass-secret")
    settings = no_admin_settings()
    model = FakeCombinedModel(structured_result={"order_id": None, "request_type": "refund", "expected_solution": "退款"})
    app = create_app(settings=settings, model=model, knowledge_admin_service=knowledge, rag_eval_runner=fake_eval_runner)

    async with AsyncClient(transport=ASGITransport(app=app, client=("192.168.1.20", 4321)), base_url="http://localhost:8000") as remote:
        for method, path, body in PROTECTED_ADMIN_ENDPOINTS:
            assert (await remote.request(method, path, json=body)).status_code == 503, f"{method} {path}"
            assert (await remote.request(method, path, headers=LOCAL_ADMIN_HEADERS, json=body)).status_code == 403, f"{method} {path}"
    assert knowledge.calls == [] and eval_calls == [0] and model.structured_runnable.seen_messages == ()

    settings.admin_token = SecretStr("lan-operator-secret")
    async with AsyncClient(transport=ASGITransport(app=app, client=("192.168.1.20", 4321)), base_url="http://192.168.1.50:8000") as remote:
        assert (await remote.post("/v1/rag-eval/run", headers={**LOCAL_ADMIN_HEADERS, "X-Admin-Token": "wrong"}, json={"confirm_external_model_usage": True})).status_code == 401
        assert (await remote.post("/v1/rag-eval/run", headers={**LOCAL_ADMIN_HEADERS, "X-Admin-Token": "lan-operator-secret"}, json={"confirm_external_model_usage": True})).status_code == 200
    assert eval_calls == [1]


@pytest.mark.parametrize("peer,base_url", [("127.0.0.1", "http://localhost:8000"), ("::1", "http://[::1]:8000"), ("127.0.0.1", "http://127.0.0.1:8000")])
async def test_local_pages_read_and_mutate_without_admin_token(operations, peer: str, base_url: str) -> None:
    app, _, flywheel, pipeline = operations
    headers = {**LOCAL_ADMIN_HEADERS, "Origin": base_url, "Sec-Fetch-Site": "same-origin"}
    async with AsyncClient(transport=ASGITransport(app=app, client=(peer, 123)), base_url=base_url) as client:
        for method, path, body in OPS_ENDPOINTS:
            assert (await client.request(method, path, headers=headers, json=body)).status_code == 200
    assert flywheel.review.await_count == 2 and pipeline.run.await_count == 1


@pytest.mark.parametrize("peer,headers", [
    ("192.168.1.10", LOCAL_ADMIN_HEADERS), ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Host": "attacker.example:8000"}),
    ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Origin": "https://attacker.example"}), ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Origin": "null"}),
    ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Origin": "http://localhost:9000"}), ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Origin": "http://127.0.0.1:8000"}),
    ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Sec-Fetch-Site": "cross-site"}), ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Sec-Fetch-Site": "same-site"}),
    ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Forwarded": "for=192.168.1.10"}), ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "X-Forwarded-For": "127.0.0.1"}),
    ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "X-Forwarded-Host": "localhost:8000"}), ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "X-Forwarded-Proto": "http"}),
    ("127.0.0.1", {**LOCAL_ADMIN_HEADERS, "Host": "localhost:invalid"}),
])
async def test_local_bypass_rejects_spoofed_cross_origin_and_proxy_requests(operations, peer: str, headers: dict[str, str]) -> None:
    app, _, flywheel, pipeline = operations
    async with AsyncClient(transport=ASGITransport(app=app, client=(peer, 123)), base_url="http://localhost:8000") as client:
        for method, path, body in OPS_ENDPOINTS:
            assert (await client.request(method, path, headers=headers, json=body)).status_code == 403
    assert all(getattr(flywheel, n).await_count == 0 for n in ("list", "detail", "process", "review", "publish")) and pipeline.run.await_count == pipeline.history.await_count == 0


async def test_operations_token_tiers_csrf_window_and_offline_calibration(operations) -> None:
    app, settings, flywheel, pipeline = operations
    async with AsyncClient(transport=ASGITransport(app=app, client=("192.168.1.10", 123)), base_url="http://localhost:8000") as remote:
        assert (await remote.post("/api/review/process")).status_code == 503
        settings.admin_token = SecretStr("test-only-admin")
        assert (await remote.post("/api/review/process")).status_code == 401
        assert (await remote.post("/api/review/process", headers={"X-Admin-Token": "wrong"})).status_code == 401
        assert (await remote.post("/api/review/process", headers={"X-Admin-Token": "test-only-admin"})).status_code == 200
    settings.admin_token = SecretStr("")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://localhost:8000") as local:
        assert (await local.post("/api/review/process", headers={"Origin": "https://attacker.example"})).status_code == 503
        for days in (0, 91, "bad"):
            assert (await local.get(f"/api/observability?days={days}", headers=LOCAL_ADMIN_HEADERS)).status_code == 422
        assert (await local.post("/api/observability/calibration/analyze", headers=LOCAL_ADMIN_HEADERS)).json() == {"available": False}
    assert flywheel.process.await_count == 1 and pipeline.run.await_count == pipeline.history.await_count == 0


async def test_citation_chunk_and_client_storage_migration(tmp_path: Path) -> None:
    app = create_app(settings=no_admin_settings(admin_token=SecretStr("operator-token")), model=FakeCombinedModel(), knowledge_admin_service=_GuardedKnowledge(), runtime_root=tmp_path)
    async with AsyncClient(transport=ASGITransport(app=app, client=("192.168.1.30", 5000)), base_url="http://192.168.1.50:8000") as remote:
        pub = await remote.get("/v1/knowledge/chunks/12")
        assert pub.status_code == 200 and pub.json() == {"id": 12, "category": "售后政策", "section_path": "售后政策 / 七天无理由", "questions": "七天无理由退货条件是什么？", "answer": "签收次日起 7 天内且商品完好未拆封可申请。"}
        assert all(f not in pub.json() for f in ("vector_id", "vectorize_status", "source_kind", "source_path", "content_type", "is_key_clause"))
        assert (await remote.get("/v1/knowledge/chunks/12", headers={"X-Admin-Token": "wrong"})).status_code == 401
        adm = await remote.get("/v1/knowledge/chunks/12", headers={"X-Admin-Token": "operator-token"})
        assert adm.status_code == 200 and adm.json()["vector_id"] == "12" and adm.json()["source_path"] == "policies/refund.md"
        mig_none = await remote.get("/v1/client-storage-migration")
        assert mig_none.status_code == 200 and mig_none.json() == {"needed": False, "id": None, "rules": []}

    runtime_dir = tmp_path / ".runtime"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    (runtime_dir / "client-storage-migration.json").write_text(json.dumps({"id": "v1-local", "rules": [{"source": "legacy.userId", "target": "pawhelp.userId", "kind": "uuid"}]}), encoding="utf-8")
    async with AsyncClient(transport=ASGITransport(app=app, client=("172.18.0.1", 54321)), base_url="http://192.168.1.88:8000") as lan:
        assert (await lan.get("/v1/client-storage-migration")).status_code == 403
    async with AsyncClient(transport=ASGITransport(app=app, client=("127.0.0.1", 5000)), base_url="http://localhost:8000") as local:
        assert (await local.get("/v1/knowledge/chunks/12", headers=LOCAL_ADMIN_HEADERS)).json()["source_path"] == "policies/refund.md"
        loc = await local.get("/v1/client-storage-migration")
        assert loc.status_code == 200 and loc.json()["needed"] is True and loc.json()["id"] == "v1-local"


def test_schema_validators_and_extraction_api() -> None:
    uid = uuid4()
    for kwargs, match in (({"category": "🐾" * 251, "questions": "q", "answer": "a"}, "1000 UTF-8 bytes"), ({"category": "售后", "section_path": "🐾" * 501, "questions": "q", "answer": "a"}, "2000 UTF-8 bytes"), ({"category": "售后", "questions": "问" * 10_000, "answer": "答" * 10_001}, "60000 UTF-8 bytes")):
        with pytest.raises(ValidationError, match=match):
            ManualKnowledgeRequest(**kwargs)
    assert ManualKnowledgeRequest(category="售后政策", section_path="售后 / 退换", questions="问" * 5000, answer="答" * 5000).category == "售后政策"
    with pytest.raises(ValidationError, match="30000 UTF-8 bytes"):
        ReviewRequest(approved_answer="🐾" * 7501)
    assert ReviewRequest(approved_answer="核准答案").approved_answer == "核准答案"
    assert [KnowledgeChunkView.model_validate(_chunk_row(status=s)).vectorize_status for s in ("failed", "deleting")] == ["failed", "deleting"]
    assert len(ChatRequest(user_id=uid, message="喵" * 8000).message) == 8000 and len(ExtractionRequest(description="退" * 4000).description) == 4000
    for bad in ("", "   ", "a" * 8001):
        with pytest.raises(ValidationError):
            ChatRequest(user_id=uid, message=bad)
    for bad_payload in ({"description": ""}, {"description": "   "}, {"description": "a" * 4001}, {"description": "退款", "unexpected": True}):
        with pytest.raises(ValidationError):
            ExtractionRequest.model_validate(bad_payload)

    ok_model = FakeCombinedModel(structured_result={"order_id": None, "request_type": "refund", "expected_solution": "原路退款"})
    ok_app = create_app(settings=no_admin_settings(), model=ok_model, session_factory=NeverCalledSessionFactory("no DB"), tool_chat_service=object())
    with TestClient(ok_app) as anon:
        assert anon.post("/v1/after-sales/extract", json={"description": "买错了"}).status_code == 503 and ok_model.structured_runnable.seen_messages == ()
    with local_admin_client(ok_app) as client:
        ok = client.post("/v1/after-sales/extract", json={"description": "买错了，想原路退款"})
        assert ok.status_code == 200 and ok.json() == {"order_id": None, "request_type": "refund", "expected_solution": "原路退款"}
        over_chat = client.post("/v1/chat/stream", json={"user_id": str(uid), "message": "x" * 8001})
        assert over_chat.status_code == 422 and over_chat.headers["content-security-policy"] == STRICT_CSP
        for bad_body in ({"description": "  "}, {"description": "x" * 4001}, {"description": "退货", "extra_field": "rejected"}):
            assert client.post("/v1/after-sales/extract", json=bad_body).status_code == 422
    with local_admin_client(create_app(settings=no_admin_settings(), model=FakeCombinedModel(structured_error=RuntimeError("secret body")), session_factory=NeverCalledSessionFactory())) as client:
        fail = client.post("/v1/after-sales/extract", json={"description": "退款"})
    assert fail.status_code == 502 and "secret body" not in fail.text and fail.json() == {"detail": {"code": "structured_output_error", "message": "售后信息暂时无法解析，请稍后重试"}}


async def test_ticket_and_refund_actions_persist_idempotent_confirmations_and_409_messages(monkeypatch) -> None:
    owner_id, refund_store, ticket_store = str(uuid4()), {}, {}
    conv = Conversation(id=7, user_id=owner_id, status="进行中")
    stored = [
        Message(id=1, conversation_id=7, role="user", content="订单 1001 想申请售后"),
        Message(id=2, conversation_id=7, role="assistant", content="可提交工单或申请退款。", suggested_actions=["建工单", "申请退款"], related_order_id="1001"),
        Message(id=3, conversation_id=7, role="assistant", content="待付款订单说明。", suggested_actions=["申请退款"], related_order_id="1003"),
    ]

    class _FakeSession(AsyncCtx):
        async def get(self, model, identity):
            return conv if model is Conversation and identity == 7 else None

        async def scalar(self, statement):
            if "messages.suggested_actions" in str(statement) or "messages.role" in str(statement):
                params = statement.compile().params
                for val in params.values():
                    if isinstance(val, str) and val.startswith(("工单已创建：", "退款申请已提交：")):
                        prefix = val.removesuffix("%")
                        return next((m.id for m in stored if m.role == "assistant" and (m.content or "").startswith(prefix)), None)
                target_id = next((v for k, v in params.items() if "id" in k and v != 7), None)
                return next((m for m in stored if m.id == target_id), None)
            return None

        async def scalars(self, statement):
            return list(stored)

        def add(self, obj):
            if isinstance(obj, Message):
                obj.id = len(stored) + 1
                stored.append(obj)

    async def fake_ticket(self, *, ticket_no, conversation_id, description, ticket_type, status):
        created = ticket_no not in ticket_store
        if created:
            ticket_store[ticket_no] = SimpleNamespace(ticket_no=ticket_no, status=status, created_at=datetime(2026, 10, 1, 8, 0))
        return ticket_store[ticket_no], created

    async def fake_refund(self, *, conversation_id, source_message_id, order_id, order_user_id, reason, description):
        req_no = f"REFUND-{source_message_id}"
        if (existing := refund_store.get(req_no)) is not None:
            if existing.reason != reason or existing.description != description:
                raise RefundRequestConflict("conflict")
            return existing
        row = RefundRequest(request_no=req_no, conversation_id=conversation_id, source_message_id=source_message_id, order_id=order_id, order_user_id=order_user_id, reason=reason, description=description, status="待人工审核", created_at=datetime(2026, 10, 1, 8, 5))
        refund_store[req_no] = row
        return row

    monkeypatch.setattr(TicketRepository, "create_or_get", fake_ticket)
    monkeypatch.setattr(OrderRepository, "get_owned", lambda self, uid, oid: _async_order(oid))
    monkeypatch.setattr(RefundRequestRepository, "create_or_get", fake_refund)
    app = create_app(settings=no_admin_settings(), model=FakeCombinedModel(), session_factory=_FakeSession, tool_chat_service=object())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        t_body = {"user_id": owner_id, "message_id": 2, "ticket_type": "售后", "description": "包装破损需要跟进"}
        t1, t2 = await client.post("/v1/conversations/7/tickets", json=t_body), await client.post("/v1/conversations/7/tickets", json=t_body)
        assert t1.status_code == t2.status_code == 200 and t1.json() == t2.json()
        unpaid = await client.post("/v1/conversations/7/refund-requests", json={"user_id": owner_id, "message_id": 3, "order_id": "1003", "reason": "七天无理由"})
        assert unpaid.status_code == 409 and unpaid.json()["detail"]["message"] == "订单尚未付款，无需申请退款"
        r_body = {"user_id": owner_id, "message_id": 2, "order_id": "1001", "reason": "商品破损", "description": "外箱压坏"}
        r1, r2 = await client.post("/v1/conversations/7/refund-requests", json=r_body), await client.post("/v1/conversations/7/refund-requests", json=r_body)
        conflict = await client.post("/v1/conversations/7/refund-requests", json={**r_body, "reason": "质量问题"})
        assert r1.status_code == r2.status_code == 200 and r1.json() == r2.json() and conflict.status_code == 409 and conflict.json()["detail"]["code"] == "refund_request_already_submitted" and conflict.json()["detail"]["message"]
        history = await client.get("/v1/conversations/7/messages", headers={"X-Demo-User-Id": owner_id})
        contents = [row["content"] for row in history.json()]
        assert history.status_code == 200 and sum(c.startswith("工单已创建：") for c in contents) == 1 and sum(c.startswith("退款申请已提交：") for c in contents) == 1


async def _async_order(oid: str) -> dict[str, str]:
    return {"order_id": oid, "status": "pending_payment" if oid == "1003" else "delivered"}
