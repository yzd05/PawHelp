from datetime import UTC, datetime, timedelta
import json
from pathlib import Path
import ssl
from types import SimpleNamespace
from unittest.mock import AsyncMock
from fastapi import Depends, FastAPI, Request
import httpx
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, SecretStr
import pytest
from app.api.auth import authorize, authorize_private_read, bind_admin_settings
from app.api.rate_limit import ChatRateLimiter
from app.config import Settings
from app.database.session import prepare_mysql_url_and_connect_args
from app.extraction import AfterSalesExtraction
from app.llm import _ALLOWED_GEMINI_SCHEMA_KEYS, _UNAVAILABLE_GEMINI_MODELS, _CompatibleChatOpenAI, create_chat_model, create_fast_chat_model, normalize_openai_base_url
from app.tools.schemas import LogisticsArgs, OrderArgs, TicketArgs
from app.topics.reports import acceptance_reports
from app.workflow.nodes import _order_policy_context, _order_policy_question
from app.workflow.titles import TitleResult
from app.workflow.understanding import ExpandedQueries, IntentDecision, ResolvedQuestion, TurnUnderstanding
from tests.fakes import no_admin_settings

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai"


class _SampleDecision(BaseModel):
    intent: str


def _chat_ok(model: str, content: str) -> httpx.Response:
    return httpx.Response(200, json={"id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}]})


def test_gemini_base_url_alias_json_mode_and_deepseek_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    assert normalize_openai_base_url("https://generativelanguage.googleapis.com") == normalize_openai_base_url(f"{GEMINI_URL}/") == GEMINI_URL
    settings = Settings.model_validate({"CHAT_BASE_URL": "https://generativelanguage.googleapis.com", "OPENAI_MODEL": "gemini-2.5-flash", "GEMINI_API_KEY": "test-gemini-key", "DATABASE_URL": "mysql+asyncmy://unused"})
    assert settings.openai_api_key.get_secret_value() == "test-gemini-key" and str(create_chat_model(settings, streaming=False).openai_api_base).rstrip("/") == GEMINI_URL

    captured: list[str] = []
    monkeypatch.setattr(ChatOpenAI, "with_structured_output", lambda self, schema=None, *, method="json_schema", **_: (captured.append(method), method)[1])
    create_chat_model(no_admin_settings(chat_base_url=GEMINI_URL, openai_model="gemini-2.5-flash", structured_output_method="json_mode"), streaming=False).with_structured_output(_SampleDecision, method="json_mode")
    create_chat_model(no_admin_settings(chat_base_url="https://api.deepseek.com/v1", openai_model="deepseek-chat", structured_output_method="json_mode"), streaming=False).with_structured_output(_SampleDecision, method="json_mode")
    assert captured == ["function_calling", "json_mode"]

    ds_default = no_admin_settings(chat_base_url="https://api.deepseek.com", openai_model="deepseek-v4-flash")
    assert create_chat_model(ds_default)._get_request_payload([HumanMessage(content="你好")]).get("extra_body") == {"thinking": {"type": "disabled"}}
    ds_opt_in = no_admin_settings(chat_base_url="https://api.deepseek.com", openai_model="deepseek-v4-flash", model_thinking_enabled=True)
    assert "extra_body" not in create_chat_model(ds_opt_in)._get_request_payload([HumanMessage(content="你好")])
    assert create_fast_chat_model(ds_opt_in)._get_request_payload([HumanMessage(content="你好")]).get("extra_body") == {"thinking": {"type": "disabled"}}


def test_gemini_schema_sanitizer_thought_signature_and_gemini3() -> None:
    model = create_fast_chat_model(no_admin_settings(chat_base_url=GEMINI_URL, openai_model="gemini-2.5-flash", structured_output_method="json_mode"))

    def assert_strict(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                assert_strict(item)
        elif isinstance(node, dict):
            assert set(node.keys()).issubset(_ALLOWED_GEMINI_SCHEMA_KEYS), f"disallowed keys: {node.keys()}"
            for sub in (node["properties"].values() if isinstance(node.get("properties"), dict) else ()):
                assert_strict(sub)
            if "items" in node:
                assert_strict(node["items"])

    for cls in (IntentDecision, ResolvedQuestion, TurnUnderstanding, ExpandedQueries, AfterSalesExtraction, TitleResult, OrderArgs, LogisticsArgs, TicketArgs):
        bound = model.with_structured_output(cls, method="json_mode").first
        payload = bound.bound._get_request_payload([HumanMessage(content="test")], **bound.kwargs)
        assert "parallel_tool_calls" not in payload and payload["reasoning_effort"] == "none" and payload["tool_choice"] == "required"
        fn = payload["tools"][0]["function"]
        assert fn["description"]
        assert_strict(fn["parameters"])
        if cls is TitleResult:
            assert "title" in fn["parameters"]["properties"]

    history = model._get_request_payload([HumanMessage(content="查订单1001"), AIMessage(content="", tool_calls=[{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}]), ToolMessage(content='{"order_id":"1001"}', tool_call_id="c1")])
    assert history["messages"][2]["name"] == "query_order" and history["messages"][1]["tool_calls"][0]["extra_content"] == {"google": {"thought_signature": "skip_thought_signature_validator"}}
    g3 = create_fast_chat_model(no_admin_settings(chat_base_url=GEMINI_URL, openai_model="gemini-3.8-flash"))._get_request_payload([HumanMessage(content="hi")])
    assert g3["reasoning_effort"] == "low" and g3["max_completion_tokens"] == 4096


async def test_gemini_404_auto_upgrade_and_503_failover() -> None:
    seen_404, seen_503 = [], []

    async def handle_404(req: httpx.Request) -> httpx.Response:
        m = json.loads(req.content)["model"]
        seen_404.append(m)
        if m == "gemini-2.5-flash":
            return httpx.Response(404, json={"error": {"code": 404, "message": "This model models/gemini-2.5-flash is no longer available to new users. Please update your code to use models/gemini-3.8-flash for the latest features."}})
        return _chat_ok(m, "已自动升级模型")

    m_404 = _CompatibleChatOpenAI(model="gemini-2.5-flash", api_key="test-key", base_url=GEMINI_URL, streaming=False, max_retries=0, http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle_404)))
    assert (await m_404.ainvoke([HumanMessage(content="你好")])).content == "已自动升级模型" and seen_404 == ["gemini-2.5-flash", "gemini-3.8-flash"] and m_404.model_name == "gemini-3.8-flash"

    _UNAVAILABLE_GEMINI_MODELS.clear()

    async def handle_503(req: httpx.Request) -> httpx.Response:
        m = json.loads(req.content)["model"]
        seen_503.append(m)
        if m == "gemini-3.8-flash":
            return httpx.Response(503, json={"error": {"code": 503, "message": "high demand", "status": "UNAVAILABLE"}})
        if m == "gemini-3.5-flash-lite":
            return httpx.Response(404, json={"error": {"code": 404, "message": "Model not found"}})
        return _chat_ok(m, "备选模型正常响应")

    try:
        m_503 = _CompatibleChatOpenAI(model="gemini-3.8-flash", api_key="test-key", base_url=GEMINI_URL, streaming=False, max_retries=0, http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handle_503)))
        assert (await m_503.ainvoke([HumanMessage(content="7天无理由运费谁出")])).content == "备选模型正常响应"
        assert seen_503 == ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"] and m_503.model_name == "gemini-3.8-flash" and "gemini-3.5-flash-lite" in _UNAVAILABLE_GEMINI_MODELS
    finally:
        _UNAVAILABLE_GEMINI_MODELS.clear()


async def test_chat_rate_limiter_tiers_and_trusted_proxy_ip() -> None:
    def limited_app(limiter: ChatRateLimiter) -> FastAPI:
        app = FastAPI()

        @app.post("/chat")
        async def chat_endpoint(request: Request) -> dict[str, bool]:
            limiter.check_and_consume(request)
            return {"ok": True}

        return app

    now = [1000.0]
    app = limited_app(ChatRateLimiter(per_minute=2, per_day=3, global_daily_limit=4, trust_proxy_headers=False, clock=lambda: now[0]))
    async with AsyncClient(transport=ASGITransport(app=app, client=("203.0.113.10", 4000)), base_url="https://demo.example") as ca:
        assert (await ca.post("/chat")).status_code == 200 and (await ca.post("/chat", headers={"X-Forwarded-For": "198.51.100.9"})).status_code == 200
        b_min = await ca.post("/chat")
        assert b_min.status_code == 429 and int(b_min.headers["Retry-After"]) >= 1 and b_min.json()["detail"]["code"] == "rate_limit_exceeded"
        now[0] += 61.0
        assert (await ca.post("/chat")).status_code == 200
        b_day = await ca.post("/chat")
        assert b_day.status_code == 429 and b_day.json()["detail"]["code"] == "daily_ip_limit_exceeded"
    async with AsyncClient(transport=ASGITransport(app=app, client=("203.0.113.99", 4001)), base_url="https://demo.example") as cb:
        assert (await cb.post("/chat")).status_code == 200
        b_glob = await cb.post("/chat")
        assert b_glob.status_code == 429 and b_glob.json()["detail"]["code"] == "global_daily_budget_exceeded"

    proxy_app = limited_app(ChatRateLimiter(per_minute=1, trust_proxy_headers=True, clock=lambda: 1000.0))
    async with AsyncClient(transport=ASGITransport(app=proxy_app, client=("10.0.0.2", 5000)), base_url="https://demo.example") as proxy:
        assert (await proxy.post("/chat", headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.7"})).status_code == 200
        assert (await proxy.post("/chat", headers={"X-Forwarded-For": "8.8.8.8, 203.0.113.7"})).status_code == 429
        assert (await proxy.post("/chat", headers={"X-Forwarded-For": "203.0.113.8"})).status_code == 200


async def test_public_demo_readonly_allows_remote_gets_and_blocks_private_and_mutations() -> None:
    settings = SimpleNamespace(admin_token=SecretStr("secret-operator-token"), public_demo_readonly=True)
    mutated = AsyncMock(return_value={"mutated": True})
    app = FastAPI(dependencies=[Depends(bind_admin_settings(settings)), Depends(authorize)])
    app.add_api_route("/api/dashboard", lambda: {"visible": True}, methods=["GET"])
    app.add_api_route("/api/private-questions", lambda: {"questions": True}, methods=["GET"], dependencies=[Depends(authorize_private_read)])
    @app.post("/api/dashboard/mutate")
    async def write_dashboard() -> dict[str, bool]:
        return await mutated()
    async with AsyncClient(transport=ASGITransport(app=app, client=("198.51.100.42", 8080)), base_url="https://pawhelp.example") as remote:
        read = await remote.get("/api/dashboard", headers={"X-PawHelp-Local-Admin": "1"})
        assert read.status_code == 200 and read.json() == {"visible": True}
        priv = await remote.get("/api/private-questions", headers={"X-PawHelp-Local-Admin": "1"})
        assert priv.status_code == 403 and "隐藏访客提问明细" in priv.json()["detail"]
        assert (await remote.get("/api/private-questions", headers={"X-Admin-Token": "secret-operator-token"})).status_code == 200
        write = await remote.post("/api/dashboard/mutate", headers={"X-PawHelp-Local-Admin": "1"})
        assert write.status_code == 403 and "只读保护" in write.json()["detail"]
        mutated.assert_not_awaited()
        assert (await remote.post("/api/dashboard/mutate", headers={"X-Admin-Token": "secret-operator-token"})).status_code == 200
        mutated.assert_awaited_once()


def test_tidb_tls_deploy_reqs_topic_reports_and_order_policy_grounding() -> None:
    raw = "mysql://2abc.root:s3cr3t@gateway01.us-east-1.prod.aws.tidbcloud.com:4000/test?charset=utf8mb4&sslMode=VERIFY_IDENTITY&ssl_ca=/nonexistent/ca.pem"
    normalized, connect_args = prepare_mysql_url_and_connect_args(raw)
    assert normalized.startswith("mysql+asyncmy://2abc.root:s3cr3t@gateway01.") and "sslMode" not in normalized and "ssl_ca" not in normalized
    assert isinstance(connect_args.get("ssl"), ssl.SSLContext) and connect_args.get("init_command") == "SET time_zone='+00:00'"

    root = Path(__file__).resolve().parents[1]
    req_bytes = (root / "requirements-deploy.txt").read_bytes()
    assert not req_bytes.startswith(b"\xef\xbb\xbf") and all(not ln.strip().lower().startswith(("torch==", "flagembedding==", "nvidia-", "cuda-", "triton==", "pyarrow==")) for ln in req_bytes.decode("utf-8").splitlines())
    projected = acceptance_reports(root)
    assert all(projected[k]["present"] is True for k in ("model", "evaluation", "threshold", "errors")) and not projected["evaluation"]["stale"] and not projected["errors"]["stale"]
    threshold_text = (root / "data/topic-classifier/model/threshold.json").read_text(encoding="utf-8")
    assert "MewHelp" not in threshold_text and "F:\\" not in threshold_text

    tag_s, hint_s = _order_policy_context(json.dumps({"order_id": "1002", "product": "宠物饮水机", "status": "shipped", "status_label": "已发货"}, ensure_ascii=False))
    q_s = _order_policy_question("那这个我不想要了，帮我退货（订单 1002）", tag_s)
    assert "商品宠物饮水机" in tag_s and "已发货运输中尚未签收" in tag_s and "拒收" in hint_s and "1002" not in q_s and all(t in q_s for t in ("已发货运输中尚未签收", "已发货订单能否取消或拒收退款", "无理由退货规则是什么？"))

    ten_days = (datetime.now(UTC) - timedelta(days=10, hours=2)).isoformat().replace("+00:00", "Z")
    tag_e, _ = _order_policy_context(json.dumps({"order_id": "1004", "product": "猫爬架", "status": "delivered", "status_label": "已签收", "delivered_at": ten_days}, ensure_ascii=False))
    q_e = _order_policy_question("订单 1004 的猫爬架还能 7 天无理由退货吗？", tag_e)
    assert "已签收满10天" in tag_e and "1004" not in q_e and "已签收满10天" in q_e and q_e.endswith("猫爬架还能 7 天无理由退货吗？")

    tag_u, hint_u = _order_policy_context(json.dumps({"order_id": "1003", "product": "猫抓板", "status": "pending_payment", "status_label": "待付款"}, ensure_ascii=False))
    q_u = _order_policy_question("订单 1003 猫抓板我不买了，帮我取消或者退钱", tag_u)
    assert "待付款未发货" in tag_u and "自助取消" in hint_u and "1003" not in q_u and "待付款未发货" in q_u and "订单未发货前可以取消吗" in q_u
    assert _order_policy_question("订单 1001 的猫爬架支持预约师傅上门拆旧回收吗？", tag_e).endswith("猫爬架支持预约师傅上门拆旧回收吗？")
