from types import SimpleNamespace
from unittest.mock import AsyncMock

from fastapi import Depends, FastAPI, Request
from httpx import ASGITransport, AsyncClient
import pytest
from pydantic import BaseModel, SecretStr

from app.api.auth import authorize, authorize_private_read, bind_admin_settings
from app.api.rate_limit import ChatRateLimiter
from app.config import Settings
from app.llm import create_chat_model, normalize_openai_base_url

DATABASE_URL = "mysql+asyncmy://pawhelp:pawhelp@127.0.0.1:3306/pawhelp"


class _SampleDecision(BaseModel):
    intent: str


def test_gemini_base_url_normalization_and_api_key_alias() -> None:
    assert (
        normalize_openai_base_url("https://generativelanguage.googleapis.com")
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    assert (
        normalize_openai_base_url("https://generativelanguage.googleapis.com/v1beta/openai/")
        == "https://generativelanguage.googleapis.com/v1beta/openai"
    )
    settings = Settings.model_validate(
        {
            "CHAT_BASE_URL": "https://generativelanguage.googleapis.com",
            "OPENAI_MODEL": "gemini-2.5-flash",
            "GEMINI_API_KEY": "test-gemini-key",
            "DATABASE_URL": DATABASE_URL,
        }
    )
    assert settings.openai_api_key.get_secret_value() == "test-gemini-key"
    model = create_chat_model(settings, streaming=False)
    assert str(model.openai_api_base).rstrip("/") == (
        "https://generativelanguage.googleapis.com/v1beta/openai"
    )


def test_gemini_upgrades_legacy_json_mode_while_preserving_other_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[str] = []

    from langchain_openai import ChatOpenAI

    def fake_structured(self: object, schema: object = None, *, method: str = "json_schema", **_: object) -> str:
        captured.append(method)
        return method

    monkeypatch.setattr(ChatOpenAI, "with_structured_output", fake_structured)

    gemini_settings = Settings(
        chat_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        openai_model="gemini-2.5-flash",
        openai_api_key="test-key",
        database_url=DATABASE_URL,
        structured_output_method="json_mode",
    )
    deepseek_settings = Settings(
        chat_base_url="https://api.deepseek.com/v1",
        openai_model="deepseek-chat",
        openai_api_key="test-key",
        database_url=DATABASE_URL,
        structured_output_method="json_mode",
    )

    create_chat_model(gemini_settings, streaming=False).with_structured_output(
        _SampleDecision, method="json_mode"
    )
    create_chat_model(deepseek_settings, streaming=False).with_structured_output(
        _SampleDecision, method="json_mode"
    )
    assert captured == ["function_calling", "json_mode"]


def test_gemini_request_payload_strips_unsupported_schema_keys_and_disables_flash_thinking() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from app.extraction import AfterSalesExtraction
    from app.llm import _ALLOWED_GEMINI_SCHEMA_KEYS, create_fast_chat_model
    from app.tools.schemas import LogisticsArgs, OrderArgs, TicketArgs
    from app.workflow.titles import TitleResult
    from app.workflow.understanding import (
        ExpandedQueries,
        IntentDecision,
        ResolvedQuestion,
        TurnUnderstanding,
    )

    gemini_settings = Settings(
        chat_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        openai_model="gemini-2.5-flash",
        openai_api_key="test-key",
        database_url=DATABASE_URL,
        structured_output_method="json_mode",
    )
    model = create_fast_chat_model(gemini_settings)

    def assert_strict_gemini_subset(node: object) -> None:
        if isinstance(node, list):
            for item in node:
                assert_strict_gemini_subset(item)
            return
        if not isinstance(node, dict):
            return
        assert set(node.keys()).issubset(_ALLOWED_GEMINI_SCHEMA_KEYS), f"disallowed keys: {node.keys()}"
        for key, val in node.items():
            if key == "properties" and isinstance(val, dict):
                for sub in val.values():
                    assert_strict_gemini_subset(sub)
            elif key == "items":
                assert_strict_gemini_subset(val)

    for schema_cls in (
        IntentDecision,
        ResolvedQuestion,
        TurnUnderstanding,
        ExpandedQueries,
        AfterSalesExtraction,
        TitleResult,
        OrderArgs,
        LogisticsArgs,
        TicketArgs,
    ):
        runnable = model.with_structured_output(schema_cls, method="json_mode")
        bound = runnable.first
        payload = bound.bound._get_request_payload([HumanMessage(content="test")], **bound.kwargs)
        assert "parallel_tool_calls" not in payload
        assert payload["reasoning_effort"] == "none"
        assert payload["tool_choice"] == "required"
        fn = payload["tools"][0]["function"]
        assert fn["description"]
        assert_strict_gemini_subset(fn["parameters"])

    history_payload = model._get_request_payload(
        [
            HumanMessage(content="查订单1001"),
            AIMessage(content="", tool_calls=[{"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}]),
            ToolMessage(content='{"order_id":"1001"}', tool_call_id="c1"),
        ]
    )
    assert history_payload["messages"][2]["name"] == "query_order"
    assert history_payload["messages"][1]["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "skip_thought_signature_validator"}
    }

    gemini3_settings = Settings(
        chat_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        openai_model="gemini-3.8-flash",
        openai_api_key="test-key",
        database_url=DATABASE_URL,
    )
    gemini3_model = create_fast_chat_model(gemini3_settings)
    gemini3_payload = gemini3_model._get_request_payload([HumanMessage(content="hi")])
    assert gemini3_payload["reasoning_effort"] == "low"
    assert gemini3_payload["max_completion_tokens"] == 4096

    title_runnable = model.with_structured_output(TitleResult, method="json_mode")
    title_bound = title_runnable.first
    title_payload = title_bound.bound._get_request_payload(
        [HumanMessage(content="test")], **title_bound.kwargs
    )
    assert "title" in title_payload["tools"][0]["function"]["parameters"]["properties"]


@pytest.mark.asyncio
async def test_retired_gemini_25_flash_auto_upgrades_to_recommended_model() -> None:
    import json
    import httpx
    from langchain_core.messages import HumanMessage
    from app.llm import _CompatibleChatOpenAI

    seen_models: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body["model"] == "gemini-2.5-flash":
            return httpx.Response(
                404,
                json={
                    "error": {
                        "code": 404,
                        "message": (
                            "This model models/gemini-2.5-flash is no longer available to new users. "
                            "Please update your code to use models/gemini-3.8-flash for the latest features."
                        ),
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "已自动升级模型"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    client_model = _CompatibleChatOpenAI(
        model="gemini-2.5-flash",
        api_key="test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        streaming=False,
        max_retries=0,
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    reply = await client_model.ainvoke([HumanMessage(content="你好")])
    assert reply.content == "已自动升级模型"
    assert seen_models == ["gemini-2.5-flash", "gemini-3.8-flash"]
    assert client_model.model_name == "gemini-3.8-flash"


@pytest.mark.asyncio
async def test_gemini_503_high_demand_fails_over_to_flash_lite_without_mutating_primary() -> None:
    import json
    import httpx
    from langchain_core.messages import HumanMessage
    from app.llm import _CompatibleChatOpenAI, _UNAVAILABLE_GEMINI_MODELS

    _UNAVAILABLE_GEMINI_MODELS.clear()
    seen_models: list[str] = []

    async def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_models.append(body["model"])
        if body["model"] == "gemini-3.8-flash":
            return httpx.Response(
                503,
                json={
                    "error": {
                        "code": 503,
                        "message": "This model is currently experiencing high demand. Please try again later.",
                        "status": "UNAVAILABLE",
                    }
                },
            )
        if body["model"] == "gemini-3.5-flash-lite":
            return httpx.Response(
                404,
                json={"error": {"code": 404, "message": "Model not found"}},
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 1,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "备选模型正常响应"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    client_model = _CompatibleChatOpenAI(
        model="gemini-3.8-flash",
        api_key="test-key",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        streaming=False,
        max_retries=0,
        http_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    reply = await client_model.ainvoke([HumanMessage(content="7天无理由运费谁出")])
    assert reply.content == "备选模型正常响应"
    assert seen_models == ["gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.1-flash-lite"]
    assert client_model.model_name == "gemini-3.8-flash"
    assert "gemini-3.5-flash-lite" in _UNAVAILABLE_GEMINI_MODELS
    _UNAVAILABLE_GEMINI_MODELS.clear()


def _limited_app(limiter: ChatRateLimiter) -> FastAPI:
    app = FastAPI()

    @app.post("/chat")
    async def chat_endpoint(request: Request) -> dict[str, bool]:
        limiter.check_and_consume(request)
        return {"ok": True}

    return app


@pytest.mark.asyncio
async def test_chat_rate_limiter_enforces_ip_minute_day_and_global_caps() -> None:
    now = [1000.0]
    limiter = ChatRateLimiter(
        per_minute=2,
        per_day=3,
        global_daily_limit=4,
        trust_proxy_headers=False,
        clock=lambda: now[0],
    )
    app = _limited_app(limiter)

    async with AsyncClient(
        transport=ASGITransport(app=app, client=("203.0.113.10", 4000)),
        base_url="https://demo.example",
    ) as client_a:
        assert (await client_a.post("/chat")).status_code == 200
        assert (
            await client_a.post("/chat", headers={"X-Forwarded-For": "198.51.100.9"})
        ).status_code == 200
        blocked_min = await client_a.post("/chat")
        assert blocked_min.status_code == 429
        assert int(blocked_min.headers["Retry-After"]) >= 1
        assert blocked_min.json()["detail"]["code"] == "rate_limit_exceeded"

        now[0] += 61.0
        assert (await client_a.post("/chat")).status_code == 200
        blocked_day = await client_a.post("/chat")
        assert blocked_day.status_code == 429
        assert blocked_day.json()["detail"]["code"] == "daily_ip_limit_exceeded"

    async with AsyncClient(
        transport=ASGITransport(app=app, client=("203.0.113.99", 4001)),
        base_url="https://demo.example",
    ) as client_b:
        assert (await client_b.post("/chat")).status_code == 200
        blocked_global = await client_b.post("/chat")
        assert blocked_global.status_code == 429
        assert blocked_global.json()["detail"]["code"] == "global_daily_budget_exceeded"


@pytest.mark.asyncio
async def test_trusted_proxy_uses_proxy_appended_ip_so_spoofed_prefix_cannot_bypass() -> None:
    limiter = ChatRateLimiter(per_minute=1, trust_proxy_headers=True, clock=lambda: 1000.0)
    app = _limited_app(limiter)

    async with AsyncClient(
        transport=ASGITransport(app=app, client=("10.0.0.2", 5000)),
        base_url="https://demo.example",
    ) as proxy:
        first = await proxy.post("/chat", headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.7"})
        assert first.status_code == 200
        spoofed = await proxy.post("/chat", headers={"X-Forwarded-For": "8.8.8.8, 203.0.113.7"})
        assert spoofed.status_code == 429
        other_visitor = await proxy.post("/chat", headers={"X-Forwarded-For": "203.0.113.8"})
        assert other_visitor.status_code == 200


@pytest.mark.asyncio
async def test_public_demo_readonly_allows_remote_gets_and_blocks_mutations() -> None:
    settings = SimpleNamespace(
        admin_token=SecretStr("secret-operator-token"),
        public_demo_readonly=True,
    )
    mutated = AsyncMock(return_value={"mutated": True})
    app = FastAPI(dependencies=[Depends(bind_admin_settings(settings)), Depends(authorize)])

    @app.get("/api/dashboard")
    async def read_dashboard() -> dict[str, bool]:
        return {"visible": True}

    @app.get("/api/private-questions", dependencies=[Depends(authorize_private_read)])
    async def read_private_questions() -> dict[str, bool]:
        return {"questions": True}

    @app.post("/api/dashboard/mutate")
    async def write_dashboard() -> dict[str, bool]:
        return await mutated()

    async with AsyncClient(
        transport=ASGITransport(app=app, client=("198.51.100.42", 8080)),
        base_url="https://pawhelp.example",
    ) as remote:
        read_resp = await remote.get(
            "/api/dashboard", headers={"X-PawHelp-Local-Admin": "1"}
        )
        assert read_resp.status_code == 200
        assert read_resp.json() == {"visible": True}

        private_resp = await remote.get(
            "/api/private-questions", headers={"X-PawHelp-Local-Admin": "1"}
        )
        assert private_resp.status_code == 403
        assert "隐藏访客提问明细" in private_resp.json()["detail"]

        authed_private = await remote.get(
            "/api/private-questions", headers={"X-Admin-Token": "secret-operator-token"}
        )
        assert authed_private.status_code == 200

        write_resp = await remote.post(
            "/api/dashboard/mutate", headers={"X-PawHelp-Local-Admin": "1"}
        )
        assert write_resp.status_code == 403
        assert "只读保护" in write_resp.json()["detail"]
        mutated.assert_not_awaited()

        authed_resp = await remote.post(
            "/api/dashboard/mutate", headers={"X-Admin-Token": "secret-operator-token"}
        )
        assert authed_resp.status_code == 200
        mutated.assert_awaited_once()


def test_tidb_cloud_mysql_url_auto_upgrades_driver_and_attaches_tls() -> None:
    from pathlib import Path
    import ssl
    from app.database.session import prepare_mysql_url_and_connect_args

    raw = (
        "mysql://2abc.root:s3cr3t@gateway01.us-east-1.prod.aws.tidbcloud.com:4000"
        "/test?charset=utf8mb4&sslMode=VERIFY_IDENTITY&ssl_ca=/nonexistent/ca.pem"
    )
    normalized, connect_args = prepare_mysql_url_and_connect_args(raw)
    assert normalized.startswith("mysql+asyncmy://2abc.root:s3cr3t@gateway01.")
    assert "sslMode" not in normalized
    assert "ssl_ca" not in normalized
    assert isinstance(connect_args.get("ssl"), ssl.SSLContext)
    assert connect_args.get("init_command") == "SET time_zone='+00:00'"

    deploy_reqs = Path(__file__).resolve().parents[1] / "requirements-deploy.txt"
    raw_bytes = deploy_reqs.read_bytes()
    assert not raw_bytes.startswith(b"\xef\xbb\xbf")
    forbidden_prefixes = ("torch==", "flagembedding==", "nvidia-", "cuda-", "triton==", "pyarrow==")
    for line in raw_bytes.decode("utf-8").splitlines():
        entry = line.strip().lower()
        assert not entry.startswith(forbidden_prefixes), f"bloat package in requirements-deploy.txt: {line}"


def test_tracked_topic_classifier_reports_are_valid_and_path_sanitized() -> None:
    from pathlib import Path
    from app.topics.reports import acceptance_reports

    root = Path(__file__).resolve().parents[1]
    projected = acceptance_reports(root)
    assert projected["model"]["present"] is True
    assert projected["evaluation"]["present"] is True
    assert projected["evaluation"]["stale"] is False
    assert projected["threshold"]["present"] is True
    assert projected["errors"]["present"] is True
    assert projected["errors"]["stale"] is False

    threshold_text = (root / "data/topic-classifier/model/threshold.json").read_text(encoding="utf-8")
    assert "MewHelp" not in threshold_text
    assert "F:\\" not in threshold_text


def test_order_policy_question_grounds_all_order_states_and_preserves_out_of_scope_queries() -> None:
    from datetime import UTC, datetime, timedelta
    import json
    from app.workflow.nodes import _order_policy_context, _order_policy_question

    shipped_obs = json.dumps(
        {"order_id": "1002", "product": "宠物饮水机", "status": "shipped", "status_label": "已发货"},
        ensure_ascii=False,
    )
    tag_shipped, hint_shipped = _order_policy_context(shipped_obs)
    assert "商品宠物饮水机" in tag_shipped
    assert "已发货运输中尚未签收" in tag_shipped
    assert "拒收" in hint_shipped
    q_shipped = _order_policy_question("那这个我不想要了，帮我退货（订单 1002）", tag_shipped)
    assert "1002" not in q_shipped
    assert "已发货运输中尚未签收" in q_shipped
    assert "已发货订单能否取消或拒收退款" in q_shipped
    assert "无理由退货规则是什么？" in q_shipped

    ten_days_ago = (datetime.now(UTC) - timedelta(days=10, hours=2)).isoformat().replace("+00:00", "Z")
    expired_obs = json.dumps(
        {"order_id": "1004", "product": "猫爬架", "status": "delivered", "status_label": "已签收", "delivered_at": ten_days_ago},
        ensure_ascii=False,
    )
    tag_expired, _ = _order_policy_context(expired_obs)
    assert "已签收满10天" in tag_expired
    q_expired = _order_policy_question("订单 1004 的猫爬架还能 7 天无理由退货吗？", tag_expired)
    assert "1004" not in q_expired
    assert "已签收满10天" in q_expired
    assert q_expired.endswith("猫爬架还能 7 天无理由退货吗？")

    unpaid_obs = json.dumps(
        {"order_id": "1003", "product": "猫抓板", "status": "pending_payment", "status_label": "待付款"},
        ensure_ascii=False,
    )
    tag_unpaid, hint_unpaid = _order_policy_context(unpaid_obs)
    assert "待付款未发货" in tag_unpaid
    assert "自助取消" in hint_unpaid
    q_unpaid = _order_policy_question("订单 1003 猫抓板我不买了，帮我取消或者退钱", tag_unpaid)
    assert "1003" not in q_unpaid
    assert "待付款未发货" in q_unpaid
    assert "订单未发货前可以取消吗" in q_unpaid

    q_oos = _order_policy_question("订单 1001 的猫爬架支持预约师傅上门拆旧回收吗？", tag_expired)
    assert q_oos.endswith("猫爬架支持预约师傅上门拆旧回收吗？")


def test_deepseek_disables_thinking_by_default_and_allows_opt_in() -> None:
    from langchain_core.messages import HumanMessage
    from app.llm import create_chat_model, create_fast_chat_model

    default_settings = Settings(
        chat_base_url="https://api.deepseek.com",
        openai_model="deepseek-v4-flash",
        openai_api_key="test-key",
        database_url=DATABASE_URL,
    )
    chat_payload = create_chat_model(default_settings)._get_request_payload([HumanMessage(content="你好")])
    assert chat_payload.get("extra_body") == {"thinking": {"type": "disabled"}}

    opt_in_settings = Settings(
        chat_base_url="https://api.deepseek.com",
        openai_model="deepseek-v4-flash",
        openai_api_key="test-key",
        database_url=DATABASE_URL,
        model_thinking_enabled=True,
    )
    opt_in_payload = create_chat_model(opt_in_settings)._get_request_payload([HumanMessage(content="你好")])
    assert "extra_body" not in opt_in_payload
    fast_payload = create_fast_chat_model(opt_in_settings)._get_request_payload([HumanMessage(content="你好")])
    assert fast_payload.get("extra_body") == {"thinking": {"type": "disabled"}}
