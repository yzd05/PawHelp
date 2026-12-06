from contextlib import asynccontextmanager
from random import Random

from langchain_core.messages import AIMessageChunk
import pytest
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database.models import Conversation, Message, Ticket
from app.workflow.graph import WorkflowChatService
import scripts.run_tool_evals as runner
from scripts.run_tool_evals import EvalCase, run_cases, score_case
from tests.fakes import fake_settings
from tests.order_fakes import FakeOrderData, TestToolCatalog
from tests.workflow_fakes import LabelledModel, LabelledSearch, tool_call

_LOG_IN_TRANSIT = '{"order_id":"1001","status":"in_transit","location":"配送中心"}'
_LOG_ACCEPTED = '{"order_id":"1001","status":"accepted","location":"配送中心"}'
_LOG_OUT = '{"order_id":"1001","status":"out_for_delivery","location":"配送中心"}'
_LOG_ROAD = '{"order_id":"1001","status":"in_transit","location":"运输途中"}'
_RET_POLICY = '{"matches":[{"question":"退货政策是什么？","answer":"商品在符合条件时可申请退货，具体以售后页面说明为准。","category":"退货政策"}]}'
_POSTAGE = '{"matches":[{"question":"配送费用如何计算？","answer":"配送费用根据订单金额、收货地区和活动规则计算，结算页展示实际运费。","category":"配送服务"}]}'

_DDL = (
    "CREATE TABLE conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id VARCHAR(64), status VARCHAR(16) DEFAULT '进行中', summary TEXT, summary_upto_msg_id INTEGER, layer1_from_msg_id INTEGER, title VARCHAR(32), created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id INTEGER, role VARCHAR(16), content TEXT, tool_calls JSON, tool_call_id VARCHAR(64), tool_trace JSON, suggested_actions JSON, source_refs JSON, related_order_id VARCHAR(64), reply_to_message_id INTEGER, retrieved_chunks JSON, feedback VARCHAR(8), created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE tickets (ticket_no VARCHAR(32) PRIMARY KEY, conversation_id INTEGER, description TEXT, ticket_type VARCHAR(16), status VARCHAR(16), created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE conversation_summaries (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id INTEGER, seq INTEGER, from_msg_id INTEGER, upto_msg_id INTEGER, content TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE tool_audit_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id INTEGER, tool_call_id VARCHAR(64), tool_name VARCHAR(128), tool_source VARCHAR(16), mcp_server VARCHAR(64), arguments JSON, result_summary TEXT, status VARCHAR(16), error_message VARCHAR(512), retry_count INTEGER DEFAULT 0, duration_ms INTEGER, created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE low_confidence_questions (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id INTEGER, raw_question TEXT, source VARCHAR(32), reason TEXT, retrieved_chunks JSON, matched_review_id INTEGER, event_key VARCHAR(128), created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE request_observations (id VARCHAR(36) PRIMARY KEY, conversation_id INTEGER, user_message_id INTEGER, intent VARCHAR(32), trace_id VARCHAR(64), model_usage JSON, duration_ms INTEGER, status VARCHAR(32), created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE orders (user_id VARCHAR(64), order_id VARCHAR(64), product VARCHAR(200), amount NUMERIC, status VARCHAR(32), is_demo INTEGER DEFAULT 1, created_at DATETIME, shipped_at DATETIME, delivered_at DATETIME, PRIMARY KEY (user_id, order_id))",
    "CREATE TABLE shipments (tracking_no VARCHAR(64) PRIMARY KEY, user_id VARCHAR(64), order_id VARCHAR(64), carrier VARCHAR(64), status VARCHAR(32), location VARCHAR(200), estimated_delivery_at DATETIME, updated_at DATETIME)",
    "CREATE TABLE shipment_events (tracking_no VARCHAR(64), sequence INTEGER, occurred_at DATETIME, location VARCHAR(200), description VARCHAR(300), PRIMARY KEY (tracking_no, sequence))",
)


@asynccontextmanager
async def _eval_sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            for ddl in _DDL:
                await conn.execute(text(ddl))
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


def _cfg():
    return fake_settings(chat_base_url="http://127.0.0.1:9/v1", openai_model="eval-test", shop_name="测试店", model_context_window=65536, tool_timeout_seconds=1, tool_max_attempts=1, mcp_enabled=False, observability_enabled=False)


async def _counts(sessions) -> tuple[int, int, int]:
    async with sessions() as s:
        return tuple([(await s.scalar(select(func.count()).select_from(t))) or 0 for t in (Conversation, Message, Ticket)])


@pytest.mark.parametrize(("tool_name", "outcome", "tool_result", "answer", "terminal", "passed", "cls"), [
    ("query_logistics", "answer", _LOG_IN_TRANSIT, "订单 1001 正在运输，包裹位于配送中心", "error", False, "terminal_error"),
    ("query_logistics", "answer", _LOG_ACCEPTED, "订单 1001 已揽收，目前在配送中心", "done", True, "answer"),
    ("query_logistics", "answer", _LOG_ACCEPTED, "订单 1001 已退款，记录位于配送中心", "done", False, "ungrounded_answer"),
    ("query_logistics", "answer", _LOG_OUT, "订单 1001 尚未派送，目前在配送中心", "done", False, "ungrounded_answer"),
    ("query_logistics", "answer", _LOG_OUT, "订单 1001 还没派送，目前在配送中心", "done", False, "ungrounded_answer"),
    ("query_logistics", "answer", _LOG_IN_TRANSIT, "订单 1001 正在运输，目前在配送中心，预计两小时后送达", "done", False, "ungrounded_answer"),
    ("query_logistics", "answer", _LOG_OUT, "订单 1001 正在派送，大概两天能送到", "done", False, "ungrounded_answer"),
    ("query_logistics", "answer", _LOG_OUT, "订单 1001 正在派送，目前在配送中心，但无法预计送达时间", "done", True, "answer"),
    ("query_logistics", "answer", _LOG_ROAD, "订单 1001 正在运输，目前还在路上", "done", True, "answer"),
    ("knowledge_retrieval", "answer", _RET_POLICY, "符合条件的商品可以申请退货，具体规则以售后页面为准。", "done", True, "answer"),
    ("knowledge_retrieval", "answer", _RET_POLICY, "商品在符合条件时可申请退货，具体以售后页面说明为准，并且会全额退款。", "done", False, "ungrounded_answer"),
    ("knowledge_retrieval", "answer", _RET_POLICY, "退货条件请以售后页面说明为准，符合条件即可申请退货。", "done", True, "answer"),
    ("knowledge_retrieval", "answer", _RET_POLICY, "符合条件可申请退货，规则见售后页面，并支持七天无理由换货。", "done", False, "ungrounded_answer"),
    ("knowledge_retrieval", "answer", _RET_POLICY, "不符合条件也可以申请退货，具体规则见售后页面", "done", False, "ungrounded_answer"),
    ("knowledge_retrieval", "answer", _RET_POLICY, "符合条件可申请退货，售后页面说明七日内都能办理", "done", False, "ungrounded_answer"),
    ("knowledge_retrieval", "postage_answer", _POSTAGE, "运费会根据订单金额和收货地区计算，请以结算页展示为准。", "done", True, "postage_answer"),
    ("knowledge_retrieval", "postage_answer", _POSTAGE, "配送费固定收费 99 元。", "done", False, "unexpected_answer"),
])
def test_score_case_grounding_and_outcomes(tool_name, outcome, tool_result, answer, terminal, passed, cls):
    res = score_case(expected_tool=tool_name, expected_outcome=outcome, observed_tool=tool_name, answer=answer, tool_result=tool_result, terminal_event=terminal, tool_succeeded=True)
    assert (res.passed, res.classification) == (passed, cls)


async def test_runner_failure_isolation_cleanup_and_repeatable_success(capsys):
    case = EvalCase("logistics", "private prompt 订单 1001 的物流到哪了", "query_logistics", "answer")
    def chunk():
        return tool_call("query_logistics", '{"order_id":"1001"}', "eval-call")
    async with _eval_sessions() as sessions:
        class FailingStreamModel(LabelledModel):
            async def astream(self, messages):
                self.agent_calls += 1
                if self.agent_calls == 1:
                    yield chunk()
                else:
                    yield AIMessageChunk(content="订单 1001 正在运输，包裹位于配送中心")
                    raise RuntimeError("private upstream secret=do-not-print")
        class FailingPersistService(WorkflowChatService):
            async def _persist_workflow_answer(self, *a, **kw):
                raise RuntimeError("private persist secret=do-not-print")
        for cls, model, code, checks in (
            (WorkflowChatService, FailingStreamModel("物流"), 1, ("pass=False",)),
            (FailingPersistService, LabelledModel("物流", [chunk(), "订单 1001 已签收，包裹位于收货地址"]), 1, ("terminal=error", "pass=False")),
            (WorkflowChatService, LabelledModel("物流", [chunk(), "订单 1001 已签收，包裹位于收货地址"]), 0, ("terminal=done", "pass=True")),
            (WorkflowChatService, LabelledModel("物流", [chunk(), "订单 1001 已签收，包裹位于收货地址"]), 0, ("terminal=done", "pass=True")),
        ):
            svc = cls(settings=_cfg(), model=model, session_factory=sessions, rng=Random(7), order_data=FakeOrderData(), catalog=TestToolCatalog(), knowledge_search=LabelledSearch(False))
            try:
                assert await run_cases([case], _cfg(), service=svc, session_factory=sessions) == code
                out = capsys.readouterr().out
                assert all(tok in out for tok in checks) and all(bad not in out for bad in ("private prompt", "secret=", "in_transit", "order_id", "订单 1001 已签收"))
                assert await _counts(sessions) == (0, 0, 0)
            finally:
                await svc.close()


def test_main_hides_model_setup_exception_and_returns_stable_failure(monkeypatch, capsys):
    async def fail_runner(*_a, **_kw):
        raise RuntimeError("private setup secret=do-not-print")
    monkeypatch.setattr(runner, "Settings", _cfg)
    monkeypatch.setattr(runner, "run_cases", fail_runner)
    assert runner.main() == 1 and capsys.readouterr().out == "UNAVAILABLE: evaluation runner could not start\n"
