import asyncio
import base64
import hashlib
import hmac
import json
import os
from pathlib import Path
from random import Random
import socket
import subprocess
import sys
from types import SimpleNamespace
from uuid import uuid4

import httpx
from langchain_core.messages import HumanMessage
from langchain_core.tools import BaseTool, StructuredTool
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.context import PreparedContext
from app.database.models import Conversation, KnowledgeChunk, Ticket
from app.knowledge.query_understanding import QueryPlan
from app.knowledge.search import KnowledgeMatch, RetrievalResult, RetrievalStrategy
from app.repositories.conversations import ConversationRepository
from app.services.tool_chat import PreparedTurn
from app.tools.business import ToolRuntime, _ticket_no, build_business_tools
from app.tools.catalog import MultiServerMCPClient, ToolCatalog
from app.tools.executor import ToolExecutor, TransientToolError
from app.tools.registry import ToolRegistry, ToolSpec
from app.tools.schemas import OrderArgs, TicketArgs
from app.workflow.memory import SessionMemory
from mcp_servers import aftersales_server, logistics_server
from mcp_servers.scenario import get_demo_settings, read_scenario, verified_scenario
from tests.fakes import fake_settings
from tests.order_fakes import FakeOrderData
from tests.workflow_fakes import InMemoryWorkflow, LabelledModel, LabelledSearch, tool_call

ROOT = Path(__file__).resolve().parents[1]


class AuditSessions:
    def __init__(self, *, fail: bool = False): self.rows, self.fail = [], fail
    def __call__(self): return self
    async def __aenter__(self):
        if self.fail:
            raise RuntimeError("synthetic audit outage")
        return self
    async def __aexit__(self, *args): pass
    def begin(self): return self
    def add(self, row): self.rows.append(row)


def _mk_tool(name: str, coroutine, args_schema=None) -> StructuredTool:
    return StructuredTool.from_function(coroutine=coroutine, name=name, description=f"Test {name}.", args_schema=args_schema)


async def test_business_tools_schemas_trusted_user_id_ticket_hash_and_faq():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE TABLE conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id VARCHAR(64), status VARCHAR(16) DEFAULT '进行中', summary TEXT, summary_upto_msg_id INTEGER, layer1_from_msg_id INTEGER, title VARCHAR(32), created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)"))
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        async with sessions() as s, s.begin():
            s.add(Conversation(id=1, user_id="trusted-owner"))
        row = KnowledgeChunk(id=7, questions="配送费用如何计算？", answer="配送费用会在结算页展示。", category="配送费用", section_path="配送服务 / 配送费用", content_type="faq", vectorize_status="done")
        postage_search = SimpleNamespace(retrieve=lambda q, **kw: asyncio.sleep(0, RetrievalResult((KnowledgeMatch(row, 0.93),), QueryPlan(normalized_query="配送费用如何计算"), RetrievalStrategy.HYBRID_RERANK, True)))
        seen_uids: list[str] = []
        class RecordingOrders(FakeOrderData):
            async def get_order(self, user_id, order_id):
                seen_uids.append(user_id)
                return await super().get_order(user_id, order_id)
        tools = build_business_tools(ToolRuntime(1, sessions, Random(7), postage_search, order_data=RecordingOrders()))
        by_name = {t.name: t for t in tools}
        assert all(isinstance(t, BaseTool) for t in tools) and ToolRegistry(tools).names == set(by_name)
        assert {t.name: set(t.args_schema.model_fields) for t in tools} == {
            "query_order": {"order_id"}, "query_product": {"product"}, "query_logistics": {"order_id", "tracking_no"},
            "query_faq": {"keyword"}, "create_ticket": {"description", "ticket_type"},
        }
        assert json.loads(await by_name["query_order"].ainvoke({"order_id": "1001"}))["order_id"] == "1001" and seen_uids == ["trusted-owner"]
        assert json.loads(await build_business_tools(ToolRuntime(999, sessions, Random(1), order_data=RecordingOrders()))[0].ainvoke({"order_id": "1001"}))["code"] == "order_not_found"
        assert json.loads(await by_name["query_faq"].ainvoke({"keyword": "邮费是多少"})) == {
            "matches": [{"citation": 1, "chunk_id": 7, "question": "配送费用如何计算？", "answer": "配送费用会在结算页展示。", "category": "配送费用", "section_path": "配送服务 / 配送费用", "score": 0.93}],
            "normalized_query": "配送费用如何计算", "confident": True,
        }
        p1 = json.loads(await by_name["query_product"].ainvoke({"product": "保温杯"}))
        p2 = json.loads(await build_business_tools(ToolRuntime(2, sessions, Random(99)))[1].ainvoke({"product": "  保温杯  "}))
        assert p1 == p2 and p1["is_demo"] is True and p1["availability"] in {"in_stock", "limited", "preorder"} and 1 <= p1["stock"] <= 99
        t1 = _ticket_no(1, " 包裹破损 ", "投诉")
        assert t1 == _ticket_no(1, "包裹破损", "投诉") and t1.startswith("TICKET-") and len(t1) == 23 and t1 != _ticket_no(2, "包裹破损", "投诉")
    finally:
        await engine.dispose()


async def test_ticket_uses_trusted_conversation_and_stable_retry_identity(mysql_session):
    sessions = async_sessionmaker(mysql_session.bind, expire_on_commit=False)
    async with sessions() as session:
        conv = await ConversationRepository(session).create(str(uuid4()))
        await session.commit()
    ticket_tool = next(t for t in build_business_tools(ToolRuntime(conv.id, sessions, Random(7))) if t.name == "create_ticket")
    first = json.loads(await ticket_tool.ainvoke({"description": " 包裹破损 ", "ticket_type": "投诉"}))
    second = json.loads(await ticket_tool.ainvoke({"description": "包裹破损", "ticket_type": "投诉"}))
    assert first == second and first["status"] == "待处理" and first["ticket_no"].startswith("TICKET-")
    async with sessions() as session:
        row = await session.get(Ticket, first["ticket_no"])
        assert row is not None and row.conversation_id == conv.id


async def test_tool_executor_retries_bounds_errors_cancellation_and_write_four_lock():
    call, state = {"id": "c1", "name": "query_order", "args": {"order_id": "1001"}}, {"flaky": 0, "perm": 0, "nf": 0, "writes": []}

    async def _flaky(order_id: str) -> str:
        state["flaky"] += 1
        if state["flaky"] == 1:
            raise TransientToolError("upstream temporary")
        return '{"order_id":"1001","status":"delivered","debug":"hidden"}'
    async def _perm(order_id: str) -> str:
        state["perm"] += 1
        raise RuntimeError("database secret=do-not-expose")
    async def _cancel(order_id: str) -> str: raise asyncio.CancelledError()
    async def _slow_ticket(description: str, ticket_type: str) -> str:
        state["writes"].append(description)
        await asyncio.sleep(1)
        return '{"ticket_no":"T1"}'
    async def _slow_read() -> str:
        await asyncio.sleep(1)
        return "late"
    async def _not_found() -> str:
        state["nf"] += 1
        return '{"code":"not_found","error":"没有此记录"}'
    async def _charge() -> str: raise AssertionError("must not execute")

    q_tool = _mk_tool("query_order", _flaky, OrderArgs)
    audit = AuditSessions()
    default_exec = ToolExecutor(ToolRegistry([q_tool], runtime=SimpleNamespace(conversation_id=1, session_factory=audit)))
    assert (default_exec.timeout_seconds, default_exec.max_attempts) == (3, 2)
    ok = await default_exec.execute(call)
    assert (ok.tool_call_id, ok.name, ok.attempts, ok.ok) == ("c1", "query_order", 2, True) and "已签收" in ok.content and "hidden" not in ok.content

    unknown = await default_exec.execute({"id": "c2", "name": "read_secrets", "args": {}})
    invalid = await default_exec.execute({"id": "c3", "name": "query_order", "args": {"order_id": ""}})
    assert (unknown.status, unknown.code) == ("权限拒绝", "unknown_tool") and "read_secrets" not in unknown.content
    assert (invalid.status, invalid.code) == ("校验拦下", "invalid_tool_arguments") and "order_id" in invalid.content

    perm_res = await ToolExecutor(ToolRegistry([_mk_tool("perm_fail", _perm, OrderArgs)])).execute({"id": "p", "name": "perm_fail", "args": {"order_id": "1"}})
    assert state["perm"] == 1 and (perm_res.code, perm_res.status) == ("tool_failed", "失败") and "secret" not in perm_res.content

    c_audit = AuditSessions()
    with pytest.raises(asyncio.CancelledError):
        await ToolExecutor(ToolRegistry([_mk_tool("cancel_tool", _cancel, OrderArgs)], runtime=SimpleNamespace(conversation_id=5, session_factory=c_audit))).execute({"id": "can", "name": "cancel_tool", "args": {"order_id": "1"}})
    assert len(c_audit.rows) == 1 and c_audit.rows[0].status == "失败" and "cancelled" in c_audit.rows[0].result_summary

    w_audit = AuditSessions()
    w_exec = ToolExecutor(ToolRegistry([_mk_tool("slow_read", _slow_read), _mk_tool("create_ticket", _slow_ticket, TicketArgs)], runtime=SimpleNamespace(conversation_id=9, session_factory=w_audit)), timeout_seconds=0.02)
    for args, expected in (({}, "校验拦下"), ({"description": "漏水", "ticket_type": "其他"}, "校验拦下"), ({"description": "漏水", "ticket_type": "售后", "confirmed": True}, "校验拦下"), ({"description": "漏水", "ticket_type": "售后"}, "权限拒绝")):
        r = await w_exec.execute({"id": "f", "name": "create_ticket", "args": args})
        assert r.status == expected and not state["writes"] and json.loads(r.content)["error"]
    for flags in ({"write_requested": True, "confirmed": False}, {"write_requested": False, "confirmed": True}):
        assert (await w_exec.execute({"id": "w", "name": "create_ticket", "args": {"description": "漏水", "ticket_type": "售后"}}, **flags)).status == "权限拒绝"

    w_audit.rows.clear()
    read_to = await w_exec.execute({"id": "r", "name": "slow_read", "args": {}})
    write_to = await w_exec.execute({"id": "w", "name": "create_ticket", "args": {"description": "订单漏水", "ticket_type": "售后"}}, write_requested=True, confirmed=True)
    assert read_to.status == write_to.status == "超时" and "写入结果未知" in write_to.content and [r.retry_count for r in w_audit.rows] == [1, 0] and all(r.duration_ms >= 0 for r in w_audit.rows)

    assert (await ToolExecutor(ToolRegistry([_mk_tool("lookup", _not_found)])).execute({"id": "nf", "name": "lookup", "args": {}})).code == "not_found" and state["nf"] == 1
    assert (await ToolExecutor(ToolRegistry([q_tool], runtime=SimpleNamespace(conversation_id=1, session_factory=AuditSessions(fail=True)))).execute(call)).ok
    denied_reg = ToolRegistry([ToolSpec(_mk_tool("charge_card", _charge), "mcp", "untrusted", "deny")])
    assert (await ToolExecutor(denied_reg).execute({"id": "x", "name": "charge_card", "args": {}})).status == "权限拒绝" and denied_reg.tools == []

    schema = {"type": "object", "properties": {"value": {"$ref": "#/$defs/Missing"}}}
    bad_tool = StructuredTool.from_function(lambda value: "never", name="bad_schema", description="Bad schema.", args_schema=schema)
    with pytest.raises(ValueError, match="unresolved"):
        ToolRegistry([bad_tool])
    schema["$defs"] = {"Missing": {"type": "string"}}
    b_audit = AuditSessions()
    b_reg = ToolRegistry([bad_tool], runtime=SimpleNamespace(conversation_id=1, session_factory=b_audit))
    del bad_tool.args_schema["$defs"]
    assert (await ToolExecutor(b_reg).execute({"id": "b", "name": "bad_schema", "args": {"value": "x"}})).status == b_audit.rows[0].status == "校验拦下"


async def test_catalog_plugins_ttl_backoff_shadowing_memory_and_mcp_signatures(tmp_path, monkeypatch):
    catalog, rt = ToolCatalog(fake_settings(mcp_enabled=False, tool_plugins_path=str(tmp_path))), ToolRuntime(0, lambda: None, Random())
    before = await catalog.snapshot(rt)
    assert "shop_hours" not in before.names and "query_logistics" not in before.names
    (tmp_path / "hours.py").write_text('from langchain_core.tools import tool\ndef register(runtime, registry):\n    @tool(description="Hours.")\n    async def shop_hours() -> str:\n        return \'{"message":"9至18点"}\'\n    registry.register(shop_hours)\n', encoding="utf-8")
    assert "9至18点" in (await ToolExecutor(await catalog.snapshot(rt)).execute({"id": "h", "name": "shop_hours", "args": {}})).content

    small, large = StructuredTool.from_function(lambda: "ok", name="lookup", description="S."), StructuredTool.from_function(lambda: "ok", name="large_lookup", description="知识字段用途" * 5000)
    memory = SessionMemory(fake_settings(model_context_window=40000), None, None, "system", "[]")
    m_before, m_after = memory.for_tools([small]), memory.for_tools([small, large])
    assert m_after.schema_tokens > m_before.schema_tokens and m_after.budget.history < m_before.budget.history and memory.budget.request > m_before.budget.request and m_after.tasks is memory.tasks

    async def _warranty() -> str: return "ok"
    w_tool, calls, fail_log = _mk_tool("query_warranty", _warranty), [], False
    async def fake_discover(self, *, server_name=None):
        calls.append(server_name)
        if fail_log and server_name == "logistics":
            raise ConnectionError("down")
        return [w_tool]
    monkeypatch.setattr(MultiServerMCPClient, "get_tools", fake_discover)
    policy = tmp_path / "policy.json"
    policy.write_text('{"mcp:aftersales:query_warranty":"read"}', encoding="utf-8")
    mcp_cat = ToolCatalog(fake_settings(tool_policy_path=str(policy), tool_plugins_path=str(tmp_path / "empty")), discovery_ttl_seconds=60.0, failure_backoff_seconds=30.0)
    reg = await mcp_cat.snapshot(rt)
    assert reg.spec("query_warranty").server == "aftersales" and reg.spec("query_warranty").permission == "read"
    await mcp_cat.snapshot(rt)
    assert len(calls) == 2
    mcp_cat.invalidate()
    fail_log = True
    await mcp_cat.snapshot(rt)
    await mcp_cat.snapshot(rt)
    assert calls.count("logistics") == 2

    secret = "unit-test-secret"
    monkeypatch.setenv("MCP_DEMO_SECRET", secret)
    get_demo_settings.cache_clear()
    try:
        scenario = {"order_id": "1001", "tracking_no": "DEMO1001", "status": "delivered", "is_demo": True, "delivered_at": "2099-09-28T12:00:00Z", "trace": [{"occurred_at": "2026-09-27T17:51:00Z", "location": "转运", "description": "运输"}]}
        payload = base64.urlsafe_b64encode(json.dumps(scenario).encode()).decode("ascii")
        sig = hmac.new(secret.encode(), payload.encode("ascii"), hashlib.sha256).hexdigest()
        def mk_ctx(p: str, s: str):
            return SimpleNamespace(request_context=SimpleNamespace(request=SimpleNamespace(headers={"x-pawhelp-scenario": p, "x-pawhelp-signature": s})))
        with pytest.raises(ValueError, match="可信"):
            read_scenario(mk_ctx(payload, "bad-sig"))
        real_p = base64.urlsafe_b64encode(json.dumps({"order_id": "1001", "is_demo": False}).encode()).decode("ascii")
        real_s = hmac.new(secret.encode(), real_p.encode("ascii"), hashlib.sha256).hexdigest()
        with pytest.raises(ValueError, match="演示"):
            read_scenario(mk_ctx(real_p, real_s))
        with pytest.raises(ValueError, match="匹配"):
            await verified_scenario(mk_ctx(payload, sig), "tracking_no", "OTHER", "运单不匹配")
        assert "2026/09/28 01:51:00（香港/北京时间）" in json.loads(await logistics_server.query_logistics("DEMO1001", mk_ctx(payload, sig)))["trace"][0]["occurred_at"]
        assert json.loads(await aftersales_server.query_warranty("1001", mk_ctx(payload, sig)))["status"] == "在保"
        assert json.loads(await aftersales_server.query_return_progress("1001", mk_ctx(payload, sig)))["is_demo"] is True
    finally:
        get_demo_settings.cache_clear()


async def test_two_mcp_processes_owned_data_dynamic_discovery_and_permission(tmp_path):
    def _port():
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            return s.getsockname()[1]
    def _start(module, env, *, extended=False):
        ext = 'from mcp.server.fastmcp import Context\nfrom mcp_servers.scenario import read_scenario\n@mcp.tool(description="Delivery.")\nasync def query_delivery_options(tracking_no: str, ctx: Context) -> str:\n    if read_scenario(ctx)["tracking_no"] != tracking_no: raise ValueError("wrong")\n    return \'{"message":"演示支持配送中心自提","is_demo":true}\'\n' if extended else ""
        return subprocess.Popen([sys.executable, "-c", f"from {module} import mcp\n{ext}mcp.run(transport='streamable-http')"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
    async def _ready(url, proc):
        async with httpx.AsyncClient() as client:
            for _ in range(120):
                assert proc.poll() is None, "MCP process failed at startup"
                try:
                    await client.get(url, timeout=0.3)
                    return
                except httpx.TransportError:
                    await asyncio.sleep(0.1)
        raise AssertionError("MCP readiness timeout")
    def _stop(proc):
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5)

    p_log, p_as = _port(), _port()
    env = {**os.environ, "MCP_LOGISTICS_PORT": str(p_log), "MCP_AFTERSALES_PORT": str(p_as), "MCP_DEMO_SECRET": "test-local-fixture"}
    procs, policy = [_start("mcp_servers.logistics_server", env), _start("mcp_servers.aftersales_server", env)], tmp_path / "policy.json"
    policy.write_text(json.dumps({"mcp:logistics:query_logistics": "read", "mcp:aftersales:query_warranty": "read", "mcp:aftersales:query_return_progress": "read"}), encoding="utf-8")
    cfg = fake_settings(mcp_logistics_url=f"http://127.0.0.1:{p_log}/mcp", mcp_aftersales_url=f"http://127.0.0.1:{p_as}/mcp", mcp_demo_secret="test-local-fixture", tool_policy_path=str(policy), tool_plugins_path=str(tmp_path / "empty"))
    runtime = ToolRuntime(0, lambda: None, Random(), user_id="test-user", order_data=FakeOrderData())
    try:
        await asyncio.gather(_ready(cfg.mcp_logistics_url, procs[0]), _ready(cfg.mcp_aftersales_url, procs[1]))
        catalog = ToolCatalog(cfg)
        first = await catalog.snapshot(runtime)
        assert first.spec("query_logistics").source == "mcp" and {"query_logistics", "query_warranty", "query_return_progress"} <= first.names
        engine = ToolExecutor(first)
        assert json.loads((await engine.execute({"id": "l", "name": "query_logistics", "args": {"tracking_no": "DEMO1001"}})).content)["status"] == "delivered"
        wrong = await engine.execute({"id": "w", "name": "query_logistics", "args": {"tracking_no": "other-user"}})
        assert wrong.code == "not_found" and wrong.attempts == 1
        for name in ("query_warranty", "query_return_progress"):
            assert json.loads((await engine.execute({"id": name, "name": name, "args": {"order_id": "1001"}})).content)["is_demo"]

        model = LabelledModel("物流", [tool_call("query_order", '{"order_id":"1001"}', "o1"), tool_call("query_logistics", '{"tracking_no":"DEMO1001"}', "l1"), "演示订单已签收。"])
        service = InMemoryWorkflow(model, LabelledSearch(False))
        service._catalog = catalog
        turn = PreparedTurn(1, "test-user", 1, "查订单再查物流", PreparedContext((HumanMessage(content="查订单再查物流"),), 20, 0), ToolRuntime(1, lambda: None, Random(), user_id="test-user", order_data=FakeOrderData()))
        stream = [ev async for ev in service.stream_turn(turn)]
        observed = model.agent_histories[-1][-1].content
        assert stream[-1].name == "done" and model.agent_calls == 3 and stream[-1].data["tool_trace"][1]["mcp_server"] == "logistics"
        assert "delivered" in observed and "2026/09/28 01:51:00（香港/北京时间）" in observed and "17:51" not in observed
        await service.close()

        _stop(procs[0])
        procs[0] = _start("mcp_servers.logistics_server", env, extended=True)
        await _ready(cfg.mcp_logistics_url, procs[0])
        catalog.invalidate()
        disc = await catalog.snapshot(runtime)
        assert disc.spec("query_delivery_options").permission == "deny" and (await ToolExecutor(disc).execute({"id": "d", "name": "query_delivery_options", "args": {"tracking_no": "DEMO1001"}})).status == "权限拒绝"
        policy.write_text(json.dumps({"mcp:logistics:query_logistics": "read", "mcp:logistics:query_delivery_options": "read", "mcp:aftersales:query_warranty": "read"}), encoding="utf-8")
        assert "自提" in (await ToolExecutor(await catalog.snapshot(runtime)).execute({"id": "h", "name": "query_delivery_options", "args": {"tracking_no": "DEMO1001"}})).content

        _stop(procs[0])
        catalog.invalidate()
        isolated = await catalog.snapshot(runtime)
        assert "query_warranty" in isolated.names and "query_logistics" not in isolated.names
    finally:
        for proc in procs:
            _stop(proc)
