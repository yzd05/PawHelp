import asyncio
from random import Random
from uuid import uuid4

from httpx import ASGITransport, AsyncClient
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.context import PreparedContext
from app.database.models import Ticket, ToolAuditLog
from app.main import create_app
from app.services.tool_chat import PreparedTurn
from app.tools.business import ToolRuntime
from app.tools.executor import ToolExecutor
from app.workflow.tool_agent import ticket_requested
from tests.order_fakes import FakeOrderData
from tests.workflow_fakes import InMemoryWorkflow, LabelledModel, LabelledSearch, cleanup_mysql, open_workflow, parse_sse, run_example, tool_call, tool_calls_chunk, wf_settings

@pytest.mark.parametrize("confirmed,uncertain", [(True, False), (False, False), (True, True)])
async def test_preview_refresh_resume_owned_once_and_cancel_audit(mysql_session, tmp_path, monkeypatch, confirmed, uncertain):
    sessions, user = async_sessionmaker(mysql_session.bind, expire_on_commit=False), str(uuid4())
    model = LabelledModel("人工", ["请描述需要登记的问题。", tool_call("create_ticket", '{"description":"订单1001漏水，承诺三天退款（编造草稿）","ticket_type":"售后"}', "ticket-proposal-1")])
    model._structured["IntentDecision"] = lambda msgs: {"intent": "售后" if model.agent_calls else "人工", "confidence": 0.95}
    cfg = wf_settings(model_context_window=100000, tool_timeout_seconds=1 if uncertain else 3)
    if uncertain:
        import app.workflow.tool_agent as agent_module
        orig_builder = agent_module.build_business_tools
        def slow_builder(runtime):
            tools = orig_builder(runtime)
            wt = next(t for t in tools if t.name == "create_ticket")
            orig = wt.coroutine
            async def slow_write(description, ticket_type):
                await orig(description, ticket_type)
                await asyncio.sleep(5)
            wt.coroutine = slow_write
            return tools
        monkeypatch.setattr(agent_module, "build_business_tools", slow_builder)
    ckpt, cid = str(tmp_path / "ticket-confirmation.sqlite3"), None
    try:
        async with AsyncSqliteSaver.from_conn_string(ckpt) as saver, open_workflow(sessions, model, settings=cfg, checkpointer=saver) as service:
            app = create_app(settings=cfg, model=model, session_factory=sessions, tool_chat_service=service)
            async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
                first = await client.post("/v1/chat/stream", json={"user_id": user, "message": "帮我建个工单"})
                cid = next(d["conversation_id"] for _, d in parse_sse(first.text) if "conversation_id" in d)
                assert "请描述" in first.text and "ticket_confirmation" not in first.text
                second = await client.post("/v1/chat/stream", json={"user_id": user, "conversation_id": cid, "message": "订单1001饮水机漏水，请售后联系"})
                assert "ticket_confirmation" in second.text
                preview = (await client.get(f"/v1/conversations/{cid}/pending-ticket", headers={"X-Demo-User-Id": user})).json()["confirmation"]
                assert preview["description"] == "订单1001饮水机漏水，请售后联系" and model.agent_calls == 2
                async with sessions() as session:
                    assert not list(await session.scalars(select(Ticket).where(Ticket.conversation_id == cid))) and not list(await session.scalars(select(ToolAuditLog).where(ToolAuditLog.conversation_id == cid)))
                assert (await client.post("/v1/chat/stream", json={"user_id": user, "conversation_id": cid, "message": "你好"})).status_code == 409
                payload, path = {"user_id": user, "message_id": preview["message_id"], "proposal_id": preview["proposal_id"], "confirmed": confirmed}, f"/v1/conversations/{cid}/confirm-ticket"
                assert (await client.post(path, json={**payload, "user_id": str(uuid4())})).status_code == 404 and (await client.post(path, json={**payload, "proposal_id": "forged"})).status_code == 409
        async with AsyncSqliteSaver.from_conn_string(ckpt) as saver, open_workflow(sessions, model, settings=cfg, checkpointer=saver) as restored:
            app2 = create_app(settings=cfg, model=model, session_factory=sessions, tool_chat_service=restored)
            async with AsyncClient(transport=ASGITransport(app=app2), base_url="http://test") as resumed:
                result = await resumed.post(path, json=payload)
                assert (await resumed.post(path, json=payload)).status_code == 409 and "done" in result.text and "ticket_confirmation" not in result.text and model.agent_calls == 2
                assert ("结果暂时无法确认" if uncertain else "TICKET-" if confirmed else "已取消") in result.text
                assert (await resumed.get(f"/v1/conversations/{cid}/pending-ticket", headers={"X-Demo-User-Id": user})).json()["pending"] is False
        async with sessions() as session:
            tickets = list(await session.scalars(select(Ticket).where(Ticket.conversation_id == cid)))
            logs = list(await session.scalars(select(ToolAuditLog).where(ToolAuditLog.conversation_id == cid)))
            assert len(tickets) == int(confirmed) and len(logs) == 1 and logs[0].status == ("超时" if uncertain else "成功" if confirmed else "权限拒绝")
            assert logs[0].retry_count == 0 and logs[0].tool_call_id == preview["proposal_id"] and logs[0].arguments["description"] == preview["description"]
    finally:
        await cleanup_mysql(sessions, cids=[cid] if cid else ())

async def test_invalid_tool_args_and_ticket_authorization_guards():
    _, m1, _, s1 = await run_example("订单", "查订单1001", [tool_call("query_order", '{"order_id":123}', "invalid"), tool_call("query_order", '{"order_id":"1001"}', "corrected"), "已查询订单1001。"])
    assert s1[-1].name == "done" and m1.agent_calls == 3 and [t["status"] for t in s1[-1].data["tool_trace"]] == ["failed", "succeeded"] and "校验拦下" in str(m1.agent_histories[1][-1].content)
    _, _, _, s2 = await run_example("人工", "转人工，不要建工单", [tool_call("create_ticket", '{"description":"用户未请求","ticket_type":"咨询"}', "unauthorized"), "您可以点击转人工。[建议选项:转人工]"])
    assert not any(e.name == "ticket_confirmation" for e in s2) and s2[-1].name == "done" and s2[-1].data["suggested_actions"] == ["转人工"] and s2[-1].data["tool_trace"][0]["status"] == "failed"
    _, m3, _, s3 = await run_example("人工", "帮我建个工单", [tool_call("create_ticket", '{"description":"订单1001漏水，用户从未说过","ticket_type":"售后"}', "fabricated"), "请先描述您遇到的具体问题。"])
    assert not any(e.name == "ticket_confirmation" for e in s3) and s3[-1].name == "done" and m3.agent_calls == 2 and "尚未提供具体问题" in m3.agent_histories[-1][-1].content

@pytest.mark.parametrize("question", ["查订单1001是否还在保", "订单1001在保吗", "订单1001退货进度到哪了"])
async def test_dynamic_aftersales_queries_bypass_policy_gate(question):
    _, _, search, stream = await run_example("售后", question, ["需要使用演示售后查询工具。"], confident=False, decision={"task_kind": "progress_query"})
    assert stream[-1].name == "done" and not search.calls

def test_write_request_is_explicit_not_a_hypothetical():
    for q, prev, exp in (("帮我建个工单", False, True), ("转人工，不要建工单", True, False), ("如果我请你创建工单会怎样", False, False), ("工单是什么", False, False), ("订单1001饮水机漏水", True, True)):
        assert ticket_requested(q, prev) is exp

async def test_execution_cap_audits_all_and_failed_prefetch_blocks_refund(monkeypatch):
    audit = []
    async def capture(self, result, spec, args, error, duration):
        audit.append(result)
    monkeypatch.setattr(ToolExecutor, "_audit", capture)
    _, model, _, stream = await run_example("订单", "查订单1001", [tool_calls_chunk(*(("query_order", '{"order_id":"1001"}', f"cap-{i}") for i in range(4)))])
    assert stream[-1].name == "done" and model.agent_calls == 1 and len(stream[-1].data["tool_trace"]) == 4 and len(audit) == 4 and all(r.status == "权限拒绝" and r.attempts == 0 for r in audit)

    class UnavailableOrders(FakeOrderData):
        async def list_orders(self, user_id):
            return await FakeOrderData().list_orders(user_id)
        async def get_order(self, user_id, order_id):
            raise ConnectionError("controlled outage")

    service = InMemoryWorkflow(LabelledModel("退款退货", ["目前无法确认订单情况，通用政策可参考证据。[1]"]), LabelledSearch(True))
    service._orders = UnavailableOrders()
    prepared = PreparedTurn(1, "test", 1, "订单1001能退吗", PreparedContext((HumanMessage(content="订单1001能退吗"),), 20, 0), ToolRuntime(1, lambda: None, Random(), user_id="test", order_data=service._orders))
    res = [e async for e in service.stream_turn(prepared)]
    assert res[-1].name == "done" and res[-1].data["tool_trace"][0]["status"] == "failed" and "申请退款" not in res[-1].data["suggested_actions"]
    await service.close()
