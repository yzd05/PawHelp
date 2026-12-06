import asyncio
import json
from uuid import uuid4

from fastapi import FastAPI
import httpx
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.api import create_api_router
from app.context import ContextBudgetExceeded, prepare_context
from app.database.models import Conversation, ConversationSummary
from app.prompts import render_customer_service_messages
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.schemas import ChatRequest
from app.services.history import to_langchain_messages, to_public_messages
from app.workflow.memory import SUMMARY_PROMPT, ConversationMemory, SessionMemory, _allowed_summary_numbers, resolve_model_context_window
from tests.fakes import fake_settings as settings
from tests.workflow_fakes import LabelledModel, checkpoint_state, cleanup_mysql, open_workflow, run_turn, tool_call, wf_settings

def _session_model(intent: str = "闲聊", *, stream_fn=None, extra_structured=None):
    state = {"wait": asyncio.Event(), "started": asyncio.Event(), "batches": [], "fail": False}
    state["wait"].set()
    async def _summarize(messages):
        state["batches"].append(messages)
        state["started"].set()
        await state["wait"].wait()
        if state["fail"]:
            raise ValueError("synthetic summary failure")
        return {"content": "用户询问订单1001物流，随后希望申请退款，尚未处理。" if "1001" in json.dumps(json.loads(messages[-1].content)["new_interval"], ensure_ascii=False) else ""}
    def _resolve(messages):
        q = next((m.content for m in reversed(messages) if isinstance(m, HumanMessage) and not m.additional_kwargs.get("context_material")), messages[-1].content)
        if "最开始" in q:
            assert any("订单1001" in str(m.content) for m in messages if m.additional_kwargs.get("context_material")) and sum(bool(m.additional_kwargs.get("current_question")) for m in messages) == 1
            return {"question": "订单1001当前情况"}
        return {"question": q}
    async def _default_stream(model, messages):
        yield "订单1001尚需确认。"
    return LabelledModel(intent, structured={"SummaryResult": _summarize, "ResolvedQuestion": _resolve, **(extra_structured or {})}, stream_fn=stream_fn or _default_stream), state

async def _seed_long(sessions, cid: int, count: int, prefix: str = "订单1001", reply: str = "补充说明", tail: str | None = None):
    rows = []
    async with sessions() as session, session.begin():
        repo = MessageRepository(session)
        for idx in range(count):
            rows.append(await repo.add_user(cid, f"{prefix}第{idx}轮" + "业务说明" * 50))
            rows.append(await repo.add_assistant(cid, reply * 50))
        cur = await repo.add_user(cid, tail) if tail else None
    return (rows, cur) if tail else rows

def test_prompt_prepare_context_trimming_and_never_orphans_tool_result() -> None:
    rendered = render_customer_service_messages(shop_name="示例店铺", messages=[HumanMessage(content="你好")])
    assert isinstance(rendered[0], SystemMessage) and "示例店铺" in rendered[0].content and isinstance(rendered[-1], HumanMessage)
    hist = [HumanMessage(content="旧问题"), AIMessage(content="旧回答"), HumanMessage(content="新问题"), AIMessage(content="新回答"), HumanMessage(content="追问")]
    prep = prepare_context(hist, shop_name="本店", token_budget=4, token_counter=len)
    assert [type(m) for m in prep.messages] == [SystemMessage, HumanMessage, AIMessage, HumanMessage] and [m.content for m in prep.messages[1:]] == ["新问题", "新回答", "追问"] and (prep.trimmed_messages, prep.input_tokens_estimate) == (2, 4)
    with pytest.raises(ContextBudgetExceeded):
        prepare_context([HumanMessage(content="很长的问题")], shop_name="本店", token_budget=1, token_counter=len)
    tp = prepare_context([HumanMessage(content="查订单"), AIMessage(content="", tool_calls=[{"id": "call-1", "name": "query_logistics", "args": {}}]), ToolMessage(content='{"location": "Shanghai"}', tool_call_id="call-1"), AIMessage(content="订单在运输中"), HumanMessage(content="什么时候到？")], shop_name="本店", token_budget=2, token_counter=len)
    assert [type(m) for m in tp.messages] == [SystemMessage, HumanMessage] and tp.messages[-1].content == "什么时候到？" and tp.trimmed_messages == 4

def test_budget_copy_and_window_validation(caplog) -> None:
    mem = SessionMemory(settings(model_context_window=24000, model_max_output_tokens=2000, tool_result_max_tokens=1200), None, None, "系统规则", "工具定义")
    assert mem.budget.history == 24000 - mem.budget.fixed - mem.budget.peak and mem.budget.layer1 + mem.budget.layer2 == mem.budget.history
    raw = [HumanMessage(content="用户原话" * 100), AIMessage(content="回答" * 100), AIMessage(content="", tool_calls=[{"name": "query_order", "id": "call-1", "args": {}}]), ToolMessage(content="x" * 4000, name="query_order", tool_call_id="call-1")]
    comp = mem.compress(raw)
    assert comp[0].content == raw[0].content and len(comp[1].content) == 60 and "历史工具结果" in comp[3].content and len(raw[1].content) == 200 and len(raw[3].content) == 4000
    obs = json.loads(mem.tool_observation(json.dumps({"tracking_no": "DEMO1001", "order_id": "1001", "detail": "x" * 20000})))
    assert obs["tracking_no"] == "DEMO1001" and obs["truncated"]
    for name in ("deepseek-chat", "deepseek-reasoner", "deepseek-v3-0324", "deepseek-ai/DeepSeek-V3", "deepseek-v4-flash", "gpt-4o", "gpt-4.1-mini", "gpt-5-mini", "qwen-plus", "Qwen/Qwen3-32B", "claude-3-7-sonnet-20250219", "gemini-2.5-flash", "glm-4-plus"):
        m = ConversationMemory(settings(openai_model=name, model_context_window=0), None, None, "系统规则", "[]")
        assert (resolve_model_context_window(name) or 0) >= 65536 and m.window_known is True and m.budget.history > 0
        m.validate_budget()
    unknown = ConversationMemory(settings(openai_model="unknown-custom-model", model_context_window=0), None, None, "系统规则", "[]")
    tiny = ConversationMemory(settings(openai_model="deepseek-chat", model_context_window=4096), None, None, "系统规则", "[]")
    assert unknown.budget.window == 8192 and not unknown.window_known and "未知模型窗口" in caplog.text and tiny.budget.history == 0
    for bad in (unknown, tiny):
        with pytest.raises(ContextBudgetExceeded, match="MODEL_CONTEXT_WINDOW"):
            bad.validate_budget()

async def test_24_turns_full_checkpoint_and_sidebar_history(context_sessions, caplog):
    model, state = _session_model()
    user, cid = str(uuid4()), None
    caplog.set_level("DEBUG", logger="app.workflow.memory")
    async with open_workflow(context_sessions, model, settings=wf_settings(model_context_window=1_000_000)) as service:
        for idx in range(24):
            t, evs = await run_turn(service, ChatRequest(user_id=user, conversation_id=cid, message=f"第{idx}轮问候" + "你好" * 50))
            cid = t.conversation_id
            assert evs[-1].name == "done"
        full = (await checkpoint_state(service, user, cid))["messages"]
        assert len(full) == 48 and len({m.id for m in full}) == 48 and not state["batches"] and caplog.text.count("history_ctx") == 24
        async with context_sessions() as session, session.begin():
            rows, conv = await MessageRepository(session).list_ordered(cid), await ConversationRepository(session).get_owned(cid, user)
            assert len(rows) == 48 and len(to_public_messages(rows, {})) == 48 and conv.layer1_from_msg_id is None and conv.summary_upto_msg_id is None
            another = await ConversationRepository(session).create(user)
            listed = await ConversationRepository(session).list_owned(user)
            assert [r["id"] for r in listed] == [another.id, cid] and listed[1]["preview"].startswith("第0轮") and await ConversationRepository(session).list_owned(str(uuid4())) == []

async def test_async_summary_cascade_failure_and_immutable_segments(context_sessions, caplog):
    model, state = _session_model()
    state["wait"].clear()
    cfg = settings(model_context_window=24000, max_user_input_tokens=600, model_max_output_tokens=500, tool_result_max_tokens=1200)
    memory, user = SessionMemory(cfg, context_sessions, model, "系统" * 4000, "工具"), str(uuid4())
    assert memory.budget.history >= memory.budget.steady
    async with context_sessions() as session, session.begin():
        cid = (await ConversationRepository(session).create(user)).id
    rows, cur = await _seed_long(context_sessions, cid, 22, "订单1001物流之后退款", "订单1001待核实", tail="最开始那个订单后来怎么说")
    caplog.set_level("INFO", logger="app.workflow.memory")
    view = await memory.prepare(cid, user, to_langchain_messages([*rows, cur]), cur.id)
    assert view.layer1_from > 0 and view.layer2_tokens > memory.budget.layer2 and memory.count(view.messages) <= memory.budget.history
    memory.schedule(cid, user, view)
    await asyncio.wait_for(state["started"].wait(), 2)
    async with context_sessions() as session:
        assert (await session.get(Conversation, cid)).summary_upto_msg_id is None
    state["wait"].set()
    await asyncio.gather(*list(memory.tasks.values()))
    async with context_sessions() as session:
        segs, fresh = list(await session.scalars(select(ConversationSummary).where(ConversationSummary.conversation_id == cid))), await session.get(Conversation, cid)
    assert len(segs) == 1 and segs[0].content.startswith("用户询问订单1001") and fresh.summary_upto_msg_id == segs[0].upto_msg_id
    first_content, before, state["fail"] = segs[0].content, fresh.summary_upto_msg_id, True
    more, cur2 = await _seed_long(context_sessions, cid, 22, "订单1001新一轮", tail="最开始那个订单")
    view2 = await memory.prepare(cid, user, to_langchain_messages([*rows, *more, cur2]), cur2.id)
    memory.schedule(cid, user, view2)
    await asyncio.gather(*list(memory.tasks.values()))
    async with context_sessions() as session:
        assert (await session.get(Conversation, cid)).summary_upto_msg_id == before and segs[0].content == first_content
    assert "summary failed" in caplog.text and "summary done" in caplog.text
    state["fail"] = False
    memory.schedule(cid, user, view2)
    await asyncio.gather(*list(memory.tasks.values()))
    await memory._summarize(cid, user, view2)
    async with context_sessions() as session:
        all_segs = list(await session.scalars(select(ConversationSummary).where(ConversationSummary.conversation_id == cid).order_by(ConversationSummary.seq)))
        assert [s.seq for s in all_segs] == [1, 2] and all_segs[0].content == first_content and all_segs[1].from_msg_id > all_segs[0].upto_msg_id
    assert "stale_boundary" in caplog.text
    await memory.close()

async def test_summary_prompt_chinese_numerals_and_failure_cap(context_sessions):
    assert "不超过120个字" in SUMMARY_PROMPT
    allowed = _allowed_summary_numbers("顾客买了两千块的猫爬架，另一单是一万二，口述订单一零零一，还有订单1002。")
    assert {"2000", "12000", "1001", "1002"} <= allowed and "9999" not in allowed
    invocations = 0
    def _bad(messages):
        nonlocal invocations
        invocations += 1
        return {"content": "用户询问订单999999。"}
    cfg = settings(model_context_window=24000, max_user_input_tokens=600, model_max_output_tokens=500, tool_result_max_tokens=1200)
    memory, user = ConversationMemory(cfg, context_sessions, LabelledModel("闲聊", structured={"SummaryResult": _bad}), "系统" * 4000, "[]", max_summary_attempts=2), str(uuid4())
    async with context_sessions() as session, session.begin():
        cid = (await ConversationRepository(session).create(user)).id
    rows, cur = await _seed_long(context_sessions, cid, 22, tail="后续问题")
    view = await memory.prepare(cid, user, to_langchain_messages([*rows, cur]), cur.id)
    for _ in range(5):
        memory.schedule(cid, user, view)
        if memory.tasks:
            await asyncio.gather(*list(memory.tasks.values()))
    async with context_sessions() as session:
        assert invocations == 2 and (await session.get(Conversation, cid)).summary_upto_msg_id is None and list(await session.scalars(select(ConversationSummary).where(ConversationSummary.conversation_id == cid))) == []
    await memory.close()

async def test_mysql_summary_and_new_tool_trace_persistence(mysql_session):
    user = str(uuid4())
    conv = await ConversationRepository(mysql_session).create(user)
    row = await MessageRepository(mysql_session).add_user(conv.id, "订单1001查询")
    final = await MessageRepository(mysql_session).add_assistant(conv.id, "订单待核实", tool_trace=[{"call_id": "a", "name": "query_order", "label": "查询订单", "status": "succeeded"}])
    mysql_session.add(ConversationSummary(conversation_id=conv.id, seq=1, from_msg_id=row.id, upto_msg_id=final.id, content="用户询问订单1001"))
    conv.summary, conv.summary_upto_msg_id, conv.layer1_from_msg_id = "用户询问订单1001", final.id, final.id
    await mysql_session.flush()
    listed = await ConversationRepository(mysql_session).list_owned(user)
    assert len(to_public_messages([row, final], {"query_order": "查询订单"})[1].tool_trace) == 1 and listed[0]["has_summary"] is True and listed[0]["preview"] == row.content and len(await MessageRepository(mysql_session).list_ordered(conv.id)) == 2

async def test_owned_list_history_aliases_and_sidebar_title_fallback(context_sessions):
    title_state = {"calls": 0, "err": None}
    def _title(messages):
        title_state["calls"] += 1
        if title_state["err"]:
            raise title_state["err"]
        return {"title": "“猫粮软便换粮。”"}
    model, _ = _session_model(extra_structured={"TitleResult": _title, "IntentDecision": lambda msgs: {"intent": "闲聊" if "你好" in str(msgs[-1].content) else "其他", "confidence": 0.99}})
    user = str(uuid4())
    async with open_workflow(context_sessions, model, settings=wf_settings(model_context_window=1_000_000)) as service:
        async def chat(msg, cid=None):
            t, evs = await run_turn(service, ChatRequest(user_id=user, conversation_id=cid, message=msg))
            assert evs[-1].name == "done"
            await asyncio.gather(*list(service._titles.tasks.values()))
            return t.conversation_id
        titled = await chat("你好")
        assert title_state["calls"] == 0
        await chat("我家猫换了新买的猫粮以后一直软便，需要换回原来的吗", titled)
        await chat("另外狗粮有没有小颗粒的款式可以推荐一下", titled)
        short = await chat("猫砂怎么选？")
        assert title_state["calls"] == 1
        title_state["err"] = TimeoutError()
        failed = await chat("订单1001买的猫抓板到了但是少了一个配件怎么办")
        app = FastAPI()
        app.include_router(create_api_router(settings(), model, context_sessions, object(), object()))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app), base_url="http://test") as client:
            headers = {"X-Demo-User-Id": user}
            listing = {r["id"]: r for r in (await client.get("/api/conversations", headers=headers)).json()}
            assert listing[titled]["preview"] == listing[titled]["title"] == "猫粮软便换粮" and listing[short]["preview"] == "猫砂怎么选" and listing[failed]["preview"] == "订单1001买的猫抓板到了但是少了一个配件怎么办" and listing[failed]["title"] is None
            for prefix in ("api", "v1"):
                assert (await client.get(f"/{prefix}/conversations/{short}/messages", headers=headers)).json()[0]["content"] == "猫砂怎么选？" and (await client.get(f"/{prefix}/conversations/{short}/messages", headers={"X-Demo-User-Id": str(uuid4())})).status_code == 404

async def test_same_session_serialization_and_summary_reference(context_sessions):
    model, _ = _session_model()
    user = str(uuid4())
    async with open_workflow(context_sessions, model, settings=wf_settings(model_context_window=1_000_000)) as service:
        first = await service.prepare_turn(ChatRequest(user_id=user, message="订单1001的物流"))
        stream = service.stream_turn(first)
        assert (await anext(stream)).name == "conversation"
        competing = asyncio.create_task(service.prepare_turn(ChatRequest(user_id=user, conversation_id=first.conversation_id, message="最开始那个订单")))
        await asyncio.sleep(0)
        assert not competing.done() and [e async for e in stream][-1].name == "done"
        second = await asyncio.wait_for(competing, 2)
        async with context_sessions() as session, session.begin():
            conv, rows = await session.get(Conversation, first.conversation_id), await MessageRepository(session).list_ordered(first.conversation_id)
            assert [r.role for r in rows] == ["user", "assistant", "user"]
            conv.summary, conv.summary_upto_msg_id, conv.layer1_from_msg_id = "第1段：用户询问订单1001的物流，并想申请退款，尚未解决。", rows[1].id, rows[1].id
        assert [e async for e in service.stream_turn(second)][-1].name == "done" and (await checkpoint_state(service, user, first.conversation_id))["question"] == "订单1001当前情况"

async def test_partial_tool_failure_keeps_checkpoint_and_safe_trace(context_sessions, caplog):
    model, user = LabelledModel("订单", [tool_call("query_order", '{"order_id":"1001"}', "tool-1"), RuntimeError("synthetic later model error")]), str(uuid4())
    caplog.set_level("DEBUG", logger="app.workflow.memory")
    async with open_workflow(context_sessions, model, settings=wf_settings(model_context_window=32768)) as service:
        t, evs = await run_turn(service, ChatRequest(user_id=user, message="查询订单1001"))
        assert evs[-1].name == "done" and "部分查询" in evs[-1].data["content"] and len([m for m in (await checkpoint_state(service, user, t.conversation_id))["messages"] if isinstance(m, ToolMessage)]) == 1
        async with context_sessions() as session:
            rows = await MessageRepository(session).list_ordered(t.conversation_id)
            assert [r.role for r in rows] == ["user", "assistant"] and rows[-1].tool_trace[0]["call_id"] == "tool-1"
        assert sum(isinstance(m, SystemMessage) for m in model.agent_histories[0]) == 1 and "call=1" in caplog.text and "call=2" in caplog.text and f"turn={t.user_message_id}" in caplog.text

async def test_checkpoint_rebuild_from_db_restores_queried_orders_and_telemetry(context_sessions) -> None:
    seen: list[list] = []
    model = LabelledModel("订单", [tool_call("query_order", '{"order_id":"1001"}', "call-1001"), "订单1001猫爬架已签收。", "已核实订单1001。"], structured={"ResolvedQuestion": lambda msgs: (seen.append(list(msgs)), {"question": msgs[-1].content})[1]})
    cfg, user = wf_settings(model_context_window=26000, max_user_input_tokens=600, model_max_output_tokens=500, tool_result_max_tokens=1200), str(uuid4())
    async with open_workflow(context_sessions, model, settings=cfg) as service:
        t1, e1 = await run_turn(service, ChatRequest(user_id=user, message="查询订单1001"))
        assert e1[-1].name == "done" and e1[-1].data["input_tokens_estimate"] > 100
        service.set_checkpointer(InMemorySaver())
        _, e2 = await run_turn(service, ChatRequest(user_id=user, conversation_id=t1.conversation_id, message="它现在什么状态"))
        assert e2[-1].name == "done" and seen and '"order_id": "1001"' in seen[-1][1].content and '"product": "猫爬架"' in seen[-1][1].content
        vals = await checkpoint_state(service, user, t1.conversation_id)
        assert "messages" in vals and all(k not in vals for k in ("history_messages", "understanding_messages", "agent_context", "history_summary"))

async def test_done_event_reports_trimmed_messages_when_history_exceeds_budget(context_sessions) -> None:
    user, cfg = str(uuid4()), wf_settings(model_context_window=24000, max_user_input_tokens=600, model_max_output_tokens=500, tool_result_max_tokens=1200)
    async with open_workflow(context_sessions, LabelledModel("闲聊"), settings=cfg) as service:
        async with context_sessions() as session, session.begin():
            cid = (await ConversationRepository(session).create(user)).id
        await _seed_long(context_sessions, cid, 25, "长文本", "历史助手回复")
        _, evs = await run_turn(service, ChatRequest(user_id=user, conversation_id=cid, message="你好"))
        assert evs[-1].name == "done" and evs[-1].data["trimmed_messages"] > 0

async def test_24_agent_turns_mysql_and_sqlite_checkpoint_restart(mysql_session, tmp_path, caplog):
    async def _agent_stream(model, messages):
        phase = (model.agent_calls - 1) % 3
        yield tool_call("query_order", '{"order_id":"1001"}', f"call-{model.agent_calls}") if phase == 0 else (tool_call("query_logistics", json.dumps({"tracking_no": json.loads(messages[-1].content)["tracking_no"]}), f"call-{model.agent_calls}") if phase == 1 else "本轮订单与物流查询已完成。")
    model, state = _session_model("订单", stream_fn=_agent_stream)
    sessions, cfg, user, cid, ckpt = async_sessionmaker(mysql_session.bind, expire_on_commit=False), wf_settings(model_context_window=1_000_000), str(uuid4()), None, str(tmp_path / "acceptance.sqlite3")
    caplog.set_level("DEBUG", logger="app.workflow.memory")
    try:
        async with AsyncSqliteSaver.from_conn_string(ckpt) as saver, open_workflow(sessions, model, settings=cfg, checkpointer=saver) as svc:
            for idx in range(24):
                t, evs = await run_turn(svc, ChatRequest(user_id=user, conversation_id=cid, message=f"第{idx}轮，先查订单1001，再查物流，分别告诉我。"))
                cid = t.conversation_id
                assert evs[-1].name == "done" and len(evs[-1].data["tool_trace"]) == 2
            msgs = (await checkpoint_state(svc, user, cid))["messages"]
            assert len(msgs) == 144 and sum(isinstance(m, ToolMessage) for m in msgs) == 48 and len({c[0].content for c in model.agent_histories}) == 1
            assert all(svc._memory.count(c) <= svc._memory.budget.request and sum(isinstance(m, SystemMessage) for m in c) == 1 for c in model.agent_histories)
            assert all({c["id"] for m in ctx if isinstance(m, AIMessage) for c in m.tool_calls} == {m.tool_call_id for m in ctx if isinstance(m, ToolMessage)} for ctx in model.agent_histories)
        async with AsyncSqliteSaver.from_conn_string(ckpt) as saver, open_workflow(sessions, model, settings=cfg, checkpointer=saver) as svc:
            _, evs = await run_turn(svc, ChatRequest(user_id=user, conversation_id=cid, message="再查订单1001和物流"))
            msgs = (await checkpoint_state(svc, user, cid))["messages"]
            assert evs[-1].name == "done" and len(msgs) == 150 and len({m.id for m in msgs}) == 150
        async with sessions() as session:
            conv, rows = await ConversationRepository(session).get_owned(cid, user), await MessageRepository(session).list_ordered(cid)
            assert not conv.layer1_from_msg_id and not conv.summary_upto_msg_id and len(rows) == 50 and all(r.role != "tool" for r in rows) and len(to_public_messages(rows, {"query_order": "查询订单", "query_logistics": "查询物流"})[-1].tool_trace) == 2
        assert not state["batches"] and caplog.text.count("model_ctx") == 75
    finally:
        await cleanup_mysql(sessions, cids=[cid] if cid is not None else ())
