from __future__ import annotations

import asyncio
import contextvars
import json
import logging
from random import Random
from types import SimpleNamespace
from uuid import uuid4

import httpx
from langchain_core.messages import AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool
import pytest
from sqlalchemy import Column, DateTime, Integer, JSON, MetaData, String, Table, Text, select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database.models import RequestObservation
from app.database.session import MYSQL_UTC_INIT_COMMAND, create_async_engine_from_settings
from app.knowledge.chunking import KnowledgeDraft
from app.knowledge.evidence import EvidenceDecision
from app.knowledge.jev_evidence import INSTRUCTIONS_SHA256, JevEvidenceJudge, JevRoutedChecker
from app.llm import create_chat_model, create_fast_chat_model
from app.observability import Observability, is_allowed_self_hosted_langfuse_url
from app.prompts import CONVERSATION_KNOWLEDGE_EXTRACTION_SYSTEM_TEMPLATE, CUSTOMER_SERVICE_SYSTEM_TEMPLATE, render_conversation_knowledge_messages, render_customer_service_messages, render_workflow_system_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.knowledge import KnowledgeRepository
from app.schemas import ChatRequest
from app.services.tool_chat import ChatService
from app.tools.business import ToolRuntime, build_business_tools
from app.tools.catalog import MultiServerMCPClient, ToolCatalog
from app.tools.executor import ToolExecutor
from app.workflow.context_logging import configure_context_logging
from app.workflow.memory import ConversationMemory
from app.workflow.titles import ConversationTitles, render_title_prompt
from app.workflow.understanding import classify_intent
from mcp_servers.scenario import get_demo_settings
from tests.fakes import fake_settings
from tests.order_fakes import FakeOrderData, TestToolCatalog
from tests.workflow_fakes import InMemoryWorkflow, LabelledModel, LabelledSearch, ScriptedUnderstandingModel, make_chunk, open_workflow, run_turn, turn, wf_settings

def test_create_fast_chat_model_disables_streaming_and_uses_fast_model_override() -> None:
    fast = create_fast_chat_model(fake_settings(openai_model="deepseek-chat"))
    over = create_fast_chat_model(fake_settings(openai_model="deepseek-reasoner", fast_openai_model="deepseek-chat", fast_model_timeout_seconds=8.5))
    main = create_chat_model(fake_settings(openai_model="deepseek-chat"))
    assert (fast.streaming, fast.stream_usage, fast.model_name, fast.request_timeout, fast.max_retries) == (False, False, "deepseek-chat", 15.0, 1)
    assert (over.streaming, over.model_name, over.request_timeout, over.max_retries) == (False, "deepseek-chat", 8.5, 1)
    assert (main.streaming, main.stream_usage, main.request_timeout, main.max_retries) == (True, True, 60, 2)

async def test_first_turn_clear_question_skips_resolve_question_llm_call(context_sessions) -> None:
    model, user = LabelledModel("订单", ["请提供您需要查询的具体事项。", "订单1001已签收。"]), str(uuid4())
    async with open_workflow(context_sessions, model) as service:
        t1, e1 = await run_turn(service, ChatRequest(user_id=user, message="查询订单1001的状态"))
        assert e1[-1].name == "done" and model.resolution_calls == 0
        _, e2 = await run_turn(service, ChatRequest(user_id=user, conversation_id=t1.conversation_id, message="它发货了吗"))
        assert e2[-1].name == "done" and model.resolution_calls == 1

async def test_business_route_streams_tokens_incrementally_and_strips_action_tag(context_sessions) -> None:
    gate = asyncio.Event()
    async def _gated(model, messages):
        yield "订单1001"
        await gate.wait()
        for part in ("目前正在派送中", "。\n[建议", "选项:转人工,建工单]  "):
            yield part
    async with open_workflow(context_sessions, LabelledModel("订单", stream_fn=_gated)) as service:
        stream = service.stream_turn(await service.prepare_turn(ChatRequest(user_id=uuid4(), message="查订单1001进展")))
        assert (await anext(stream)).name == "conversation"
        first_tok = await asyncio.wait_for(anext(stream), timeout=2)
        assert first_tok.name == "token" and first_tok.data["content"] == "订单1001"
        gate.set()
        rest = [e async for e in stream]
        tokens = [first_tok.data["content"], *(e.data["content"] for e in rest if e.name == "token")]
        assert len(tokens) >= 2 and "".join(tokens) == "订单1001目前正在派送中。" and all("建议选项" not in p for p in tokens)
        assert rest[-1].name == "done" and rest[-1].data["content"] == "订单1001目前正在派送中。" and rest[-1].data["suggested_actions"] == ["转人工", "建工单"]

@pytest.mark.parametrize("route_case,intent,decision,question,stream_text,expected,actions", [
    ("business", "订单", None, "逐字流式测试订单1001", "订单1001目前正在派送中。\n[建议选项:转人工,建工单]  ", "订单1001目前正在派送中。", ["转人工", "建工单"]),
    ("knowledge", "退款退货", {"task_kind": "general_information"}, "退货规则是什么？", "签收后 7 天内支持无理由退货 [1]。", "签收后 7 天内支持无理由退货 [1]。", None),
    ("resume", "退款退货", None, "帮我退货", "签收后 7 天内支持无理由退货 [1]。", "签收后 7 天内支持无理由退货 [1]。", None),
])
async def test_char_by_char_streaming_emits_timing_ms_across_routes(context_sessions, route_case, intent, decision, question, stream_text, expected, actions) -> None:
    async def _chars(model, messages):
        for ch in stream_text:
            yield ch
    user = uuid4()
    async with open_workflow(context_sessions, LabelledModel(intent, decision=decision, stream_fn=_chars), settings=wf_settings(openai_model="deepseek-v4-flash")) as service:
        t, evs = await run_turn(service, ChatRequest(user_id=user, message=question))
        if route_case == "resume":
            sel = next(e for e in evs if e.name == "order_selection")
            evs = [e async for e in service.resume_order(str(user), t.conversation_id, "1001", int(sel.data["message_id"]))]
        tokens = [e.data["content"] for e in evs if e.name == "token"]
        assert len(tokens) >= 8 and "".join(tokens) == expected and evs[-1].name == "done" and evs[-1].data["timing_ms"]["total_ms"] >= evs[-1].data["timing_ms"]["ttft_ms"] >= 0
        assert actions is None or (evs[-1].data["suggested_actions"] == actions and all("[" not in p and "建议选项" not in p for p in tokens))

async def test_resume_order_with_non_layered_context_does_not_duplicate_prefetch_messages() -> None:
    model = ScriptedUnderstandingModel([{"intent": "物流", "confidence": 0.95, "task_kind": "progress_query"}], outputs=["订单1001已签收。"])
    service = InMemoryWorkflow(model, LabelledSearch(True))
    assert [e async for e in service.stream_turn(turn("查询订单物流", history=[HumanMessage(content="你好")]))][-1].name == "order_selection"
    assert [e async for e in service.resume_order("demo", 1, "1001", 1)][-1].name == "done" and len([m for m in model.agent_histories[-1] if isinstance(m, ToolMessage)]) == 1

async def test_lazy_tool_snapshot_mcp_ttl_backoff_policy_cache_and_demo_lru(tmp_path, monkeypatch, context_sessions) -> None:
    class CountingCatalog(TestToolCatalog):
        calls = 0
        async def snapshot(self, runtime):
            self.calls += 1
            return await super().snapshot(runtime)
    counting, user = CountingCatalog(), str(uuid4())
    async with open_workflow(context_sessions, LabelledModel("闲聊", ["此前未查过订单。"]), catalog=counting) as service:
        for msg in ("你好", "我之前查询的是哪个订单"):
            await run_turn(service, ChatRequest(user_id=user, message=msg))
        assert counting.calls == 0

    seen_users, discover_calls = [], {"logistics": 0, "aftersales": 0}
    @tool(description="Probe runtime isolation.")
    async def mcp_probe() -> str:
        from app.tools.catalog import _active_runtime
        rt = _active_runtime.get()
        seen_users.append(rt.user_id if rt else "missing")
        return '{"status":"ok"}'
    async def fake_get_tools(self, *, server_name=None):
        discover_calls[server_name] += 1
        if server_name == "aftersales":
            raise ConnectionError("aftersales down")
        return [mcp_probe]
    monkeypatch.setattr(MultiServerMCPClient, "get_tools", fake_get_tools)
    policy_path = tmp_path / "policy.json"
    policy_path.write_text(json.dumps({"mcp:logistics:mcp_probe": "deny"}), encoding="utf-8")
    catalog = ToolCatalog(fake_settings(mcp_enabled=True, tool_policy_path=str(policy_path), tool_plugins_path=str(tmp_path / "no_plugins")), discovery_ttl_seconds=30.0, failure_backoff_seconds=20.0)
    rt_a, rt_b = ToolRuntime(1, lambda: None, Random(), user_id="user-A", order_data=FakeOrderData()), ToolRuntime(2, lambda: None, Random(), user_id="user-B", order_data=FakeOrderData())
    assert (await catalog.snapshot(rt_a)).spec("mcp_probe").permission == "deny" and discover_calls == {"logistics": 1, "aftersales": 1}
    policy_path.write_text(json.dumps({"mcp:logistics:mcp_probe": "read", "unused_padding": True}), encoding="utf-8")
    reg_a, reg_b = await catalog.snapshot(rt_a), await catalog.snapshot(rt_b)
    assert discover_calls == {"logistics": 1, "aftersales": 1} and reg_a.spec("mcp_probe").permission == "read"
    assert (await ToolExecutor(reg_a).execute({"id": "c-a", "name": "mcp_probe", "args": {}})).ok and (await ToolExecutor(reg_b).execute({"id": "c-b", "name": "mcp_probe", "args": {}})).ok and seen_users == ["user-A", "user-B"]
    get_demo_settings.cache_clear()
    assert get_demo_settings() is get_demo_settings()

def test_prompts_braces_extraction_keys_and_context_logging_privacy(tmp_path, caplog) -> None:
    tricky = "萌宠{旗舰}店{raw_key}"
    assert "query_faq" not in CUSTOMER_SERVICE_SYSTEM_TEMPLATE and "source_conversation_id" in CONVERSATION_KNOWLEDGE_EXTRACTION_SYSTEM_TEMPLATE and "{items: [{source_conversation_id, question, answer}]}" in str(render_conversation_knowledge_messages("[]")[0].content)
    assert tricky in render_workflow_system_prompt(tricky) and "query_faq" not in render_workflow_system_prompt(tricky) and tricky in str(render_customer_service_messages(tricky, [HumanMessage(content="你好")])[0].content) and tricky in render_title_prompt(tricky)
    detach = configure_context_logging(tmp_path)
    try:
        assert logging.getLogger("app.workflow").propagate is False
        memory = ConversationMemory(fake_settings(openai_model="deepseek-chat"), None, None, "sys", '[{"name":"secret_schema"}]')
        with caplog.at_level(logging.INFO, logger="app.workflow.memory"):
            memory.log_context("model_ctx", 1, [HumanMessage(content="敏感手机号13800138000")])
    finally:
        detach()
    log_text = (tmp_path / "log" / "app.log").read_text(encoding="utf-8")
    assert "13800138000" not in log_text and "secret_schema" not in log_text

async def test_prepare_turn_without_stream_and_langfuse_url_validation(context_sessions) -> None:
    user = str(uuid4())
    async with open_workflow(context_sessions, LabelledModel("闲聊")) as service:
        abandoned = await service.prepare_turn(ChatRequest(user_id=user, message="未消费的请求"))
        assert not service._lock_for(user, abandoned.conversation_id).locked()
        follow_up = await asyncio.wait_for(service.prepare_turn(ChatRequest(user_id=user, conversation_id=abandoned.conversation_id, message="你好")), timeout=1.0)
        c1, c2 = await asyncio.wait_for(asyncio.gather(service.prepare_turn(ChatRequest(user_id=user, message="新会话A")), service.prepare_turn(ChatRequest(user_id=user, message="新会话B"))), timeout=1.0)
        assert c1.conversation_id != c2.conversation_id and [e async for e in service.stream_turn(follow_up)][-1].name == "done"
    for url, allowed in (("http://127.0.0.1:3000", True), ("http://localhost:3000", True), ("http://langfuse-web:3000", True), ("http://host.docker.internal:3000", True), ("http://langfuse.svc.cluster.local:3000", True), ("http://172.18.0.5:3000", True), ("https://cloud.langfuse.com", False), ("https://us.cloud.langfuse.com", False), ("https://8.8.8.8:3000", False), ("http://user:pass@localhost:3000", False), ("https://public.example.com", False)):
        assert is_allowed_self_hosted_langfuse_url(url) is allowed

async def test_observability_async_request_handles_cross_context_and_tracks_background_tokens(context_sessions) -> None:
    meta = MetaData()
    Table("request_observations", meta, Column("id", String, primary_key=True), Column("conversation_id", Integer), Column("user_message_id", Integer), Column("intent", String), Column("trace_id", String), Column("model_usage", JSON), Column("duration_ms", Integer), Column("status", String), Column("created_at", DateTime, server_default=text("CURRENT_TIMESTAMP")))
    async with context_sessions.kw["bind"].begin() as conn:
        await conn.run_sync(meta.create_all)
    cfg = fake_settings(openai_model="deepseek-chat", observability_enabled=True, langfuse_enabled=False)
    obs = Observability(cfg, context_sessions)
    scope = obs.request(SimpleNamespace(raw_question="你好", conversation_id=999, user_id="u1"))
    record = await scope.__aenter__()
    await contextvars.copy_context().run(asyncio.ensure_future, scope.__aexit__(None, None, None))
    await obs.save(record, SimpleNamespace(conversation_id=999, user_message_id=999))
    async def _run(messages, config):
        for cb in getattr(cbs := config.get("callbacks", []), "handlers", cbs):
            if hasattr(cb, "on_llm_end"):
                await cb.on_llm_end(LLMResult(generations=[[ChatGeneration(message=AIMessageChunk(content="ok", usage_metadata={"input_tokens": 42, "output_tokens": 6, "total_tokens": 48}))]]), run_id=uuid4())
        return {"title": "饮水机漏水换新"}
    user = str(uuid4())
    async with context_sessions() as session, session.begin():
        cid = (await ConversationRepository(session).create(user)).id
    titles = ConversationTitles(cfg, context_sessions, SimpleNamespace(model_name="deepseek-chat", with_structured_output=lambda s, **kw: RunnableLambda(_run)), observability=obs)
    titles.schedule(cid, user, "我买的宠物自动饮水机收到后一直漏水想换一个新的")
    await asyncio.gather(*list(titles.tasks.values()))
    async with context_sessions() as session:
        saved = list(await session.scalars(select(RequestObservation).where(RequestObservation.conversation_id == cid)))
    assert len(saved) == 1 and saved[0].intent == "后台:会话标题" and saved[0].model_usage[0]["source"] == "title" and (saved[0].model_usage[0]["input_tokens"], saved[0].model_usage[0]["output_tokens"]) == (42, 6)

async def test_query_product_offline_and_aftersales_retrieve_without_policy_hard_filter() -> None:
    t1 = next(t for t in build_business_tools(ToolRuntime(1, lambda: None, Random(1))) if t.name == "query_product")
    t2 = next(t for t in build_business_tools(ToolRuntime(2, lambda: None, Random(999))) if t.name == "query_product")
    a1, a2, b = [json.loads(await fn) for fn in (t1.ainvoke({"product": "智能喂食器 Pro"}), t1.ainvoke({"product": "智能喂食器 Pro"}), t2.ainvoke({"product": "  智能喂食器   pro "}))]
    assert a1["is_demo"] and json.loads(await t1.ainvoke({"product": "除臭猫砂盆"}))["is_demo"] and a1["availability"] == a2["availability"] == b["availability"] and a1["stock"] == a2["stock"] == b["stock"] and isinstance(ChatService, type)
    for intent, q, ctype, spath, ans in (("售后", "智能喂食器保修期是多久？怎么寄修？", "manual", "售后与保养手册 / 保修期限与寄修流程", "智能硬件整机提供 12 个月保修。"), ("退款退货", "飞轮审核补充的特殊赠品退货规则是什么？", "faq", "人工核准 FAQ / 特殊赠品退货规则", "随单赠品需与主商品一并退回。")):
        search = LabelledSearch(True, chunk=make_chunk(88, category="售后服务", questions=q, answer=ans, section_path=spath, content_type=ctype), respect_content_types=True)
        events = [e async for e in InMemoryWorkflow(LabelledModel(intent, [f"{ans}[1]"], {"task_kind": "general_information"}), search).stream_turn(turn(q))]
        assert events[-1].name == "done" and search.calls and all("content_types" not in kw for kw in search.calls) and events[-1].data["sources"][0]["section_path"] == spath and ans in events[-1].data["content"]

async def test_knowledge_repository_links_neighbors_only_within_same_section_path() -> None:
    engine, meta = create_async_engine("sqlite+aiosqlite:///:memory:"), MetaData()
    Table("knowledge_chunks", meta, Column("id", Integer, primary_key=True), Column("category", String), Column("questions", Text), Column("answer", Text), Column("section_path", String), Column("content_type", String), Column("source_kind", String, server_default=text("'manual'")), Column("source_path", String), Column("is_key_clause", Integer, server_default=text("0")), Column("prev_chunk_id", Integer), Column("next_chunk_id", Integer), Column("vector_id", String), Column("vectorize_status", String, server_default=text("'pending'")), Column("created_at", DateTime, server_default=text("CURRENT_TIMESTAMP")), Column("updated_at", DateTime, server_default=text("CURRENT_TIMESTAMP")))
    async with engine.begin() as conn:
        await conn.run_sync(meta.create_all)
    try:
        drafts = [KnowledgeDraft("售后政策", "退货条件", "第1段", section_path="售后政策 / 退货条件", content_type="policy"), KnowledgeDraft("售后政策", "退货条件", "第2段", section_path="售后政策 / 退货条件", content_type="policy"), KnowledgeDraft("MH-FD100", "清洁说明", "拆洗粮桶", section_path="MH-FD100 / 清洁保养", content_type="manual"), KnowledgeDraft("MH-LP100", "故障码", "E1说明", section_path="MH-LP100 / 故障排查", content_type="manual"), KnowledgeDraft("MH-LP100", "故障码", "E3说明", section_path="MH-LP100 / 故障排查", content_type="manual")]
        async with async_sessionmaker(engine, expire_on_commit=False)() as session, session.begin():
            rows = await KnowledgeRepository(session).add_drafts(drafts, link_neighbors=True, source_kind="markdown")
            ids = [r.id for r in rows]
            assert [(r.prev_chunk_id, r.next_chunk_id) for r in rows] == [(None, ids[1]), (ids[0], None), (None, None), (None, ids[4]), (ids[3], None)]
    finally:
        await engine.dispose()

async def test_intent_transport_degrade_turn_timeout_pool_and_jev_shadow_cancel(context_sessions, monkeypatch, tmp_path) -> None:
    for err in (TimeoutError("fast model timeout"), ConnectionError("connection reset"), httpx.ConnectTimeout("connect timed out")):
        calls = 0
        def _boom(messages, _e=err):
            nonlocal calls
            calls += 1
            raise _e
        dec = await classify_intent(LabelledModel("其他", structured={"IntentDecision": _boom}), "json_mode", "查询订单1001物流")
        assert calls == 1 and dec.intent == "其他" and dec.confidence == 0.0

    async def _hang(model, messages):
        await asyncio.sleep(10)
        yield "永不到达"
    async with open_workflow(context_sessions, LabelledModel("订单", stream_fn=_hang), settings=wf_settings(workflow_turn_timeout_seconds=0.05)) as service:
        _, evs = await asyncio.wait_for(run_turn(service, ChatRequest(user_id=uuid4(), message="查订单1001状态")), timeout=2.0)
        assert evs[-1].name == "error" and evs[-1].data["code"] == "workflow_timeout"

    captured: list[tuple[str, dict[str, object]]] = []
    monkeypatch.setattr("app.database.session.create_async_engine", lambda url, **kw: captured.append((url, kw)) or SimpleNamespace(url=url, kwargs=kw))
    create_async_engine_from_settings(fake_settings(database_url="mysql+asyncmy://u:p@127.0.0.1:3306/pawhelp"))
    assert captured[-1][1] == {"pool_pre_ping": True, "connect_args": {"init_command": MYSQL_UTC_INIT_COMMAND}, "pool_size": 10, "max_overflow": 20, "pool_recycle": 1800}
    create_async_engine_from_settings(fake_settings(database_url="mysql+asyncmy://u:p@127.0.0.1:3306/pawhelp", db_pool_size=24, db_max_overflow=48, db_pool_recycle_seconds=900))
    assert (captured[-1][1]["pool_size"], captured[-1][1]["max_overflow"], captured[-1][1]["pool_recycle"]) == (24, 48, 900)
    create_async_engine_from_settings(fake_settings(database_url="sqlite+aiosqlite:///:memory:"))
    assert all(k not in captured[-1][1] for k in ("pool_size", "max_overflow", "pool_recycle"))

    cal_path = tmp_path / "jev.json"
    cal_path.write_text(json.dumps({"purpose": "jev_evidence_sufficiency", "model": "jev-1.14.0", "instructions_sha256": INSTRUCTIONS_SHA256, "lower": 0.2, "upper": 0.8, "validation": {"passed": True}}), encoding="utf-8")
    jev_cancelled = asyncio.Event()
    async def _slow_s1(state, questions, *, model=None, timeout=None):
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            jev_cancelled.set()
            raise
    async def _fast_check(q, ev):
        await asyncio.sleep(0)
        return EvidenceDecision(useful=True, reason="LLM 判定充分")
    checker = JevRoutedChecker(SimpleNamespace(check=_fast_check), JevEvidenceJudge(SimpleNamespace(system_one=_slow_s1), model="jev-1.14.0", timeout=5.0), mode="shadow", calibration_path=cal_path)
    decision = await checker.check("包邮门槛是多少", [{"n": 1, "answer": "满99包邮"}])
    assert decision.useful is True and decision.jev == {"error": "SlowerThanLlm"} and jev_cancelled.is_set()
