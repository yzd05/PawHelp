from __future__ import annotations

import asyncio
from types import SimpleNamespace
from uuid import uuid4

from app.knowledge.evidence import EvidenceDecision
from app.knowledge.fast_cache import CANONICAL_POLICY_QUERIES, CachedEmbedder, CachedKnowledgeSearch, CachedQueryPlanner, KnowledgeRevisionTracker
from app.knowledge.query_understanding import QueryPlan
from app.knowledge.search import KnowledgeMatch, RetrievalResult, RetrievalStrategy
from app.schemas import ChatRequest
from app.workflow.fast_path import can_speculate_retrieval, match_fast_smalltalk
from tests.workflow_fakes import InMemoryWorkflow, LabelledModel, LabelledSearch, make_chunk, make_workflow, open_workflow, run_turn, turn, wf_settings

async def test_l1_answer_cache_hits_on_normalized_repeat_and_invalidates_on_revision_bump() -> None:
    model = LabelledModel("商品咨询", outputs=["7天无理由退货自签收次日起算。[1]", "更新后的7天退货规则。[1]"], decision={"task_kind": "general_information"})
    search, revision, saved = LabelledSearch(True), KnowledgeRevisionTracker(), []
    service = make_workflow(lambda: None, model, search=search, settings=wf_settings(model_context_window=65536), revision_tracker=revision)
    async def fake_persist(*args, **kwargs) -> int:
        saved.append(args[1])
        return 100 + len(saved)
    service._persist_workflow_answer = fake_persist
    first = [e async for e in service.stream_turn(turn("7天无理由退货怎么算？", user_id="u1"))]
    assert first[-1].name == "done" and not first[-1].data.get("cache_hit") and (model.classifier_calls, model.agent_calls, len(search.calls)) == (1, 1, 1)
    second = [e async for e in service.stream_turn(turn("7天无理由退货怎么算", user_id="u2"))]
    assert second[-1].name == "done" and second[-1].data["cache_hit"] is True and second[-1].data["content"] == first[-1].data["content"] and second[-1].data["sources"] == first[-1].data["sources"]
    assert any(e.name == "token" and e.data["content"] == first[-1].data["content"] for e in second) and (model.classifier_calls, model.agent_calls, len(search.calls)) == (1, 1, 1)
    revision.bump()
    third = [e async for e in service.stream_turn(turn("7天无理由退货怎么算？", user_id="u3"))]
    assert third[-1].name == "done" and not third[-1].data.get("cache_hit") and third[-1].data["content"] == "更新后的7天退货规则。[1]" and (model.classifier_calls, model.agent_calls, len(search.calls)) == (2, 2, 2)

async def test_l2_caches_dedupe_embeddings_plans_and_invalidate_search_on_revision() -> None:
    embed_batches: list[list[str]] = []
    def _embed(texts):
        embed_batches.append(batch := list(texts))
        return [[float(len(t)), 1.0] for t in batch]
    embedder = CachedEmbedder(SimpleNamespace(warm=lambda: None, embed=_embed), max_entries=16)
    v1, v2 = embedder.embed(["运费", "退货"]), embedder.embed(["退货", "保修"])
    assert embed_batches == [["运费", "退货"], ["保修"]] and v1[1] == v2[0]

    counts = {"plan": 0, "search": 0}
    async def _understand(query: str) -> QueryPlan:
        counts["plan"] += 1
        await asyncio.sleep(0.03)
        return QueryPlan(normalized_query=query, synonyms=["同义词"])
    planner = CachedQueryPlanner(SimpleNamespace(understand=_understand), max_entries=16, ttl_seconds=60.0)
    for canonical in CANONICAL_POLICY_QUERIES:
        assert (await planner.understand(canonical)).normalized_query == canonical
    assert counts["plan"] == 0
    p1, p2 = await asyncio.gather(planner.understand("猫砂能退吗？"), planner.understand("猫砂能退吗"))
    assert counts["plan"] == 1 and p1 == p2

    def _hit(q):
        return RetrievalResult((KnowledgeMatch(make_chunk(), 0.9),), QueryPlan(normalized_query=q), RetrievalStrategy.HYBRID_RERANK, True)
    async def _retrieve(query: str, **kwargs):
        counts["search"] += 1
        return _hit(query)
    async def _retrieve_many(queries, **kwargs):
        counts["search"] += 1
        return [_hit(q) for q in queries]
    tracker = KnowledgeRevisionTracker()
    cached = CachedKnowledgeSearch(SimpleNamespace(retrieve=_retrieve, retrieve_many=_retrieve_many), tracker, max_entries=32, ttl_seconds=60.0)
    await cached.retrieve("运费规则？")
    await cached.retrieve("运费规则")
    assert counts["search"] == 1
    tracker.bump()
    await cached.retrieve("运费规则")
    assert counts["search"] == 2

async def test_fast_smalltalk_skips_llm_without_matching_business_questions() -> None:
    assert match_fast_smalltalk("你好！") is not None and match_fast_smalltalk("hi") is not None and match_fast_smalltalk("闲聊") is None and match_fast_smalltalk("你好，订单1001到哪了") is None
    assert can_speculate_retrieval("7天无理由退货怎么算？", has_prior_context=False) and not can_speculate_retrieval("我要投诉", has_prior_context=False) and not can_speculate_retrieval("订单1001到哪了", has_prior_context=False)
    model, search = LabelledModel("闲聊"), LabelledSearch(True)
    events = [e async for e in InMemoryWorkflow(model, search).stream_turn(turn("你好！"))]
    assert events[-1].name == "done" and model.classifier_calls == 0 and model.agent_calls == 0 and search.calls == []

async def test_speculative_retrieval_and_generation_overlap_and_cancel_cleanly_on_refusal() -> None:
    flags = {"intent": False, "search": False, "checker": False, "ov_ret": False, "ov_gen": False}
    async def delayed_intent(messages):
        flags["intent"], flags["ov_ret"] = True, flags["ov_ret"] or flags["search"]
        try:
            await asyncio.sleep(0.08)
            return {"intent": "退款退货", "confidence": 0.95, "task_kind": "general_information"}
        finally:
            flags["intent"] = False
    async def delayed_stream(model, messages):
        flags["ov_gen"] = flags["ov_gen"] or flags["checker"]
        await asyncio.sleep(0.05)
        yield "这是实测可答的政策答复。[1]"
    class DelayedSearch(LabelledSearch):
        async def retrieve(self, query, **kwargs):
            flags["search"], flags["ov_ret"] = True, flags["ov_ret"] or flags["intent"]
            try:
                await asyncio.sleep(0.08)
                return await super().retrieve(query, **kwargs)
            finally:
                flags["search"] = False
    def _checker(useful: bool):
        async def check(q, ev):
            flags["checker"] = True
            try:
                await asyncio.sleep(0.08)
                return EvidenceDecision(useful=useful, reason="充分" if useful else "不足")
            finally:
                flags["checker"] = False
        return SimpleNamespace(check=check)
    async def persist_ok(*args, **kwargs) -> int:
        return 1

    approve_model, approve_search = LabelledModel("退款退货", structured={"IntentDecision": delayed_intent}, stream_fn=delayed_stream), DelayedSearch(True)
    approve_svc = make_workflow(lambda: None, approve_model, search=approve_search, settings=wf_settings(model_context_window=65536, fast_cache_enabled=False), evidence_checker=_checker(True))
    approve_svc._persist_workflow_answer = persist_ok
    events = [e async for e in approve_svc.stream_turn(turn("猫窝可以放进洗衣机洗吗？"))]
    assert events[-1].name == "done" and "实测可答" in events[-1].data["content"] and approve_model.expansion_calls == 0 and len(approve_search.calls) == 1 and flags["ov_ret"] and flags["ov_gen"]

    async def leaky_stream(model, messages):
        yield "绝不能泄露的投机内容[1]"
        await asyncio.sleep(0.5)
        yield "后续内容"
    low_conf: list[str] = []
    refuse_svc = make_workflow(lambda: None, LabelledModel("商品咨询", decision={"task_kind": "general_information"}, stream_fn=leaky_stream), settings=wf_settings(model_context_window=65536, fast_cache_enabled=False, speculative_generation_enabled=True), evidence_checker=_checker(False))
    refuse_svc._persist_workflow_answer = persist_ok
    async def record_low(*args, **kwargs) -> None:
        low_conf.append(kwargs["source"])
    refuse_svc._record_low_confidence = record_low
    refuse_events = [e async for e in refuse_svc.stream_turn(turn("这个型号支持卫星定位吗？"))]
    assert "绝不能泄露" not in "".join(e.data["content"] for e in refuse_events if e.name == "token")
    assert "不会猜测" in refuse_events[-1].data["content"] and refuse_events[-1].data["suggested_actions"] == ["转人工", "建工单"] and low_conf == ["retrieval_low_conf"]

async def test_fused_multiturn_understanding_runs_single_llm_call_with_number_guard(context_sessions) -> None:
    fused_calls, user = 0, str(uuid4())
    def _fused(messages):
        nonlocal fused_calls
        fused_calls += 1
        return {"question": "订单1001发货了吗", "reference_status": "resolved", "intent": "物流", "confidence": 0.96, "task_kind": "progress_query", "requested_lookups": [], "clarification_question": ""}
    model = LabelledModel("订单", ["订单1001目前状态正常。", "订单1001已签收。"], structured={"TurnUnderstanding": _fused}, supports_fused_understanding=True)
    async with open_workflow(context_sessions, model, settings=wf_settings(model_context_window=65536, fast_cache_enabled=False, fused_turn_understanding_enabled=True)) as service:
        t1, e1 = await run_turn(service, ChatRequest(user_id=user, message="查订单1001状态"))
        assert e1[-1].name == "done" and fused_calls == 0 and model.classifier_calls == 1
        _, e2 = await run_turn(service, ChatRequest(user_id=user, conversation_id=t1.conversation_id, message="它发货了吗"))
        assert e2[-1].name == "done" and fused_calls == 1 and model.resolution_calls == 0 and model.classifier_calls == 1

def test_conversation_memory_for_tools_memoizes_tool_schemas() -> None:
    service = InMemoryWorkflow(LabelledModel("订单"), LabelledSearch(True))
    tools = service._startup_registry.tools
    v1, v2 = service._memory.for_tools(tools), service._memory.for_tools(tools)
    assert v1.schema_tokens == v2.schema_tokens and v1.budget == v2.budget and len(service._memory._for_tools_cache) == 1

async def test_adaptive_policy_expansion_falls_back_when_direct_search_misses() -> None:
    async def _retrieve(query: str, **kwargs):
        hit = "扩写后的退货规则" in query
        return RetrievalResult((KnowledgeMatch(make_chunk(), 0.92),) if hit else (), QueryPlan(normalized_query=query), RetrievalStrategy.HYBRID_RERANK, hit)
    def _expand(messages):
        model.expansion_calls += 1
        return {"queries": ["扩写后的退货规则"]}
    model = LabelledModel("退款退货", ["扩写召回后的退货答复。[1]"], {"task_kind": "general_information"}, structured={"ExpandedQueries": _expand})
    events = [e async for e in InMemoryWorkflow(model, SimpleNamespace(retrieve=_retrieve)).stream_turn(turn("口语化问法怎么退东西"))]
    assert events[-1].name == "done" and model.expansion_calls == 1 and "扩写召回后的退货答复" in events[-1].data["content"]
