from __future__ import annotations

import asyncio
from uuid import uuid4

from langchain_core.messages import AIMessageChunk
import pytest

from app.config import Settings
from app.database.models import KnowledgeChunk
from app.knowledge.evidence import EvidenceDecision
from app.knowledge.fast_cache import (
    CANONICAL_POLICY_QUERIES,
    CachedEmbedder,
    CachedKnowledgeSearch,
    CachedQueryPlanner,
    KnowledgeRevisionTracker,
)
from app.knowledge.query_understanding import QueryPlan
from app.knowledge.search import KnowledgeMatch, RetrievalResult, RetrievalStrategy
from app.schemas import ChatRequest
from app.workflow.fast_path import can_speculate_retrieval, match_fast_smalltalk
from app.workflow.graph import WorkflowChatService
from tests.order_fakes import FakeOrderData, TestToolCatalog
from tests.workflow_fakes import InMemoryWorkflow, LabelledModel, LabelledSearch, turn


def _chunk(chunk_id: int = 41) -> KnowledgeChunk:
    return KnowledgeChunk(
        id=chunk_id,
        category="退款退货",
        questions="七天无理由退货如何申请",
        answer="自签收之日起7天内可申请无理由退货。",
        section_path="退货政策 / 无理由退货",
        content_type="policy",
        vectorize_status="done",
    )


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "chat_base_url": "http://localhost:11434/v1",
        "openai_model": "deepseek-chat",
        "model_context_window": 65536,
        "openai_api_key": "fake",
        "database_url": "mysql+asyncmy://user:pass@localhost/db",
        "mcp_enabled": False,
        "observability_enabled": False,
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.mark.asyncio
async def test_l1_answer_cache_hits_on_normalized_repeat_and_invalidates_on_revision_bump() -> None:
    model = LabelledModel(
        "商品咨询",
        outputs=["7天无理由退货自签收次日起算。[1]", "更新后的7天退货规则。[1]"],
        decision={"task_kind": "general_information"},
    )
    search = LabelledSearch(True)
    revision = KnowledgeRevisionTracker()
    service = WorkflowChatService(
        settings=_settings(),
        model=model,
        session_factory=lambda: None,
        knowledge_search=search,
        order_data=FakeOrderData(),
        catalog=TestToolCatalog(),
        revision_tracker=revision,
    )
    saved: list[str] = []

    async def fake_persist(*args, **kwargs) -> int:
        saved.append(args[1])
        return 100 + len(saved)

    service._persist_workflow_answer = fake_persist

    first = [e async for e in service.stream_turn(turn("7天无理由退货怎么算？", user_id="u1"))]
    assert first[-1].name == "done"
    assert not first[-1].data.get("cache_hit")
    assert model.classifier_calls == 1
    assert model.agent_calls == 1
    assert len(search.calls) == 1

    second = [e async for e in service.stream_turn(turn("7天无理由退货怎么算", user_id="u2"))]
    assert second[-1].name == "done"
    assert second[-1].data["cache_hit"] is True
    assert second[-1].data["content"] == first[-1].data["content"]
    assert second[-1].data["sources"] == first[-1].data["sources"]
    assert any(e.name == "token" and e.data["content"] == first[-1].data["content"] for e in second)
    assert model.classifier_calls == 1
    assert model.agent_calls == 1
    assert len(search.calls) == 1

    revision.bump()
    third = [e async for e in service.stream_turn(turn("7天无理由退货怎么算？", user_id="u3"))]
    assert third[-1].name == "done"
    assert not third[-1].data.get("cache_hit")
    assert third[-1].data["content"] == "更新后的7天退货规则。[1]"
    assert model.classifier_calls == 2
    assert model.agent_calls == 2
    assert len(search.calls) == 2


@pytest.mark.asyncio
async def test_l2_caches_dedupe_embeddings_plans_and_invalidate_search_on_revision() -> None:
    embed_batches: list[list[str]] = []

    class DummyEmbedder:
        def warm(self) -> None:
            return None

        def embed(self, texts):
            batch = list(texts)
            embed_batches.append(batch)
            return [[float(len(t)), 1.0] for t in batch]

    embedder = CachedEmbedder(DummyEmbedder(), max_entries=16)
    first_vecs = embedder.embed(["运费", "退货"])
    second_vecs = embedder.embed(["退货", "保修"])
    assert embed_batches == [["运费", "退货"], ["保修"]]
    assert first_vecs[1] == second_vecs[0]

    plan_calls = 0

    class SlowPlanner:
        async def understand(self, query: str) -> QueryPlan:
            nonlocal plan_calls
            plan_calls += 1
            await asyncio.sleep(0.03)
            return QueryPlan(normalized_query=query, synonyms=["同义词"])

    planner = CachedQueryPlanner(SlowPlanner(), max_entries=16, ttl_seconds=60.0)
    for canonical in CANONICAL_POLICY_QUERIES:
        plan = await planner.understand(canonical)
        assert plan.normalized_query == canonical
    assert plan_calls == 0

    p1, p2 = await asyncio.gather(planner.understand("猫砂能退吗？"), planner.understand("猫砂能退吗"))
    assert plan_calls == 1
    assert p1 == p2

    search_calls = 0

    class DummySearch:
        async def retrieve(self, query: str, **kwargs):
            nonlocal search_calls
            search_calls += 1
            return RetrievalResult(
                (KnowledgeMatch(_chunk(), 0.9),),
                QueryPlan(normalized_query=query),
                RetrievalStrategy.HYBRID_RERANK,
                True,
            )

        async def retrieve_many(self, queries, **kwargs):
            nonlocal search_calls
            search_calls += 1
            return [
                RetrievalResult(
                    (KnowledgeMatch(_chunk(), 0.9),),
                    QueryPlan(normalized_query=q),
                    RetrievalStrategy.HYBRID_RERANK,
                    True,
                )
                for q in queries
            ]

    tracker = KnowledgeRevisionTracker()
    cached_search = CachedKnowledgeSearch(DummySearch(), tracker, max_entries=32, ttl_seconds=60.0)
    await cached_search.retrieve("运费规则？")
    await cached_search.retrieve("运费规则")
    assert search_calls == 1
    tracker.bump()
    await cached_search.retrieve("运费规则")
    assert search_calls == 2


@pytest.mark.asyncio
async def test_fast_smalltalk_skips_llm_without_matching_business_questions() -> None:
    assert match_fast_smalltalk("你好！") is not None
    assert match_fast_smalltalk("hi") is not None
    assert match_fast_smalltalk("闲聊") is None
    assert match_fast_smalltalk("你好，订单1001到哪了") is None
    assert can_speculate_retrieval("7天无理由退货怎么算？", has_prior_context=False) is True
    assert can_speculate_retrieval("我要投诉", has_prior_context=False) is False
    assert can_speculate_retrieval("订单1001到哪了", has_prior_context=False) is False

    model = LabelledModel("闲聊")
    search = LabelledSearch(True)
    service = InMemoryWorkflow(model, search)
    events = [e async for e in service.stream_turn(turn("你好！"))]
    assert events[-1].name == "done"
    assert model.classifier_calls == 0
    assert model.agent_calls == 0
    assert search.calls == []


@pytest.mark.asyncio
async def test_speculative_retrieval_and_generation_overlap_and_cancel_cleanly_on_refusal() -> None:
    in_intent = False
    in_search = False
    in_checker = False
    overlapped_retrieval = False
    overlapped_generation = False

    class DelayedModel(LabelledModel):
        def with_structured_output(self, schema, *, method):
            inner = super().with_structured_output(schema, method=method)

            class DelayedRunnable:
                async def ainvoke(self, messages):
                    nonlocal in_intent, overlapped_retrieval
                    if schema.__name__ == "IntentDecision":
                        in_intent = True
                        if in_search:
                            overlapped_retrieval = True
                        try:
                            await asyncio.sleep(0.08)
                            return await inner.ainvoke(messages)
                        finally:
                            in_intent = False
                    return await inner.ainvoke(messages)

            return DelayedRunnable()

        async def astream(self, messages):
            nonlocal overlapped_generation
            self.agent_calls += 1
            if in_checker:
                overlapped_generation = True
            await asyncio.sleep(0.05)
            yield AIMessageChunk(content="这是实测可答的政策答复。[1]")

    class DelayedSearch(LabelledSearch):
        async def retrieve(self, query, **kwargs):
            nonlocal in_search, overlapped_retrieval
            in_search = True
            if in_intent:
                overlapped_retrieval = True
            try:
                await asyncio.sleep(0.08)
                return await super().retrieve(query, **kwargs)
            finally:
                in_search = False

    class DelayedChecker:
        def __init__(self, useful: bool) -> None:
            self.useful = useful

        async def check(self, question, evidence):
            nonlocal in_checker
            in_checker = True
            try:
                await asyncio.sleep(0.08)
                return EvidenceDecision(useful=self.useful, reason="充分" if self.useful else "不足")
            finally:
                in_checker = False

    approve_model = DelayedModel("退款退货", decision={"task_kind": "general_information"})
    approve_search = DelayedSearch(True)
    approve_service = WorkflowChatService(
        settings=_settings(fast_cache_enabled=False),
        model=approve_model,
        session_factory=lambda: None,
        knowledge_search=approve_search,
        evidence_checker=DelayedChecker(useful=True),
        order_data=FakeOrderData(),
        catalog=TestToolCatalog(),
    )

    async def persist_ok(*args, **kwargs) -> int:
        return 1

    approve_service._persist_workflow_answer = persist_ok
    events = [e async for e in approve_service.stream_turn(turn("猫窝可以放进洗衣机洗吗？"))]
    assert events[-1].name == "done"
    assert "实测可答" in events[-1].data["content"]
    assert approve_model.expansion_calls == 0
    assert len(approve_search.calls) == 1
    assert overlapped_retrieval is True
    assert overlapped_generation is True

    class LeakySpeculativeModel(LabelledModel):
        async def astream(self, messages):
            self.agent_calls += 1
            yield AIMessageChunk(content="绝不能泄露的投机内容[1]")
            await asyncio.sleep(0.5)
            yield AIMessageChunk(content="后续内容")

    refuse_model = LeakySpeculativeModel("商品咨询", decision={"task_kind": "general_information"})
    refuse_service = WorkflowChatService(
        settings=_settings(fast_cache_enabled=False, speculative_generation_enabled=True),
        model=refuse_model,
        session_factory=lambda: None,
        knowledge_search=LabelledSearch(True),
        evidence_checker=DelayedChecker(useful=False),
        order_data=FakeOrderData(),
        catalog=TestToolCatalog(),
    )
    low_conf: list[str] = []

    async def persist_refuse(*args, **kwargs) -> int:
        return 2

    async def record_low(*args, **kwargs) -> None:
        low_conf.append(kwargs["source"])

    refuse_service._persist_workflow_answer = persist_refuse
    refuse_service._record_low_confidence = record_low
    refuse_events = [e async for e in refuse_service.stream_turn(turn("这个型号支持卫星定位吗？"))]
    tokens = "".join(e.data["content"] for e in refuse_events if e.name == "token")
    assert "绝不能泄露" not in tokens
    assert "不会猜测" in refuse_events[-1].data["content"]
    assert refuse_events[-1].data["suggested_actions"] == ["转人工", "建工单"]
    assert low_conf == ["retrieval_low_conf"]


@pytest.mark.asyncio
async def test_fused_multiturn_understanding_runs_single_llm_call_with_number_guard(context_sessions) -> None:
    class FusedFakeModel(LabelledModel):
        supports_fused_understanding = True

        def __init__(self) -> None:
            super().__init__("订单", ["订单1001目前状态正常。", "订单1001已签收。"])
            self.fused_calls = 0

        def with_structured_output(self, schema, *, method):
            parent = self
            if schema.__name__ == "TurnUnderstanding":
                class FusedRunnable:
                    async def ainvoke(self, messages):
                        parent.fused_calls += 1
                        return {
                            "question": "订单1001发货了吗",
                            "reference_status": "resolved",
                            "intent": "物流",
                            "confidence": 0.96,
                            "task_kind": "progress_query",
                            "requested_lookups": [],
                            "clarification_question": "",
                        }

                return FusedRunnable()
            return super().with_structured_output(schema, method=method)

    model = FusedFakeModel()
    service = WorkflowChatService(
        settings=_settings(fast_cache_enabled=False, fused_turn_understanding_enabled=True),
        model=model,
        session_factory=context_sessions,
        order_data=FakeOrderData(),
        catalog=TestToolCatalog(),
        knowledge_search=LabelledSearch(True),
    )
    user = str(uuid4())
    try:
        t1 = await service.prepare_turn(ChatRequest(user_id=user, message="查订单1001状态"))
        e1 = [e async for e in service.stream_turn(t1)]
        assert e1[-1].name == "done"
        assert model.fused_calls == 0
        assert model.classifier_calls == 1

        t2 = await service.prepare_turn(
            ChatRequest(user_id=user, conversation_id=t1.conversation_id, message="它发货了吗")
        )
        e2 = [e async for e in service.stream_turn(t2)]
        assert e2[-1].name == "done"
        assert model.fused_calls == 1
        assert model.resolution_calls == 0
        assert model.classifier_calls == 1
    finally:
        await service.close()


def test_conversation_memory_for_tools_memoizes_tool_schemas() -> None:
    service = InMemoryWorkflow(LabelledModel("订单"), LabelledSearch(True))
    tools = service._startup_registry.tools
    view1 = service._memory.for_tools(tools)
    view2 = service._memory.for_tools(tools)
    assert view1.schema_tokens == view2.schema_tokens
    assert view1.budget == view2.budget
    assert len(service._memory._for_tools_cache) == 1


@pytest.mark.asyncio
async def test_adaptive_policy_expansion_falls_back_when_direct_search_misses() -> None:
    class MissThenHitSearch:
        def __init__(self) -> None:
            self.queries: list[str] = []

        async def retrieve(self, query: str, **kwargs):
            self.queries.append(query)
            hit = "扩写后的退货规则" in query
            return RetrievalResult(
                (KnowledgeMatch(_chunk(), 0.92),) if hit else (),
                QueryPlan(normalized_query=query),
                RetrievalStrategy.HYBRID_RERANK,
                hit,
            )

    class ExpandingModel(LabelledModel):
        def with_structured_output(self, schema, *, method):
            parent = self
            if schema.__name__ == "ExpandedQueries":
                class ExpandRunnable:
                    async def ainvoke(self, messages):
                        parent.expansion_calls += 1
                        return {"queries": ["扩写后的退货规则"]}

                return ExpandRunnable()
            return super().with_structured_output(schema, method=method)

    model = ExpandingModel(
        "退款退货",
        outputs=["扩写召回后的退货答复。[1]"],
        decision={"task_kind": "general_information"},
    )
    search = MissThenHitSearch()
    service = InMemoryWorkflow(model, search)
    events = [e async for e in service.stream_turn(turn("口语化问法怎么退东西"))]
    assert events[-1].name == "done"
    assert model.expansion_calls == 1
    assert "扩写召回后的退货答复" in events[-1].data["content"]

