from contextlib import asynccontextmanager
import inspect
import json
from random import Random

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy import delete, select

from app.context import PreparedContext
from app.database.models import (
    Conversation, ConversationSummary, KnowledgeChunk, LowConfidenceQuestion, Message,
    Order, RefundRequest, RequestObservation, Shipment, ShipmentEvent, Ticket, ToolAuditLog,
)
from app.knowledge.evidence import EvidenceDecision
from app.knowledge.query_understanding import QueryPlan
from app.knowledge.search import KnowledgeMatch, RetrievalResult, RetrievalStrategy
from app.services.tool_chat import PreparedTurn
from app.tools.business import ToolRuntime
from app.workflow.graph import WorkflowChatService
from tests.fakes import fake_settings
from tests.order_fakes import FakeOrderData, TestToolCatalog

class _FnRunnable:
    def __init__(self, fn):
        self._fn = fn

    async def ainvoke(self, messages, config=None):
        res = self._fn(messages)
        return await res if inspect.isawaitable(res) else res

def tool_calls_chunk(*calls: tuple[str, str, str]) -> AIMessageChunk:
    return AIMessageChunk(content="", tool_call_chunks=[{"name": n, "args": a, "id": cid, "index": i, "type": "tool_call_chunk"} for i, (n, a, cid) in enumerate(calls)])

def tool_call(name: str, args: str, call_id: str) -> AIMessageChunk:
    return tool_calls_chunk((name, args, call_id))

def make_chunk(chunk_id: int = 41, *, category: str = "退款退货", questions: str = "七天无理由退货如何申请", answer: str = "签收后七天内可申请退货。", section_path: str = "退货政策 / 无理由退货", content_type: str = "policy") -> KnowledgeChunk:
    return KnowledgeChunk(id=chunk_id, category=category, questions=questions, answer=answer, section_path=section_path, content_type=content_type, vectorize_status="done")

def pipeline_default(schema_name: str, messages):
    return {"KnowledgeSubquestions": {"queries": [str(messages[-1].content)]}, "EvidenceDecision": {"useful": True, "reason": "证据可回答问题"}, "TitleResult": {"title": "测试会话标题"}}.get(schema_name)

def wf_settings(**overrides: object):
    return fake_settings(**{"openai_model": "deepseek-chat", "mcp_enabled": False, "observability_enabled": False, **overrides})

class FixedEvidenceChecker:
    def __init__(self, useful: bool = True) -> None:
        self.useful = useful

    async def check(self, question, evidence):
        return EvidenceDecision(useful=self.useful, reason="证据足够" if self.useful else "缺少答案")

class LabelledModel:
    def __init__(self, intent: str, outputs=(), decision=None, *, structured=None, stream_fn=None, supports_fused_understanding: bool = False) -> None:
        self.intent, self.decision, self.outputs = intent, decision or {}, list(outputs)
        self._structured, self._stream_fn = dict(structured or {}), stream_fn
        if supports_fused_understanding:
            self.supports_fused_understanding = True
        self.classifier_calls = self.resolution_calls = self.expansion_calls = self.agent_calls = 0
        self.agent_histories, self.tool_names = [], []

    def with_structured_output(self, schema, *, method=None, **kwargs):
        name = schema.__name__
        if name in self._structured:
            return _FnRunnable(self._structured[name])

        def _handle(messages):
            if (default := pipeline_default(name, messages)) is not None:
                return default
            if name == "ResolvedQuestion":
                self.resolution_calls += 1
                return {"question": messages[-1].content}
            if name == "ExpandedQueries":
                self.expansion_calls += 1
                return {"queries": [messages[-1].content]}
            self.classifier_calls += 1
            return {"intent": self.intent, "confidence": 0.95, **self.decision}

        return _FnRunnable(_handle)

    def bind_tools(self, tools, **kwargs):
        self.tool_names = [tool.name for tool in tools]
        return self

    async def astream(self, messages):
        self.agent_calls += 1
        self.agent_histories.append(list(messages))
        if self._stream_fn is not None:
            async for chunk in self._stream_fn(self, messages):
                yield chunk if isinstance(chunk, AIMessageChunk) else AIMessageChunk(content=chunk)
            return
        assert self.outputs, "unexpected agent model call"
        item = self.outputs.pop(0)
        if isinstance(item, BaseException):
            raise item
        yield item if isinstance(item, AIMessageChunk) else AIMessageChunk(content=item)

class ScriptedUnderstandingModel(LabelledModel):
    def __init__(self, decisions, outputs=(), resolution=None, **kwargs):
        super().__init__("其他", outputs, **kwargs)
        self.decisions, self.resolution, self.inputs = list(decisions), resolution, []

    def with_structured_output(self, schema, *, method=None, **kwargs):
        name = schema.__name__
        if name == "ExpandedQueries" or name in self._structured:
            return super().with_structured_output(schema, method=method, **kwargs)

        def _handle(messages):
            if (default := pipeline_default(name, messages)) is not None:
                return default
            self.inputs.append((name, messages))
            if name == "ResolvedQuestion":
                return self.resolution or {"question": messages[-1].content}
            self.classifier_calls += 1
            assert self.decisions, "classifier exceeded its bounded call count"
            return self.decisions.pop(0)

        return _FnRunnable(_handle)

class KeywordModel(LabelledModel):
    def __init__(self):
        self.structured: list[tuple[str, str]] = []
        async def _reply(model, messages):
            yield "可以查看本次政策依据，具体能否退还要核对订单条件。[1]"
        super().__init__("其他", stream_fn=_reply)

    def with_structured_output(self, schema, *, method=None, **kwargs):
        name = schema.__name__

        def _handle(messages):
            if (default := pipeline_default(name, messages)) is not None:
                return default
            q = str(messages[-1].content)
            self.structured.append((name, q))
            if name == "ResolvedQuestion":
                return {"question": {"它能退吗": "订单1001的猫爬架能退吗", "能退吗": "订单9999能退吗"}.get(q, q)}
            if name == "ExpandedQueries":
                return {"queries": ["猫爬架退货政策", "退货办理条件", "猫爬架退货政策"]}
            if q == "怪问题":
                return {"intent": "物流", "confidence": "high"}
            for kw, intent, conf in (("退", "退款退货", 0.95), ("售后", "售后", 0.94), ("物流", "物流", 0.96)):
                if kw in q:
                    return {"intent": intent, "confidence": conf}
            return {"intent": "其他", "confidence": 0.2}

        return _FnRunnable(_handle)

class LabelledSearch:
    def __init__(self, confident: bool = True, *, chunk: KnowledgeChunk | None = None, respect_content_types: bool = False) -> None:
        self.confident, self.chunk, self.respect_content_types = confident, chunk, respect_content_types
        self.calls: list[dict[str, object]] = []
        self.queries: list[tuple[str, dict[str, object]]] = []

    async def retrieve(self, query, **kwargs):
        self.calls.append(kwargs)
        self.queries.append((query, kwargs))
        chunk, allowed = self.chunk or make_chunk(), kwargs.get("content_types")
        ok = self.confident and not (self.respect_content_types and allowed is not None and chunk.content_type not in allowed)
        return RetrievalResult((KnowledgeMatch(chunk, 0.9),) if ok else (), QueryPlan(normalized_query=query), RetrievalStrategy.HYBRID_RERANK, ok)

class InMemoryWorkflow(WorkflowChatService):
    def __init__(self, model, search):
        super().__init__(settings=fake_settings(), model=model, session_factory=lambda: None, knowledge_search=search, checkpointer=InMemorySaver(), order_data=FakeOrderData(), catalog=TestToolCatalog())
        self.saved, self.low_confidence = [], []

    async def _persist_workflow_answer(self, conversation_id, answer, actions, sources, *, related_order_id=None, tool_trace=None, reply_to_message_id=None, retrieved_chunks=None):
        self.saved.append((answer, actions))
        return 20 + len(self.saved)

    async def _record_low_confidence(self, turn, *, source, reason, retrieved_chunks=None):
        self.low_confidence.append(source)

def make_workflow(session_factory, model, *, search=None, settings=None, catalog=None, **kwargs) -> WorkflowChatService:
    return WorkflowChatService(settings=settings or wf_settings(), model=model, session_factory=session_factory, order_data=FakeOrderData(), catalog=catalog or TestToolCatalog(), knowledge_search=search if search is not None else LabelledSearch(True), **kwargs)

@asynccontextmanager
async def open_workflow(session_factory, model, **kwargs):
    service = make_workflow(session_factory, model, **kwargs)
    try:
        yield service
    finally:
        await service.close()

def turn(question: str, history=(), *, user_id: str = "demo") -> PreparedTurn:
    return PreparedTurn(1, user_id, 1, question, PreparedContext((SystemMessage(content="安全客服"), *history, HumanMessage(content=question)), 50, 0), ToolRuntime(1, lambda: None, Random(0), user_id=user_id, order_data=FakeOrderData()))

async def run_turn(service, request):
    prepared = await service.prepare_turn(request)
    return prepared, [e async for e in service.stream_turn(prepared)]

async def run_example(intent, question, outputs=(), confident=True, decision=None):
    model, search = LabelledModel(intent, outputs, decision), LabelledSearch(confident)
    service = InMemoryWorkflow(model, search)
    prepared = PreparedTurn(1, "example-user", 1, question, PreparedContext((SystemMessage(content="You are a safe assistant."), HumanMessage(content=question)), 30, 0), ToolRuntime(1, lambda: None, Random(0), search, user_id="example-user", order_data=service._orders))
    return service, model, search, [e async for e in service.stream_turn(prepared)]

async def run_script(question, decisions, *, outputs=(), resolution=None, history=(), confident=True):
    model, search = ScriptedUnderstandingModel(decisions, outputs, resolution), LabelledSearch(confident)
    service = InMemoryWorkflow(model, search)
    return service, model, search, [e async for e in service.stream_turn(turn(question, history))]

async def checkpoint_state(service, user_id: str = "demo", conversation_id: int = 1) -> dict:
    return (await service._checkpointer.aget_tuple({"configurable": {"thread_id": f"{user_id}:{conversation_id}"}})).checkpoint["channel_values"]

def parse_sse(text: str) -> list[tuple[str, dict[str, object]]]:
    return [(ls[0].removeprefix("event: "), json.loads(ls[1].removeprefix("data: "))) for b in text.strip().split("\n\n") if (ls := b.splitlines())]

async def cleanup_mysql(sessions, *, cids=(), users=()) -> None:
    cids, users = list(cids), list(users)
    if not cids and not users:
        return
    async with sessions() as session, session.begin():
        for cls in ((RequestObservation, ToolAuditLog, RefundRequest, Ticket, LowConfidenceQuestion, ConversationSummary, Message) if cids else ()):
            await session.execute(delete(cls).where(cls.conversation_id.in_(cids)))
        if cids:
            await session.execute(delete(Conversation).where(Conversation.id.in_(cids)))
        if users:
            tracking = select(Shipment.tracking_no).where(Shipment.user_id.in_(users))
            await session.execute(delete(ShipmentEvent).where(ShipmentEvent.tracking_no.in_(tracking)))
            await session.execute(delete(Shipment).where(Shipment.user_id.in_(users)))
            await session.execute(delete(Order).where(Order.user_id.in_(users)))
