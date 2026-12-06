from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from random import Random
from typing import Annotated, Any, TypedDict
from weakref import WeakValueDictionary

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, RemoveMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from langgraph.types import Command
from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat import ChatEvent
from app.config import Settings
from app.context import ContextBudgetExceeded, PreparedContext
from app.database.models import ToolAuditLog
from app.knowledge.confidence import EvidenceGate
from app.knowledge.evidence import EvidenceSufficiencyChecker
from app.knowledge.fast_cache import KnowledgeAnswerCache, KnowledgeRevisionTracker
from app.knowledge.jev_evidence import build_evidence_checker
from app.knowledge.model_backends import build_embedder, build_reranker
from app.knowledge.pipeline import KnowledgeEvidencePipeline, QuestionSplitter
from app.knowledge.search import HybridKnowledgeSearch, KnowledgeSearch
from app.knowledge.vector_store import MilvusKnowledgeStore
from app.llm import create_fast_chat_model
from app.observability import Observability, finish_trace
from app.prompts import WORKFLOW_AGENT_RULES, render_workflow_system_prompt
from app.repositories.conversations import ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.quality import QualityRepository
from app.schemas import ChatRequest
from app.services.orders import OrderData
from app.services.tool_chat import PreparedTurn, ToolBuilder, ToolCallingChatModel, build_done_event, build_error_event, citations_are_valid
from app.tools.business import ToolRuntime, build_business_tools
from app.tools.catalog import ToolCatalog
from app.tools.registry import ToolRegistry
from app.workflow.memory import ConversationMemory
from app.workflow.nodes import ContextAwareQuestionSplitter, TurnNodes, after_agent, after_confidence_gate, after_route, after_select_order
from app.workflow.titles import ConversationTitles
from app.workflow.tool_agent import ToolAgentNodes, ticket_requested
from app.workflow.understanding import Intent, Route, extract_order_snapshot

logger = logging.getLogger(__name__)
_AGENT_RULES = WORKFLOW_AGENT_RULES
_INTERRUPT_EVENTS = {"select_order": "order_selection", "confirm_ticket": "ticket_confirmation"}
_ROUTE_MAP = {
    "cached_answer": "cached_answer", "knowledge": "retrieve", "order_knowledge": "select_order",
    "business": "agent", "select_order": "select_order", "complaint": "complaint", "smalltalk": "smalltalk", "other": "other",
}
_SIMPLE_EDGES = (
    (START, "resolve_reference"), ("resolve_reference", "classify_intent"), ("classify_intent", "route"),
    ("retrieve", "confidence_gate"), ("complaint", "log"), ("smalltalk", "log"), ("other", "log"), ("cached_answer", "log"), ("log", END),
)

class PendingWorkflowAction(ValueError):
    pass

WorkflowState = TypedDict("WorkflowState", {
    "raw_question": str, "user_message_id": int, "question": str, "messages": Annotated[list[BaseMessage], add_messages],
    "context_version": int, "layered_context": bool, "input_tokens_estimate": int, "trimmed_messages": int,
    "intent": Intent, "intent_confidence": float, "task_kind": str, "required_tools": list[str],
    "reference_status": str, "clarification_question": str, "routing_decision": str, "routing_reason": str,
    "needs_order": bool, "route": Route, "order_id": str, "order_observation": str, "refund_available": bool,
    "queries": list[str], "evidence": list[dict[str, object]], "retrieved_chunks": list[dict] | None,
    "evidence_confidence": dict, "confident": bool, "answer": str, "sources": list[dict[str, object]],
    "trace": list[dict[str, object]], "tool_records": list[tuple[dict[str, object], str]], "actions": list[str],
    "message_id": int, "pending_calls": list[dict], "agent_steps": int, "agent_reminders": int,
    "agent_next": str, "ticket_requested": bool, "cache_hit": bool,
}, total=False)

def _thread_config(user_id: str, conversation_id: int) -> dict[str, dict[str, str]]:
    return {"configurable": {"thread_id": f"{user_id}:{conversation_id}"}}

def _initial_workflow_state(turn: PreparedTurn, delta: list[BaseMessage], prev_ticket: bool) -> WorkflowState:
    return {
        "raw_question": turn.raw_question, "user_message_id": turn.user_message_id, "question": turn.raw_question,
        "messages": delta, "context_version": 7, "layered_context": turn.layered_context,
        "input_tokens_estimate": turn.prepared_context.input_tokens_estimate, "trimmed_messages": turn.prepared_context.trimmed_messages,
        "evidence": [], "sources": [], "trace": [], "tool_records": [], "actions": [], "retrieved_chunks": None,
        "evidence_confidence": {}, "answer": "", "confident": False, "intent": "其他", "intent_confidence": 0.0,
        "task_kind": "unspecified", "required_tools": [], "reference_status": "clear", "clarification_question": "",
        "routing_decision": "execute", "routing_reason": "", "needs_order": False, "order_id": "", "order_observation": "",
        "refund_available": False, "queries": [], "pending_calls": [], "agent_steps": 0, "agent_reminders": 0,
        "agent_next": "agent", "ticket_requested": ticket_requested(turn.raw_question, prev_ticket), "cache_hit": False,
    }

class WorkflowChatService:
    _citations_are_valid = staticmethod(citations_are_valid)
    _done_event = staticmethod(build_done_event)

    def __init__(
        self, *, settings: Settings, model: ToolCallingChatModel, session_factory: async_sessionmaker[AsyncSession],
        rng: Random | None = None, tool_builder: ToolBuilder = build_business_tools, knowledge_search: KnowledgeSearch | None = None,
        evidence_checker: EvidenceSufficiencyChecker | None = None, order_data: OrderData | None = None,
        checkpointer: BaseCheckpointSaver | None = None, catalog: Any = None, fast_model: Any = None,
        revision_tracker: KnowledgeRevisionTracker | None = None,
    ) -> None:
        self._settings, self._model, self._session_factory = settings, model, session_factory
        self._fast_model = fast_model if fast_model is not None else (create_fast_chat_model(settings) if isinstance(model, ChatOpenAI) else model)
        self._revision_tracker = revision_tracker or KnowledgeRevisionTracker()
        self._answer_cache = KnowledgeAnswerCache(
            self._revision_tracker, max_entries=settings.fast_cache_max_entries if settings.fast_cache_enabled else 0,
            ttl_seconds=settings.fast_cache_ttl_seconds if settings.fast_cache_enabled else 0.0,
        )
        self._rng, self._tool_builder, self._orders = rng or Random(), tool_builder, order_data or OrderData(session_factory)
        self._knowledge_search = knowledge_search or HybridKnowledgeSearch(
            session_factory, build_embedder(settings), MilvusKnowledgeStore.from_settings(settings), build_reranker(settings),
            confidence_threshold=settings.knowledge_rerank_threshold, dense_limit=settings.dense_recall_limit, bm25_limit=settings.bm25_recall_limit, rerank_limit=settings.rerank_limit,
        )
        self._checkpointer, self._observability = checkpointer or InMemorySaver(), Observability(settings, session_factory)
        self._evidence_gate, self._catalog = EvidenceGate(settings, Path(__file__).resolve().parents[2] / "knowledge"), catalog or ToolCatalog(settings, builder=tool_builder)
        self._turn_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        tools = [t for t in tool_builder(self._runtime(0, "")) if t.name not in {"query_logistics", "query_faq"}]
        self._startup_registry, self._titles = ToolRegistry(tools), ConversationTitles(settings, session_factory, self._fast_model, observability=self._observability)
        self._memory = ConversationMemory(settings, session_factory, self._fast_model, render_workflow_system_prompt(settings.shop_name), json.dumps([convert_to_openai_tool(t) for t in tools], ensure_ascii=False), observability=self._observability)
        self._evidence_pipeline = KnowledgeEvidencePipeline(
            self._knowledge_search, self._evidence_gate, evidence_checker or build_evidence_checker(settings, self._fast_model),
            ContextAwareQuestionSplitter(QuestionSplitter(self._fast_model, method=settings.structured_output_method)),
            top_k=settings.rerank_top_k, bound_text=lambda text: self._memory.bound_text(text, settings.evidence_chunk_max_tokens),
        )

    def _runtime(self, conversation_id: int, user_id: str) -> ToolRuntime:
        return ToolRuntime(conversation_id, self._session_factory, self._rng, self._knowledge_search, user_id=user_id, order_data=self._orders)

    def validate_budget(self) -> None:
        self._memory.validate_budget()

    def is_summarizing(self, conversation_id: int) -> bool:
        return self._memory.is_summarizing(conversation_id)

    def _lock_for(self, user_id: str, conversation_id: int) -> asyncio.Lock:
        if (lock := self._turn_locks.get(key := f"{user_id}:{conversation_id}")) is None:
            lock = self._turn_locks[key] = asyncio.Lock()
        return lock

    @asynccontextmanager
    async def _conversation_lock(self, user_id: str, conversation_id: int) -> AsyncIterator[None]:
        async with self._lock_for(user_id, conversation_id):
            yield

    async def prepare_turn(self, request: ChatRequest) -> PreparedTurn:
        self._memory.validate_budget()
        if (user_tokens := self._memory.count([HumanMessage(content=request.message)])) > self._settings.max_user_input_tokens:
            raise ContextBudgetExceeded("current user message exceeds max_user_input_tokens")
        user_id = str(request.user_id)
        if request.conversation_id is None:
            conversation_id, user_message_id = await self._persist_user_turn(user_id, None, request.message)
        else:
            async with self._conversation_lock(user_id, request.conversation_id):
                if await self.pending_ticket(user_id, request.conversation_id):
                    raise PendingWorkflowAction("confirm or cancel the pending ticket first")
                conversation_id, user_message_id = await self._persist_user_turn(user_id, request.conversation_id, request.message)
        user_msg = HumanMessage(content=request.message, id=f"db-{user_message_id}", additional_kwargs={"db_message_id": user_message_id})
        return PreparedTurn(
            conversation_id=conversation_id, user_id=user_id, user_message_id=user_message_id, raw_question=request.message,
            prepared_context=PreparedContext((user_msg,), user_tokens, 0), tool_runtime=self._runtime(conversation_id, user_id),
            layered_context=True, is_new_conversation=request.conversation_id is None,
        )

    async def _persist_user_turn(self, user_id: str, conversation_id: int | None, message_text: str) -> tuple[int, int]:
        async with self._session_factory() as session, session.begin():
            convs = ConversationRepository(session)
            conv = await convs.create(user_id) if conversation_id is None else await convs.get_owned(conversation_id, user_id)
            row = await MessageRepository(session).add_user(conv.id, message_text)
            return conv.id, row.id

    async def _reconstruct_history_from_db(self, conversation_id: int) -> list[BaseMessage]:
        async with self._session_factory() as session:
            rows = await MessageRepository(session).list_ordered(conversation_id)
            audit_by_call_id: dict[str, dict[str, object]] = {}
            with suppress(SQLAlchemyError):
                audits = await session.scalars(select(ToolAuditLog).where(
                    ToolAuditLog.conversation_id == conversation_id, ToolAuditLog.tool_name == "query_order", ToolAuditLog.status == "成功",
                ))
                audit_by_call_id = {a.tool_call_id: snap for a in audits if a.tool_call_id and (snap := extract_order_snapshot(a.result_summary))}
        rebuilt: list[BaseMessage] = []
        latest_user_id = 0
        for row in rows:
            if row.role == "user":
                latest_user_id = row.id
                rebuilt.append(HumanMessage(content=row.content or "", id=f"db-{row.id}", additional_kwargs={"db_message_id": row.id}))
            elif row.role == "tool":
                rebuilt.append(ToolMessage(content=row.content or "", tool_call_id=row.tool_call_id or "", id=f"db-{row.id}", additional_kwargs={"db_message_id": row.id, "turn_message_id": latest_user_id}))
            else:
                turn_id = row.reply_to_message_id or latest_user_id
                for item in row.tool_trace or []:
                    if not isinstance(item, dict) or item.get("status") != "succeeded" or item.get("name") != "query_order":
                        continue
                    call_id, payload = str(item.get("call_id") or ""), item.get("observed_order")
                    if not isinstance(payload, dict) or not payload.get("order_id"):
                        payload = audit_by_call_id.get(call_id)
                    if call_id and isinstance(payload, dict) and payload.get("order_id"):
                        rebuilt.extend((
                            AIMessage(content="", tool_calls=[{"id": call_id, "name": "query_order", "args": {"order_id": str(payload["order_id"])}}], id=f"reconstructed-ai-{row.id}-{call_id}", additional_kwargs={"turn_message_id": turn_id}),
                            ToolMessage(content=json.dumps(payload, ensure_ascii=False), tool_call_id=call_id, name="query_order", id=f"reconstructed-tool-{row.id}-{call_id}", additional_kwargs={"turn_message_id": turn_id}),
                        ))
                rebuilt.append(AIMessage(content=row.content or "", tool_calls=row.tool_calls if isinstance(row.tool_calls, list) else [], id=f"db-{row.id}", additional_kwargs={"db_message_id": row.id, "turn_message_id": turn_id}))
        return rebuilt

    async def _record_low_confidence(self, turn: PreparedTurn, *, source: str, reason: str, retrieved_chunks: list[dict] | None = None) -> None:
        async with self._session_factory() as session, session.begin():
            await QualityRepository(session).add_low_confidence(
                conversation_id=turn.conversation_id, raw_question=turn.raw_question, source=source, reason=reason,
                retrieved_chunks=retrieved_chunks, event_key=f"{source}:{turn.user_message_id}",
            )

    def _error_event(self, turn: PreparedTurn, *, code: str, message: str) -> ChatEvent:
        return build_error_event(code=code, message=message)

    async def close(self) -> None:
        await self._memory.close()
        await self._titles.close()
        await self._observability.close()

    def set_checkpointer(self, checkpointer: BaseCheckpointSaver) -> None:
        self._checkpointer = checkpointer

    def _build_graph(self, turn: PreparedTurn) -> tuple[Any, TurnNodes]:
        nodes, builder = TurnNodes(self, turn), StateGraph(WorkflowState)
        agent = ToolAgentNodes(self, turn, nodes)
        for name, node in (
            ("resolve_reference", nodes.resolve_reference), ("classify_intent", nodes.classify_intent), ("route", nodes.route),
            ("select_order", nodes.select_order), ("retrieve", nodes.retrieve), ("confidence_gate", nodes.confidence_gate),
            ("agent", agent.step), ("execute_tools", agent.execute), ("complaint", nodes.complaint),
            ("smalltalk", nodes.smalltalk), ("other", nodes.other), ("cached_answer", nodes.cached_answer_node), ("log", nodes.log_result),
        ):
            builder.add_node(name, node)
        for src, dst in _SIMPLE_EDGES:
            builder.add_edge(src, dst)
        builder.add_conditional_edges("route", after_route, _ROUTE_MAP)
        builder.add_conditional_edges("select_order", after_select_order)
        builder.add_conditional_edges("confidence_gate", after_confidence_gate, {"agent": "agent", "log": "log"})
        builder.add_conditional_edges("agent", after_agent, {"agent": "agent", "execute_tools": "execute_tools", "log": "log"})
        builder.add_conditional_edges("execute_tools", after_agent, {"agent": "agent", "log": "log"})
        return builder.compile(checkpointer=self._checkpointer), nodes

    async def _persist_workflow_answer(
        self, conversation_id: int, answer: str, actions: list[str], sources: list[dict[str, object]], *,
        related_order_id: str | None = None, tool_trace: list[dict[str, object]] | None = None,
        reply_to_message_id: int | None = None, retrieved_chunks: list[dict] | None = None,
    ) -> int:
        async with self._session_factory() as session, session.begin():
            row = await MessageRepository(session).add_assistant(
                conversation_id, answer, suggested_actions=actions, source_refs=sources, related_order_id=related_order_id,
                tool_trace=tool_trace, reply_to_message_id=reply_to_message_id, retrieved_chunks=retrieved_chunks,
            )
        return row.id

    async def stream_turn(self, turn: PreparedTurn) -> AsyncIterator[ChatEvent]:
        async with self._conversation_lock(turn.user_id, turn.conversation_id):
            async for event in self._stream_turn_locked(turn):
                yield event

    async def _stream_turn_locked(self, turn: PreparedTurn) -> AsyncIterator[ChatEvent]:
        yield ChatEvent("conversation", {"conversation_id": turn.conversation_id})
        graph, nodes = self._build_graph(turn)
        incoming = [m for m in turn.prepared_context.messages if not isinstance(m, SystemMessage)]
        if turn.is_new_conversation:
            values, delta = {}, [RemoveMessage(id=REMOVE_ALL_MESSAGES), *incoming]
        else:
            cp = await self._checkpointer.aget_tuple(_thread_config(turn.user_id, turn.conversation_id))
            values = cp.checkpoint.get("channel_values", {}) if cp else {}
            if values.get("context_version") != 7:
                rebuilt = await self._reconstruct_history_from_db(turn.conversation_id) if turn.layered_context else []
                seen = {m.id for m in rebuilt if m.id}
                delta = [RemoveMessage(id=REMOVE_ALL_MESSAGES), *rebuilt, *(m for m in incoming if m.id not in seen)]
            else:
                ids = {m.id for m in values.get("messages", [])}
                delta = [m for m in incoming if m.id not in ids]
        async for event in self._run_graph(graph, nodes, _initial_workflow_state(turn, delta, bool(values.get("ticket_requested", False))), turn):
            yield event

    async def _run_graph(self, graph: Any, nodes: TurnNodes, graph_input: object, turn: PreparedTurn) -> AsyncIterator[ChatEvent]:
        async with self._observability.request(turn) as record:
            try:
                async for event in self._run_observed_graph(graph, nodes, graph_input, turn, record):
                    if event.name == "error":
                        record["status"] = "failed"
                    yield event
            except BaseException:
                record["status"] = "cancelled"
                raise
            finally:
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(self._observability.save(record, turn))

    async def _run_observed_graph(
        self, graph: Any, nodes: TurnNodes, graph_input: object, turn: PreparedTurn, record: dict[str, Any],
    ) -> AsyncIterator[ChatEvent]:
        config, turn_timeout = _thread_config(turn.user_id, turn.conversation_id), getattr(self._settings, "workflow_turn_timeout_seconds", 90.0)
        started_at, first_token_ms = time.perf_counter(), None
        try:
            async with asyncio.timeout(turn_timeout):
                stream_cfg = {**config, "recursion_limit": 50, "callbacks": record["callbacks"],
                              "metadata": {"conversation_id": turn.conversation_id, "user_message_id": turn.user_message_id}}
                async for item in graph.astream(graph_input, config=stream_cfg, stream_mode="custom", durability="async"):
                    if isinstance(item, dict) and isinstance(item.get("name"), str):
                        ev_name, ev_data = item["name"], dict(item.get("data") or {})
                        if ev_name == "token" and first_token_ms is None and ev_data.get("content"):
                            first_token_ms = max(0, round((time.perf_counter() - started_at) * 1000))
                        elif ev_name == "done":
                            total_ms = max(0, round((time.perf_counter() - started_at) * 1000))
                            ev_data["timing_ms"] = {"ttft_ms": first_token_ms if first_token_ms is not None else total_ms, "total_ms": total_ms}
                        yield ChatEvent(ev_name, ev_data)
                snapshot = await graph.aget_state(config)
                finish_trace(record, snapshot.values)
                if snapshot.tasks:
                    record["status"] = "interrupted"
                elif snapshot.values.get("message_id"):
                    if turn.layered_context:
                        view = await nodes.memory.prepare(turn.conversation_id, turn.user_id, snapshot.values["messages"], snapshot.values["user_message_id"])
                        nodes.memory.schedule(turn.conversation_id, turn.user_id, view)
                    if snapshot.values.get("intent") != "闲聊":
                        self._titles.schedule(turn.conversation_id, turn.user_id, snapshot.values["raw_question"])
                for pending in (p for t in snapshot.tasks for p in t.interrupts):
                    if isinstance(pending.value, dict) and (ev := _INTERRUPT_EVENTS.get(str(pending.value.get("kind")))):
                        yield ChatEvent(ev, pending.value)
        except TimeoutError:
            logger.warning("workflow turn timed out after %ss conversation=%s", turn_timeout, turn.conversation_id)
            yield self._error_event(turn, code="workflow_timeout", message="客服响应超时，请稍后重试")
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("workflow execution failed conversation=%s", turn.conversation_id)
            yield self._error_event(turn, code="workflow_error", message="客服暂时无法处理，请稍后重试")
        finally:
            await nodes.cleanup()

    async def _pending_order_context(
        self, user_id: str, conversation_id: int, kind: str = "select_order",
    ) -> tuple[PreparedTurn, tuple[Any, TurnNodes], dict[str, Any]] | None:
        config = _thread_config(user_id, conversation_id)
        cp = await self._checkpointer.aget_tuple(config)
        values = cp.checkpoint.get("channel_values", {}) if cp else None
        if not isinstance(values, dict) or not isinstance(values.get("raw_question"), str) or not isinstance(values.get("messages"), list):
            return None
        messages = values["messages"]
        turn = PreparedTurn(
            conversation_id=conversation_id, user_id=user_id, user_message_id=int(values.get("user_message_id", 0)),
            raw_question=values["raw_question"], prepared_context=PreparedContext(tuple(messages), count_tokens_approximately(messages), 0),
            tool_runtime=self._runtime(conversation_id, user_id), layered_context=bool(values.get("layered_context", False)),
        )
        graph, nodes = self._build_graph(turn)
        snapshot = await graph.aget_state(config)
        return next(((turn, (graph, nodes), p.value) for t in snapshot.tasks for p in t.interrupts if isinstance(p.value, dict) and p.value.get("kind") == kind), None)

    async def _resume_pending(
        self, user_id: str, conversation_id: int, kind: str, is_valid: Callable[[dict[str, Any]], bool],
        error_msg: str, resume_value: object, *, order_id: str | None = None,
    ) -> AsyncIterator[ChatEvent]:
        async with self._conversation_lock(user_id, conversation_id):
            if (ctx := await self._pending_order_context(user_id, conversation_id, kind)) is None or not is_valid(ctx[2]):
                raise ValueError(error_msg)
            if order_id is not None:
                await self._orders.get_order(user_id, order_id)
            turn, (graph, nodes), _ = ctx
            yield ChatEvent("conversation", {"conversation_id": conversation_id})
            async for event in self._run_graph(graph, nodes, Command(resume=resume_value), turn):
                yield event

    async def pending_ticket(self, user_id: str, conversation_id: int) -> dict[str, Any] | None:
        return ctx[2] if (ctx := await self._pending_order_context(user_id, conversation_id, "confirm_ticket")) else None

    async def resume_ticket(self, user_id: str, conversation_id: int, proposal_id: str, message_id: int, confirmed: bool) -> AsyncIterator[ChatEvent]:
        async for event in self._resume_pending(user_id, conversation_id, "confirm_ticket", lambda p: p.get("message_id") == message_id and p.get("proposal_id") == proposal_id, "no matching pending ticket", {"proposal_id": proposal_id, "confirmed": confirmed}):
            yield event

    async def pending_order(self, user_id: str, conversation_id: int) -> dict[str, object] | None:
        return ctx[2] if (ctx := await self._pending_order_context(user_id, conversation_id)) else None

    async def resume_order(self, user_id: str, conversation_id: int, order_id: str, message_id: int) -> AsyncIterator[ChatEvent]:
        async for event in self._resume_pending(user_id, conversation_id, "select_order", lambda p: p.get("message_id") == message_id and order_id in {str(o["order_id"]) for o in p.get("orders", [])}, "no matching pending order", order_id, order_id=order_id):
            yield event
