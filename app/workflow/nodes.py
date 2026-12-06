from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from datetime import UTC, datetime
import json
import logging
import re
from typing import Any
from uuid import uuid4

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from app.context import ContextBudgetExceeded
from app.knowledge.search import RetrievalStrategy
from app.observability import record_intent
from app.repositories.orders import OrderNotFound
from app.services.tool_chat import _KNOWLEDGE_REFUSAL, _KNOWLEDGE_REFUSAL_ACTIONS, PreparedTurn, build_done_event
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.workflow.fast_path import (
    FIRST_TURN_PRONOUN_RE as _NEEDS_FIRST_TURN_RESOLVE, SpeculativeGeneration, can_speculate_retrieval, cancel_task, match_fast_smalltalk,
)
from app.workflow.tool_agent import build_initial_agent_context
from app.workflow.understanding import (
    IntentDecision, ResolvedQuestion, classify_intent, expand_queries, explicit_history_recall, explicit_order_ambiguity,
    explicit_order_id, explicit_order_ids, extract_order_snapshot, order_like_numbers, plan_route, resolve_question, understand_turn, understanding_history,
)

logger = logging.getLogger(__name__)
_POLICY_INTENTS, _LOOKUP_INTENTS = {"退款退货", "售后"}, {"订单", "物流"}
_ACTION_POLICY_TAIL_RE = re.compile(
    r"(?:帮我|给我|我要|我想|麻烦|请|申请|想)?\s*(?:退货|退款|退钱|退掉|退单|换货|取消(?:订单)?|撤单)"
    r"(?:\s*(?:或者?|或|/|、|和)\s*(?:退货|退款|退钱|退掉|退单|换货|取消(?:订单)?|撤单))?\s*[。！!]*$"
)
_QUESTION_MARKER_RE = re.compile(r"[?？]|(?:吗|呢|么)\s*[。！!]*$|怎么|如何|多少|多久|谁|哪|能否|可否|可以.*吗|还能")
_BARE_RETURN_QUERY_RE = re.compile(r"(?:退货|退款|退钱|取消(?:订单)?|撤单)")
_EXTRA_CONDITION_RE = re.compile(r"拆封|破损|坏|裂|漏|故障|保修|维修|换货|发票|安装|回收|上门|偏远|运费|邮费|积分|优惠券|价保|定制|生鲜|猫砂")
_ORDER_STATUS_POLICY = {
    "pending_payment": ("待付款未发货", "订单处于待付款未发货状态，需覆盖：订单可以修改或取消吗（订单未发货前可在我的订单自助取消）、如何申请退款。"),
    "processing": ("已付款待发货", "订单处于已付款待发货状态，需覆盖：订单可以修改或取消吗（订单未发货前可在我的订单自助取消）、如何申请退款。"),
    "shipped": ("已发货运输中尚未签收", "订单已发货在途尚未签收，需同时覆盖：订单可以修改或取消吗（已发货可拒收后走退款流程）、拒收后的退款、无理由退货适用范围。"),
}
_ORDER_CLEANUPS = (
    (re.compile(r"^针对用户本次明确选择的订单\s*\d{4,20}\s*[:：]\s*"), ""),
    (re.compile(r"[（(]\s*(?:订单(?:号)?|单号)\s*#?\s*\d{4,20}\s*[)）]"), ""),
    (re.compile(r"(?:订单(?:号)?|单号)\s*[:：#]?\s*\d{4,20}\s*的?|\d{4,20}\s*号?\s*订单\s*的?"), ""),
    (re.compile(r"[,，]\s*(?=(?:帮我|给我|我要|我想|麻烦|请|申请|想))"), " "),
    (re.compile(r"\s+"), " "),
)
_STATUS_REWRITES = (
    ("状态为已发货", "已发货订单能否取消或拒收退款，以及签收后无理由退货规则是什么？"),
    ("状态为待付款", "订单未发货前可以取消吗，以及如何申请退款？"),
    ("状态为已付款待发货", "订单未发货前可以取消吗，以及如何申请退款？"),
    ("状态为已签收", "是否符合无理由退货期限条件，以及如何申请退款？"),
)
_DETERMINISTIC_SUBQUERIES = (
    ("已发货订单能否取消或拒收退款，以及签收后无理由退货规则是什么？", ["订单可以修改或取消吗", "拒收后的退款", "无理由退货适用范围"]),
    ("订单未发货前可以取消吗，以及如何申请退款？", ["订单可以修改或取消吗", "如何申请退款"]),
    ("是否符合无理由退货期限条件，以及如何申请退款？", ["无理由退货适用范围", "如何申请退款"]),
)
_SOURCE_KEYS = ("number", "chunk_id", "category", "section_path")
PRE_SPLIT_QUERIES: ContextVar[list[str] | None] = ContextVar("PRE_SPLIT_QUERIES", default=None)

@contextmanager
def _pre_split_scope(pre_split: list[str] | None) -> Iterator[None]:
    token = PRE_SPLIT_QUERIES.set(pre_split) if pre_split is not None else None
    try:
        yield
    finally:
        if token is not None:
            PRE_SPLIT_QUERIES.reset(token)

def _order_policy_context(raw_observation: str) -> tuple[str, str]:
    try:
        obs = json.loads(raw_observation) if raw_observation else None
    except (TypeError, ValueError):
        return "", ""
    if not isinstance(obs, dict) or obs.get("error") or obs.get("code"):
        return "", ""
    product, status = str(obs.get("product") or obs.get("item") or "").strip(), str(obs.get("status") or "").strip()
    if status in _ORDER_STATUS_POLICY:
        state_desc, hint = _ORDER_STATUS_POLICY[status]
    elif status == "delivered":
        days_note = ""
        if isinstance(delivered_at := obs.get("delivered_at"), str) and delivered_at:
            with suppress(ValueError):
                dt = datetime.fromisoformat(delivered_at.replace("Z", "+00:00"))
                days_note = f"满{max(0, int((datetime.now(UTC) - (dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt)).total_seconds() // 86400))}天"
        state_desc = f"已签收{days_note}"
        hint = f"订单{state_desc}，需覆盖：自签收之日起7天无理由退货适用范围、如何申请退款、换货与保修政策。"
    else:
        state_desc, hint = str(obs.get("status_label") or "").strip(), ""
    return ("·".join(p for p in (f"商品{product}" if product else "", f"状态为{state_desc}" if state_desc else "") if p), hint)

def _order_policy_question(question: str, summary_tag: str) -> str:
    if not summary_tag:
        return question
    cleaned = question
    for pattern, repl in _ORDER_CLEANUPS:
        cleaned = pattern.sub(repl, cleaned).strip()
    cleaned = cleaned or question
    has_q, no_extra = bool(_QUESTION_MARKER_RE.search(cleaned)), not _EXTRA_CONDITION_RE.search(cleaned)
    bare_action = not has_q and bool(_ACTION_POLICY_TAIL_RE.search(cleaned)) and no_extra
    bare_query = has_q and bool(_BARE_RETURN_QUERY_RE.search(cleaned)) and no_extra
    tags = _STATUS_REWRITES if bare_action else (_STATUS_REWRITES[:3] if bare_query else ())
    if matched := next((text for key, text in tags if key in summary_tag), None):
        cleaned = matched
    elif bare_action or (not has_q and _ACTION_POLICY_TAIL_RE.search(cleaned)):
        cleaned = cleaned.rstrip("。！! ") + "的适用规则是什么？"
    return f"（已核实{summary_tag}）{cleaned}"

class ContextAwareQuestionSplitter:
    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def split_uncached(self, question: str) -> list[str]:
        return await self._inner.split(question)

    async def split(self, question: str) -> list[str]:
        return list(cached) if (cached := PRE_SPLIT_QUERIES.get()) is not None else await self._inner.split(question)

def _deterministic_order_subqueries(summary_tag: str, eval_question: str) -> list[str] | None:
    if not summary_tag:
        return None
    for suffix, extra in _DETERMINISTIC_SUBQUERIES:
        if eval_question.endswith(suffix):
            return [eval_question, *extra]
    if "状态为已签收" in summary_tag and not _EXTRA_CONDITION_RE.search(eval_question) and re.search(r"能退|退货|退款|无理由", eval_question):
        return [eval_question, "无理由退货适用范围", "如何申请退款"]
    return None

class TurnNodes:
    def __init__(self, service: Any, turn: PreparedTurn) -> None:
        self.service, self.turn = service, turn
        self._registry = self._memory = self.history_messages = self.understanding_messages = self.agent_context = None
        self.cached_answer = self.fused_intent_decision = self.fast_smalltalk_decision = None
        self._speculative_gather_task = self._resources_task = self._speculative_generation = None
        self.history_summary = self._speculative_gather_question = ""
        self.cache_eligible, self.cache_start_revision = False, 0

    @property
    def memory(self) -> Any:
        return self._memory or self.service._memory

    async def _load_resources(self) -> tuple[ToolRegistry, Any]:
        registry = await self.service._catalog.snapshot(self.turn.tool_runtime)
        memory = self.service._memory.for_tools(registry.tools)
        if self.turn.layered_context and memory.budget.history <= 0:
            raise ContextBudgetExceeded()
        self._registry, self._memory = registry, memory
        return registry, memory

    def prefetch_resources(self) -> None:
        if self._registry is None and self._resources_task is None:
            self._resources_task = asyncio.create_task(self._load_resources())

    async def resources(self) -> tuple[ToolRegistry, Any]:
        if self._registry is not None:
            return self._registry, self._memory
        if self._resources_task is not None:
            task, self._resources_task = self._resources_task, None
            return await task
        return await self._load_resources()

    def pop_speculative_generation(self) -> SpeculativeGeneration | None:
        spec, self._speculative_generation = self._speculative_generation, None
        return spec

    async def _cancel_speculative_gather(self) -> None:
        task, self._speculative_gather_task, self._speculative_gather_question = self._speculative_gather_task, None, ""
        await cancel_task(task)

    async def cleanup(self) -> None:
        await self._cancel_speculative_gather()
        res_task, self._resources_task = self._resources_task, None
        await cancel_task(res_task)
        if (spec := self.pop_speculative_generation()) is not None:
            await spec.cancel()

    async def load_history(self, state: dict[str, Any]) -> tuple[list[BaseMessage], str, int]:
        if self.history_messages is not None:
            return self.history_messages, self.history_summary, int(state.get("trimmed_messages", 0))
        if self.turn.is_new_conversation:
            self.history_messages, self.history_summary = [], ""
            return [], "", 0
        if self.turn.layered_context:
            prior_count = sum(len(msgs) for _, msgs in self.memory.groups(state["messages"], state["user_message_id"]))
            view = await self.memory.prepare(self.turn.conversation_id, self.turn.user_id, state["messages"], state["user_message_id"])
            history, summary, trimmed = list(view.messages), view.summary, max(0, prior_count - len(view.messages))
        else:
            cid = state.get("user_message_id")
            history = [m for m in state["messages"] if not isinstance(m, SystemMessage) and m.content != state["raw_question"] and (not cid or (m.additional_kwargs.get("turn_message_id") != cid and m.additional_kwargs.get("db_message_id") != cid))]
            summary, trimmed = "", self.turn.prepared_context.trimmed_messages
        self.history_messages, self.history_summary = history, summary
        return history, summary, trimmed

    def _resolved_payload(self, shared: list[BaseMessage], trimmed: int, question: str, status: str = "clear", clarification: str = "") -> dict[str, object]:
        return {"question": question, "reference_status": status, "clarification_question": clarification,
                "input_tokens_estimate": max(1, self.memory.count(shared)), "trimmed_messages": trimmed}

    async def resolve_reference(self, state: dict[str, Any]) -> dict[str, object]:
        s, turn, raw = self.service, self.turn, state["raw_question"]
        logger.info("workflow node=resolve_reference conversation=%s", turn.conversation_id)
        history, summary, trimmed = await self.load_history(state)
        collecting = bool(state.get("ticket_requested"))
        shared = self.understanding_messages = understanding_history(history, raw, summary=summary, collecting_ticket=collecting)
        s._memory.log_context("history_ctx", turn.conversation_id, shared, summary, turn_id=state["user_message_id"])
        has_prior = bool(history) or bool(summary) or collecting
        self.cache_eligible = (
            not has_prior and s._settings.fast_cache_enabled and not explicit_history_recall(raw)
            and not explicit_order_ids(raw) and not explicit_order_ambiguity(raw) and not _NEEDS_FIRST_TURN_RESOLVE.search(raw)
        )
        if self.cache_eligible:
            self.cache_start_revision = s._answer_cache.revision
            if (hit := s._answer_cache.get(raw, model_name=s._settings.openai_model, shop_name=s._settings.shop_name)) is not None:
                self.cached_answer = hit
                logger.info("workflow cache_hit=l1 conversation=%s", turn.conversation_id)
                return self._resolved_payload(shared, trimmed, raw)
        if not has_prior and s._settings.fast_path_enabled and (fast_st := match_fast_smalltalk(raw)) is not None:
            self.fast_smalltalk_decision = fast_st
            logger.info("workflow fast_path=smalltalk conversation=%s", turn.conversation_id)
            return self._resolved_payload(shared, trimmed, raw)
        res = await self._resolve(raw, shared, has_prior_context=has_prior)
        if not has_prior and res.reference_status == "clear" and s._settings.speculative_retrieval_enabled and can_speculate_retrieval(res.question, has_prior_context=False) and callable(getattr(s._evidence_pipeline, "gather", None)):
            self._speculative_gather_question = res.question
            self._speculative_gather_task = asyncio.create_task(s._evidence_pipeline.gather(res.question, strategy=RetrievalStrategy.HYBRID_RERANK, limit=s._settings.rerank_top_k))
            self.prefetch_resources()
        logger.info("workflow resolved question=%s reference_status=%s", res.question, res.reference_status)
        return self._resolved_payload(shared, trimmed, res.question, res.reference_status, res.clarification_question)

    def _sanitize_resolution(self, raw: str, shared: list[BaseMessage], res: ResolvedQuestion) -> ResolvedQuestion:
        known = order_like_numbers("\n".join(str(m.content) for m in shared if isinstance(m, HumanMessage)))
        if not order_like_numbers(res.question).issubset(known) or self.service._memory.count([HumanMessage(content=res.question)]) > self.service._settings.max_user_input_tokens:
            logger.warning("workflow resolver invented an order-like number; using raw question")
            res = ResolvedQuestion(question=raw)
        if res.reference_status == "ambiguous":
            res = res.model_copy(update={"question": raw})
        if len(requested := explicit_order_ids(raw)) == 1 and explicit_order_ids(res.question) != requested:
            res = res.model_copy(update={"question": raw})
            logger.info("workflow current_order_binding preserved order=%s", requested[0])
        return res

    async def _resolve(self, raw: str, shared: list[BaseMessage], *, has_prior_context: bool) -> ResolvedQuestion:
        if clarification := explicit_order_ambiguity(raw):
            logger.info("workflow ambiguity_guard conversation=%s reason=multiple_explicit_orders", self.turn.conversation_id)
            return ResolvedQuestion(question=raw, reference_status="ambiguous", clarification_question=clarification)
        if explicit_history_recall(raw):
            return ResolvedQuestion(question=raw)
        if not has_prior_context and not _NEEDS_FIRST_TURN_RESOLVE.search(raw):
            return ResolvedQuestion(question=raw, reference_status="clear")
        s = self.service
        if has_prior_context and s._settings.fused_turn_understanding_enabled and (
            isinstance(s._fast_model, ChatOpenAI) or bool(getattr(s._fast_model, "supports_fused_understanding", False))
        ):
            try:
                res, self.fused_intent_decision = await understand_turn(s._fast_model, s._settings.structured_output_method, raw, shared)
                return self._sanitize_resolution(raw, shared, res)
            except Exception:
                logger.exception("workflow fused understanding failed conversation=%s", self.turn.conversation_id)
                self.fused_intent_decision = None
        try:
            return self._sanitize_resolution(raw, shared, await resolve_question(s._fast_model, s._settings.structured_output_method, raw, shared))
        except Exception:
            logger.exception("workflow reference resolution failed conversation=%s", self.turn.conversation_id)
            return ResolvedQuestion(question=raw)

    async def classify_intent(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info("workflow node=classify_intent conversation=%s", self.turn.conversation_id)
        if (hit := self.cached_answer) is not None:
            record_intent(hit.intent)
            return {"intent": hit.intent, "intent_confidence": hit.intent_confidence, "task_kind": hit.task_kind, "required_tools": [], "clarification_question": ""}
        if (decision := self.fast_smalltalk_decision or self.fused_intent_decision) is None:
            try:
                if (msgs := self.understanding_messages) is None:
                    history, summary, _ = await self.load_history(state)
                    msgs = self.understanding_messages = understanding_history(history, state["raw_question"], summary=summary, collecting_ticket=bool(state.get("ticket_requested")))
                decision = await classify_intent(self.service._fast_model, self.service._settings.structured_output_method, state["question"], msgs)
            except Exception:
                logger.exception("workflow intent parsing failed conversation=%s", self.turn.conversation_id)
                return {"intent": "其他", "intent_confidence": 0.0}
        record_intent(decision.intent)
        return {
            "intent": decision.intent, "intent_confidence": decision.confidence, "task_kind": decision.task_kind,
            "required_tools": list(decision.requested_lookups) if decision.intent in _LOOKUP_INTENTS else [],
            "clarification_question": "" if self.fast_smalltalk_decision is not None else (state.get("clarification_question") or decision.clarification_question),
        }

    async def route(self, state: dict[str, Any]) -> dict[str, object]:
        if self.cached_answer is not None:
            return {"route": "knowledge", "routing_decision": "cached_hit", "routing_reason": "l1_answer_cache", "needs_order": False, "clarification_question": "", "ticket_requested": False}
        collecting = bool(state.get("ticket_requested")) and state["intent"] in {"人工", "售后", "投诉"}
        decision = IntentDecision(intent=state["intent"], confidence=state["intent_confidence"], task_kind=state.get("task_kind", "unspecified"), clarification_question=state.get("clarification_question", ""))
        resolution = ResolvedQuestion(question=state["question"], reference_status=state.get("reference_status", "clear"), clarification_question=state.get("clarification_question", ""))
        plan = plan_route(decision, resolution, collecting_ticket=collecting)
        if plan.route != "knowledge" or plan.decision != "execute":
            await self._cancel_speculative_gather()
        cid = self.turn.conversation_id
        logger.info("workflow node=route intent=%s destination=%s conversation=%s", state["intent"], plan.route, cid)
        logger.info(
            "routing_decision conversation=%s raw=%s resolved=%s intent=%s confidence=%s task_kind=%s decision=%s reason=%s needs_order=%s",
            cid, json.dumps(state["raw_question"], ensure_ascii=False), json.dumps(state["question"], ensure_ascii=False),
            state["intent"], state["intent_confidence"], decision.task_kind, plan.decision, plan.reason, plan.needs_order,
        )
        return {
            "route": plan.route, "routing_decision": plan.decision, "routing_reason": plan.reason, "needs_order": plan.needs_order,
            "clarification_question": plan.clarification,
            "ticket_requested": collecting and plan.route == "business" and (state["intent"] == "人工" or plan.reason == "ticket_description_continuation"),
        }

    async def cached_answer_node(self, state: dict[str, Any]) -> dict[str, object]:
        if (hit := self.cached_answer) is None:
            return {"answer": _KNOWLEDGE_REFUSAL, "sources": [], "actions": list(_KNOWLEDGE_REFUSAL_ACTIONS)}
        return {
            "queries": list(hit.queries), "sources": [dict(i) for i in hit.sources], "retrieved_chunks": [dict(i) for i in hit.retrieved_chunks],
            "evidence_confidence": dict(hit.evidence_confidence), "confident": True, "answer": hit.answer, "actions": list(hit.actions), "cache_hit": True,
        }

    async def select_order(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info("workflow node=select_order conversation=%s", self.turn.conversation_id)
        ambiguous = state.get("routing_reason") == "ambiguous_order"
        order_id = None if ambiguous else explicit_order_id(state["question"])
        choices = await self.service._orders.list_orders(self.turn.user_id)
        valid_ids = {str(o["order_id"]) for o in choices}
        if order_id not in valid_ids:
            order_id = str(interrupt({"kind": "select_order", "message_id": state["user_message_id"], "message": "请先选择您需要查询或办理的订单；标有“演示订单”的记录仅供功能体验。", "orders": choices}))
            if order_id not in valid_ids:
                raise ValueError("invalid selected order")
        call, content, ok, status = await self._prefetch_order(order_id)
        if (obs := json.loads(content)).get("code") == "order_not_found":
            raise OrderNotFound("没有找到您的这笔订单")
        question = (
            f"针对用户本次明确选择的订单 {order_id}：{state['question']}" if ambiguous
            else (state["question"] if explicit_order_id(state["question"]) == order_id else f"{state['question']}（订单 {order_id}）")
        )
        tag = {"turn_message_id": state["user_message_id"]}
        return {
            "question": question, "order_id": order_id, "order_observation": content,
            "refund_available": ok and obs.get("status") in {"paid", "processing", "shipped", "delivered"},
            "trace": [status], "tool_records": [(call, content)],
            "messages": [
                AIMessage(content="", tool_calls=[call], id=f"prefetch-ai-{call['id']}", additional_kwargs=tag),
                ToolMessage(content=content, tool_call_id=call["id"], name="query_order", id=f"prefetch-result-{call['id']}", additional_kwargs=tag),
            ],
        }

    async def _prefetch_order(self, order_id: str) -> tuple[dict[str, object], str, bool, dict[str, object]]:
        s, turn = self.service, self.turn
        tool = next(t for t in s._tool_builder(turn.tool_runtime) if t.name == "query_order")
        executor = ToolExecutor(ToolRegistry([tool], runtime=turn.tool_runtime), timeout_seconds=s._settings.tool_timeout_seconds, max_attempts=s._settings.tool_max_attempts)
        call: dict[str, object] = {"id": f"order-prefetch-{uuid4().hex}", "name": "query_order", "args": {"order_id": order_id}}
        writer, status = get_stream_writer(), {"call_id": call["id"], "name": "query_order", "label": "查询订单"}
        writer({"name": "tool_status", "data": {**status, "status": "running"}})
        try:
            result = await executor.execute(call)
        except Exception:
            writer({"name": "tool_status", "data": {**status, "status": "failed"}})
            raise
        rs = "succeeded" if result.ok else "failed"
        writer({"name": "tool_status", "data": {**status, "status": rs}})
        return call, result.content, result.ok, {**status, "status": rs}

    def _pack_evidence(self, pipeline: Any, matches: Any) -> tuple[list[dict[str, object]], list[dict[str, object]], list[dict[str, object]]]:
        evidence = pipeline.evidence(matches)
        sources = [{k: item[k] for k in _SOURCE_KEYS} for item in evidence]
        snapshot = [{**item, "answer": match.chunk.answer} for item, match in zip(evidence, matches)][: self.service._settings.observation_snapshot_limit]
        return evidence, sources, snapshot

    async def _start_speculative_generation(
        self, state: dict[str, Any], evidence: list[dict[str, object]], sources: list[dict[str, object]],
    ) -> SpeculativeGeneration | None:
        if not self.service._settings.speculative_generation_enabled or state.get("required_tools"):
            return None
        registry, memory = await self.resources()
        history, summary, trimmed = await self.load_history(state)
        spec_context = build_initial_agent_context(state, history, summary, memory, knowledge=True, recalling=False, evidence=evidence)
        if (tokens := memory.count(spec_context)) > memory.budget.request:
            return None
        selector = self.service._model.bind_tools(registry.tools, parallel_tool_calls=False)
        return SpeculativeGeneration(selector, spec_context, step_input_estimate=tokens + memory.schema_tokens, trimmed_messages=trimmed, sources=sources)

    async def retrieve(self, state: dict[str, Any]) -> dict[str, object]:
        s, cid = self.service, self.turn.conversation_id
        logger.info("workflow node=retrieve intent=%s conversation=%s", state["intent"], cid)
        kwargs: dict[str, object] = {"strategy": RetrievalStrategy.HYBRID_RERANK, "limit": s._settings.rerank_top_k}
        summary_tag, order_hint = _order_policy_context(str(state.get("order_observation") or ""))
        eval_q, pipeline = _order_policy_question(state["question"], summary_tag), s._evidence_pipeline
        fast_queries = _deterministic_order_subqueries(summary_tag, eval_q) if callable(getattr(pipeline.search, "retrieve_many", None)) else None
        pre_split: list[str] | None = None
        if fast_queries is not None:
            queries, pre_split = fast_queries, fast_queries[1:]
        elif state["intent"] in _POLICY_INTENTS and state.get("route") == "order_knowledge":
            splitter = getattr(pipeline, "splitter", None)
            split_fn = getattr(splitter, "split_uncached", None) or getattr(splitter, "split", None)
            policy_coro = self._policy_queries(state, eval_question=eval_q, order_hint=order_hint)
            if callable(split_fn):
                split_parts, queries = await asyncio.gather(split_fn(eval_q), policy_coro)
                pre_split = list(split_parts)
            else:
                queries = await policy_coro
        else:
            queries = [eval_q]
        if callable(getattr(pipeline, "gather", None)) and hasattr(pipeline, "gate") and hasattr(pipeline, "checker"):
            if self._speculative_gather_task is not None and pre_split is None and self._speculative_gather_question == eval_q and (not queries or queries == [eval_q]):
                task, self._speculative_gather_task, self._speculative_gather_question = self._speculative_gather_task, None, ""
                results, matches, retrieval_queries = await task
            else:
                await self._cancel_speculative_gather()
                with _pre_split_scope(pre_split):
                    results, matches, retrieval_queries = await pipeline.gather(eval_q, extra_queries=queries, **kwargs)
            def eval_matches(res_list: Any, match_list: Any) -> tuple[Any, Any, Any, Any]:
                ev, src, snap = self._pack_evidence(pipeline, match_list)
                return ev, src, snap, pipeline.gate.check(ev, legacy_confident=any(r.confident for r in res_list))
            evidence, sources, snapshot, numeric = eval_matches(results, matches)
            if not numeric.accepted and state["intent"] in _POLICY_INTENTS and state.get("route") == "knowledge" and fast_queries is None:
                expanded = await self._policy_queries(state, eval_question=eval_q, order_hint=order_hint)
                if len(expanded) > 1 or (expanded and expanded != [eval_q]):
                    results, matches, retrieval_queries = await pipeline.gather(eval_q, extra_queries=expanded, **kwargs)
                    evidence, sources, snapshot, numeric = eval_matches(results, matches)
            completeness, spec = None, None
            if numeric.accepted:
                checker_task = asyncio.create_task(pipeline.checker.check(eval_q, evidence))
                try:
                    spec = await self._start_speculative_generation(state, evidence, sources)
                    completeness = await checker_task
                except BaseException:
                    await cancel_task(checker_task)
                    if spec is not None:
                        await spec.cancel()
                    raise
            accepted = numeric.accepted and completeness is not None and completeness.useful and not completeness.check_failed
            if accepted and spec is not None:
                self._speculative_generation = spec
            elif spec is not None:
                await spec.cancel()
            confidence = {
                "calibrated": numeric.calibrated, "signals": numeric.signals, "threshold": numeric.threshold,
                "reason": completeness.reason if completeness is not None else numeric.reason, "relevance_accepted": numeric.accepted,
                "complete": completeness.useful if completeness is not None else None, "check_failed": completeness.check_failed if completeness is not None else False,
            }
        else:
            await self._cancel_speculative_gather()
            with _pre_split_scope(pre_split):
                retrieval = await pipeline.retrieve(eval_q, extra_queries=queries, **kwargs)
            evidence, sources, snapshot = self._pack_evidence(pipeline, retrieval.result.matches)
            accepted, confidence, retrieval_queries = retrieval.result.confident, retrieval.confidence, retrieval.queries
        if not confidence["calibrated"]:
            logger.warning("evidence gate uncalibrated conversation=%s reason=%s", cid, confidence["reason"])
        return {"queries": retrieval_queries, "evidence": evidence, "sources": sources, "retrieved_chunks": snapshot, "confident": accepted, "evidence_confidence": confidence}

    async def _policy_queries(self, state: dict[str, Any], *, eval_question: str | None = None, order_hint: str = "") -> list[str]:
        query = eval_question or state["question"]
        if not eval_question and state.get("order_id") and not explicit_order_id(query):
            query += f"（订单 {state['order_id']}）"
        try:
            return await expand_queries(self.service._fast_model, self.service._settings.structured_output_method, query, order_hint=order_hint)
        except Exception:
            logger.exception("workflow query expansion failed conversation=%s", self.turn.conversation_id)
            return [query]

    async def confidence_gate(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info("workflow node=confidence_gate confident=%s conversation=%s", state["confident"], self.turn.conversation_id)
        if state["confident"]:
            return {}
        await self.service._record_low_confidence(self.turn, source="retrieval_low_conf", reason=json.dumps(state.get("evidence_confidence", {}), ensure_ascii=False), retrieved_chunks=state.get("retrieved_chunks"))
        return {"answer": _KNOWLEDGE_REFUSAL, "sources": [], "actions": list(_KNOWLEDGE_REFUSAL_ACTIONS)}

    async def complaint(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info("workflow node=complaint conversation=%s", self.turn.conversation_id)
        return {"answer": "非常抱歉给您带来了不好的购物体验，十分理解您的心情。您可以点击下方转接人工客服或提交售后工单，我们会第一时间为您优先跟进处理。", "actions": ["转人工", "建工单"]}

    async def smalltalk(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info("workflow node=smalltalk conversation=%s", self.turn.conversation_id)
        return {"answer": "您好！欢迎光临，我是本店宠物客服助手。请问有什么可以帮您？商品咨询、订单物流或售后服务都可以随时告诉我。"}

    async def other(self, state: dict[str, Any]) -> dict[str, object]:
        return {"answer": state.get("clarification_question") or "您好，为了更准确地帮您核实，请补充一下订单号、商品名称或您遇到的具体问题，我马上为您查看。"}

    async def log_result(self, state: dict[str, Any]) -> dict[str, object]:
        s, turn = self.service, self.turn
        logger.info("workflow node=log conversation=%s", turn.conversation_id)
        answer, actions, trace = state["answer"], state.get("actions", []), state.get("trace", [])
        order_id = state.get("order_id") if "申请退款" in actions else None
        message_id = await s._persist_workflow_answer(
            turn.conversation_id, answer, actions, state.get("sources", []), related_order_id=order_id,
            tool_trace=_enrich_trace_for_persistence(trace, state.get("tool_records", [])),
            reply_to_message_id=turn.user_message_id, retrieved_chunks=state.get("retrieved_chunks"),
        )
        writer, route = get_stream_writer(), state["route"]
        if state.get("cache_hit") or route not in {"business", "knowledge", "order_knowledge"} or (route in {"knowledge", "order_knowledge"} and not state.get("confident", False)):
            writer({"name": "token", "data": {"content": answer}})
        done = build_done_event(turn, message_id, answer, trace, state.get("sources", []),
                                input_tokens_estimate=state.get("input_tokens_estimate"), trimmed_messages=state.get("trimmed_messages"))
        payload: dict[str, object] = {**done.data, "suggested_actions": actions, "related_order_id": order_id, **({"cache_hit": True} if state.get("cache_hit") else {})}
        writer({"name": "done", "data": payload})
        return {"message_id": message_id, "messages": [AIMessage(content=answer, id=f"db-{message_id}", additional_kwargs={"db_message_id": message_id, "turn_message_id": state["user_message_id"]})]}

def _enrich_trace_for_persistence(trace: list[dict[str, object]], tool_records: list[tuple[dict[str, object], str]]) -> list[dict[str, object]]:
    if not trace or not tool_records:
        return trace
    observed = {str(c["id"]): snap for c, raw in tool_records if c.get("name") == "query_order" and c.get("id") and (snap := extract_order_snapshot(raw))}
    if not observed:
        return trace
    return [{**item, "observed_order": observed[cid]} if item.get("status") == "succeeded" and (cid := str(item.get("call_id") or "")) in observed else item for item in trace]

def after_route(state: dict[str, Any]) -> str:
    if state.get("routing_decision") == "cached_hit":
        return "cached_answer"
    return "select_order" if state["route"] == "business" and state.get("routing_decision") == "select_order" else state["route"]

def after_select_order(state: dict[str, Any]) -> str:
    return "retrieve" if state["route"] == "order_knowledge" else "agent"

def after_confidence_gate(state: dict[str, Any]) -> str:
    return "agent" if state["confident"] else "log"

def after_agent(state: dict[str, Any]) -> str:
    return state["agent_next"]
