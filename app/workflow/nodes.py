from __future__ import annotations

import asyncio
from contextlib import suppress
from contextvars import ContextVar
from datetime import UTC, datetime
import json
import logging
import re
from typing import Any
from uuid import uuid4

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.config import get_stream_writer
from langgraph.types import interrupt

from app.context import ContextBudgetExceeded
from app.knowledge.fast_cache import CachedKnowledgeAnswer
from app.knowledge.search import RetrievalStrategy
from app.observability import record_intent
from app.repositories.orders import OrderNotFound
from app.services.tool_chat import (
    _KNOWLEDGE_REFUSAL,
    _KNOWLEDGE_REFUSAL_ACTIONS,
    PreparedTurn,
    build_done_event,
)
from app.tools.executor import ToolExecutor
from app.tools.registry import ToolRegistry
from app.workflow.fast_path import (
    SpeculativeGeneration,
    can_speculate_retrieval,
    match_fast_smalltalk,
)
from app.workflow.tool_agent import build_initial_agent_context
from app.workflow.understanding import (
    IntentDecision,
    ResolvedQuestion,
    classify_intent,
    expand_queries,
    explicit_history_recall,
    explicit_order_ambiguity,
    explicit_order_id,
    explicit_order_ids,
    order_like_numbers,
    plan_route,
    resolve_question,
    understand_turn,
    understanding_history,
)

logger = logging.getLogger(__name__)
_POLICY_INTENTS = {"退款退货", "售后"}
_LOOKUP_INTENTS = {"订单", "物流"}
_NEEDS_FIRST_TURN_RESOLVE = re.compile(
    r"它|这个|那个|这笔|那笔|这单|那单|这件|那件|刚才|之前|上次|前面|上面|同款|前者|后者|处理.*(?:订单|单号)"
)
_ACTION_POLICY_TAIL_RE = re.compile(
    r"(?:帮我|给我|我要|我想|麻烦|请|申请|想)?\s*(?:退货|退款|退钱|退掉|退单|换货|取消(?:订单)?|撤单)"
    r"(?:\s*(?:或者?|或|/|、|和)\s*(?:退货|退款|退钱|退掉|退单|换货|取消(?:订单)?|撤单))?\s*[。！!]*$"
)
_QUESTION_MARKER_RE = re.compile(r"[?？]|(?:吗|呢|么)\s*[。！!]*$|怎么|如何|多少|多久|谁|哪|能否|可否|可以.*吗|还能")
_BARE_RETURN_QUERY_RE = re.compile(r"(?:退货|退款|退钱|取消(?:订单)?|撤单)")
_EXTRA_CONDITION_RE = re.compile(
    r"拆封|破损|坏|裂|漏|故障|保修|维修|换货|发票|安装|回收|上门|偏远|运费|邮费|积分|优惠券|价保|定制|生鲜|猫砂"
)


def _order_policy_context(raw_observation: str) -> tuple[str, str]:

    if not raw_observation:
        return "", ""
    try:
        obs = json.loads(raw_observation)
    except (TypeError, ValueError):
        return "", ""
    if not isinstance(obs, dict) or obs.get("error") or obs.get("code"):
        return "", ""
    product = str(obs.get("product") or obs.get("item") or "").strip()
    status = str(obs.get("status") or "").strip()
    status_label = str(obs.get("status_label") or "").strip()
    delivered_at = obs.get("delivered_at")
    if status == "pending_payment":
        state_desc = "待付款未发货"
        hint = "订单处于待付款未发货状态，需覆盖：订单可以修改或取消吗（订单未发货前可在我的订单自助取消）、如何申请退款。"
    elif status == "processing":
        state_desc = "已付款待发货"
        hint = "订单处于已付款待发货状态，需覆盖：订单可以修改或取消吗（订单未发货前可在我的订单自助取消）、如何申请退款。"
    elif status == "shipped":
        state_desc = "已发货运输中尚未签收"
        hint = "订单已发货在途尚未签收，需同时覆盖：订单可以修改或取消吗（已发货可拒收后走退款流程）、拒收后的退款、无理由退货适用范围。"
    elif status == "delivered":
        days_note = ""
        if isinstance(delivered_at, str) and delivered_at:
            try:
                dt = datetime.fromisoformat(delivered_at.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                days = max(0, int((datetime.now(UTC) - dt).total_seconds() // 86400))
                days_note = f"满{days}天"
            except ValueError:
                pass
        state_desc = f"已签收{days_note}"
        hint = f"订单{state_desc}，需覆盖：自签收之日起7天无理由退货适用范围、如何申请退款、换货与保修政策。"
    else:
        state_desc = status_label
        hint = ""
    parts = [p for p in (f"商品{product}" if product else "", f"状态为{state_desc}" if state_desc else "") if p]
    return ("·".join(parts), hint)


def _order_policy_question(question: str, summary_tag: str) -> str:

    if not summary_tag:
        return question
    cleaned = re.sub(r"^针对用户本次明确选择的订单\s*\d{4,20}\s*[:：]\s*", "", question).strip()
    cleaned = re.sub(r"[（(]\s*(?:订单(?:号)?|单号)\s*#?\s*\d{4,20}\s*[)）]", "", cleaned).strip()
    cleaned = re.sub(
        r"(?:订单(?:号)?|单号)\s*[:：#]?\s*\d{4,20}\s*的?|\d{4,20}\s*号?\s*订单\s*的?",
        "",
        cleaned,
    ).strip()
    cleaned = re.sub(
        r"[,，]\s*(?=(?:帮我|给我|我要|我想|麻烦|请|申请|想))",
        " ",
        cleaned,
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip() or question
    has_question = bool(_QUESTION_MARKER_RE.search(cleaned))
    bare_return_action = not has_question and bool(_ACTION_POLICY_TAIL_RE.search(cleaned)) and not _EXTRA_CONDITION_RE.search(cleaned)
    bare_return_query = has_question and bool(_BARE_RETURN_QUERY_RE.search(cleaned)) and not _EXTRA_CONDITION_RE.search(cleaned)
    if bare_return_action or (bare_return_query and ("状态为已发货" in summary_tag or "状态为待付款" in summary_tag or "状态为已付款待发货" in summary_tag)):
        if "状态为已发货" in summary_tag:
            cleaned = "已发货订单能否取消或拒收退款，以及签收后无理由退货规则是什么？"
        elif "状态为待付款" in summary_tag or "状态为已付款待发货" in summary_tag:
            cleaned = "订单未发货前可以取消吗，以及如何申请退款？"
        elif "状态为已签收" in summary_tag:
            cleaned = "是否符合无理由退货期限条件，以及如何申请退款？"
        else:
            cleaned = cleaned.rstrip("。！! ") + "的适用规则是什么？"
    elif not has_question and _ACTION_POLICY_TAIL_RE.search(cleaned):
        cleaned = cleaned.rstrip("。！! ") + "的适用规则是什么？"
    return f"（已核实{summary_tag}）{cleaned}"


PRE_SPLIT_QUERIES: ContextVar[list[str] | None] = ContextVar("PRE_SPLIT_QUERIES", default=None)


class ContextAwareQuestionSplitter:

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    async def split_uncached(self, question: str) -> list[str]:
        return await self._inner.split(question)

    async def split(self, question: str) -> list[str]:
        cached = PRE_SPLIT_QUERIES.get()
        if cached is not None:
            return list(cached)
        return await self._inner.split(question)


def _deterministic_order_subqueries(summary_tag: str, eval_question: str) -> list[str] | None:
    if not summary_tag:
        return None
    if eval_question.endswith("已发货订单能否取消或拒收退款，以及签收后无理由退货规则是什么？"):
        return [eval_question, "订单可以修改或取消吗", "拒收后的退款", "无理由退货适用范围"]
    if eval_question.endswith("订单未发货前可以取消吗，以及如何申请退款？"):
        return [eval_question, "订单可以修改或取消吗", "如何申请退款"]
    if eval_question.endswith("是否符合无理由退货期限条件，以及如何申请退款？"):
        return [eval_question, "无理由退货适用范围", "如何申请退款"]
    if (
        "状态为已签收" in summary_tag
        and not _EXTRA_CONDITION_RE.search(eval_question)
        and re.search(r"能退|退货|退款|无理由", eval_question)
    ):
        return [eval_question, "无理由退货适用范围", "如何申请退款"]
    return None


class TurnNodes:

    def __init__(self, service: Any, turn: PreparedTurn) -> None:
        self.service = service
        self.turn = turn
        self._registry: ToolRegistry | None = None
        self._memory: Any = None
        self.history_messages: list[BaseMessage] | None = None
        self.history_summary: str = ""
        self.understanding_messages: list[BaseMessage] | None = None
        self.agent_context: list[BaseMessage] | None = None
        self.cached_answer: CachedKnowledgeAnswer | None = None
        self.cache_eligible: bool = False
        self.cache_start_revision: int = 0
        self.fused_intent_decision: IntentDecision | None = None
        self.fast_smalltalk_decision: IntentDecision | None = None
        self._speculative_gather_task: asyncio.Task[tuple[Any, Any, list[str]]] | None = None
        self._speculative_gather_question: str = ""
        self._resources_task: asyncio.Task[tuple[ToolRegistry, Any]] | None = None
        self._speculative_generation: SpeculativeGeneration | None = None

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
            task = self._resources_task
            self._resources_task = None
            return await task
        return await self._load_resources()

    def pop_speculative_generation(self) -> SpeculativeGeneration | None:
        spec = self._speculative_generation
        self._speculative_generation = None
        return spec

    async def _cancel_speculative_gather(self) -> None:
        task = self._speculative_gather_task
        self._speculative_gather_task = None
        self._speculative_gather_question = ""
        if task is not None:
            if not task.done():
                task.cancel()
            with suppress(asyncio.CancelledError, BaseException):
                await task

    async def cleanup(self) -> None:
        await self._cancel_speculative_gather()
        if self._resources_task is not None:
            res_task = self._resources_task
            self._resources_task = None
            if not res_task.done():
                res_task.cancel()
            with suppress(asyncio.CancelledError, BaseException):
                await res_task
        spec = self.pop_speculative_generation()
        if spec is not None:
            await spec.cancel()

    async def load_history(self, state: dict[str, Any]) -> tuple[list[BaseMessage], str, int]:

        if self.history_messages is not None:
            return self.history_messages, self.history_summary, int(state.get("trimmed_messages", 0))
        if self.turn.is_new_conversation:
            self.history_messages = []
            self.history_summary = ""
            return [], "", 0
        memory = self.memory
        if self.turn.layered_context:
            prior_groups = memory.groups(state["messages"], state["user_message_id"])
            prior_count = sum(len(msgs) for _, msgs in prior_groups)
            view = await memory.prepare(
                self.turn.conversation_id,
                self.turn.user_id,
                state["messages"],
                state["user_message_id"],
            )
            history = list(view.messages)
            summary = view.summary
            trimmed = max(0, prior_count - len(history))
        else:
            current_id = state.get("user_message_id")
            history = [
                m
                for m in state["messages"]
                if not isinstance(m, SystemMessage)
                and m.content != state["raw_question"]
                and (
                    not current_id
                    or (
                        m.additional_kwargs.get("turn_message_id") != current_id
                        and m.additional_kwargs.get("db_message_id") != current_id
                    )
                )
            ]
            summary = ""
            trimmed = self.turn.prepared_context.trimmed_messages
        self.history_messages = history
        self.history_summary = summary
        return history, summary, trimmed

    async def resolve_reference(self, state: dict[str, Any]) -> dict[str, object]:
        service, turn = self.service, self.turn
        logger.info("workflow node=resolve_reference conversation=%s", turn.conversation_id)
        history, summary, trimmed = await self.load_history(state)
        collecting_ticket = bool(state.get("ticket_requested"))
        shared = understanding_history(
            history,
            state["raw_question"],
            summary=summary,
            collecting_ticket=collecting_ticket,
        )
        self.understanding_messages = shared
        service._memory.log_context(
            "history_ctx",
            turn.conversation_id,
            shared,
            summary,
            turn_id=state["user_message_id"],
        )
        has_prior_context = bool(history) or bool(summary) or collecting_ticket
        raw = state["raw_question"]
        self.cache_eligible = (
            not has_prior_context
            and service._settings.fast_cache_enabled
            and not explicit_history_recall(raw)
            and not explicit_order_ids(raw)
            and not explicit_order_ambiguity(raw)
            and not _NEEDS_FIRST_TURN_RESOLVE.search(raw)
        )
        if self.cache_eligible:
            self.cache_start_revision = service._answer_cache.revision
            hit = service._answer_cache.get(
                raw,
                model_name=service._settings.openai_model,
                shop_name=service._settings.shop_name,
            )
            if hit is not None:
                self.cached_answer = hit
                logger.info("workflow cache_hit=l1 conversation=%s", turn.conversation_id)
                return {
                    "question": raw,
                    "reference_status": "clear",
                    "clarification_question": "",
                    "input_tokens_estimate": max(1, self.memory.count(shared)),
                    "trimmed_messages": trimmed,
                }
        if not has_prior_context and service._settings.fast_path_enabled:
            fast_smalltalk = match_fast_smalltalk(raw)
            if fast_smalltalk is not None:
                self.fast_smalltalk_decision = fast_smalltalk
                logger.info("workflow fast_path=smalltalk conversation=%s", turn.conversation_id)
                return {
                    "question": raw,
                    "reference_status": "clear",
                    "clarification_question": "",
                    "input_tokens_estimate": max(1, self.memory.count(shared)),
                    "trimmed_messages": trimmed,
                }
        resolution = await self._resolve(raw, shared, has_prior_context=has_prior_context)
        if (
            not has_prior_context
            and resolution.reference_status == "clear"
            and service._settings.speculative_retrieval_enabled
            and can_speculate_retrieval(resolution.question, has_prior_context=False)
            and callable(getattr(service._evidence_pipeline, "gather", None))
        ):
            self._speculative_gather_question = resolution.question
            self._speculative_gather_task = asyncio.create_task(
                service._evidence_pipeline.gather(
                    resolution.question,
                    strategy=RetrievalStrategy.HYBRID_RERANK,
                    limit=service._settings.rerank_top_k,
                )
            )
            self.prefetch_resources()
        logger.info(
            "workflow resolved question=%s reference_status=%s",
            resolution.question,
            resolution.reference_status,
        )
        return {
            "question": resolution.question,
            "reference_status": resolution.reference_status,
            "clarification_question": resolution.clarification_question,
            "input_tokens_estimate": max(1, self.memory.count(shared)),
            "trimmed_messages": trimmed,
        }

    def _sanitize_resolution(
        self,
        raw: str,
        shared: list[BaseMessage],
        resolution: ResolvedQuestion,
    ) -> ResolvedQuestion:
        service = self.service
        known_numbers = order_like_numbers(
            "\n".join(str(m.content) for m in shared if isinstance(m, HumanMessage))
        )
        too_long = (
            service._memory.count([HumanMessage(content=resolution.question)])
            > service._settings.max_user_input_tokens
        )
        if not order_like_numbers(resolution.question).issubset(known_numbers) or too_long:
            logger.warning("workflow resolver invented an order-like number; using raw question")
            resolution = ResolvedQuestion(question=raw)
        if resolution.reference_status == "ambiguous":
            resolution = resolution.model_copy(update={"question": raw})
        requested_ids = explicit_order_ids(raw)
        if len(requested_ids) == 1 and explicit_order_ids(resolution.question) != requested_ids:
            resolution = resolution.model_copy(update={"question": raw})
            logger.info("workflow current_order_binding preserved order=%s", requested_ids[0])
        return resolution

    async def _resolve(
        self,
        raw: str,
        shared: list[BaseMessage],
        *,
        has_prior_context: bool,
    ) -> ResolvedQuestion:

        clarification = explicit_order_ambiguity(raw)
        if clarification:
            logger.info("workflow ambiguity_guard conversation=%s reason=multiple_explicit_orders", self.turn.conversation_id)
            return ResolvedQuestion(
                question=raw,
                reference_status="ambiguous",
                clarification_question=clarification,
            )
        if explicit_history_recall(raw):
            return ResolvedQuestion(question=raw)
        if not has_prior_context and not _NEEDS_FIRST_TURN_RESOLVE.search(raw):
            return ResolvedQuestion(question=raw, reference_status="clear")

        service = self.service
        use_fused = (
            has_prior_context
            and service._settings.fused_turn_understanding_enabled
            and (
                isinstance(service._fast_model, ChatOpenAI)
                or bool(getattr(service._fast_model, "supports_fused_understanding", False))
            )
        )
        if use_fused:
            try:
                resolution, decision = await understand_turn(
                    service._fast_model,
                    service._settings.structured_output_method,
                    raw,
                    shared,
                )
                self.fused_intent_decision = decision
                return self._sanitize_resolution(raw, shared, resolution)
            except Exception:
                logger.exception("workflow fused understanding failed conversation=%s", self.turn.conversation_id)
                self.fused_intent_decision = None
        try:
            resolution = await resolve_question(
                service._fast_model,
                service._settings.structured_output_method,
                raw,
                shared,
            )
            return self._sanitize_resolution(raw, shared, resolution)
        except Exception:
            logger.exception("workflow reference resolution failed conversation=%s", self.turn.conversation_id)
            return ResolvedQuestion(question=raw)

    async def classify_intent(self, state: dict[str, Any]) -> dict[str, object]:
        service = self.service
        logger.info("workflow node=classify_intent conversation=%s", self.turn.conversation_id)
        if self.cached_answer is not None:
            record_intent(self.cached_answer.intent)
            return {
                "intent": self.cached_answer.intent,
                "intent_confidence": self.cached_answer.intent_confidence,
                "task_kind": self.cached_answer.task_kind,
                "required_tools": [],
                "clarification_question": "",
            }
        if self.fast_smalltalk_decision is not None:
            decision = self.fast_smalltalk_decision
            record_intent(decision.intent)
            return {
                "intent": decision.intent,
                "intent_confidence": decision.confidence,
                "task_kind": decision.task_kind,
                "required_tools": [],
                "clarification_question": "",
            }
        if self.fused_intent_decision is not None:
            decision = self.fused_intent_decision
            record_intent(decision.intent)
            return {
                "intent": decision.intent,
                "intent_confidence": decision.confidence,
                "task_kind": decision.task_kind,
                "required_tools": list(decision.requested_lookups) if decision.intent in _LOOKUP_INTENTS else [],
                "clarification_question": state.get("clarification_question") or decision.clarification_question,
            }
        try:
            understanding_msgs = self.understanding_messages
            if understanding_msgs is None:
                history, summary, _ = await self.load_history(state)
                understanding_msgs = understanding_history(
                    history,
                    state["raw_question"],
                    summary=summary,
                    collecting_ticket=bool(state.get("ticket_requested")),
                )
                self.understanding_messages = understanding_msgs
            decision = await classify_intent(
                service._fast_model,
                service._settings.structured_output_method,
                state["question"],
                understanding_msgs,
            )
            record_intent(decision.intent)
            return {
                "intent": decision.intent,
                "intent_confidence": decision.confidence,
                "task_kind": decision.task_kind,
                "required_tools": list(decision.requested_lookups) if decision.intent in _LOOKUP_INTENTS else [],
                "clarification_question": state.get("clarification_question") or decision.clarification_question,
            }
        except Exception:
            logger.exception("workflow intent parsing failed conversation=%s", self.turn.conversation_id)
            return {"intent": "其他", "intent_confidence": 0.0}

    async def route(self, state: dict[str, Any]) -> dict[str, object]:
        if self.cached_answer is not None:
            return {
                "route": "knowledge",
                "routing_decision": "cached_hit",
                "routing_reason": "l1_answer_cache",
                "needs_order": False,
                "clarification_question": "",
                "ticket_requested": False,
            }
        collecting_ticket = bool(state.get("ticket_requested")) and state["intent"] in {"人工", "售后", "投诉"}
        decision = IntentDecision(
            intent=state["intent"],
            confidence=state["intent_confidence"],
            task_kind=state.get("task_kind", "unspecified"),
            clarification_question=state.get("clarification_question", ""),
        )
        resolution = ResolvedQuestion(
            question=state["question"],
            reference_status=state.get("reference_status", "clear"),
            clarification_question=state.get("clarification_question", ""),
        )
        plan = plan_route(decision, resolution, collecting_ticket=collecting_ticket)
        if plan.route != "knowledge" or plan.decision != "execute":
            await self._cancel_speculative_gather()
        conversation_id = self.turn.conversation_id
        logger.info(
            "workflow node=route intent=%s destination=%s conversation=%s",
            state["intent"],
            plan.route,
            conversation_id,
        )
        logger.info(
            "routing_decision conversation=%s raw=%s resolved=%s intent=%s confidence=%s task_kind=%s decision=%s reason=%s needs_order=%s",
            conversation_id,
            json.dumps(state["raw_question"], ensure_ascii=False),
            json.dumps(state["question"], ensure_ascii=False),
            state["intent"],
            state["intent_confidence"],
            decision.task_kind,
            plan.decision,
            plan.reason,
            plan.needs_order,
        )
        return {
            "route": plan.route,
            "routing_decision": plan.decision,
            "routing_reason": plan.reason,
            "needs_order": plan.needs_order,
            "clarification_question": plan.clarification,
            "ticket_requested": (
                collecting_ticket
                and plan.route == "business"
                and (state["intent"] == "人工" or plan.reason == "ticket_description_continuation")
            ),
        }

    async def cached_answer_node(self, state: dict[str, Any]) -> dict[str, object]:
        hit = self.cached_answer
        if hit is None:
            return {"answer": _KNOWLEDGE_REFUSAL, "sources": [], "actions": list(_KNOWLEDGE_REFUSAL_ACTIONS)}
        return {
            "queries": list(hit.queries),
            "sources": [dict(item) for item in hit.sources],
            "retrieved_chunks": [dict(item) for item in hit.retrieved_chunks],
            "evidence_confidence": dict(hit.evidence_confidence),
            "confident": True,
            "answer": hit.answer,
            "actions": list(hit.actions),
            "cache_hit": True,
        }

    async def select_order(self, state: dict[str, Any]) -> dict[str, object]:

        service, turn = self.service, self.turn
        logger.info("workflow node=select_order conversation=%s", turn.conversation_id)
        ambiguous_order = state.get("routing_reason") == "ambiguous_order"
        order_id = None if ambiguous_order else explicit_order_id(state["question"])
        choices = await service._orders.list_orders(turn.user_id)
        valid_ids = {str(order["order_id"]) for order in choices}
        if order_id not in valid_ids:
            selected = interrupt(
                {
                    "kind": "select_order",
                    "message_id": state["user_message_id"],
                    "message": "请先选择您需要查询或办理的订单；标有“演示订单”的记录仅供功能体验。",
                    "orders": choices,
                }
            )
            order_id = str(selected)
            if order_id not in valid_ids:
                raise ValueError("invalid selected order")
        call, content, ok, status = await self._prefetch_order(order_id)
        observation = json.loads(content)
        if observation.get("code") == "order_not_found":
            raise OrderNotFound("没有找到您的这笔订单")
        if ambiguous_order:
            question = f"针对用户本次明确选择的订单 {order_id}：{state['question']}"
        elif explicit_order_id(state["question"]) == order_id:
            question = state["question"]
        else:
            question = f"{state['question']}（订单 {order_id}）"
        turn_tag = {"turn_message_id": state["user_message_id"]}
        return {
            "question": question,
            "order_id": order_id,
            "order_observation": content,
            "refund_available": ok and observation.get("status") in {"paid", "processing", "shipped", "delivered"},
            "trace": [status],
            "tool_records": [(call, content)],
            "messages": [
                AIMessage(content="", tool_calls=[call], id=f"prefetch-ai-{call['id']}", additional_kwargs=turn_tag),
                ToolMessage(
                    content=content,
                    tool_call_id=call["id"],
                    name="query_order",
                    id=f"prefetch-result-{call['id']}",
                    additional_kwargs=turn_tag,
                ),
            ],
        }

    async def _prefetch_order(self, order_id: str) -> tuple[dict[str, object], str, bool, dict[str, object]]:

        service, turn = self.service, self.turn
        tool = next(tool for tool in service._tool_builder(turn.tool_runtime) if tool.name == "query_order")
        executor = ToolExecutor(
            ToolRegistry([tool], runtime=turn.tool_runtime),
            timeout_seconds=service._settings.tool_timeout_seconds,
            max_attempts=service._settings.tool_max_attempts,
        )
        call: dict[str, object] = {"id": f"order-prefetch-{uuid4().hex}", "name": "query_order", "args": {"order_id": order_id}}
        writer = get_stream_writer()
        status = {"call_id": call["id"], "name": "query_order", "label": "查询订单"}
        writer({"name": "tool_status", "data": {**status, "status": "running"}})
        try:
            result = await executor.execute(call)
        except Exception:
            writer({"name": "tool_status", "data": {**status, "status": "failed"}})
            raise
        result_status = "succeeded" if result.ok else "failed"
        writer({"name": "tool_status", "data": {**status, "status": result_status}})
        return call, result.content, result.ok, {**status, "status": result_status}

    async def retrieve(self, state: dict[str, Any]) -> dict[str, object]:
        service, conversation_id = self.service, self.turn.conversation_id
        logger.info("workflow node=retrieve intent=%s conversation=%s", state["intent"], conversation_id)
        kwargs: dict[str, object] = {
            "strategy": RetrievalStrategy.HYBRID_RERANK,
            "limit": service._settings.rerank_top_k,
        }
        summary_tag, order_hint = _order_policy_context(str(state.get("order_observation") or ""))
        eval_question = _order_policy_question(state["question"], summary_tag)
        supports_batch_search = callable(getattr(service._evidence_pipeline.search, "retrieve_many", None))
        fast_queries = _deterministic_order_subqueries(summary_tag, eval_question) if supports_batch_search else None
        pre_split: list[str] | None = None
        if fast_queries is not None:
            queries = fast_queries
            pre_split = fast_queries[1:]
        elif state["intent"] in _POLICY_INTENTS and state.get("route") == "order_knowledge":
            splitter = getattr(service._evidence_pipeline, "splitter", None)
            split_fn = getattr(splitter, "split_uncached", None) or getattr(splitter, "split", None)
            if callable(split_fn):
                split_parts, queries = await asyncio.gather(
                    split_fn(eval_question),
                    self._policy_queries(state, eval_question=eval_question, order_hint=order_hint),
                )
                pre_split = list(split_parts)
            else:
                queries = await self._policy_queries(state, eval_question=eval_question, order_hint=order_hint)
        else:
            queries = [eval_question]
        pipeline = service._evidence_pipeline
        can_overlap = (
            callable(getattr(pipeline, "gather", None))
            and hasattr(pipeline, "gate")
            and hasattr(pipeline, "checker")
        )
        if can_overlap:
            if (
                self._speculative_gather_task is not None
                and pre_split is None
                and self._speculative_gather_question == eval_question
                and (not queries or queries == [eval_question])
            ):
                task = self._speculative_gather_task
                self._speculative_gather_task = None
                self._speculative_gather_question = ""
                results, matches, used_queries = await task
            else:
                await self._cancel_speculative_gather()
                if pre_split is not None:
                    token = PRE_SPLIT_QUERIES.set(pre_split)
                    try:
                        results, matches, used_queries = await pipeline.gather(
                            eval_question, extra_queries=queries, **kwargs
                        )
                    finally:
                        PRE_SPLIT_QUERIES.reset(token)
                else:
                    results, matches, used_queries = await pipeline.gather(
                        eval_question, extra_queries=queries, **kwargs
                    )
            evidence = pipeline.evidence(matches)
            sources = [{key: item[key] for key in ("number", "chunk_id", "category", "section_path")} for item in evidence]
            snapshot = [{**item, "answer": match.chunk.answer} for item, match in zip(evidence, matches)][
                : service._settings.observation_snapshot_limit
            ]
            numeric = pipeline.gate.check(evidence, legacy_confident=any(r.confident for r in results))
            if (
                not numeric.accepted
                and state["intent"] in _POLICY_INTENTS
                and state.get("route") == "knowledge"
                and fast_queries is None
            ):
                expanded = await self._policy_queries(state, eval_question=eval_question, order_hint=order_hint)
                if len(expanded) > 1 or (expanded and expanded != [eval_question]):
                    results, matches, used_queries = await pipeline.gather(
                        eval_question, extra_queries=expanded, **kwargs
                    )
                    evidence = pipeline.evidence(matches)
                    sources = [
                        {key: item[key] for key in ("number", "chunk_id", "category", "section_path")}
                        for item in evidence
                    ]
                    snapshot = [{**item, "answer": match.chunk.answer} for item, match in zip(evidence, matches)][
                        : service._settings.observation_snapshot_limit
                    ]
                    numeric = pipeline.gate.check(evidence, legacy_confident=any(r.confident for r in results))
            completeness = None
            spec: SpeculativeGeneration | None = None
            if numeric.accepted:
                checker_task = asyncio.create_task(pipeline.checker.check(eval_question, evidence))
                try:
                    if (
                        service._settings.speculative_generation_enabled
                        and not state.get("required_tools")
                    ):
                        registry, memory = await self.resources()
                        history_messages, history_summary, trimmed_messages = await self.load_history(state)
                        spec_context = build_initial_agent_context(
                            state,
                            history_messages,
                            history_summary,
                            memory,
                            knowledge=True,
                            recalling=False,
                            evidence=evidence,
                        )
                        context_tokens = memory.count(spec_context)
                        if context_tokens <= memory.budget.request:
                            selector = service._model.bind_tools(registry.tools, parallel_tool_calls=False)
                            spec = SpeculativeGeneration(
                                selector,
                                spec_context,
                                step_input_estimate=context_tokens + memory.schema_tokens,
                                trimmed_messages=trimmed_messages,
                                sources=sources,
                            )
                    completeness = await checker_task
                except BaseException:
                    if not checker_task.done():
                        checker_task.cancel()
                    with suppress(asyncio.CancelledError, BaseException):
                        await checker_task
                    if spec is not None:
                        await spec.cancel()
                    raise
            accepted = numeric.accepted and completeness is not None and completeness.useful and not completeness.check_failed
            if accepted and spec is not None:
                self._speculative_generation = spec
            elif spec is not None:
                await spec.cancel()
            confidence = {
                "calibrated": numeric.calibrated,
                "signals": numeric.signals,
                "threshold": numeric.threshold,
                "reason": completeness.reason if completeness is not None else numeric.reason,
                "relevance_accepted": numeric.accepted,
                "complete": completeness.useful if completeness is not None else None,
                "check_failed": completeness.check_failed if completeness is not None else False,
            }
            retrieval_queries = used_queries
        else:
            await self._cancel_speculative_gather()
            if pre_split is not None:
                token = PRE_SPLIT_QUERIES.set(pre_split)
                try:
                    retrieval = await pipeline.retrieve(eval_question, extra_queries=queries, **kwargs)
                finally:
                    PRE_SPLIT_QUERIES.reset(token)
            else:
                retrieval = await pipeline.retrieve(eval_question, extra_queries=queries, **kwargs)
            matches = retrieval.result.matches
            evidence = pipeline.evidence(matches)
            sources = [{key: item[key] for key in ("number", "chunk_id", "category", "section_path")} for item in evidence]
            snapshot = [{**item, "answer": match.chunk.answer} for item, match in zip(evidence, matches)][
                : service._settings.observation_snapshot_limit
            ]
            accepted = retrieval.result.confident
            confidence = retrieval.confidence
            retrieval_queries = retrieval.queries
        if not confidence["calibrated"]:
            logger.warning(
                "evidence gate uncalibrated conversation=%s reason=%s",
                conversation_id,
                confidence["reason"],
            )
        return {
            "queries": retrieval_queries,
            "evidence": evidence,
            "sources": sources,
            "retrieved_chunks": snapshot,
            "confident": accepted,
            "evidence_confidence": confidence,
        }

    async def _policy_queries(
        self,
        state: dict[str, Any],
        *,
        eval_question: str | None = None,
        order_hint: str = "",
    ) -> list[str]:

        query = eval_question or state["question"]
        if not eval_question and state.get("order_id") and not explicit_order_id(query):
            query += f"（订单 {state['order_id']}）"
        try:
            return await expand_queries(
                self.service._fast_model,
                self.service._settings.structured_output_method,
                query,
                order_hint=order_hint,
            )
        except Exception:
            logger.exception("workflow query expansion failed conversation=%s", self.turn.conversation_id)
            return [query]

    async def confidence_gate(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info(
            "workflow node=confidence_gate confident=%s conversation=%s",
            state["confident"],
            self.turn.conversation_id,
        )
        if state["confident"]:
            return {}
        await self.service._record_low_confidence(
            self.turn,
            source="retrieval_low_conf",
            reason=json.dumps(state.get("evidence_confidence", {}), ensure_ascii=False),
            retrieved_chunks=state.get("retrieved_chunks"),
        )
        return {"answer": _KNOWLEDGE_REFUSAL, "sources": [], "actions": list(_KNOWLEDGE_REFUSAL_ACTIONS)}

    async def complaint(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info("workflow node=complaint conversation=%s", self.turn.conversation_id)
        return {
            "answer": "非常抱歉给您带来了不好的购物体验，十分理解您的心情。您可以点击下方转接人工客服或提交售后工单，我们会第一时间为您优先跟进处理。",
            "actions": ["转人工", "建工单"],
        }

    async def smalltalk(self, state: dict[str, Any]) -> dict[str, object]:
        logger.info("workflow node=smalltalk conversation=%s", self.turn.conversation_id)
        return {"answer": "您好！欢迎光临，我是本店宠物客服助手。请问有什么可以帮您？商品咨询、订单物流或售后服务都可以随时告诉我。"}

    async def other(self, state: dict[str, Any]) -> dict[str, object]:
        return {"answer": state.get("clarification_question") or "您好，为了更准确地帮您核实，请补充一下订单号、商品名称或您遇到的具体问题，我马上为您查看。"}

    async def log_result(self, state: dict[str, Any]) -> dict[str, object]:
        service, turn = self.service, self.turn
        logger.info("workflow node=log conversation=%s", turn.conversation_id)
        answer = state["answer"]
        actions = state.get("actions", [])
        order_id = state.get("order_id") if "申请退款" in actions else None
        trace = state.get("trace", [])
        persisted_trace = _enrich_trace_for_persistence(trace, state.get("tool_records", []))
        message_id = await service._persist_workflow_answer(
            turn.conversation_id,
            answer,
            actions,
            state.get("sources", []),
            related_order_id=order_id,
            tool_trace=persisted_trace,
            reply_to_message_id=turn.user_message_id,
            retrieved_chunks=state.get("retrieved_chunks"),
        )
        writer = get_stream_writer()
        if (
            state.get("cache_hit")
            or state["route"] not in {"business", "knowledge", "order_knowledge"}
            or (state["route"] in {"knowledge", "order_knowledge"} and not state.get("confident", False))
        ):
            writer({"name": "token", "data": {"content": answer}})
        done = build_done_event(
            turn,
            message_id,
            answer,
            trace,
            state.get("sources", []),
            input_tokens_estimate=state.get("input_tokens_estimate"),
            trimmed_messages=state.get("trimmed_messages"),
        )
        done_payload: dict[str, object] = {
            **done.data,
            "suggested_actions": actions,
            "related_order_id": order_id,
        }
        if state.get("cache_hit"):
            done_payload["cache_hit"] = True
        writer({"name": "done", "data": done_payload})
        tags = {"db_message_id": message_id, "turn_message_id": state["user_message_id"]}
        return {
            "message_id": message_id,
            "messages": [AIMessage(content=answer, id=f"db-{message_id}", additional_kwargs=tags)],
        }


def _enrich_trace_for_persistence(
    trace: list[dict[str, object]],
    tool_records: list[tuple[dict[str, object], str]],
) -> list[dict[str, object]]:

    if not trace or not tool_records:
        return trace
    observed_by_call: dict[str, dict[str, object]] = {}
    for call, raw_content in tool_records:
        call_id = str(call.get("id") or "")
        if call.get("name") != "query_order" or not call_id:
            continue
        try:
            payload = json.loads(raw_content)
        except (TypeError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("order_id") and not payload.get("error") and not payload.get("code"):
            observed_by_call[call_id] = {
                key: payload[key] for key in ("order_id", "product", "item") if key in payload
            }
    if not observed_by_call:
        return trace
    enriched: list[dict[str, object]] = []
    for item in trace:
        call_id = str(item.get("call_id") or "")
        if item.get("status") == "succeeded" and call_id in observed_by_call:
            enriched.append({**item, "observed_order": observed_by_call[call_id]})
        else:
            enriched.append(item)
    return enriched


def after_route(state: dict[str, Any]) -> str:
    if state.get("routing_decision") == "cached_hit":
        return "cached_answer"
    if state["route"] == "business" and state.get("routing_decision") == "select_order":
        return "select_order"
    return state["route"]


def after_select_order(state: dict[str, Any]) -> str:
    return "retrieve" if state["route"] == "order_knowledge" else "agent"


def after_confidence_gate(state: dict[str, Any]) -> str:
    return "agent" if state["confident"] else "log"


def after_agent(state: dict[str, Any]) -> str:
    return state["agent_next"]
