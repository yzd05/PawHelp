from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
import re
from typing import Any
import unicodedata

from langchain_core.messages import BaseMessage

from app.workflow.understanding import (
    IntentDecision,
    explicit_history_recall,
    explicit_order_ambiguity,
    explicit_order_ids,
)

_FAST_SMALLTALK_RE = re.compile(
    r"^(?:你好(?:呀|啊|嘛)?|您好(?:呀|啊)?|哈喽|嗨|在吗|在么|有人吗|客服在吗"
    r"|早上好|上午好|中午好|下午好|晚上好|早安|晚安|hi|hello|hey)$",
    re.IGNORECASE,
)
_FIRST_TURN_PRONOUN_RE = re.compile(
    r"它|这个|那个|这笔|那笔|这单|那单|这件|那件|刚才|之前|上次|前面|上面|同款|前者|后者|处理.*(?:订单|单号)"
)
_NON_KNOWLEDGE_HINT_RE = re.compile(
    r"投诉|差评|举报|转人工|人工客服|建工单|建个工单|创建工单|提交工单|登记工单"
    r"|物流|快递|包裹|运单|到哪|发货了吗|查订单|订单状态|进度"
    r"|我要退|申请退|帮我退|给我退|取消订单|撤单"
    r"|账号被盗|异常登录|账号被冻结"
)
_GREETING_PUNCT = " \t\r\n！!。？?～~,，.·"


def match_fast_smalltalk(raw_question: str) -> IntentDecision | None:
    normalized = unicodedata.normalize("NFKC", raw_question).strip(_GREETING_PUNCT)
    if not normalized or len(normalized) > 12:
        return None
    if _FAST_SMALLTALK_RE.fullmatch(normalized):
        return IntentDecision(intent="闲聊", confidence=0.99, task_kind="unspecified")
    return None


def can_speculate_retrieval(raw_question: str, *, has_prior_context: bool) -> bool:
    if has_prior_context:
        return False
    stripped = raw_question.strip()
    if len(stripped) < 4:
        return False
    if match_fast_smalltalk(stripped) is not None:
        return False
    if explicit_history_recall(stripped):
        return False
    if explicit_order_ids(stripped) or explicit_order_ambiguity(stripped):
        return False
    if _FIRST_TURN_PRONOUN_RE.search(stripped):
        return False
    if _NON_KNOWLEDGE_HINT_RE.search(stripped):
        return False
    return True


class SpeculativeGeneration:
    def __init__(
        self,
        selector: Any,
        context: list[BaseMessage],
        *,
        step_input_estimate: int,
        trimmed_messages: int,
        sources: list[dict[str, object]],
    ) -> None:
        self._selector = selector
        self.context = context
        self.step_input_estimate = step_input_estimate
        self.trimmed_messages = trimmed_messages
        self.sources = sources
        self._queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        self._task: asyncio.Task[None] = asyncio.create_task(self._pump())
        self._consumed = False

    async def _pump(self) -> None:
        try:
            async for chunk in self._selector.astream(self.context):
                await self._queue.put(("chunk", chunk))
            await self._queue.put(("done", None))
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            await self._queue.put(("error", exc))

    async def chunks(self) -> AsyncIterator[Any]:
        self._consumed = True
        try:
            while True:
                kind, payload = await self._queue.get()
                if kind == "chunk":
                    yield payload
                elif kind == "done":
                    break
                elif kind == "error":
                    raise payload
        finally:
            await self.cancel()

    async def cancel(self) -> None:
        if not self._task.done():
            self._task.cancel()
        with suppress(asyncio.CancelledError, BaseException):
            await self._task
