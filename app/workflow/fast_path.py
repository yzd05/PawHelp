from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import suppress
import re
from typing import Any
import unicodedata

from langchain_core.messages import BaseMessage

from app.workflow.understanding import IntentDecision, explicit_history_recall, explicit_order_ambiguity, explicit_order_ids

_FAST_SMALLTALK_RE = re.compile(
    r"^(?:你好(?:呀|啊|嘛)?|您好(?:呀|啊)?|哈喽|嗨|在吗|在么|有人吗|客服在吗|早上好|上午好|中午好|下午好|晚上好|早安|晚安|hi|hello|hey)$",
    re.IGNORECASE,
)
FIRST_TURN_PRONOUN_RE = re.compile(r"它|这个|那个|这笔|那笔|这单|那单|这件|那件|刚才|之前|上次|前面|上面|同款|前者|后者|处理.*(?:订单|单号)")
_FIRST_TURN_PRONOUN_RE = FIRST_TURN_PRONOUN_RE
_NON_KNOWLEDGE_HINT_RE = re.compile(
    r"投诉|差评|举报|转人工|人工客服|建工单|建个工单|创建工单|提交工单|登记工单|物流|快递|包裹|运单|到哪|发货了吗|查订单|订单状态|进度"
    r"|我要退|申请退|帮我退|给我退|取消订单|撤单|账号被盗|异常登录|账号被冻结"
)
_GREETING_PUNCT = " \t\r\n！!。？?～~,，.·"

async def cancel_task(task: asyncio.Task[Any] | None) -> None:
    if task is not None:
        if not task.done():
            task.cancel()
        with suppress(asyncio.CancelledError, BaseException):
            await task

def match_fast_smalltalk(raw_question: str) -> IntentDecision | None:
    normalized = unicodedata.normalize("NFKC", raw_question).strip(_GREETING_PUNCT)
    if normalized and len(normalized) <= 12 and _FAST_SMALLTALK_RE.fullmatch(normalized):
        return IntentDecision(intent="闲聊", confidence=0.99, task_kind="unspecified")
    return None

def can_speculate_retrieval(raw_question: str, *, has_prior_context: bool) -> bool:
    s = raw_question.strip()
    return (
        not has_prior_context and len(s) >= 4 and match_fast_smalltalk(s) is None
        and not explicit_history_recall(s) and not explicit_order_ids(s) and not explicit_order_ambiguity(s)
        and not FIRST_TURN_PRONOUN_RE.search(s) and not _NON_KNOWLEDGE_HINT_RE.search(s)
    )

class SpeculativeGeneration:
    def __init__(
        self, selector: Any, context: list[BaseMessage], *,
        step_input_estimate: int, trimmed_messages: int, sources: list[dict[str, object]],
    ) -> None:
        self._selector, self.context = selector, context
        self.step_input_estimate, self.trimmed_messages, self.sources = step_input_estimate, trimmed_messages, sources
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
                elif kind == "error":
                    raise payload
                else:
                    break
        finally:
            await self.cancel()

    async def cancel(self) -> None:
        await cancel_task(self._task)
