from collections.abc import Callable, Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately

from app.prompts import render_customer_service_messages

TokenCounter = Callable[[list[BaseMessage]], int]

def bound_text(value: str, tokens: int, token_counter: TokenCounter) -> str:
    low, high = 0, len(value)
    while low < high:
        mid = (low + high + 1) // 2
        if token_counter([HumanMessage(content=value[:mid])]) <= tokens:
            low = mid
        else:
            high = mid - 1
    return value[:low]

class ContextBudgetExceeded(ValueError):
    pass

@dataclass(frozen=True)
class PreparedContext:
    messages: tuple[BaseMessage, ...]
    input_tokens_estimate: int
    trimmed_messages: int

def _has_complete_tool_pairs(messages: Sequence[BaseMessage]) -> bool:
    requested = {
        call["id"] for m in messages if isinstance(m, AIMessage)
        for call in m.tool_calls if isinstance(call, dict) and isinstance(call.get("id"), str)
    }
    return requested == {m.tool_call_id for m in messages if isinstance(m, ToolMessage)}

def prepare_context(
    history: Sequence[BaseMessage], shop_name: str, token_budget: int, token_counter: TokenCounter = count_tokens_approximately,
) -> PreparedContext:
    api_messages = list(history)
    if not api_messages or not isinstance(api_messages[-1], HumanMessage):
        raise ContextBudgetExceeded("current user message is required")
    rendered_current = render_customer_service_messages(shop_name, [api_messages[-1]])
    if token_counter([rendered_current[0], rendered_current[-1]]) > token_budget:
        raise ContextBudgetExceeded("current user message exceeds the context token budget")
    trimmed_api, trimmed = [api_messages[-1]], rendered_current
    for start in range(len(api_messages)):
        candidate = api_messages[start:]
        if isinstance(api_messages[start], HumanMessage) and _has_complete_tool_pairs(candidate):
            if token_counter(rendered := render_customer_service_messages(shop_name, candidate)) <= token_budget:
                trimmed_api, trimmed = candidate, rendered
                break
    return PreparedContext(tuple(trimmed), token_counter(trimmed), len(api_messages) - len(trimmed_api))
