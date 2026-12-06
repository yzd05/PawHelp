from collections.abc import AsyncIterator, Sequence
from typing import NamedTuple, Protocol

from langchain_core.messages import AIMessageChunk, BaseMessage

class StreamingChatModel(Protocol):
    def astream(self, messages: Sequence[BaseMessage]) -> AsyncIterator[AIMessageChunk]: ...

class ChatEvent(NamedTuple):
    name: str
    data: dict[str, object]

def text_from_chunk(chunk: AIMessageChunk) -> str:
    if isinstance(chunk.content, str):
        return chunk.content
    if not isinstance(chunk.content, list):
        return ""
    return "".join(
        part for block in chunk.content
        if isinstance(part := (block if isinstance(block, str) else (block.get("text") if isinstance(block, dict) and block.get("type") == "text" else None)), str)
    )
