from collections.abc import AsyncIterator, Callable, Sequence
from langchain_core.messages import AIMessageChunk, BaseMessage
from langchain_core.tools import BaseTool
from app.config import Settings

StreamItem = object | BaseException
LOCAL_ADMIN_HEADERS = {"X-PawHelp-Local-Admin": "1"}


async def async_val(value: object) -> object:
    return value


def fake_settings(**overrides: object) -> Settings:
    return Settings(**{"_env_file": None, "chat_base_url": "http://localhost/v1", "openai_model": "fake", "openai_api_key": "fake", "database_url": "mysql+asyncmy://unused", "admin_token": "test-only-admin", **overrides})


def no_admin_settings(**overrides: object) -> Settings:
    return fake_settings(**{"admin_token": "", **overrides})


def local_admin_client(app: object, **kwargs: object):
    from fastapi.testclient import TestClient
    return TestClient(app, base_url="http://localhost:8000", client=("127.0.0.1", 50000), headers=LOCAL_ADMIN_HEADERS, **kwargs)


class NeverCalledSessionFactory:
    def __init__(self, message: str = "unexpected database session") -> None:
        self.message, self.calls = message, 0

    def __call__(self) -> object:
        self.calls += 1
        raise AssertionError(self.message)


class DisposableEngine:
    def __init__(self) -> None:
        self.dispose_calls = 0

    async def dispose(self) -> None:
        self.dispose_calls += 1


class AsyncCtx:
    async def __aenter__(self):
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def begin(self) -> "AsyncCtx":
        return AsyncCtx()

    async def flush(self) -> None:
        return None

    async def commit(self) -> None:
        return None


def _chunk_from_item(item: StreamItem) -> AIMessageChunk:
    if isinstance(item, BaseException):
        raise item
    return item if isinstance(item, AIMessageChunk) else AIMessageChunk(content=item)


class FakeStructuredRunnable:
    def __init__(self, result: object | None, error: Exception | None) -> None:
        self.result, self.error, self.seen_messages = result, error, ()

    async def ainvoke(self, messages: Sequence[BaseMessage]) -> object:
        self.seen_messages = tuple(messages)
        if self.error is not None:
            raise self.error
        return self.result


class FakeStructuredModel:
    def __init__(self, result: object | None = None, error: Exception | None = None) -> None:
        self.result, self.error = result, error
        self.structured_schema = self.structured_kwargs = self.structured_runnable = None

    def _structured_pair(self) -> tuple[object | None, Exception | None]:
        return self.result, self.error

    def with_structured_output(self, schema: object, **kwargs: object) -> FakeStructuredRunnable:
        self.structured_schema, self.structured_kwargs = schema, kwargs
        self.structured_runnable = FakeStructuredRunnable(*self._structured_pair())
        return self.structured_runnable


class FakeChatModel(FakeStructuredModel):
    def __init__(self, chunks: Sequence[object] = (), error: BaseException | None = None) -> None:
        super().__init__(None, None)
        self.chunks, self.error, self.seen_messages = chunks, error, ()

    def _structured_pair(self) -> tuple[object | None, Exception | None]:
        return None, None

    async def astream(self, messages: Sequence[BaseMessage]) -> AsyncIterator[AIMessageChunk]:
        self.seen_messages = tuple(messages)
        if self.error is not None:
            raise self.error
        for content in self.chunks:
            yield _chunk_from_item(content)


class FakeCombinedModel(FakeChatModel):
    def __init__(self, chunks: Sequence[object] = (), error: Exception | None = None, structured_result: object | None = None, structured_error: Exception | None = None) -> None:
        super().__init__(chunks=chunks, error=error)
        self._structured_result, self._structured_error = structured_result, structured_error

    def _structured_pair(self) -> tuple[object | None, Exception | None]:
        return self._structured_result, self._structured_error


class FakeBoundChatModel:
    def __init__(self, parent: "FakeToolCallingChatModel") -> None:
        self._parent = parent

    async def astream(self, messages: Sequence[BaseMessage]) -> AsyncIterator[AIMessageChunk]:
        self._parent.selector_calls += 1
        self._parent.selector_seen_messages = tuple(messages)
        if self._parent.on_selector_stream is not None:
            self._parent.on_selector_stream()
        for item in self._parent.selector_items:
            yield _chunk_from_item(item)


class FakeToolCallingChatModel:
    def __init__(self, *, selector_items: Sequence[StreamItem] = (), final_items: Sequence[StreamItem] = (), bind_error: BaseException | None = None, on_selector_stream: Callable[[], None] | None = None, on_final_stream: Callable[[], None] | None = None) -> None:
        self.selector_items, self.final_items = tuple(selector_items), tuple(final_items)
        self.bind_error, self.on_selector_stream, self.on_final_stream = bind_error, on_selector_stream, on_final_stream
        self.bound_tool_names, self.bind_kwargs, self.bind_calls, self.selector_calls, self.final_calls = (), {}, 0, 0, 0
        self.selector_seen_messages = self.final_seen_messages = ()

    def bind_tools(self, tools: Sequence[BaseTool], **kwargs: object) -> FakeBoundChatModel:
        self.bind_calls += 1
        if self.bind_error is not None:
            raise self.bind_error
        self.bound_tool_names, self.bind_kwargs = tuple(tool.name for tool in tools), kwargs
        return FakeBoundChatModel(self)

    async def astream(self, messages: Sequence[BaseMessage]) -> AsyncIterator[AIMessageChunk]:
        self.final_calls += 1
        self.final_seen_messages = tuple(messages)
        if self.on_final_stream is not None:
            self.on_final_stream()
        for item in self.final_items:
            yield _chunk_from_item(item)
