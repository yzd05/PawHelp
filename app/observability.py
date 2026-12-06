from __future__ import annotations

import asyncio
from contextlib import AbstractAsyncContextManager, AbstractContextManager, ExitStack, asynccontextmanager, suppress
from contextvars import ContextVar, Token
import inspect
import ipaddress
import logging
from time import perf_counter
from typing import Any
from urllib.parse import urlparse
from uuid import uuid4

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables import Runnable as LCRunnable

from app.database.models import RequestObservation

logger = logging.getLogger(__name__)
_active: ContextVar[dict[str, Any] | None] = ContextVar("pawhelp_observation", default=None)
_CLOUD_HOSTS = ("langfuse.com", "langfuse.dev")
_INTERNAL_SUFFIXES = (".internal", ".local", ".lan", ".home.arpa", ".svc", ".cluster.local", ".docker", ".corp", ".intranet")

def is_allowed_self_hosted_langfuse_url(raw_url: str) -> bool:
    parsed = urlparse(raw_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower().rstrip(".")
    if host in _CLOUD_HOSTS or any(host.endswith("." + h) for h in _CLOUD_HOSTS):
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return "." not in host or host.endswith(_INTERNAL_SUFFIXES)
    return address.is_loopback or address.is_private

async def invoke_with_callbacks(runnable: Any, payload: Any, callbacks: list[Any]) -> Any:
    if not callbacks:
        return await runnable.ainvoke(payload)
    accepts = isinstance(runnable, LCRunnable)
    if not accepts:
        try:
            params = inspect.signature(runnable.ainvoke).parameters
            accepts = "config" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):
            accepts = False
    return await runnable.ainvoke(payload, config={"callbacks": callbacks}) if accepts else await runnable.ainvoke(payload)

class UsageCollector(AsyncCallbackHandler):
    def __init__(self, model: str, *, source: str = "chat") -> None:
        self.model, self.source, self.rows, self.seen = model, source, [], set()

    def _record(self, run_key: str, *, model: str, status: str, usage: dict[str, Any] | None = None) -> None:
        self.seen.add(run_key)
        self.rows.append({"run_id": run_key, "model": model, "status": status, "source": self.source, "input_tokens": usage.get("input_tokens", usage.get("prompt_tokens")) if usage else None, "output_tokens": usage.get("output_tokens", usage.get("completion_tokens")) if usage else None})

    async def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        if (run_key := str(run_id)) in self.seen:
            return
        usages = [u for g in response.generations for gen in g if (u := getattr(getattr(gen, "message", None), "usage_metadata", None))]
        output = response.llm_output or {}
        self._record(run_key, model=output.get("model_name", self.model), status="success", usage=(usages[-1] if usages else None) or output.get("token_usage") or output.get("usage"))

    async def on_llm_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        if (run_key := str(run_id)) not in self.seen:
            self._record(run_key, model=self.model, status="failed")

class _RequestObservationScope(AbstractAsyncContextManager[dict[str, Any]], AbstractContextManager[dict[str, Any]]):
    def __init__(self, obs: Observability, turn: Any) -> None:
        self._obs, self._turn, self._stack, self._token = obs, turn, None, None

    @staticmethod
    def _safe_reset(token: Token[dict[str, Any] | None]) -> None:
        try:
            _active.reset(token)
        except ValueError:
            logger.debug("observation ContextVar reset skipped across async context boundary")

    def __enter__(self) -> dict[str, Any]:
        record = self._obs._build_record(intent="未识别", source="chat")
        self._token, self._stack = _active.set(record), ExitStack()
        try:
            if self._obs.client:
                from langfuse import propagate_attributes
                span = self._stack.enter_context(self._obs.client.start_as_current_observation(name="customer-service", as_type="agent", input={"question": self._turn.raw_question}))
                record["span"], record["trace_id"] = span, (span.trace_id if span else None)
                self._stack.enter_context(propagate_attributes(session_id=str(self._turn.conversation_id), user_id=str(self._turn.user_id), trace_name="customer-service"))
        except BaseException:
            self._stack.close()
            self._safe_reset(self._token)
            raise
        return record

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        try:
            if self._stack is not None:
                self._stack.__exit__(exc_type, exc, tb)
        finally:
            if self._token is not None:
                self._safe_reset(self._token)
        return False

    async def __aenter__(self) -> dict[str, Any]:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return self.__exit__(exc_type, exc, tb)

class Observability:
    def __init__(self, settings: Any, session_factory: Any) -> None:
        self.settings, self.sessions, self.client, self.enabled = settings, session_factory, None, bool(settings.observability_enabled)
        if self.enabled and settings.langfuse_enabled:
            if not is_allowed_self_hosted_langfuse_url(settings.langfuse_base_url):
                raise ValueError("LANGFUSE_BASE_URL must explicitly point to your local/private self-hosted server")
            pub, sec = settings.langfuse_public_key.get_secret_value(), settings.langfuse_secret_key.get_secret_value()
            if not pub or not sec:
                raise ValueError("self-hosted Langfuse keys are required when enabled")
            from langfuse import Langfuse
            self.client = Langfuse(public_key=pub, secret_key=sec, base_url=settings.langfuse_base_url)

    def _build_record(self, *, intent: str = "未识别", source: str = "chat", model_name: str | None = None) -> dict[str, Any]:
        collector = UsageCollector(model_name or self.settings.openai_model, source=source)
        callbacks: list[Any] = [collector] if self.enabled else []
        if self.client:
            from langfuse.langchain import CallbackHandler
            callbacks.append(CallbackHandler(public_key=self.settings.langfuse_public_key.get_secret_value()))
        return {"id": str(uuid4()), "intent": intent, "source": source, "collector": collector, "callbacks": callbacks, "status": "success", "started": perf_counter(), "span": None, "trace_id": None}

    def request(self, turn: Any) -> _RequestObservationScope:
        return _RequestObservationScope(self, turn)

    @asynccontextmanager
    async def background(self, *, source: str, intent: str, conversation_id: int | None = None, model_name: str | None = None):
        record = self._build_record(intent=intent[:32], source=source, model_name=model_name)
        try:
            yield record
        except asyncio.CancelledError:
            record["status"] = "cancelled"
            raise
        except Exception:
            record["status"] = "failed"
            raise
        finally:
            if self.enabled and record["collector"].rows:
                with suppress(asyncio.CancelledError):
                    await asyncio.shield(self._persist_observation(record, conversation_id=conversation_id, user_message_id=None))

    async def save(self, record: dict[str, Any], turn: Any) -> None:
        await self._persist_observation(record, conversation_id=getattr(turn, "conversation_id", None), user_message_id=getattr(turn, "user_message_id", None))

    async def _persist_observation(self, record: dict[str, Any], *, conversation_id: int | None, user_message_id: int | None) -> None:
        if not self.enabled or self.sessions is None:
            return
        try:
            if (session_cm := self.sessions()) is None:
                return
            async with session_cm as session, session.begin():
                session.add(RequestObservation(
                    id=record["id"], conversation_id=conversation_id, user_message_id=user_message_id, intent=record["intent"],
                    trace_id=record.get("trace_id"), model_usage=record["collector"].rows,
                    duration_ms=int((perf_counter() - record["started"]) * 1000), status=record["status"],
                ))
        except Exception:
            logger.exception("observation persistence failed request=%s", record["id"])

    async def close(self) -> None:
        if self.client:
            await asyncio.to_thread(self.client.flush)

def record_intent(intent: str) -> None:
    if (record := _active.get()) is not None:
        record["intent"] = intent
        if record.get("span"):
            record["span"].update(metadata={"intent": intent})

def finish_trace(record: dict[str, Any], state: dict[str, Any]) -> None:
    record_intent(state.get("intent", record["intent"]))
    if record.get("span"):
        from langfuse import propagate_attributes
        with propagate_attributes(metadata={"intent": record["intent"]}):
            record["span"].update(output={"answer": state.get("answer"), "intent": record["intent"]})
