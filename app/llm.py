import logging
import re
from typing import Any
from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI

from app.config import Settings

_uvicorn_logger = logging.getLogger("uvicorn.error")
_RETIRED_GEMINI_MODEL_RE = re.compile(r"use models/(gemini-[a-z0-9.\-]+)", re.IGNORECASE)
_THOUGHT_SIGNATURE_BYPASS = {"google": {"thought_signature": "skip_thought_signature_validator"}}
_GEMINI_FALLBACK_CHAIN = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-3.6-flash", "gemini-3-flash-preview")
_UNAVAILABLE_GEMINI_MODELS: set[str] = set()
_ALLOWED_GEMINI_SCHEMA_KEYS = frozenset({"type", "format", "description", "nullable", "enum", "items", "properties", "required"})


def normalize_openai_base_url(raw_url: str) -> str:
    cleaned = str(raw_url).strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.hostname == "generativelanguage.googleapis.com" and parsed.path in {"", "/"}:
        return f"{parsed.scheme or 'https'}://generativelanguage.googleapis.com/v1beta/openai"
    return cleaned

def _model_tail(model_name: str) -> str:
    return model_name.strip().lower().rsplit("/", 1)[-1]

def _is_gemini_endpoint(base_url: str, model_name: str) -> bool:
    m = model_name.strip().lower()
    return "generativelanguage.googleapis.com" in base_url.lower() or m.startswith("gemini-") or "/gemini-" in m

def _default_gemini_reasoning_effort(model_name: str) -> str | None:
    t = _model_tail(model_name)
    return "none" if t.startswith("gemini-2.5-flash") else ("low" if t.startswith(("gemini-3", "gemini-4")) else None)

def _is_deepseek_thinking_capable(base_url: str, model_name: str) -> bool:
    t = _model_tail(model_name)
    return not t.endswith("reasoner") and ("deepseek" in base_url.lower() or t.startswith("deepseek-"))

def _extract_replacement_gemini_model(exc: BaseException, current_model: str) -> str | None:
    text = str(exc)
    if "404" not in text and "no longer available" not in text.lower():
        return None
    m = _RETIRED_GEMINI_MODEL_RE.search(text)
    return m.group(1) if m and m.group(1).lower() != _model_tail(current_model) else None

def _is_gemini_404(exc: BaseException) -> bool:
    return any(tok in str(exc).lower() for tok in ("error code: 404", "not found", "no longer available"))

def _is_gemini_capacity_spike(exc: BaseException) -> bool:
    return any(tok in str(exc).lower() for tok in ("error code: 503", "unavailable", "high demand", "overloaded", "resource_exhausted"))

def _iter_gemini_fallbacks(primary_model: str) -> list[str]:
    primary = _model_tail(primary_model)
    return [c for c in _GEMINI_FALLBACK_CHAIN if c.lower() != primary and c.lower() not in _UNAVAILABLE_GEMINI_MODELS]

def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:
    defs = {
        name: target for key in ("$defs", "definitions") if isinstance(schema.get(key), dict)
        for name, target in schema[key].items() if isinstance(target, dict)
    }

    def _clean(node: Any) -> tuple[Any, bool]:
        if isinstance(node, list):
            return [_clean(i)[0] for i in node], False
        if not isinstance(node, dict):
            return node, False
        if isinstance(node.get("$ref"), str) and isinstance(ref_target := defs.get(node["$ref"].rsplit("/", 1)[-1]), dict):
            return _clean({**ref_target, **{k: v for k, v in node.items() if k != "$ref"}})
        for union_key in ("anyOf", "oneOf"):
            if isinstance(branches := node.get(union_key), list):
                non_null = [b for b in branches if not (isinstance(b, dict) and b.get("type") == "null")]
                if len(non_null) == 1 and isinstance(non_null[0], dict):
                    return _clean({**non_null[0], **{k: v for k, v in node.items() if k != union_key}})[0], len(non_null) < len(branches)
        nullable_props: set[str] = set()
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key not in _ALLOWED_GEMINI_SCHEMA_KEYS:
                continue
            if key == "properties" and isinstance(value, dict):
                props: dict[str, Any] = {}
                for prop_name, prop_schema in value.items():
                    props[prop_name], is_null = _clean(prop_schema)
                    if is_null:
                        nullable_props.add(prop_name)
                cleaned[key] = props
            else:
                cleaned[key], _ = _clean(value)
        if nullable_props and isinstance(cleaned.get("required"), list):
            cleaned["required"] = [r for r in cleaned["required"] if r not in nullable_props]
            if not cleaned["required"]:
                cleaned.pop("required", None)
        return cleaned, False

    sanitized, _ = _clean(schema)
    return sanitized if isinstance(sanitized, dict) else schema


class _CompatibleChatOpenAI(ChatOpenAI):
    def with_structured_output(self, schema: Any = None, *, method: str = "json_schema", **kwargs: Any) -> Any:
        effective = "function_calling" if method == "json_mode" and _is_gemini_endpoint(str(self.openai_api_base or ""), str(self.model_name or "")) else method
        return super().with_structured_output(schema, method=effective, **kwargs)

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        base_url, model_name = str(self.openai_api_base or ""), str(payload.get("model") or self.model_name or "")
        if not _is_gemini_endpoint(base_url, model_name):
            return payload
        payload.pop("parallel_tool_calls", None)
        if (effort := _default_gemini_reasoning_effort(model_name)) is not None:
            payload.setdefault("reasoning_effort", effort)
        if effort != "none" and isinstance(payload.get("max_completion_tokens"), int) and payload["max_completion_tokens"] < 4096:
            payload["max_completion_tokens"] = 4096
        if isinstance(payload.get("tools"), list):
            cleaned_tools: list[Any] = []
            for tool in payload["tools"]:
                if not isinstance(tool, dict) or not isinstance(tool.get("function"), dict):
                    cleaned_tools.append(tool)
                    continue
                fn = dict(tool["function"])
                if not fn.get("description"):
                    fn["description"] = f"Return structured {fn.get('name', 'tool')} arguments."
                if isinstance(fn.get("parameters"), dict):
                    fn["parameters"] = _sanitize_gemini_schema(fn["parameters"])
                cleaned_tools.append({**tool, "function": fn})
            payload["tools"] = cleaned_tools
            if len(cleaned_tools) == 1 and isinstance(payload.get("tool_choice"), dict) and payload["tool_choice"].get("type") == "function":
                payload["tool_choice"] = "required"
        if isinstance(payload.get("messages"), list):
            call_names: dict[str, str] = {}
            for msg in payload["messages"]:
                if not isinstance(msg, dict):
                    continue
                for call in msg.get("tool_calls") or []:
                    if isinstance(call, dict):
                        call.setdefault("extra_content", _THOUGHT_SIGNATURE_BYPASS)
                        if call.get("id") and isinstance(call.get("function"), dict) and call["function"].get("name"):
                            call_names[str(call["id"])] = str(call["function"]["name"])
                if msg.get("role") == "tool" and not msg.get("name") and (inferred := call_names.get(str(msg.get("tool_call_id") or ""))):
                    msg["name"] = inferred
        return payload

    def _plan_gemini_retry(
        self, exc: BaseException, base_url: str, active_model: str, current: str,
        override: str | None, candidates: list[str | None], idx: int, upgraded: bool, *, stream: bool,
    ) -> tuple[bool, bool]:
        if not upgraded and (replacement := _extract_replacement_gemini_model(exc, current)):
            _UNAVAILABLE_GEMINI_MODELS.add(_model_tail(current))
            _uvicorn_logger.warning("Upgrading retired Gemini model %s -> %s and retrying%s", current, replacement, " stream" if stream else "")
            self.model_name = replacement
            candidates.insert(idx, replacement)
            return True, True
        if _is_gemini_endpoint(base_url, current):
            if _is_gemini_404(exc) and override is not None:
                _UNAVAILABLE_GEMINI_MODELS.add(override.lower())
                return idx < len(candidates), upgraded
            if _is_gemini_capacity_spike(exc):
                if len(candidates) == 1:
                    candidates.extend(_iter_gemini_fallbacks(active_model))
                if idx < len(candidates):
                    _uvicorn_logger.warning("Gemini %s %s hit 503 high demand; failing over to %s", "stream" if stream else "model", current, candidates[idx])
                    return True, upgraded
        return False, upgraded

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        base_url, active_model = str(self.openai_api_base or ""), str(kwargs.get("model") or self.model_name or "")
        candidates: list[str | None] = [None]
        upgraded, idx = False, 0
        while idx < len(candidates):
            override, idx = candidates[idx], idx + 1
            current = override or active_model
            try:
                return await super()._agenerate(*args, **(kwargs if override is None else {**kwargs, "model": override}))
            except Exception as exc:
                retry, upgraded = self._plan_gemini_retry(exc, base_url, active_model, current, override, candidates, idx, upgraded, stream=False)
                if retry:
                    continue
                _uvicorn_logger.warning("LLM call failed (%s, model=%s): %s", type(exc).__name__, current, str(exc)[:300])
                raise

    async def _astream(self, *args: Any, **kwargs: Any) -> Any:
        base_url, active_model = str(self.openai_api_base or ""), str(kwargs.get("model") or self.model_name or "")
        candidates: list[str | None] = [None]
        upgraded, idx = False, 0
        while idx < len(candidates):
            override, idx = candidates[idx], idx + 1
            current, emitted = override or active_model, False
            try:
                async for chunk in super()._astream(*args, **(kwargs if override is None else {**kwargs, "model": override})):
                    emitted = True
                    yield chunk
                return
            except Exception as exc:
                if not emitted:
                    retry, upgraded = self._plan_gemini_retry(exc, base_url, active_model, current, override, candidates, idx, upgraded, stream=True)
                    if retry:
                        continue
                _uvicorn_logger.warning("LLM stream failed (%s, model=%s): %s", type(exc).__name__, current, str(exc)[:300])
                raise


def create_chat_model(
    settings: Settings, *, max_retries: int = 2, streaming: bool = True,
    model_name: str | None = None, timeout: float | None = None, thinking_enabled: bool | None = None,
) -> ChatOpenAI:
    resolved_model = model_name or settings.openai_model
    resolved_base_url = normalize_openai_base_url(str(settings.chat_base_url))
    active_thinking = bool(getattr(settings, "model_thinking_enabled", False)) if thinking_enabled is None else thinking_enabled
    extra = {"extra_body": {"thinking": {"type": "disabled"}}} if not active_thinking and _is_deepseek_thinking_capable(resolved_base_url, resolved_model) else {}
    return _CompatibleChatOpenAI(
        model=resolved_model, api_key=settings.openai_api_key.get_secret_value(), base_url=resolved_base_url,
        timeout=settings.model_timeout_seconds if timeout is None else timeout, max_tokens=settings.model_max_output_tokens,
        streaming=streaming, stream_usage=streaming, max_retries=max_retries, **extra,
    )

def create_fast_chat_model(settings: Settings, *, max_retries: int = 1, timeout: float | None = None) -> ChatOpenAI:
    return create_chat_model(
        settings, max_retries=max_retries, streaming=False, model_name=settings.fast_openai_model or settings.openai_model,
        timeout=getattr(settings, "fast_model_timeout_seconds", 15.0) if timeout is None else timeout, thinking_enabled=False,
    )
