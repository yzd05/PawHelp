import logging
import re
from typing import Any
from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI

from app.config import Settings

_uvicorn_logger = logging.getLogger("uvicorn.error")
_RETIRED_GEMINI_MODEL_RE = re.compile(r"use models/(gemini-[a-z0-9.\-]+)", re.IGNORECASE)
_THOUGHT_SIGNATURE_BYPASS = {"google": {"thought_signature": "skip_thought_signature_validator"}}
_GEMINI_FALLBACK_CHAIN = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
)
_UNAVAILABLE_GEMINI_MODELS: set[str] = set()


def normalize_openai_base_url(raw_url: str) -> str:

    cleaned = str(raw_url).strip().rstrip("/")
    parsed = urlsplit(cleaned)
    if parsed.hostname == "generativelanguage.googleapis.com" and parsed.path in {"", "/"}:
        return f"{parsed.scheme or 'https'}://generativelanguage.googleapis.com/v1beta/openai"
    return cleaned


def _is_gemini_endpoint(base_url: str, model_name: str) -> bool:
    lowered_base = base_url.lower()
    lowered_model = model_name.strip().lower()
    return (
        "generativelanguage.googleapis.com" in lowered_base
        or lowered_model.startswith("gemini-")
        or "/gemini-" in lowered_model
    )


def _default_gemini_reasoning_effort(model_name: str) -> str | None:
    lowered = model_name.strip().lower().rsplit("/", 1)[-1]
    if lowered.startswith("gemini-2.5-flash"):
        return "none"
    if lowered.startswith(("gemini-3", "gemini-4")):
        return "low"
    return None


def _is_deepseek_thinking_capable(base_url: str, model_name: str) -> bool:
    lowered_base = base_url.lower()
    lowered_model = model_name.strip().lower().rsplit("/", 1)[-1]
    if lowered_model.endswith("reasoner"):
        return False
    return "deepseek" in lowered_base or lowered_model.startswith("deepseek-")


def _extract_replacement_gemini_model(exc: BaseException, current_model: str) -> str | None:
    text = str(exc)
    if "404" not in text and "no longer available" not in text.lower():
        return None
    match = _RETIRED_GEMINI_MODEL_RE.search(text)
    if not match:
        return None
    replacement = match.group(1)
    if replacement.lower() == current_model.strip().lower().rsplit("/", 1)[-1]:
        return None
    return replacement


def _is_gemini_404(exc: BaseException) -> bool:
    text = str(exc).lower()
    return "error code: 404" in text or "not found" in text or "no longer available" in text


def _is_gemini_capacity_spike(exc: BaseException) -> bool:
    text = str(exc).lower()
    return (
        "error code: 503" in text
        or "unavailable" in text
        or "high demand" in text
        or "overloaded" in text
        or "resource_exhausted" in text
    )


def _iter_gemini_fallbacks(primary_model: str) -> list[str]:
    normalized_primary = primary_model.strip().lower().rsplit("/", 1)[-1]
    return [
        candidate
        for candidate in _GEMINI_FALLBACK_CHAIN
        if candidate.lower() != normalized_primary
        and candidate.lower() not in _UNAVAILABLE_GEMINI_MODELS
    ]


_ALLOWED_GEMINI_SCHEMA_KEYS = frozenset(
    {
        "type",
        "format",
        "description",
        "nullable",
        "enum",
        "items",
        "properties",
        "required",
    }
)


def _sanitize_gemini_schema(schema: dict[str, Any]) -> dict[str, Any]:

    defs: dict[str, dict[str, Any]] = {}
    for defs_key in ("$defs", "definitions"):
        raw_defs = schema.get(defs_key)
        if isinstance(raw_defs, dict):
            for name, target in raw_defs.items():
                if isinstance(target, dict):
                    defs[name] = target

    def _clean(node: Any) -> tuple[Any, bool]:
        if isinstance(node, list):
            return [_clean(item)[0] for item in node], False
        if not isinstance(node, dict):
            return node, False

        if isinstance(node.get("$ref"), str):
            ref_name = node["$ref"].rsplit("/", 1)[-1]
            ref_target = defs.get(ref_name)
            if isinstance(ref_target, dict):
                merged_ref = {**ref_target, **{k: v for k, v in node.items() if k != "$ref"}}
                return _clean(merged_ref)

        for union_key in ("anyOf", "oneOf"):
            branches = node.get(union_key)
            if isinstance(branches, list):
                non_null = [
                    b for b in branches if not (isinstance(b, dict) and b.get("type") == "null")
                ]
                has_null = len(non_null) < len(branches)
                if len(non_null) == 1 and isinstance(non_null[0], dict):
                    merged_union = {
                        **non_null[0],
                        **{k: v for k, v in node.items() if k != union_key},
                    }
                    cleaned_union, _ = _clean(merged_union)
                    return cleaned_union, has_null

        nullable_props: set[str] = set()
        cleaned: dict[str, Any] = {}
        for key, value in node.items():
            if key not in _ALLOWED_GEMINI_SCHEMA_KEYS:
                continue
            if key == "properties" and isinstance(value, dict):
                props: dict[str, Any] = {}
                for prop_name, prop_schema in value.items():
                    cleaned_prop, is_nullable = _clean(prop_schema)
                    props[prop_name] = cleaned_prop
                    if is_nullable:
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

    def with_structured_output(
        self,
        schema: Any = None,
        *,
        method: str = "json_schema",
        **kwargs: Any,
    ) -> Any:
        effective_method = method
        if method == "json_mode" and _is_gemini_endpoint(
            str(self.openai_api_base or ""), str(self.model_name or "")
        ):
            effective_method = "function_calling"
        return super().with_structured_output(
            schema,
            method=effective_method,
            **kwargs,
        )

    def _get_request_payload(
        self,
        input_: Any,
        *,
        stop: list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        base_url = str(self.openai_api_base or "")
        model_name = str(payload.get("model") or self.model_name or "")
        if not _is_gemini_endpoint(base_url, model_name):
            return payload

        payload.pop("parallel_tool_calls", None)
        effort = _default_gemini_reasoning_effort(model_name)
        if effort is not None:
            payload.setdefault("reasoning_effort", effort)
        if (
            effort != "none"
            and isinstance(payload.get("max_completion_tokens"), int)
            and payload["max_completion_tokens"] < 4096
        ):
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
            if (
                len(cleaned_tools) == 1
                and isinstance(payload.get("tool_choice"), dict)
                and payload["tool_choice"].get("type") == "function"
            ):
                payload["tool_choice"] = "required"

        if isinstance(payload.get("messages"), list):
            call_names: dict[str, str] = {}
            for msg in payload["messages"]:
                if not isinstance(msg, dict):
                    continue
                for call in msg.get("tool_calls") or []:
                    if not isinstance(call, dict):
                        continue
                    call.setdefault("extra_content", _THOUGHT_SIGNATURE_BYPASS)
                    if (
                        call.get("id")
                        and isinstance(call.get("function"), dict)
                        and call["function"].get("name")
                    ):
                        call_names[str(call["id"])] = str(call["function"]["name"])
                if msg.get("role") == "tool" and not msg.get("name"):
                    inferred = call_names.get(str(msg.get("tool_call_id") or ""))
                    if inferred:
                        msg["name"] = inferred
        return payload

    async def _agenerate(self, *args: Any, **kwargs: Any) -> Any:
        base_url = str(self.openai_api_base or "")
        active_model = str(kwargs.get("model") or self.model_name or "")
        try:
            return await super()._agenerate(*args, **kwargs)
        except Exception as exc:
            replacement = _extract_replacement_gemini_model(exc, active_model)
            if replacement:
                _UNAVAILABLE_GEMINI_MODELS.add(active_model.strip().lower().rsplit("/", 1)[-1])
                _uvicorn_logger.warning(
                    "Upgrading retired Gemini model %s -> %s and retrying",
                    active_model,
                    replacement,
                )
                self.model_name = replacement
                return await super()._agenerate(*args, **{**kwargs, "model": replacement})
            if _is_gemini_endpoint(base_url, active_model) and _is_gemini_capacity_spike(exc):
                last_exc: Exception = exc
                for candidate in _iter_gemini_fallbacks(active_model):
                    _uvicorn_logger.warning(
                        "Gemini model %s hit 503 high demand; failing over to %s",
                        active_model,
                        candidate,
                    )
                    try:
                        return await super()._agenerate(*args, **{**kwargs, "model": candidate})
                    except Exception as sub_exc:
                        last_exc = sub_exc
                        if _is_gemini_404(sub_exc):
                            _UNAVAILABLE_GEMINI_MODELS.add(candidate.lower())
                            continue
                        if _is_gemini_capacity_spike(sub_exc):
                            continue
                        break
                exc = last_exc
            _uvicorn_logger.warning(
                "LLM call failed (%s, model=%s): %s",
                type(exc).__name__,
                active_model,
                str(exc)[:300],
            )
            raise

    async def _astream(self, *args: Any, **kwargs: Any) -> Any:
        base_url = str(self.openai_api_base or "")
        active_model = str(kwargs.get("model") or self.model_name or "")
        candidates: list[str | None] = [None]
        upgraded = False
        idx = 0
        while idx < len(candidates):
            override = candidates[idx]
            idx += 1
            call_kwargs = kwargs if override is None else {**kwargs, "model": override}
            current = override or active_model
            emitted = False
            try:
                async for chunk in super()._astream(*args, **call_kwargs):
                    emitted = True
                    yield chunk
                return
            except Exception as exc:
                if not emitted and not upgraded:
                    replacement = _extract_replacement_gemini_model(exc, current)
                    if replacement:
                        upgraded = True
                        _UNAVAILABLE_GEMINI_MODELS.add(current.strip().lower().rsplit("/", 1)[-1])
                        _uvicorn_logger.warning(
                            "Upgrading retired Gemini model %s -> %s and retrying stream",
                            current,
                            replacement,
                        )
                        self.model_name = replacement
                        candidates.insert(idx, replacement)
                        continue
                if not emitted and _is_gemini_endpoint(base_url, current):
                    if _is_gemini_404(exc) and override is not None:
                        _UNAVAILABLE_GEMINI_MODELS.add(override.lower())
                        continue
                    if _is_gemini_capacity_spike(exc):
                        if len(candidates) == 1:
                            candidates.extend(_iter_gemini_fallbacks(active_model))
                        if idx < len(candidates):
                            _uvicorn_logger.warning(
                                "Gemini stream %s hit 503 high demand; failing over to %s",
                                current,
                                candidates[idx],
                            )
                            continue
                _uvicorn_logger.warning(
                    "LLM stream failed (%s, model=%s): %s",
                    type(exc).__name__,
                    current,
                    str(exc)[:300],
                )
                raise


def create_chat_model(
    settings: Settings,
    *,
    max_retries: int = 2,
    streaming: bool = True,
    model_name: str | None = None,
    timeout: float | None = None,
    thinking_enabled: bool | None = None,
) -> ChatOpenAI:

    resolved_model = model_name or settings.openai_model
    resolved_base_url = normalize_openai_base_url(str(settings.chat_base_url))
    active_thinking = (
        bool(getattr(settings, "model_thinking_enabled", False))
        if thinking_enabled is None
        else thinking_enabled
    )
    extra_kwargs: dict[str, Any] = {}
    if not active_thinking and _is_deepseek_thinking_capable(resolved_base_url, resolved_model):
        extra_kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
    return _CompatibleChatOpenAI(
        model=resolved_model,
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=resolved_base_url,
        timeout=settings.model_timeout_seconds if timeout is None else timeout,
        max_tokens=settings.model_max_output_tokens,
        streaming=streaming,
        stream_usage=streaming,
        max_retries=max_retries,
        **extra_kwargs,
    )


def create_fast_chat_model(
    settings: Settings,
    *,
    max_retries: int = 1,
    timeout: float | None = None,
) -> ChatOpenAI:

    fast_timeout = getattr(settings, "fast_model_timeout_seconds", 15.0) if timeout is None else timeout
    return create_chat_model(
        settings,
        max_retries=max_retries,
        streaming=False,
        model_name=settings.fast_openai_model or settings.openai_model,
        timeout=fast_timeout,
        thinking_enabled=False,
    )
