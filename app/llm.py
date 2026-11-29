"""LangChain model construction with Google AI Studio OpenAI-endpoint compatibility."""

from typing import Any
from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI

from app.config import Settings


def normalize_openai_base_url(raw_url: str) -> str:
    """Normalize provider base URLs, expanding bare Google AI Studio hosts automatically."""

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


class _CompatibleChatOpenAI(ChatOpenAI):
    """Upgrade bare json_mode to schema-bound function_calling on Gemini endpoints."""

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
            method=effective_method,  # type: ignore[arg-type]
            **kwargs,
        )


def create_chat_model(
    settings: Settings,
    *,
    max_retries: int = 2,
    streaming: bool = True,
    model_name: str | None = None,
    timeout: float | None = None,
) -> ChatOpenAI:
    """Create an OpenAI-compatible chat model with explicit streaming behavior."""

    resolved_model = model_name or settings.openai_model
    resolved_base_url = normalize_openai_base_url(str(settings.chat_base_url))
    return _CompatibleChatOpenAI(
        model=resolved_model,
        api_key=settings.openai_api_key.get_secret_value(),
        base_url=resolved_base_url,
        timeout=settings.model_timeout_seconds if timeout is None else timeout,
        max_tokens=settings.model_max_output_tokens,
        streaming=streaming,
        stream_usage=streaming,
        max_retries=max_retries,
    )


def create_fast_chat_model(
    settings: Settings,
    *,
    max_retries: int = 1,
    timeout: float | None = None,
) -> ChatOpenAI:
    """Create a non-streaming client for lightweight structured classification/rewrites."""

    fast_timeout = getattr(settings, "fast_model_timeout_seconds", 15.0) if timeout is None else timeout
    return create_chat_model(
        settings,
        max_retries=max_retries,
        streaming=False,
        model_name=settings.fast_openai_model or settings.openai_model,
        timeout=fast_timeout,
    )
