"""Retrieval model backends: local BGE weights or the same BGE models behind an HTTP API.

The API backend exists for hosts without a GPU. It calls OpenAI-compatible ``/embeddings``
and a ``/rerank`` endpoint (SiliconFlow-style) serving the same official BAAI weights.
Scores from a different runtime are not assumed identical: selecting this backend changes
the scoring fingerprint, so the evidence gate needs its own calibration file.
"""

from collections.abc import Callable, Sequence
import math
import time
from typing import Any

import httpx

from app.database.models import KnowledgeChunk
from app.knowledge.embedding import VECTOR_DIMENSION, BgeM3Embedder
from app.knowledge.reranking import BgeReranker, RerankedChunk
from app.knowledge.vectorization import vector_text

_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


class RetrievalApiError(RuntimeError):
    """The remote retrieval model call failed after retries."""


class _ApiClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        *,
        timeout: float,
        max_attempts: int = 3,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not api_key:
            raise ValueError("RETRIEVAL_API_KEY is required when RETRIEVAL_BACKEND=api")
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )
        self._max_attempts = max(1, max_attempts)
        self._sleep = sleep

    def post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self._max_attempts):
            try:
                response = self._client.post(path, json=payload)
                if response.status_code in _RETRYABLE_STATUS:
                    last_error = RetrievalApiError(f"{path} returned HTTP {response.status_code}")
                else:
                    response.raise_for_status()
                    return response.json()
            except httpx.HTTPStatusError as error:
                raise RetrievalApiError(f"{path} returned HTTP {error.response.status_code}") from None
            except (httpx.TimeoutException, httpx.TransportError) as error:
                last_error = RetrievalApiError(f"{path} transport error: {type(error).__name__}")
            if attempt + 1 < self._max_attempts:
                self._sleep(0.5 * (2**attempt))
        raise last_error or RetrievalApiError(f"{path} failed")


class ApiBgeM3Embedder:
    """Same interface as BgeM3Embedder, computed by a hosted BGE-M3 endpoint."""

    def __init__(self, model_name: str, client: _ApiClient, *, batch_size: int = 16) -> None:
        self._model_name = model_name
        self._client = client
        self._batch_size = max(1, batch_size)

    def warm(self) -> None:
        self.embed(["预热"])

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        items = list(texts)
        for start in range(0, len(items), self._batch_size):
            batch = items[start : start + self._batch_size]
            body = self._client.post(
                "/embeddings",
                {"model": self._model_name, "input": batch, "encoding_format": "float"},
            )
            rows = sorted(body.get("data") or [], key=lambda row: row.get("index", 0))
            if len(rows) != len(batch):
                raise RetrievalApiError("embedding API returned a different number of vectors")
            for row in rows:
                vector = [float(value) for value in row["embedding"]]
                if len(vector) != VECTOR_DIMENSION:
                    raise RetrievalApiError("embedding API returned an unexpected vector dimension")
                norm = math.sqrt(sum(value * value for value in vector)) or 1.0
                vectors.append([value / norm for value in vector])
        return vectors


class ApiBgeReranker:
    """Same interface as BgeReranker, scored by a hosted bge-reranker-v2-m3 endpoint."""

    def __init__(self, model_name: str, client: _ApiClient, *, scores_are_logits: bool = False) -> None:
        self._model_name = model_name
        self._client = client
        self._scores_are_logits = scores_are_logits

    def warm(self) -> None:
        self._score("预热", ["预热"])

    def _score(self, query: str, documents: list[str]) -> list[float]:
        body = self._client.post(
            "/rerank",
            {
                "model": self._model_name,
                "query": query,
                "documents": documents,
                "top_n": len(documents),
                "return_documents": False,
            },
        )
        scores: list[float | None] = [None] * len(documents)
        for row in body.get("results") or []:
            index = int(row["index"])
            if 0 <= index < len(documents):
                raw = float(row["relevance_score"])
                scores[index] = 1.0 / (1.0 + math.exp(-raw)) if self._scores_are_logits else raw
        if any(score is None for score in scores):
            raise RetrievalApiError("rerank API did not score every document")
        return [float(score) for score in scores]  # type: ignore[arg-type]

    def rerank(
        self, query: str, chunks: Sequence[KnowledgeChunk], *, limit: int
    ) -> list[RerankedChunk]:
        if not chunks or limit <= 0:
            return []
        unique_chunks: list[KnowledgeChunk] = []
        seen_ids: set[object] = set()
        for chunk in chunks:
            key = chunk.id if getattr(chunk, "id", None) is not None else id(chunk)
            if key not in seen_ids:
                seen_ids.add(key)
                unique_chunks.append(chunk)
        scores = self._score(query, [vector_text(chunk) for chunk in unique_chunks])
        ranked = sorted(
            (RerankedChunk(chunk=chunk, score=score) for chunk, score in zip(unique_chunks, scores, strict=True)),
            key=lambda item: item.score,
            reverse=True,
        )
        return ranked[:limit]


def _api_client(settings: object, transport: httpx.BaseTransport | None = None) -> _ApiClient:
    secret = getattr(settings, "retrieval_api_key", None)
    key = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret or "")
    return _ApiClient(
        str(getattr(settings, "retrieval_api_base_url")),
        key.strip(),
        timeout=float(getattr(settings, "retrieval_api_timeout_seconds", 20.0)),
        transport=transport,
    )


def build_embedder(settings: object) -> BgeM3Embedder | ApiBgeM3Embedder:
    if getattr(settings, "retrieval_backend", "local") == "api":
        return ApiBgeM3Embedder(
            getattr(settings, "embedding_model"),
            _api_client(settings),
            batch_size=getattr(settings, "embedding_batch_size", 16),
        )
    return BgeM3Embedder(
        getattr(settings, "embedding_model"),
        batch_size=getattr(settings, "embedding_batch_size", 16),
        max_length=getattr(settings, "embedding_max_length", 1024),
    )


def build_reranker(settings: object) -> BgeReranker | ApiBgeReranker:
    if getattr(settings, "retrieval_backend", "local") == "api":
        return ApiBgeReranker(
            getattr(settings, "reranker_model"),
            _api_client(settings),
            scores_are_logits=bool(getattr(settings, "retrieval_api_rerank_logits", False)),
        )
    return BgeReranker(
        getattr(settings, "reranker_model"),
        batch_size=getattr(settings, "reranker_batch_size", 8),
        query_max_length=getattr(settings, "reranker_query_max_length", 256),
        passage_max_length=getattr(settings, "reranker_passage_max_length", 1024),
    )
