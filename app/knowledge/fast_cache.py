from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from threading import Lock
from time import monotonic
from typing import Any, Generic, TypeVar
import unicodedata

from app.database.models import KnowledgeChunk
from app.knowledge.query_understanding import QueryPlan
from app.knowledge.search import RetrievalResult, RetrievalStrategy

_K = TypeVar("_K")
_V = TypeVar("_V")
_TRAILING_PUNCT = "？?。！!～~、,，;；:："

CANONICAL_POLICY_QUERIES: frozenset[str] = frozenset(
    {
        "订单可以修改或取消吗",
        "拒收后的退款",
        "无理由退货适用范围",
        "如何申请退款",
    }
)


def normalize_cache_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    compact = " ".join(normalized.split()).strip()
    stripped = compact.rstrip(_TRAILING_PUNCT).strip()
    return (stripped or compact).casefold()


class KnowledgeRevisionTracker:
    def __init__(self) -> None:
        self._lock = Lock()
        self._revision = 0
        self._listeners: list[Callable[[int], None]] = []

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def subscribe(self, listener: Callable[[int], None]) -> None:
        with self._lock:
            self._listeners.append(listener)

    def bump(self) -> int:
        with self._lock:
            self._revision += 1
            current = self._revision
            listeners = tuple(self._listeners)
        for listener in listeners:
            listener(current)
        return current


class _TimedLruCache(Generic[_K, _V]):
    def __init__(self, *, max_entries: int, ttl_seconds: float) -> None:
        self._max_entries = max(0, max_entries)
        self._ttl_seconds = max(0.0, ttl_seconds)
        self._items: OrderedDict[_K, tuple[float, _V]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    @property
    def enabled(self) -> bool:
        return self._max_entries > 0 and self._ttl_seconds > 0

    def get(self, key: _K) -> tuple[bool, _V | None]:
        if not self.enabled:
            self._misses += 1
            return False, None
        entry = self._items.get(key)
        if entry is None:
            self._misses += 1
            return False, None
        expires_at, value = entry
        if monotonic() >= expires_at:
            self._items.pop(key, None)
            self._misses += 1
            return False, None
        self._items.move_to_end(key)
        self._hits += 1
        return True, value

    def set(self, key: _K, value: _V) -> None:
        if not self.enabled:
            return
        self._items[key] = (monotonic() + self._ttl_seconds, value)
        self._items.move_to_end(key)
        while len(self._items) > self._max_entries:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()

    def stats(self) -> dict[str, int]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "entries": len(self._items),
        }


class CachedEmbedder:
    def __init__(self, inner: Any, *, max_entries: int = 2048) -> None:
        self._inner = inner
        self._max_entries = max(0, max_entries)
        self._lock = Lock()
        self._vectors: OrderedDict[str, list[float]] = OrderedDict()
        self._hits = 0
        self._misses = 0

    def warm(self) -> None:
        self._inner.warm()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        if self._max_entries <= 0:
            return self._inner.embed(items)
        cached_results: dict[str, list[float]] = {}
        missing: list[str] = []
        missing_set: set[str] = set()
        with self._lock:
            for item in items:
                found = self._vectors.get(item)
                if found is not None:
                    self._vectors.move_to_end(item)
                    cached_results[item] = found
                    self._hits += 1
                else:
                    self._misses += 1
                    if item not in missing_set:
                        missing_set.add(item)
                        missing.append(item)
        if missing:
            computed = self._inner.embed(missing)
            with self._lock:
                for text, vec in zip(missing, computed, strict=True):
                    vec_copy = list(vec)
                    self._vectors[text] = vec_copy
                    self._vectors.move_to_end(text)
                    cached_results[text] = vec_copy
                while len(self._vectors) > self._max_entries:
                    self._vectors.popitem(last=False)
        return [list(cached_results[item]) for item in items]

    def clear(self) -> None:
        with self._lock:
            self._vectors.clear()

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "hits": self._hits,
                "misses": self._misses,
                "entries": len(self._vectors),
            }


class CachedQueryPlanner:
    def __init__(
        self,
        inner: Any,
        *,
        max_entries: int = 1024,
        ttl_seconds: float = 1800.0,
    ) -> None:
        self._inner = inner
        self._cache: _TimedLruCache[str, QueryPlan] = _TimedLruCache(
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
        )
        self._inflight: dict[str, asyncio.Future[QueryPlan]] = {}
        self._canonical_hits = 0

    async def understand(self, query: str) -> QueryPlan:
        stripped = query.strip()
        if stripped in CANONICAL_POLICY_QUERIES:
            self._canonical_hits += 1
            return QueryPlan(normalized_query=stripped)
        key = normalize_cache_key(query)
        found, cached = self._cache.get(key)
        if found and cached is not None:
            return cached
        pending = self._inflight.get(key)
        if pending is not None:
            return await asyncio.shield(pending)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[QueryPlan] = loop.create_future()
        self._inflight[key] = future
        try:
            plan = await self._inner.understand(query)
            self._cache.set(key, plan)
            if not future.done():
                future.set_result(plan)
            return plan
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                future.exception()
            raise
        finally:
            self._inflight.pop(key, None)

    def clear(self) -> None:
        self._cache.clear()

    def stats(self) -> dict[str, int]:
        return {
            **self._cache.stats(),
            "canonical_hits": self._canonical_hits,
        }


class CachedKnowledgeSearch:
    def __init__(
        self,
        inner: Any,
        revision_tracker: KnowledgeRevisionTracker,
        *,
        max_entries: int = 512,
        ttl_seconds: float = 300.0,
    ) -> None:
        self._inner = inner
        self._revision_tracker = revision_tracker
        self._cache: _TimedLruCache[tuple[object, ...], Any] = _TimedLruCache(
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
        )
        self._inflight: dict[tuple[object, ...], asyncio.Future[Any]] = {}
        self._revision_tracker.subscribe(self._on_revision_change)

    def _on_revision_change(self, _revision: int) -> None:
        self._cache.clear()

    @property
    def revision_tracker(self) -> KnowledgeRevisionTracker:
        return self._revision_tracker

    async def _get_or_compute(
        self,
        key: tuple[object, ...],
        compute: Callable[[], Any],
    ) -> Any:
        found, cached = self._cache.get(key)
        if found:
            return cached
        pending = self._inflight.get(key)
        if pending is not None:
            return await asyncio.shield(pending)
        loop = asyncio.get_running_loop()
        future: asyncio.Future[Any] = loop.create_future()
        self._inflight[key] = future
        start_revision = self._revision_tracker.revision
        try:
            value = await compute()
            if self._revision_tracker.revision == start_revision:
                self._cache.set(key, value)
            if not future.done():
                future.set_result(value)
            return value
        except BaseException as exc:
            if not future.done():
                future.set_exception(exc)
                future.exception()
            raise
        finally:
            self._inflight.pop(key, None)

    async def retrieve(
        self,
        query: str,
        *,
        strategy: RetrievalStrategy = RetrievalStrategy.HYBRID_RERANK,
        limit: int = 10,
        categories: Sequence[str] = (),
        content_types: Sequence[str] = (),
        allowed_chunk_ids: Sequence[int] | None = None,
    ) -> RetrievalResult:
        key: tuple[object, ...] = (
            self._revision_tracker.revision,
            "single",
            normalize_cache_key(query),
            strategy,
            limit,
            tuple(categories),
            tuple(content_types),
            None if allowed_chunk_ids is None else tuple(allowed_chunk_ids),
        )
        return await self._get_or_compute(
            key,
            lambda: self._inner.retrieve(
                query,
                strategy=strategy,
                limit=limit,
                categories=categories,
                content_types=content_types,
                allowed_chunk_ids=allowed_chunk_ids,
            ),
        )

    async def retrieve_many(
        self,
        queries: Sequence[str],
        *,
        limit: int = 10,
        categories: Sequence[str] = (),
        content_types: Sequence[str] = (),
        allowed_chunk_ids: Sequence[int] | None = None,
        primary_query: str | None = None,
    ) -> list[RetrievalResult]:
        if not queries:
            return []
        key: tuple[object, ...] = (
            self._revision_tracker.revision,
            "many",
            tuple(normalize_cache_key(q) for q in queries),
            limit,
            tuple(categories),
            tuple(content_types),
            None if allowed_chunk_ids is None else tuple(allowed_chunk_ids),
            normalize_cache_key(primary_query or ""),
        )
        results = await self._get_or_compute(
            key,
            lambda: self._inner.retrieve_many(
                queries,
                limit=limit,
                categories=categories,
                content_types=content_types,
                allowed_chunk_ids=allowed_chunk_ids,
                primary_query=primary_query,
            ),
        )
        return list(results)

    async def search(self, query: str, *, limit: int = 5) -> list[KnowledgeChunk]:
        result = await self.retrieve(query, limit=limit)
        return [match.chunk for match in result.matches]

    def clear(self) -> None:
        self._cache.clear()

    def stats(self) -> dict[str, int]:
        return self._cache.stats()


@dataclass(frozen=True)
class CachedKnowledgeAnswer:
    answer: str
    sources: tuple[dict[str, object], ...]
    actions: tuple[str, ...]
    evidence_confidence: dict[str, Any]
    retrieved_chunks: tuple[dict[str, Any], ...]
    queries: tuple[str, ...]
    intent: str
    intent_confidence: float
    task_kind: str


class KnowledgeAnswerCache:
    def __init__(
        self,
        revision_tracker: KnowledgeRevisionTracker,
        *,
        max_entries: int = 512,
        ttl_seconds: float = 300.0,
    ) -> None:
        self._revision_tracker = revision_tracker
        self._cache: _TimedLruCache[tuple[object, ...], CachedKnowledgeAnswer] = _TimedLruCache(
            max_entries=max_entries,
            ttl_seconds=ttl_seconds,
        )
        self._revision_tracker.subscribe(self._on_revision_change)

    def _on_revision_change(self, _revision: int) -> None:
        self._cache.clear()

    @property
    def enabled(self) -> bool:
        return self._cache.enabled

    @property
    def revision(self) -> int:
        return self._revision_tracker.revision

    def get(
        self,
        question: str,
        *,
        model_name: str,
        shop_name: str,
    ) -> CachedKnowledgeAnswer | None:
        key = (
            self._revision_tracker.revision,
            normalize_cache_key(question),
            model_name,
            shop_name,
        )
        found, entry = self._cache.get(key)
        if not found or entry is None:
            return None
        return CachedKnowledgeAnswer(
            answer=entry.answer,
            sources=tuple(dict(item) for item in entry.sources),
            actions=tuple(entry.actions),
            evidence_confidence=dict(entry.evidence_confidence),
            retrieved_chunks=tuple(dict(item) for item in entry.retrieved_chunks),
            queries=tuple(entry.queries),
            intent=entry.intent,
            intent_confidence=entry.intent_confidence,
            task_kind=entry.task_kind,
        )

    def put(
        self,
        question: str,
        entry: CachedKnowledgeAnswer,
        *,
        model_name: str,
        shop_name: str,
        revision: int | None = None,
    ) -> None:
        current_revision = self._revision_tracker.revision
        if revision is not None and revision != current_revision:
            return
        key = (
            current_revision,
            normalize_cache_key(question),
            model_name,
            shop_name,
        )
        stored = CachedKnowledgeAnswer(
            answer=entry.answer,
            sources=tuple(dict(item) for item in entry.sources),
            actions=tuple(entry.actions),
            evidence_confidence=dict(entry.evidence_confidence),
            retrieved_chunks=tuple(dict(item) for item in entry.retrieved_chunks),
            queries=tuple(entry.queries),
            intent=entry.intent,
            intent_confidence=entry.intent_confidence,
            task_kind=entry.task_kind,
        )
        self._cache.set(key, stored)

    def clear(self) -> None:
        self._cache.clear()

    def stats(self) -> dict[str, int]:
        return self._cache.stats()
