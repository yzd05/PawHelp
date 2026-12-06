from __future__ import annotations

import asyncio
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from threading import Lock
from time import monotonic
from typing import Any, Generic, TypeVar
import unicodedata

from app.database.models import KnowledgeChunk
from app.knowledge.query_understanding import QueryPlan
from app.knowledge.search import RetrievalResult, RetrievalStrategy

_K, _V, _MISSING = TypeVar("_K"), TypeVar("_V"), object()
_TRAILING_PUNCT = "？?。！!～~、,，;；:："
CANONICAL_POLICY_QUERIES: frozenset[str] = frozenset({"订单可以修改或取消吗", "拒收后的退款", "无理由退货适用范围", "如何申请退款"})

def normalize_cache_key(text: str) -> str:
    compact = " ".join(unicodedata.normalize("NFKC", text).split()).strip()
    return (compact.rstrip(_TRAILING_PUNCT).strip() or compact).casefold()

class KnowledgeRevisionTracker:
    def __init__(self) -> None:
        self._lock, self._revision, self._listeners = Lock(), 0, []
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
            current, listeners = self._revision, tuple(self._listeners)
        for listener in listeners:
            listener(current)
        return current

class _TimedLruCache(Generic[_K, _V]):
    def __init__(self, *, max_entries: int, ttl_seconds: float, revision_tracker: KnowledgeRevisionTracker | None = None) -> None:
        self._max_entries, self._ttl_seconds, self._revision_tracker = max(0, max_entries), max(0.0, ttl_seconds), revision_tracker
        self._items: OrderedDict[_K, tuple[float, _V]] = OrderedDict()
        self._inflight: dict[_K, asyncio.Future[_V]] = {}
        self._hits = self._misses = 0
        if revision_tracker is not None:
            revision_tracker.subscribe(lambda _: self.clear())
    @property
    def enabled(self) -> bool:
        return self._max_entries > 0 and self._ttl_seconds > 0
    def get(self, key: _K) -> Any:
        entry = self._items.get(key) if self.enabled else None
        if entry is None or monotonic() >= entry[0]:
            self._items.pop(key, None) if entry is not None else None
            self._misses += 1
            return _MISSING
        self._items.move_to_end(key)
        self._hits += 1
        return entry[1]
    def set(self, key: _K, value: _V) -> None:
        if not self.enabled:
            return
        self._items[key] = (monotonic() + self._ttl_seconds, value)
        self._items.move_to_end(key)
        while len(self._items) > self._max_entries:
            self._items.popitem(last=False)
    async def get_or_load(self, key: _K, compute: Callable[[], Awaitable[_V]]) -> _V:
        if (cached := self.get(key)) is not _MISSING:
            return cached
        if (pending := self._inflight.get(key)) is not None:
            return await asyncio.shield(pending)
        future: asyncio.Future[_V] = asyncio.get_running_loop().create_future()
        self._inflight[key] = future
        tracker = self._revision_tracker
        start_revision = tracker.revision if tracker is not None else None
        try:
            value = await compute()
            if tracker is None or tracker.revision == start_revision:
                self.set(key, value)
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
    def clear(self) -> None:
        self._items.clear()
    def stats(self) -> dict[str, int]:
        return {"hits": self._hits, "misses": self._misses, "entries": len(self._items)}

class CachedEmbedder:
    def __init__(self, inner: Any, *, max_entries: int = 2048) -> None:
        self._inner, self._lock = inner, Lock()
        self._cache: _TimedLruCache[str, list[float]] = _TimedLruCache(max_entries=max_entries, ttl_seconds=float("inf"))
    def warm(self) -> None:
        self._inner.warm()
    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items or not self._cache.enabled:
            return [] if not items else self._inner.embed(items)
        results, missing = {}, {}
        with self._lock:
            for item in items:
                if (found := self._cache.get(item)) is not _MISSING:
                    results[item] = found
                else:
                    missing.setdefault(item, None)
        if missing:
            computed = self._inner.embed(list(missing))
            with self._lock:
                for text, vec in zip(missing, computed, strict=True):
                    self._cache.set(text, results.setdefault(text, list(vec)))
        return [list(results[item]) for item in items]
    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
    def stats(self) -> dict[str, int]:
        with self._lock:
            return self._cache.stats()

class _CacheFacade:
    def __init__(self, revision_tracker: KnowledgeRevisionTracker | None = None, *, max_entries: int = 512, ttl_seconds: float = 300.0) -> None:
        self._revision_tracker = revision_tracker
        self._cache: _TimedLruCache[Any, Any] = _TimedLruCache(max_entries=max_entries, ttl_seconds=ttl_seconds, revision_tracker=revision_tracker)
    def clear(self) -> None:
        self._cache.clear()
    def stats(self) -> dict[str, int]:
        return self._cache.stats()

class CachedQueryPlanner(_CacheFacade):
    def __init__(self, inner: Any, *, max_entries: int = 1024, ttl_seconds: float = 1800.0) -> None:
        super().__init__(max_entries=max_entries, ttl_seconds=ttl_seconds)
        self._inner, self._canonical_hits = inner, 0
    async def understand(self, query: str) -> QueryPlan:
        if (stripped := query.strip()) in CANONICAL_POLICY_QUERIES:
            self._canonical_hits += 1
            return QueryPlan(normalized_query=stripped)
        return await self._cache.get_or_load(normalize_cache_key(query), lambda: self._inner.understand(query))
    def stats(self) -> dict[str, int]:
        return {**self._cache.stats(), "canonical_hits": self._canonical_hits}

class CachedKnowledgeSearch(_CacheFacade):
    def __init__(self, inner: Any, revision_tracker: KnowledgeRevisionTracker, *, max_entries: int = 512, ttl_seconds: float = 300.0) -> None:
        super().__init__(revision_tracker, max_entries=max_entries, ttl_seconds=ttl_seconds)
        self._inner = inner
    @property
    def revision_tracker(self) -> KnowledgeRevisionTracker:
        assert self._revision_tracker is not None
        return self._revision_tracker
    async def _call(self, kind: str, qkey: object, extra: object, fn: Callable[..., Awaitable[Any]], arg: Any, **kw: Any) -> Any:
        key = (
            self.revision_tracker.revision, kind, qkey, kw["limit"], tuple(kw["categories"]),
            tuple(kw["content_types"]), None if kw["allowed_chunk_ids"] is None else tuple(kw["allowed_chunk_ids"]), extra,
        )
        return await self._cache.get_or_load(key, lambda: fn(arg, **kw))
    async def retrieve(
        self, query: str, *, strategy: RetrievalStrategy = RetrievalStrategy.HYBRID_RERANK, limit: int = 10,
        categories: Sequence[str] = (), content_types: Sequence[str] = (), allowed_chunk_ids: Sequence[int] | None = None,
    ) -> RetrievalResult:
        return await self._call("single", normalize_cache_key(query), strategy, self._inner.retrieve, query,
            strategy=strategy, limit=limit, categories=categories, content_types=content_types, allowed_chunk_ids=allowed_chunk_ids)
    async def retrieve_many(
        self, queries: Sequence[str], *, limit: int = 10, categories: Sequence[str] = (),
        content_types: Sequence[str] = (), allowed_chunk_ids: Sequence[int] | None = None, primary_query: str | None = None,
    ) -> list[RetrievalResult]:
        if not queries:
            return []
        return list(await self._call("many", tuple(normalize_cache_key(q) for q in queries), normalize_cache_key(primary_query or ""),
            self._inner.retrieve_many, queries, limit=limit, categories=categories, content_types=content_types,
            allowed_chunk_ids=allowed_chunk_ids, primary_query=primary_query))
    async def search(self, query: str, *, limit: int = 5) -> list[KnowledgeChunk]:
        return [match.chunk for match in (await self.retrieve(query, limit=limit)).matches]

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
    def clone(self) -> CachedKnowledgeAnswer:
        return replace(
            self, sources=tuple(dict(i) for i in self.sources), actions=tuple(self.actions),
            evidence_confidence=dict(self.evidence_confidence),
            retrieved_chunks=tuple(dict(i) for i in self.retrieved_chunks), queries=tuple(self.queries),
        )

class KnowledgeAnswerCache(_CacheFacade):
    def __init__(self, revision_tracker: KnowledgeRevisionTracker, *, max_entries: int = 512, ttl_seconds: float = 300.0) -> None:
        super().__init__(revision_tracker, max_entries=max_entries, ttl_seconds=ttl_seconds)
    @property
    def enabled(self) -> bool:
        return self._cache.enabled
    @property
    def revision(self) -> int:
        assert self._revision_tracker is not None
        return self._revision_tracker.revision
    def get(self, question: str, *, model_name: str, shop_name: str) -> CachedKnowledgeAnswer | None:
        cached = self._cache.get((self.revision, normalize_cache_key(question), model_name, shop_name))
        return None if cached is _MISSING else cached.clone()
    def put(self, question: str, entry: CachedKnowledgeAnswer, *, model_name: str, shop_name: str, revision: int | None = None) -> None:
        current = self.revision
        if revision is None or revision == current:
            self._cache.set((current, normalize_cache_key(question), model_name, shop_name), entry.clone())
