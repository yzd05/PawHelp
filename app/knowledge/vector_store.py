import asyncio
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import inspect
import logging
from typing import Any, Callable, ParamSpec, TypeVar

from pymilvus import AnnSearchRequest, DataType, Function, FunctionType, MilvusClient, RRFRanker

from app.knowledge.embedding import VECTOR_DIMENSION

logger = logging.getLogger(__name__)
MAX_ID_BYTES, MAX_CATEGORY_BYTES, MAX_CONTENT_TYPE_BYTES, MAX_SECTION_PATH_BYTES, MAX_TEXT_BYTES = 64, 1024, 32, 2048, 65535
_REQUIRED_VARCHAR_LIMITS = {
    "id": MAX_ID_BYTES, "category": MAX_CATEGORY_BYTES, "content_type": MAX_CONTENT_TYPE_BYTES,
    "section_path": MAX_SECTION_PATH_BYTES, "text": MAX_TEXT_BYTES,
}
_P, _T = ParamSpec("_P"), TypeVar("_T")
_MILVUS_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="milvus")

def _opt(obj: object, name: str) -> Callable[..., Any] | None:
    return fn if callable(fn := getattr(obj, name, None)) else None

def _check_dim(vector: Sequence[float], kind: str) -> None:
    if len(vector) != VECTOR_DIMENSION:
        raise ValueError(f"Milvus {kind} vectors must have 1024 dimensions")

async def milvus_call(fn: Callable[_P, _T], *args: _P.args, **kwargs: _P.kwargs) -> _T:
    return await asyncio.get_running_loop().run_in_executor(_MILVUS_EXECUTOR, partial(fn, *args, **kwargs))

class MilvusKnowledgeStore:
    def __init__(self, uri: str, collection_name: str = "knowledge_hybrid", *, token: str = "") -> None:
        self._uri, self._token, self._collection_name, self._client, self._ensured = uri, token, collection_name, None, False
    @classmethod
    def from_settings(cls, settings: object) -> "MilvusKnowledgeStore":
        secret = getattr(settings, "milvus_token", None)
        token = secret.get_secret_value() if hasattr(secret, "get_secret_value") else str(secret or "")
        return cls(getattr(settings, "milvus_uri"), getattr(settings, "milvus_hybrid_collection", "knowledge_hybrid"), token=token)
    @property
    def client(self) -> MilvusClient:
        if self._client is None:
            self._client = MilvusClient(uri=self._uri, token=self._token) if self._token else MilvusClient(uri=self._uri)
        return self._client
    @property
    def collection_name(self) -> str:
        return self._collection_name
    def _has_collection(self) -> bool:
        return bool(self.client.has_collection(collection_name=self._collection_name))
    def _count_query(self, query_fn: Callable[..., list[dict[str, object]]]) -> int:
        return int(query_fn(collection_name=self._collection_name, filter="", output_fields=["count(*)"], consistency_level="Strong")[0]["count(*)"])
    def close(self) -> None:
        if self._client is not None:
            if close_fn := _opt(self._client, "close"):
                close_fn()
            self._client, self._ensured = None, False
    def _raw_count(self) -> int | None:
        try:
            if not (query_fn := _opt(self.client, "query")):
                return None
            if load_fn := _opt(self.client, "load_collection"):
                load_fn(collection_name=self._collection_name)
            return self._count_query(query_fn)
        except Exception:
            return None
    def _incompatible_varchar_fields(self) -> dict[str, tuple[int, int]]:
        try:
            describe = _opt(self.client, "describe_collection")
            fields = describe(collection_name=self._collection_name).get("fields") if describe else None
        except Exception:
            return {}
        if not isinstance(fields, list):
            return {}
        return {
            name: (actual, expected)
            for f in fields
            if isinstance(f, dict)
            and (expected := _REQUIRED_VARCHAR_LIMITS.get(name := str(f.get("name") or ""))) is not None
            and isinstance(actual := (f.get("params") if isinstance(f.get("params"), dict) else {}).get("max_length", f.get("max_length")), int)
            and actual < expected
        }
    def count_entities(self) -> int:
        if not self._has_collection():
            return 0
        self.ensure_collection()
        return self._count_query(self.client.query)
    def existing_ids(self, ids: Sequence[str]) -> set[str]:
        if not ids or not self._has_collection():
            return set()
        self.ensure_collection()
        return {
            str(row["id"]) for offset in range(0, len(ids), 1000)
            for row in self.client.query(collection_name=self._collection_name, ids=list(ids[offset : offset + 1000]), output_fields=["id"])
        }
    def list_all_ids(self, *, batch_size: int = 1000) -> set[str]:
        if not self._has_collection():
            return set()
        self.ensure_collection()
        found: set[str] = set()
        if iterator_fn := _opt(self.client, "query_iterator"):
            iterator = iterator_fn(collection_name=self._collection_name, batch_size=batch_size, filter="", output_fields=["id"])
            try:
                while batch := iterator.next():
                    found.update(str(row["id"]) for row in batch)
            finally:
                if close_iter := _opt(iterator, "close"):
                    close_iter()
            return found
        last_id = ""
        while rows := self.client.query(collection_name=self._collection_name, filter=f'id > "{last_id}"' if last_id else "", output_fields=["id"], limit=batch_size):
            if not (new_ids := [item for item in sorted(str(row["id"]) for row in rows) if item not in found]):
                break
            found.update(new_ids)
            if len(rows) < batch_size:
                break
            last_id = new_ids[-1]
        return found
    def ensure_collection(self, *, recreate_incompatible: bool = False) -> None:
        if self._ensured and not recreate_incompatible:
            return
        if self._has_collection():
            mismatches, drop_fn = self._incompatible_varchar_fields(), _opt(self.client, "drop_collection")
            if mismatches and drop_fn and (recreate_incompatible or self._raw_count() == 0):
                logger.info("recreating Milvus collection '%s' to upgrade legacy VARCHAR limits: %s", self._collection_name, mismatches)
                drop_fn(collection_name=self._collection_name)
                self._ensured = False
            else:
                if mismatches:
                    logger.warning("Milvus collection '%s' uses legacy VARCHAR byte limits %s; rebuild or re-sync the collection to avoid UTF-8 length overflows", self._collection_name, mismatches)
                self.client.load_collection(collection_name=self._collection_name)
                self._ensured = True
                return
        schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
        for name, max_len in _REQUIRED_VARCHAR_LIMITS.items():
            extra = {"is_primary": True} if name == "id" else ({"enable_analyzer": True, "analyzer_params": {"type": "chinese"}, "enable_match": True} if name == "text" else {})
            schema.add_field(field_name=name, datatype=DataType.VARCHAR, max_length=max_len, **extra)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=VECTOR_DIMENSION)
        schema.add_function(Function(name="text_bm25", function_type=FunctionType.BM25, input_field_names=["text"], output_field_names=["sparse_vector"]))
        index_params = self.client.prepare_index_params()
        for field, idx_type, metric in (("dense_vector", "AUTOINDEX", "COSINE"), ("sparse_vector", "SPARSE_INVERTED_INDEX", "BM25")):
            index_params.add_index(field_name=field, index_type=idx_type, metric_type=metric)
        self.client.create_collection(collection_name=self._collection_name, schema=schema, index_params=index_params)
        self.client.load_collection(collection_name=self._collection_name)
        self._ensured = True
    def upsert(self, ids: Sequence[str], vectors: Sequence[Sequence[float]], texts: Sequence[str], metadata: Sequence[dict[str, str]]) -> None:
        if not (len(ids) == len(vectors) == len(texts) == len(metadata)):
            raise ValueError("knowledge IDs, vectors, texts, and metadata must align")
        for vector in vectors:
            _check_dim(vector, "knowledge")
        payload = [
            {"id": vid, "text": text, "dense_vector": list(vec), "category": meta.get("category", ""),
             "content_type": meta.get("content_type", ""), "section_path": meta.get("section_path", "")}
            for vid, vec, text, meta in zip(ids, vectors, texts, metadata, strict=True)
        ]
        for row in payload:
            for field, limit in _REQUIRED_VARCHAR_LIMITS.items():
                if (size := len(str(row[field]).encode("utf-8"))) > limit:
                    raise ValueError(f"Milvus field '{field}' UTF-8 byte length {size} exceeds max_length {limit}")
        self.client.upsert(collection_name=self._collection_name, data=payload)
        self.client.flush(collection_name=self._collection_name)
    def delete(self, ids: Sequence[str]) -> None:
        if not ids or not self._has_collection():
            return
        self.client.delete(collection_name=self._collection_name, ids=list(ids))
        if flush_fn := _opt(self.client, "flush"):
            flush_fn(collection_name=self._collection_name)
    def _search(self, data: list[object], anns_field: str, metric: str, limit: int, filter_expression: str) -> list[tuple[str, float]]:
        self.ensure_collection()
        return self._hits(self.client.search(
            collection_name=self._collection_name, data=data, anns_field=anns_field,
            search_params={"metric_type": metric, "params": {}}, limit=limit, filter=filter_expression,
        ))
    def search_dense(self, vector: Sequence[float], *, limit: int, filter_expression: str = "") -> list[tuple[str, float]]:
        _check_dim(vector, "query")
        return self._search([list(vector)], "dense_vector", "COSINE", limit, filter_expression)
    def search_bm25(self, query: str, *, limit: int, filter_expression: str = "") -> list[tuple[str, float]]:
        return self._search([query], "sparse_vector", "BM25", limit, filter_expression)
    def search_hybrid(
        self, vector: Sequence[float], query: str, *, dense_limit: int, bm25_limit: int, limit: int, filter_expression: str = ""
    ) -> list[tuple[str, float]]:
        _check_dim(vector, "query")
        self.ensure_collection()
        filt = filter_expression or None
        reqs = [
            AnnSearchRequest(data=[list(vector)], anns_field="dense_vector", param={"metric_type": "COSINE", "params": {}}, limit=dense_limit, filter=filt),
            AnnSearchRequest(data=[query], anns_field="sparse_vector", param={"metric_type": "BM25", "params": {}}, limit=bm25_limit, filter=filt),
        ]
        return self._hits(self.client.hybrid_search(collection_name=self._collection_name, reqs=reqs, ranker=RRFRanker(), limit=limit))
    @staticmethod
    def _hits(results: list[list[dict[str, object]]]) -> list[tuple[str, float]]:
        return [(str(hit["id"]), float(hit["distance"])) for hit in results[0]] if results else []

def supports_recreate_flag(store: object) -> bool:
    try:
        return bool((ensure_fn := _opt(store, "ensure_collection")) and "recreate_incompatible" in inspect.signature(ensure_fn).parameters)
    except (TypeError, ValueError):
        return False
