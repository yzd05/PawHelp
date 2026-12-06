import asyncio
from collections.abc import Awaitable, Callable, Sequence
import logging
from typing import Any

from pymilvus import exceptions as milvus_exceptions

from app.database.models import KnowledgeChunk
from app.knowledge.vector_store import milvus_call, supports_recreate_flag

logger = logging.getLogger(__name__)
_TRANSIENT_MILVUS = tuple(
    cls for name in ("ConnectError", "ConnectionNotExistException", "ConnectionConfigException", "MilvusUnavailableException")
    if (cls := getattr(milvus_exceptions, name, None)) is not None
)
_BASE_MILVUS = getattr(milvus_exceptions, "MilvusException", ())

def _is_transient_outage(error: BaseException) -> bool:
    return isinstance(error, (ConnectionError, TimeoutError, OSError)) or (bool(_TRANSIENT_MILVUS) and isinstance(error, _TRANSIENT_MILVUS))

def _is_poison_pill_error(error: BaseException) -> bool:
    return not _is_transient_outage(error) and (isinstance(error, (ValueError, TypeError)) or (bool(_BASE_MILVUS) and isinstance(error, _BASE_MILVUS)))

def vector_text(row: KnowledgeChunk) -> str:
    return f"分类：{row.category}\n问题：{row.questions}\n答案：{row.answer}"

def _metadata(rows: Sequence[KnowledgeChunk]) -> list[dict[str, str]]:
    return [{"category": row.category, "content_type": row.content_type or "", "section_path": row.section_path or ""} for row in rows]

async def _isolate_failed(repository: Any, pairs: Sequence[tuple[KnowledgeChunk, Exception]], stage: str) -> None:
    for row, err in pairs:
        logger.warning("isolating chunk id=%s %s: %s", row.id, stage, err)
    rows = [row for row, _ in pairs]
    if callable(mark_failed := getattr(repository, "mark_failed", None)):
        await mark_failed(rows)
        return
    for row in rows:
        row.vector_id, row.vectorize_status = None, "failed"

async def _embed_rows(embedder: Any, rows: Sequence[KnowledgeChunk]) -> tuple[list[tuple[Any, ...]], list[tuple[KnowledgeChunk, Exception]]]:
    texts, metas = [vector_text(row) for row in rows], _metadata(rows)
    try:
        vectors = await asyncio.to_thread(embedder.embed, texts)
        return [(row, str(row.id), vec, text, meta) for row, vec, text, meta in zip(rows, vectors, texts, metas, strict=True)], []
    except Exception as embed_error:
        if len(rows) == 1 and not _is_poison_pill_error(embed_error):
            raise
        ready, failed = [], []
        for row, text, meta in zip(rows, texts, metas, strict=True):
            try:
                ready.append((row, str(row.id), (await asyncio.to_thread(embedder.embed, [text]))[0], text, meta))
            except Exception as item_error:
                failed.append((row, item_error))
        if not ready and not all(_is_poison_pill_error(err) for _, err in failed):
            raise embed_error
        return ready, failed

async def vectorize_pending(repository: Any, embedder: Any, vector_store: Any, commit: Callable[[], Awaitable[None]], *, batch_size: int) -> int:
    await milvus_call(vector_store.ensure_collection)
    completed = 0
    while rows := await repository.list_pending(limit=batch_size):
        embed_ready, embed_failed = await _embed_rows(embedder, rows)
        if embed_failed:
            await _isolate_failed(repository, embed_failed, "after embedding error")
            if not embed_ready:
                await commit()
                continue
        ready_rows, ids, vecs, texts, metas = (list(col) for col in zip(*embed_ready, strict=True))
        try:
            await milvus_call(vector_store.upsert, ids, vecs, texts, metas)
            await repository.mark_vectorized(ready_rows)
            await commit()
            completed += len(ready_rows)
        except Exception as batch_error:
            succeeded, failed_upserts = [], [(ready_rows[0], batch_error)] if len(ready_rows) == 1 else []
            if len(ready_rows) > 1:
                for row, vid, vec, text, meta in embed_ready:
                    try:
                        await milvus_call(vector_store.upsert, [vid], [vec], [text], [meta])
                        succeeded.append(row)
                    except Exception as row_error:
                        failed_upserts.append((row, row_error))
            isolatable = [(r, e) for r, e in failed_upserts if _is_poison_pill_error(e) or (succeeded and not _is_transient_outage(e))]
            transient = [pair for pair in failed_upserts if pair not in isolatable]
            if not succeeded and not isolatable:
                if embed_failed:
                    await commit()
                raise batch_error
            if succeeded:
                await repository.mark_vectorized(succeeded)
                completed += len(succeeded)
            if isolatable:
                await _isolate_failed(repository, isolatable, "during upsert fallback")
            await commit()
            if transient:
                raise transient[0][1]
    return completed

async def reconcile_missing_vectors(repository: Any, vector_store: Any, commit: Callable[[], Awaitable[None]], *, batch_size: int) -> int:
    repaired, store_delete = 0, getattr(vector_store, "delete", None)
    if callable(list_deleting := getattr(repository, "list_deleting", None)) and callable(delete_ids := getattr(repository, "delete_ids", None)):
        while deleting_rows := await list_deleting(limit=batch_size):
            chunk_ids = [row.id for row in deleting_rows]
            if callable(store_delete):
                await milvus_call(store_delete, [str(cid) for cid in chunk_ids])
            await delete_ids(chunk_ids)
            await commit()
            repaired += len(chunk_ids)
    valid_done_ids, after_id = set(), 0
    while rows := await repository.list_vectorized_after_id(after_id=after_id, limit=batch_size):
        ids = [str(row.id) for row in rows]
        existing = await milvus_call(vector_store.existing_ids, ids)
        valid_done_ids.update(existing & set(ids))
        if missing := [row for row in rows if str(row.id) not in existing]:
            await repository.mark_pending(missing)
            await commit()
            repaired += len(missing)
        after_id = rows[-1].id
    if callable(list_all_ids := getattr(vector_store, "list_all_ids", None)) and callable(store_delete):
        orphan_ids = sorted((await milvus_call(list_all_ids)) - valid_done_ids)
        for offset in range(0, len(orphan_ids), batch_size):
            batch = orphan_ids[offset : offset + batch_size]
            await milvus_call(store_delete, batch)
            repaired += len(batch)
    return repaired

async def rebuild_collection(repository: Any, embedder: Any, vector_store: Any, *, batch_size: int) -> int:
    await milvus_call(vector_store.ensure_collection, **({"recreate_incompatible": True} if supports_recreate_flag(vector_store) else {}))
    completed = after_id = 0
    while rows := await repository.list_after_id(after_id=after_id, limit=batch_size):
        texts = [vector_text(row) for row in rows]
        await milvus_call(vector_store.upsert, [str(row.id) for row in rows], await asyncio.to_thread(embedder.embed, texts), texts, _metadata(rows))
        completed += len(rows)
        after_id = rows[-1].id
    return completed
