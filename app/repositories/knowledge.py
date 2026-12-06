from collections.abc import Sequence
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from app.database.models import KnowledgeChunk
from app.knowledge.chunking import KnowledgeDraft

CURATED_CONTENT_TYPES = ("faq", "policy", "manual")
_REPLACEABLE_KINDS = ("markdown", "faq_table")

def knowledge_identity(question: str, answer: str) -> tuple[str, str]:
    return (" ".join(question.split()).casefold(), " ".join(answer.split()).casefold())

class KnowledgeAlreadyIngested(RuntimeError):
    pass

class KnowledgeRepository:
    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def _scalars(self, stmt) -> list[KnowledgeChunk]:
        return list(await self._session.scalars(stmt))

    async def _by_status(self, status: str, *, limit: int) -> list[KnowledgeChunk]:
        return await self._scalars(select(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == status).order_by(KnowledgeChunk.id).limit(limit))

    async def _set_status(self, rows: Sequence[KnowledgeChunk], status: str, *, set_vector_id: bool = False) -> None:
        for row in rows:
            row.vector_id = str(row.id) if set_vector_id else None
            row.vectorize_status = status
        await self._session.flush()

    async def has_curated_knowledge(self) -> bool:
        return bool(await self._session.scalar(
            select(func.count(KnowledgeChunk.id)).where(KnowledgeChunk.content_type.in_(CURATED_CONTENT_TYPES), KnowledgeChunk.vectorize_status != "deleting")
        ))
    async def list_pending(self, *, limit: int) -> list[KnowledgeChunk]:
        return await self._by_status("pending", limit=limit)
    async def list_deleting(self, *, limit: int) -> list[KnowledgeChunk]:
        return await self._by_status("deleting", limit=limit)
    async def list_unvectorized(self, *, exclude_id: int | None = None) -> list[KnowledgeChunk]:
        stmt = select(KnowledgeChunk).where(KnowledgeChunk.vectorize_status.in_(("pending", "failed")))
        if exclude_id is not None:
            stmt = stmt.where(KnowledgeChunk.id != exclude_id)
        return await self._scalars(stmt.order_by(KnowledgeChunk.id.desc()).limit(200))
    async def list_after_id(self, *, after_id: int, limit: int) -> list[KnowledgeChunk]:
        return await self._scalars(select(KnowledgeChunk).where(KnowledgeChunk.id > after_id, KnowledgeChunk.vectorize_status != "deleting").order_by(KnowledgeChunk.id).limit(limit))
    async def list_vectorized_after_id(self, *, after_id: int, limit: int) -> list[KnowledgeChunk]:
        return await self._scalars(select(KnowledgeChunk).where(KnowledgeChunk.id > after_id, KnowledgeChunk.vectorize_status == "done").order_by(KnowledgeChunk.id).limit(limit))
    async def list_chunks(self, *, status: str | None = None, offset: int = 0, limit: int = 20) -> list[KnowledgeChunk]:
        cond = KnowledgeChunk.vectorize_status == status if status is not None else KnowledgeChunk.vectorize_status != "deleting"
        return await self._scalars(select(KnowledgeChunk).where(cond).order_by(KnowledgeChunk.id.desc()).offset(offset).limit(limit))
    async def count_chunks_by_status(self) -> dict[str, int]:
        rows = await self._session.execute(select(KnowledgeChunk.vectorize_status, func.count(KnowledgeChunk.id)).group_by(KnowledgeChunk.vectorize_status))
        return {str(status): int(count) for status, count in rows.all()}
    async def list_identities(self, *, exclude_id: int | None = None) -> set[tuple[str, str]]:
        stmt = select(KnowledgeChunk.questions, KnowledgeChunk.answer).where(KnowledgeChunk.vectorize_status != "deleting")
        if exclude_id is not None:
            stmt = stmt.where(KnowledgeChunk.id != exclude_id)
        return {knowledge_identity(q, a) for q, a in (await self._session.execute(stmt)).all()}
    async def mark_vectorized(self, rows: Sequence[KnowledgeChunk]) -> None:
        await self._set_status(rows, "done", set_vector_id=True)
    async def mark_pending(self, rows: Sequence[KnowledgeChunk]) -> None:
        await self._set_status(rows, "pending")
    async def mark_deleting(self, rows: Sequence[KnowledgeChunk]) -> None:
        await self._set_status(rows, "deleting")
    async def mark_failed(self, rows: Sequence[KnowledgeChunk]) -> None:
        await self._set_status(rows, "failed")
    async def get_vectorized_by_ids(self, vector_ids: Sequence[str]) -> list[KnowledgeChunk]:
        if not vector_ids:
            return []
        rows = await self._scalars(select(KnowledgeChunk).where(KnowledgeChunk.vector_id.in_(vector_ids), KnowledgeChunk.vectorize_status == "done"))
        by_id = {row.vector_id: row for row in rows}
        return [by_id[vid] for vid in vector_ids if vid in by_id]
    async def get_vectorized(self, chunk_id: int) -> KnowledgeChunk | None:
        return await self._session.scalar(select(KnowledgeChunk).where(KnowledgeChunk.id == chunk_id, KnowledgeChunk.vectorize_status == "done"))
    async def get_by_id(self, chunk_id: int) -> KnowledgeChunk | None:
        return await self._session.get(KnowledgeChunk, chunk_id)
    async def list_replaceable_imports(self) -> list[KnowledgeChunk]:
        return await self._scalars(select(KnowledgeChunk).where(KnowledgeChunk.source_kind.in_(_REPLACEABLE_KINDS)).order_by(KnowledgeChunk.id))
    async def list_kept_entries(self) -> list[KnowledgeChunk]:
        return await self._scalars(
            select(KnowledgeChunk).where(KnowledgeChunk.source_kind.not_in(_REPLACEABLE_KINDS), KnowledgeChunk.vectorize_status != "deleting").order_by(KnowledgeChunk.id)
        )
    async def delete_ids(self, chunk_ids: Sequence[int]) -> None:
        if chunk_ids:
            await self._session.execute(delete(KnowledgeChunk).where(KnowledgeChunk.id.in_(chunk_ids)))
            await self._session.flush()

    async def add_drafts(
        self, drafts: Sequence[KnowledgeDraft], *, link_neighbors: bool, source_kind: str = "manual", source_path: str | None = None
    ) -> list[KnowledgeChunk]:
        rows = [
            KnowledgeChunk(
                category=d.category, questions=d.questions, answer=d.answer, section_path=d.section_path,
                content_type=d.content_type, source_kind=source_kind, source_path=source_path,
                is_key_clause=d.is_key_clause, vectorize_status="pending",
            )
            for d in drafts
        ]
        self._session.add_all(rows)
        await self._session.flush()
        if link_neighbors:
            for i, row in enumerate(rows):
                row.prev_chunk_id = rows[i - 1].id if i and rows[i - 1].section_path == row.section_path else None
                row.next_chunk_id = rows[i + 1].id if i + 1 < len(rows) and rows[i + 1].section_path == row.section_path else None
            await self._session.flush()
        return rows
