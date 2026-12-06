import asyncio
from collections.abc import AsyncIterator, Callable, Iterator, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.database.models import KnowledgeChunk
from app.knowledge.chunking import KnowledgeDraft, _TABLE_DIVIDER, chunk_markdown
from app.knowledge.confidence import kept_entries_sha256
from app.knowledge.consistency import KnowledgeConsistencyChecker, lexical_overlap_score
from app.knowledge.embedding import BgeM3Embedder
from app.knowledge.mining import ConversationKnowledgeExtractor
from app.knowledge.search import RetrievalResult, RetrievalStrategy, SemanticKnowledgeSearch
from app.knowledge.vector_store import MilvusKnowledgeStore, milvus_call
from app.knowledge.vectorization import reconcile_missing_vectors, vectorize_pending
from app.repositories.knowledge import KnowledgeRepository, knowledge_identity
from app.repositories.knowledge_mining import KnowledgeMiningRepository
from app.schemas import (
    KnowledgeMaterial, KnowledgeMiningResult, KnowledgeMiningStats, KnowledgeOverview, KnowledgeRecheckFlag,
    KnowledgeSyncResult, ManualKnowledgeRequest, MarkdownKnowledgeIngestResult, MarkdownKnowledgePreviewItem,
    MarkdownKnowledgePreviewResult, MarkdownKnowledgeRequest,
)

DIRECTORY_CONTENT_TYPES = {"policies": "policy", "product-faq": "faq", "manuals": "manual"}


def _is_table_block(answer: str) -> bool:
    lines = answer.splitlines()
    return len(lines) > 1 and bool(_TABLE_DIVIDER.match(lines[1]))

def _duplicate_flags(drafts: list[KnowledgeDraft], existing: set[tuple[str, str]]) -> list[bool]:
    seen, flags = set(existing), []
    for d in drafts:
        ident = knowledge_identity(d.questions, d.answer)
        flags.append(ident in seen)
        seen.add(ident)
    return flags

def dual_write_is_consistent(counts: dict[str, int], milvus_total: int | None) -> bool | None:
    if milvus_total is None:
        return None
    total = sum(counts.values())
    return counts.get("pending", 0) == counts.get("failed", 0) == counts.get("deleting", 0) == 0 and counts.get("done", 0) == total == milvus_total

def _supports_extra_entries(checker: object) -> bool:
    check_fn = getattr(checker, "check", None)
    if not callable(check_fn):
        return False
    try:
        return "extra_entries" in inspect.signature(check_fn).parameters
    except (TypeError, ValueError):
        return False

class KnowledgeMaterialNotFound(ValueError):
    pass
class KnowledgeChunkNotFound(ValueError):
    pass
class KnowledgeDuplicateError(ValueError):
    pass
class KnowledgeConflictError(ValueError):
    pass
class KnowledgeCheckUnavailable(RuntimeError):
    pass

_VERDICT_ERRORS: dict[str, type[Exception]] = {
    "unavailable": KnowledgeCheckUnavailable, "duplicate": KnowledgeDuplicateError, "conflict": KnowledgeConflictError,
}


class KnowledgeAdminService:
    def __init__(
        self, session_factory: async_sessionmaker[AsyncSession], embedder: BgeM3Embedder,
        vector_store: MilvusKnowledgeStore, search: SemanticKnowledgeSearch, *, documents_root: Path,
        vectorize_batch_size: int, conversation_extractor: ConversationKnowledgeExtractor | None = None,
        conversation_batch_size: int = 20, consistency_checker: KnowledgeConsistencyChecker | None = None,
        calibration_path: Path | None = None, on_knowledge_change: Callable[[], object] | None = None,
    ) -> None:
        self._session_factory, self._embedder, self._vector_store, self._search = session_factory, embedder, vector_store, search
        self._documents_root, self._vectorize_batch_size = documents_root.resolve(), vectorize_batch_size
        self._conversation_extractor, self._conversation_batch_size = conversation_extractor, conversation_batch_size
        self._consistency_checker, self._calibration_path = consistency_checker, calibration_path
        self._on_knowledge_change, self._mutation_lock = on_knowledge_change, asyncio.Lock()

    @asynccontextmanager
    async def _repo(self, *, write: bool = False) -> AsyncIterator[KnowledgeRepository]:
        async with self._session_factory() as session:
            if write:
                async with session.begin():
                    yield KnowledgeRepository(session)
            else:
                yield KnowledgeRepository(session)

    def _notify_knowledge_change(self) -> None:
        if self._on_knowledge_change is not None:
            self._on_knowledge_change()

    def _iter_material_files(self) -> Iterator[tuple[Path, Path, str]]:
        if not self._documents_root.exists():
            return
        for path in sorted(self._documents_root.rglob("*.md")):
            if path.is_file():
                rel = path.relative_to(self._documents_root)
                if rel.parts and (ct := DIRECTORY_CONTENT_TYPES.get(rel.parts[0])):
                    yield path, rel, ct

    def count_materials(self) -> int:
        return sum(1 for _ in self._iter_material_files())

    def list_materials(self) -> list[KnowledgeMaterial]:
        out: list[KnowledgeMaterial] = []
        for path, rel, ct in self._iter_material_files():
            text = path.read_text(encoding="utf-8")
            drafts = chunk_markdown(text, content_type=ct)
            out.append(KnowledgeMaterial(
                path=rel.as_posix(), name=path.name, content_type=ct, size=path.stat().st_size,
                character_count=len(text), line_count=len(text.splitlines()), chunk_count=len(drafts),
                key_clause_count=sum(r.is_key_clause for r in drafts), table_chunk_count=sum(_is_table_block(r.answer) for r in drafts),
            ))
        return out

    def preview(self, relative_path: str) -> list[KnowledgeDraft]:
        rel = Path(relative_path)
        if rel.is_absolute():
            raise KnowledgeMaterialNotFound(relative_path)
        candidate = (self._documents_root / rel).resolve()
        try:
            norm = candidate.relative_to(self._documents_root)
        except ValueError as err:
            raise KnowledgeMaterialNotFound(relative_path) from err
        ct = DIRECTORY_CONTENT_TYPES.get(norm.parts[0]) if norm.parts else None
        if ct is None or candidate.suffix.lower() != ".md" or not candidate.is_file():
            raise KnowledgeMaterialNotFound(relative_path)
        return chunk_markdown(candidate.read_text(encoding="utf-8"), content_type=ct)

    async def preview_markdown(self, request: MarkdownKnowledgeRequest) -> MarkdownKnowledgePreviewResult:
        drafts = chunk_markdown(request.markdown, content_type=request.content_type)
        async with self._repo() as repo:
            flags = _duplicate_flags(drafts, await repo.list_identities())
        items = [
            MarkdownKnowledgePreviewItem(
                category=d.category, questions=d.questions, answer=d.answer, section_path=d.section_path,
                content_type=d.content_type, is_key_clause=d.is_key_clause, is_table_block=_is_table_block(d.answer), duplicate=dup,
            )
            for d, dup in zip(drafts, flags, strict=True)
        ]
        dups = sum(flags)
        return MarkdownKnowledgePreviewResult(
            items=items, total=len(items), key_clause_count=sum(i.is_key_clause for i in items),
            table_block_count=sum(i.is_table_block for i in items), duplicate_count=dups, ingestible_count=len(items) - dups,
        )

    async def _load_unvectorized_entries(self, *, exclude_id: int | None = None) -> list[KnowledgeChunk]:
        if self._session_factory is None:
            return []
        try:
            async with self._session_factory() as session:
                fn = getattr(KnowledgeRepository(session), "list_unvectorized", None) if hasattr(session, "scalars") else None
                return await fn(exclude_id=exclude_id) if callable(fn) else []
        except Exception:
            return []

    @staticmethod
    def _novel_drafts(
        drafts: list[KnowledgeDraft], existing: set[tuple[str, str]], blocked: set[tuple[str, str]] = set()
    ) -> tuple[list[KnowledgeDraft], int]:
        flags = _duplicate_flags(drafts, existing)
        novel = [d for d, dup in zip(drafts, flags, strict=True) if not dup and knowledge_identity(d.questions, d.answer) not in blocked]
        return novel, sum(flags)

    async def ingest_markdown(self, request: MarkdownKnowledgeRequest) -> MarkdownKnowledgeIngestResult:
        drafts = chunk_markdown(request.markdown, content_type=request.content_type)
        async with self._repo() as repo:
            candidates, _ = self._novel_drafts(drafts, await repo.list_identities())
        checks = await self._check_all(candidates, check_intra_batch=True)
        blocked = {knowledge_identity(d.questions, d.answer) for d, r in zip(candidates, checks, strict=True) if r.verdict != "new"}
        async with self._mutation_lock:
            async with self._repo(write=True) as repo:
                novel, dup_count = self._novel_drafts(drafts, await repo.list_identities(), blocked)
                if novel:
                    await repo.add_drafts(novel, link_neighbors=True, source_kind="manual_markdown")
            vectorized = await self._vectorize_pending_unlocked() if request.vectorize_after and novel else 0
            if novel:
                self._notify_knowledge_change()
        return MarkdownKnowledgeIngestResult(
            inserted=len(novel), skipped_duplicates=dup_count, skipped_conflicts=len(drafts) - dup_count - len(novel), vectorized=vectorized,
        )

    async def list_chunks(self, *, status: str | None, page: int, page_size: int) -> tuple[list[KnowledgeChunk], dict[str, int]]:
        async with self._repo() as repo:
            return await repo.list_chunks(status=status, offset=(page - 1) * page_size, limit=page_size), await repo.count_chunks_by_status()

    async def overview(self) -> KnowledgeOverview:
        async with self._repo() as repo:
            counts, kept = await repo.count_chunks_by_status(), await repo.list_kept_entries()
        try:
            milvus_total: int | None = await milvus_call(self._vector_store.count_entities)
        except Exception:
            milvus_total = None
        return KnowledgeOverview(
            materials=await asyncio.to_thread(self.count_materials), mysql_total=sum(c for s, c in counts.items() if s != "deleting"),
            pending_total=counts.get("pending", 0), done_total=counts.get("done", 0), milvus_total=milvus_total,
            milvus_collection=self._vector_store.collection_name, dual_write_consistent=dual_write_is_consistent(counts, milvus_total),
            calibration_entries_changed=self._calibration_entries_changed(kept),
        )

    def _calibration_entries_changed(self, kept) -> bool | None:
        try:
            return json.loads(self._calibration_path.read_text(encoding="utf-8"))["kept_entries_sha256"] != kept_entries_sha256(kept)
        except (AttributeError, OSError, ValueError, KeyError, TypeError):
            return None

    async def mining_stats(self) -> KnowledgeMiningStats:
        async with self._session_factory() as session:
            return KnowledgeMiningStats(**(await KnowledgeMiningRepository(session).stats()))

    async def mine_conversations(self, *, vectorize_after: bool) -> KnowledgeMiningResult:
        if self._conversation_extractor is None:
            raise RuntimeError("conversation knowledge extractor is not configured")
        async with self._mutation_lock:
            async with self._session_factory() as session:
                transcripts = await KnowledgeMiningRepository(session).load_unstaged_transcripts(limit=self._conversation_batch_size)
            if not transcripts:
                return KnowledgeMiningResult(conversations=0, extracted=0, kept=0, discarded=0, vectorized=0)
            candidates = await self._conversation_extractor.extract(transcripts)
            seen: set[tuple[str, str]] = set()
            unique_idx, unique_drafts, rejections = [], [], [None] * len(candidates)
            for idx, c in enumerate(candidates):
                ident = knowledge_identity(c.question, c.answer)
                if ident in seen:
                    rejections[idx] = "同批次重复问法与答案"
                    continue
                seen.add(ident)
                unique_idx.append(idx)
                unique_drafts.append(SimpleNamespace(questions=c.question, answer=c.answer, section_path=f"conversation:{c.source_conversation_id}"))
            for idx, res in zip(unique_idx, await self._check_all(unique_drafts, check_intra_batch=True), strict=True):
                if res.verdict != "new":
                    rejections[idx] = res.message
            batch_no = f"{datetime.now(UTC):%Y%m%d%H%M%S}-{uuid4().hex[:8]}"
            async with self._session_factory() as session, session.begin():
                repo = KnowledgeMiningRepository(session)
                await repo.add_extracted(batch_no, candidates, rejections)
                represented = {c.source_conversation_id for c in candidates}
                await repo.add_empty_sources(batch_no, [t.conversation_id for t in transcripts if t.conversation_id not in represented])
                kept, discarded = await repo.deduplicate_and_promote()
                discarded += sum(r is not None for r in rejections)
            vectorized = await self._vectorize_pending_unlocked() if vectorize_after and kept else 0
        return KnowledgeMiningResult(
            conversations=len(transcripts), extracted=len(candidates), kept=kept, discarded=discarded, vectorized=vectorized,
        )

    @staticmethod
    async def _assert_not_duplicate(repo: KnowledgeRepository, q: str, a: str, *, exclude_id: int | None = None) -> None:
        if knowledge_identity(q, a) in await repo.list_identities(exclude_id=exclude_id):
            raise KnowledgeDuplicateError("相同问法和正文的知识已经存在")

    async def create_manual(self, request: ManualKnowledgeRequest) -> KnowledgeChunk:
        draft = KnowledgeDraft(**request.model_dump())
        await self.assert_consistent(draft.questions, draft.answer)
        async with self._mutation_lock:
            async with self._repo(write=True) as repo:
                await self._assert_not_duplicate(repo, draft.questions, draft.answer)
                rows = await repo.add_drafts([draft], link_neighbors=False, source_kind="manual")
                chunk_id = rows[0].id
            if self._embedder is not None and self._vector_store is not None:
                await self._vectorize_pending_unlocked()
                self._notify_knowledge_change()
                return await self._get_any_chunk(chunk_id)
            self._notify_knowledge_change()
        return rows[0]

    async def update_chunk(self, chunk_id: int, request: ManualKnowledgeRequest) -> KnowledgeChunk:
        await self.assert_consistent(request.questions, request.answer, exclude_id=chunk_id)
        async with self._mutation_lock:
            async with self._repo(write=True) as repo:
                row = await repo.get_by_id(chunk_id)
                if row is None:
                    raise KnowledgeChunkNotFound(chunk_id)
                await self._assert_not_duplicate(repo, request.questions, request.answer, exclude_id=chunk_id)
                for field, value in request.model_dump().items():
                    setattr(row, field, value)
                if row.source_kind == "legacy":
                    row.source_kind = "manual"
                await repo.mark_pending([row])
            await self._vectorize_pending_unlocked()
            self._notify_knowledge_change()
            return await self._get_any_chunk(chunk_id)

    async def assert_consistent(self, question: str, answer: str, *, exclude_id: int | None = None) -> None:
        if self._consistency_checker is None:
            return
        extras = await self._load_unvectorized_entries(exclude_id=exclude_id)
        kw = {"extra_entries": extras} if extras and _supports_extra_entries(self._consistency_checker) else {}
        result = await self._consistency_checker.check(question, answer, exclude_id=exclude_id, **kw)
        if (error_cls := _VERDICT_ERRORS.get(result.verdict)) is not None:
            raise error_cls(result.message)

    async def _check_all(self, drafts: Sequence[object], *, exclude_self: bool = False, check_intra_batch: bool = False) -> list:
        if self._consistency_checker is None or not drafts:
            return [SimpleNamespace(verdict="new")] * len(drafts)
        unvectorized = [] if exclude_self else await self._load_unvectorized_entries()
        supports_extra = _supports_extra_entries(self._consistency_checker)
        limit, results, events = asyncio.Semaphore(4), [None] * len(drafts), [asyncio.Event() for _ in drafts]

        async def check_index(index: int, draft: object) -> None:
            try:
                peers: list[object] = []
                if check_intra_batch and supports_extra:
                    for j in range(index):
                        if lexical_overlap_score(draft.questions, draft.answer, drafts[j]) < 2:
                            continue
                        await events[j].wait()
                        if getattr(results[j], "verdict", None) == "new":
                            p = drafts[j]
                            peers.append(SimpleNamespace(
                                id=-(j + 1), source_kind="batch",
                                section_path=getattr(p, "section_path", None) or p.questions, questions=p.questions, answer=p.answer,
                            ))
                extras = [*unvectorized, *peers]
                kw = {"extra_entries": extras} if extras and supports_extra else {}
                async with limit:
                    results[index] = await self._consistency_checker.check(
                        draft.questions, draft.answer, exclude_id=getattr(draft, "id", None) if exclude_self else None, **kw
                    )
            finally:
                events[index].set()

        await asyncio.gather(*(check_index(i, d) for i, d in enumerate(drafts)))
        if (unavailable := next((r for r in results if r.verdict == "unavailable"), None)) is not None:
            raise KnowledgeCheckUnavailable(unavailable.message)
        return list(results)

    async def delete_chunk(self, chunk_id: int) -> None:
        async with self._mutation_lock:
            async with self._repo(write=True) as repo:
                if (row := await repo.get_by_id(chunk_id)) is not None:
                    await getattr(repo, "mark_deleting", repo.mark_pending)([row])
            await milvus_call(self._vector_store.delete, [str(chunk_id)])
            async with self._repo(write=True) as repo:
                await repo.delete_ids([chunk_id])
            self._notify_knowledge_change()

    async def sync_materials(self) -> KnowledgeSyncResult:
        sources = [(m.path, self.preview(m.path)) for m in self.list_materials()]
        async with self._mutation_lock:
            async with self._repo(write=True) as repo:
                stale_rows = await repo.list_replaceable_imports()
                stale_ids = [r.id for r in stale_rows]
                if stale_rows:
                    await getattr(repo, "mark_deleting", repo.mark_pending)(stale_rows)
            await milvus_call(self._vector_store.delete, [str(cid) for cid in stale_ids])
            async with self._repo(write=True) as repo:
                await repo.delete_ids(stale_ids)
                existing, inserted = await repo.list_identities(), 0
                for source_path, drafts in sources:
                    novel, _ = self._novel_drafts(drafts, existing)
                    inserted += len(await repo.add_drafts(novel, link_neighbors=True, source_kind="markdown", source_path=source_path))
                    existing.update(knowledge_identity(d.questions, d.answer) for d in novel)
            vectorized = await self._vectorize_pending_unlocked()
            self._notify_knowledge_change()
        rechecked, flagged, unavailable = await self._recheck_kept_entries()
        return KnowledgeSyncResult(
            replaced=len(stale_ids), ingested=inserted, vectorized=vectorized,
            rechecked=rechecked, flagged=flagged, recheck_unavailable=unavailable,
        )

    async def _recheck_kept_entries(self) -> tuple[int, list[KnowledgeRecheckFlag], bool]:
        if self._consistency_checker is None:
            return 0, [], False
        async with self._repo() as repo:
            rows = await repo.list_kept_entries()
        try:
            results = await self._check_all(rows, exclude_self=True)
        except KnowledgeCheckUnavailable:
            return len(rows), [], True
        flagged = [
            KnowledgeRecheckFlag(chunk_id=r.id, verdict=res.verdict, message=res.message)
            for r, res in zip(rows, results, strict=True) if res.verdict in ("duplicate", "conflict")
        ]
        return len(rows), flagged, False

    async def get_chunk(self, chunk_id: int) -> KnowledgeChunk:
        async with self._repo() as repo:
            if (row := await repo.get_vectorized(chunk_id)) is None:
                raise KnowledgeChunkNotFound(chunk_id)
            return row

    async def _get_any_chunk(self, chunk_id: int) -> KnowledgeChunk:
        async with self._repo() as repo:
            if (row := await repo.get_by_id(chunk_id)) is None:
                raise KnowledgeChunkNotFound(chunk_id)
            return row

    async def _vectorize_pending_unlocked(self, *, reconcile: bool = False) -> int:
        async with self._session_factory() as session:
            repo = KnowledgeRepository(session)
            if reconcile:
                await reconcile_missing_vectors(repo, self._vector_store, session.commit, batch_size=self._vectorize_batch_size)
            count = await vectorize_pending(repo, self._embedder, self._vector_store, session.commit, batch_size=self._vectorize_batch_size)
            if count > 0 or reconcile:
                self._notify_knowledge_change()
            return count

    async def vectorize_pending(self) -> int:
        async with self._mutation_lock:
            return await self._vectorize_pending_unlocked(reconcile=True)

    async def search(
        self, query: str, *, strategy: str, limit: int, categories: list[str], content_types: list[str]
    ) -> RetrievalResult:
        return await self._search.retrieve(
            query, strategy=RetrievalStrategy(strategy), limit=limit, categories=categories, content_types=content_types
        )
