from collections.abc import Sequence
from dataclasses import dataclass
from sqlalchemy import exists, func, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession
from app.database.models import Conversation, KnowledgeChunk, Message, QAExtractionStaging
from app.repositories.knowledge import knowledge_identity

CONVERSATION_SOURCE_PREFIX = "conversation:"
NO_REUSABLE_KNOWLEDGE = "无可复用知识"
DEFAULT_ACTIVE_IDLE_MINUTES = 30

def conversation_source_ref(conversation_id: int) -> str:
    return f"{CONVERSATION_SOURCE_PREFIX}{conversation_id}"

def _idle_cutoff_expression(dialect_name: str, idle_minutes: int) -> object:
    if dialect_name == "sqlite":
        return func.datetime("now", f"-{int(idle_minutes)} minutes")
    return func.timestampadd(text("MINUTE"), -int(idle_minutes), func.current_timestamp())

def _has_role_message(role: str) -> object:
    return exists().where(Message.conversation_id == Conversation.id, Message.role == role, Message.content.is_not(None), Message.content != "")

def _unstaged_conversation_predicates(*, dialect_name: str = "mysql", active_idle_minutes: int = DEFAULT_ACTIVE_IDLE_MINUTES) -> tuple[object, ...]:
    already_staged = exists().where(QAExtractionStaging.source_ref == func.concat(CONVERSATION_SOURCE_PREFIX, Conversation.id))
    preds: list[object] = [~already_staged, _has_role_message("user"), _has_role_message("assistant")]
    if active_idle_minutes > 0:
        preds.append(or_(Conversation.status != "进行中", Conversation.updated_at <= _idle_cutoff_expression(dialect_name, active_idle_minutes)))
    return tuple(preds)

@dataclass(frozen=True)
class Transcript:
    conversation_id: int
    messages: tuple[dict[str, str], ...]

@dataclass(frozen=True)
class KnowledgeCandidate:
    source_conversation_id: int
    question: str
    answer: str

class KnowledgeMiningRepository:
    def __init__(self, session: AsyncSession, *, active_idle_minutes: int = DEFAULT_ACTIVE_IDLE_MINUTES) -> None:
        self._session, self._active_idle_minutes = session, active_idle_minutes

    def _predicates(self) -> tuple[object, ...]:
        try:
            dialect = self._session.get_bind().dialect.name
        except Exception:
            dialect = "mysql"
        return _unstaged_conversation_predicates(dialect_name=dialect, active_idle_minutes=self._active_idle_minutes)

    async def load_unstaged_transcripts(self, *, limit: int) -> list[Transcript]:
        conversations = list(await self._session.scalars(select(Conversation).where(*self._predicates()).order_by(Conversation.id).limit(limit)))
        if not conversations:
            return []
        ids = [row.id for row in conversations]
        messages = await self._session.scalars(
            select(Message)
            .where(Message.conversation_id.in_(ids), Message.role.in_(("user", "assistant")), Message.content.is_not(None), Message.content != "")
            .order_by(Message.conversation_id, Message.id)
        )
        grouped: dict[int, list[dict[str, str]]] = {cid: [] for cid in ids}
        for msg in messages:
            grouped[msg.conversation_id].append({"role": msg.role, "content": msg.content or ""})
        return [Transcript(row.id, tuple(grouped[row.id])) for row in conversations if grouped[row.id]]

    async def stats(self) -> dict[str, int]:
        rows = await self._session.execute(select(QAExtractionStaging.status, func.count(QAExtractionStaging.id)).group_by(QAExtractionStaging.status))
        counts = {str(s): int(c) for s, c in rows.all()}
        batches = await self._session.scalar(select(func.count(func.distinct(QAExtractionStaging.batch_no))))
        unprocessed = await self._session.scalar(select(func.count(Conversation.id)).where(*self._predicates()))
        return {
            "unprocessed_conversations": int(unprocessed or 0), "extracted": counts.get("extracted", 0),
            "kept": counts.get("kept", 0), "discarded": counts.get("discarded", 0), "batches": int(batches or 0),
        }

    async def add_extracted(self, batch_no: str, candidates: Sequence[KnowledgeCandidate], rejections: Sequence[str | None] = ()) -> None:
        reasons = list(rejections) if rejections else [None] * len(candidates)
        self._session.add_all([
            QAExtractionStaging(
                batch_no=batch_no, source_ref=conversation_source_ref(c.source_conversation_id), question=c.question,
                answer=c.answer, status="extracted" if r is None else "discarded", discard_reason=r[:500] if r else None,
            )
            for c, r in zip(candidates, reasons, strict=True)
        ])
        await self._session.flush()

    async def add_empty_sources(self, batch_no: str, conversation_ids: Sequence[int]) -> None:
        self._session.add_all([
            QAExtractionStaging(batch_no=batch_no, source_ref=conversation_source_ref(cid), question=NO_REUSABLE_KNOWLEDGE, answer=NO_REUSABLE_KNOWLEDGE, status="discarded")
            for cid in conversation_ids
        ])
        await self._session.flush()

    async def deduplicate_and_promote(self) -> tuple[int, int]:
        existing = await self._session.scalars(select(QAExtractionStaging).where(QAExtractionStaging.status == "kept").order_by(QAExtractionStaging.id))
        seen = {knowledge_identity(r.question, r.answer) for r in existing}
        chunk_rows = await self._session.execute(select(KnowledgeChunk.questions, KnowledgeChunk.answer).where(KnowledgeChunk.vectorize_status != "deleting"))
        seen.update(knowledge_identity(q, a) for q, a in chunk_rows.all())
        pending = await self._session.scalars(select(QAExtractionStaging).where(QAExtractionStaging.status == "extracted").order_by(QAExtractionStaging.id))
        kept = discarded = 0
        for row in pending:
            identity = knowledge_identity(row.question, row.answer)
            if identity in seen:
                row.status, discarded = "discarded", discarded + 1
                continue
            seen.add(identity)
            row.status = "kept"
            self._session.add(KnowledgeChunk(
                category="历史会话", questions=row.question, answer=row.answer, section_path=row.source_ref,
                content_type="conversation", source_kind="conversation", source_path=row.source_ref, is_key_clause=False, vectorize_status="pending",
            ))
            kept += 1
        await self._session.flush()
        return kept, discarded
