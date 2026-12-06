from uuid import uuid4
import pytest
from sqlalchemy.dialects.mysql import JSON
from app.config import Settings
from app.database.base import Base
from app.database.models import FaithCase, KnowledgeChunk, LowConfidenceQuestion, Message, QAExtractionStaging, ReviewQueue
from app.repositories.conversations import ConversationNotFound, ConversationRepository
from app.repositories.messages import MessageRepository
from app.repositories.tickets import TicketRepository
from tests.fakes import fake_settings


def test_settings_repr_hides_secrets_and_validates_fields() -> None:
    cfg = fake_settings(openai_api_key="super-secret", database_url="mysql+asyncmy://pawhelp:database-secret@127.0.0.1:3306/pawhelp")
    assert "super-secret" not in repr(cfg) and "database-secret" not in repr(cfg)
    assert not ({"milvus_collection", "knowledge_similarity_threshold"} & set(Settings.model_fields))
    assert (cfg.fast_openai_model, cfg.topic_service_url, cfg.mock_delay_seconds) == (None, "http://127.0.0.1:8110", 0.0)
    assert fake_settings(fast_openai_model="   ").fast_openai_model is None
    custom = fake_settings(fast_openai_model=" gpt-4o-mini ", topic_service_url="http://topic-svc:8110", mock_delay_seconds=0.25)
    assert (custom.fast_openai_model, custom.topic_service_url, custom.mock_delay_seconds) == ("gpt-4o-mini", "http://topic-svc:8110", 0.25)


@pytest.mark.parametrize("canonical,expected", [("https://canonical.example/v1", "https://canonical.example/v1"), (None, "https://legacy.example/v1")])
def test_chat_base_url_prefers_canonical_name_and_keeps_openai_alias(monkeypatch, canonical, expected) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "https://legacy.example/v1")
    monkeypatch.setenv("CHAT_BASE_URL", canonical) if canonical else monkeypatch.delenv("CHAT_BASE_URL", raising=False)
    settings = Settings(_env_file=None, OPENAI_MODEL="demo", OPENAI_API_KEY="secret", DATABASE_URL="mysql+asyncmy://unused")
    assert str(settings.chat_base_url).rstrip("/") == expected


def test_message_and_knowledge_foreign_data_contracts_are_preserved() -> None:
    assert not ({"faq", "faqs"} & set(Base.metadata.tables))
    assert isinstance(Message.__table__.c.tool_calls.type, JSON) and Message.__table__.c.content.nullable is True
    assert set(Message.__table__.c.keys()) == {
        "id", "conversation_id", "role", "content", "tool_calls", "tool_call_id", "tool_trace",
        "suggested_actions", "source_refs", "related_order_id", "reply_to_message_id", "retrieved_chunks", "feedback", "created_at",
    }
    chunks = KnowledgeChunk.__table__
    assert next(iter(chunks.c.prev_chunk_id.foreign_keys)).ondelete == next(iter(chunks.c.next_chunk_id.foreign_keys)).ondelete == "SET NULL"
    assert chunks.c.vectorize_status.type.enums == ["pending", "done", "failed", "deleting"]
    assert chunks.c.source_kind.nullable is False and chunks.c.source_path.nullable is True
    review_fk = next(iter(ReviewQueue.__table__.c.published_chunk_id.foreign_keys))
    assert (review_fk.target_fullname, review_fk.ondelete) == ("knowledge_chunks.id", "SET NULL")
    assert ("source_ref",) in {tuple(col.name for col in idx.columns) for idx in QAExtractionStaging.__table__.indexes}
    assert LowConfidenceQuestion.__table__.c.source.type.enums == ["retrieval_low_conf", "self_check", "user_feedback"]
    assert FaithCase.__table__.c.status.type.enums == ["未解决", "已解决", "无需解决"] and FaithCase.__table__.c.eval_id.unique is True


async def test_conversation_messages_and_ticket_repositories(mysql_session) -> None:
    owner_id, conv_repo = str(uuid4()), ConversationRepository(mysql_session)
    conv = await conv_repo.create(owner_id)
    assert isinstance(conv.id, int) and conv.id > 0 and conv.status == "进行中"
    assert await conv_repo.get_owned(conv.id, owner_id) is conv
    with pytest.raises(ConversationNotFound):
        await conv_repo.get_owned(conv.id, str(uuid4()))
    msg_repo = MessageRepository(mysql_session)
    await msg_repo.add_user(conv.id, "先问")
    await msg_repo.add_assistant(conv.id, "先答")
    await msg_repo.add_tool(conv.id, '{"status":"ok"}', "call-1")
    assert [(r.role, r.content) for r in await msg_repo.list_ordered(conv.id)] == [("user", "先问"), ("assistant", "先答"), ("tool", '{"status":"ok"}')]
    ticket, created = await TicketRepository(mysql_session).create_or_get(ticket_no="TICKET-TEST-1", conversation_id=conv.id, description="包裹破损", ticket_type="投诉", status="待处理")
    assert created is True and ticket.conversation_id == conv.id and ticket.status == "待处理"
