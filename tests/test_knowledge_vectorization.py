import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database.models import Conversation, KnowledgeChunk, QAExtractionStaging
from app.knowledge.chunking import chunk_markdown
from app.knowledge.consistency import KnowledgeConsistencyChecker
from app.knowledge.embedding import VECTOR_DIMENSION
from app.knowledge.mining import ConversationKnowledgeExtractor
from app.knowledge.vector_store import MAX_CATEGORY_BYTES, MAX_SECTION_PATH_BYTES, MAX_TEXT_BYTES, MilvusKnowledgeStore
from app.knowledge.vectorization import rebuild_collection, reconcile_missing_vectors, vectorize_pending
from app.repositories.conversations import ConversationRepository
from app.repositories.knowledge_mining import KnowledgeCandidate, KnowledgeMiningRepository, conversation_source_ref
from app.repositories.messages import MessageRepository
from app.schemas import ManualKnowledgeRequest, MarkdownKnowledgeRequest
from app.services.knowledge_admin import KnowledgeAdminService, KnowledgeConflictError, dual_write_is_consistent
from tests.fakes import FakeStructuredModel

ROOT = Path(__file__).resolve().parents[1]

_DDL = (
    "CREATE TABLE conversations (id INTEGER PRIMARY KEY AUTOINCREMENT, user_id VARCHAR(64), status VARCHAR(16) DEFAULT '进行中', summary TEXT, summary_upto_msg_id INTEGER, layer1_from_msg_id INTEGER, title VARCHAR(32), created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE messages (id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id INTEGER, role VARCHAR(16), content TEXT, tool_calls JSON, tool_call_id VARCHAR(64), tool_trace JSON, suggested_actions JSON, source_refs JSON, related_order_id VARCHAR(64), reply_to_message_id INTEGER, retrieved_chunks JSON, feedback VARCHAR(8), created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE knowledge_chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, category VARCHAR(255), questions TEXT, answer TEXT, section_path VARCHAR(512), content_type VARCHAR(32), source_kind VARCHAR(24) DEFAULT 'manual', source_path VARCHAR(512), is_key_clause INTEGER DEFAULT 0, prev_chunk_id INTEGER, next_chunk_id INTEGER, vector_id VARCHAR(64), vectorize_status VARCHAR(24) DEFAULT 'pending', created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
    "CREATE TABLE qa_extraction_staging (id INTEGER PRIMARY KEY AUTOINCREMENT, batch_no VARCHAR(64), source_ref VARCHAR(255), question TEXT, answer TEXT, status VARCHAR(16) DEFAULT 'extracted', discard_reason VARCHAR(500), created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
)


@asynccontextmanager
async def _kb_sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            for ddl in _DDL:
                await conn.execute(text(ddl))
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


def test_markdown_chunking_structure_tables_and_product_manuals():
    md = "# 售后政策\n\n## 退货条件\n\n第一句话说明适用范围。第二句话说明商品状态。第三句话说明申请方式。第四句话说明审核结果。\n\n> [!IMPORTANT]\n> 超过规定期限后不能直接申请退货。\n\n## 退款进度\n\n| 支付方式 | 到账时间 |\n| --- | --- |\n| 微信 | 1 至 3 天 |\n| 支付宝 | 1 至 3 天 |\n| 银行卡 | 3 至 7 天 |\n"
    chunks = chunk_markdown(md, content_type="policy", chunk_size=34, chunk_overlap=12)
    ret = [c for c in chunks if c.questions == "退货条件"]
    assert ret and all(c.category == "售后政策" and c.section_path == "售后政策 / 退货条件" for c in ret)
    assert any(c.is_key_clause for c in ret) and all(not c.answer.startswith("句话") for c in ret[1:])
    tables = [c for c in chunks if "| 支付方式 | 到账时间 |" in c.answer]
    assert len(tables) >= 2 and all("| --- | --- |" in c.answer for c in tables)
    for name in ("feeder-guide", "fountain-care", "litter-box-care", "camera-guide"):
        mc = chunk_markdown((ROOT / "knowledge" / "manuals" / f"{name}.md").read_text(encoding="utf-8"), content_type="manual")
        assert mc and all("MH-" in c.category for c in mc), name


def test_milvus_schema_limits_recreate_write_visibility_and_live_entity_count():
    class RecordingClient:
        def __init__(self, *, legacy: bool = False):
            self.legacy, self.has_col, self.events, self.fields = legacy, True, [], {}
        def has_collection(self, *, collection_name: str) -> bool:
            self.events.append("has_collection")
            return self.has_col
        def describe_collection(self, *, collection_name: str):
            return {"fields": [{"name": k, "params": {"max_length": old if self.legacy else new}} for k, old, new in (("category", 255, MAX_CATEGORY_BYTES), ("section_path", 512, MAX_SECTION_PATH_BYTES), ("text", 8192, MAX_TEXT_BYTES))]}
        def query(self, *, collection_name: str, output_fields: list[str], **_):
            assert output_fields == ["count(*)"]
            return [{"count(*)": 0 if self.legacy else 112}]
        def get_collection_stats(self, *, collection_name: str): return {"row_count": 156}
        def drop_collection(self, *, collection_name: str):
            self.events.append("drop")
            self.has_col = False
        def create_schema(self, **_):
            return SimpleNamespace(add_field=lambda *, field_name, max_length=None, **kw: self.fields.__setitem__(field_name, max_length) if max_length else None, add_function=lambda *a, **kw: None)
        def prepare_index_params(self): return SimpleNamespace(add_index=lambda **kw: None)
        def create_collection(self, **_):
            self.events.append("create")
            self.has_col = True
        def load_collection(self, *, collection_name: str): self.events.append("load_collection")
        def upsert(self, *, collection_name: str, data): self.events.append("upsert")
        def delete(self, *, collection_name: str, ids: list[str]): self.events.append(f"delete:{','.join(ids)}")
        def flush(self, *, collection_name: str): self.events.append("flush")
        def search(self, *, collection_name: str, **_):
            self.events.append("search")
            return [[]]

    legacy_store, legacy_client = MilvusKnowledgeStore("http://milvus.invalid"), RecordingClient(legacy=True)
    legacy_store._client = legacy_client
    legacy_store.ensure_collection()
    assert "drop" in legacy_client.events and "create" in legacy_client.events
    assert (legacy_client.fields["category"], legacy_client.fields["section_path"], legacy_client.fields["text"]) == (MAX_CATEGORY_BYTES, MAX_SECTION_PATH_BYTES, MAX_TEXT_BYTES)
    legacy_client.events.clear()
    legacy_store.upsert(["7"], [[0.0] * VECTOR_DIMENSION], ["正常"], [{"category": "售后", "content_type": "faq", "section_path": "退货"}])
    legacy_store.delete(["42", "43"])
    assert legacy_client.events == ["upsert", "flush", "has_collection", "delete:42,43", "flush"]
    with pytest.raises(ValueError, match="exceeds max_length"):
        legacy_store.upsert(["1"], [[0.0] * VECTOR_DIMENSION], ["超" * 25000], [{"category": "售后", "content_type": "faq", "section_path": "退货"}])

    store, client = MilvusKnowledgeStore("http://milvus.invalid"), RecordingClient(legacy=False)
    store._client = client
    store.ensure_collection()
    assert client.events == ["has_collection", "load_collection"]
    store._ensured, client.events = False, []
    assert store.search_bm25("邮费", limit=5) == [] and client.events == ["has_collection", "load_collection", "search"]
    assert store.count_entities() == 112


async def test_vectorization_resume_poison_pill_rebuild_and_three_phase_reconcile():
    def _row(rid, answer="正常答案", status="pending", vid=None):
        return SimpleNamespace(id=rid, category="售后", questions=f"问{rid}", answer=answer, section_path=f"售后/{rid}", content_type="faq", vectorize_status=status, vector_id=vid)

    class MemoryRepo:
        def __init__(self, rows): self.rows = rows
        async def list_pending(self, *, limit: int): return [r for r in self.rows if r.vectorize_status == "pending"][:limit]
        async def list_deleting(self, *, limit: int): return [r for r in self.rows if r.vectorize_status == "deleting"][:limit]
        async def delete_ids(self, ids): self.rows[:] = [r for r in self.rows if r.id not in set(ids)]
        async def list_after_id(self, *, after_id: int, limit: int): return [r for r in self.rows if r.id > after_id][:limit]
        async def list_vectorized_after_id(self, *, after_id: int, limit: int): return [r for r in self.rows if r.id > after_id and r.vectorize_status == "done"][:limit]
        async def _set(self, batch, status, set_vid=False):
            for r in batch:
                r.vector_id, r.vectorize_status = (str(r.id) if set_vid else None), status
        async def mark_vectorized(self, batch): await self._set(batch, "done", True)
        async def mark_failed(self, batch): await self._set(batch, "failed")
        async def mark_pending(self, batch): await self._set(batch, "pending")

    class FakeMilvus:
        def __init__(self, initial=None, fail_on_call=None):
            self.vectors, self.calls, self.fail_on_call = dict(initial or {}), 0, fail_on_call
        def ensure_collection(self, **_): pass
        def upsert(self, ids, vectors, texts, metadata):
            self.calls += 1
            if self.calls == self.fail_on_call:
                raise RuntimeError("simulated Milvus interruption")
            for vid, vec, txt in zip(ids, vectors, texts, strict=True):
                if len(txt.encode("utf-8")) > MAX_TEXT_BYTES:
                    raise ValueError("Milvus text byte limit exceeded")
                self.vectors[vid] = list(vec)
        def existing_ids(self, ids): return set(ids) & set(self.vectors)
        def list_all_ids(self): return set(self.vectors)
        def delete(self, ids):
            for i in ids:
                self.vectors.pop(i, None)

    embedder, commits = SimpleNamespace(embed=lambda texts: [[0.0] * VECTOR_DIMENSION for _ in texts]), 0
    async def commit():
        nonlocal commits
        commits += 1

    repo1, store1 = MemoryRepo([_row(1), _row(2), _row(3)]), FakeMilvus(fail_on_call=2)
    with pytest.raises(RuntimeError, match="simulated Milvus interruption"):
        await vectorize_pending(repo1, embedder, store1, commit, batch_size=1)
    assert [r.vectorize_status for r in repo1.rows] == ["done", "pending", "pending"]
    store1.fail_on_call = None
    assert await vectorize_pending(repo1, embedder, store1, commit, batch_size=1) == 2 and commits == 3 and set(store1.vectors) == {"1", "2", "3"}

    rebuilt = FakeMilvus()
    assert await rebuild_collection(repo1, embedder, rebuilt, batch_size=2) == 3 and set(rebuilt.vectors) == {"1", "2", "3"}

    repo2 = MemoryRepo([_row(1, answer="毒" * 25000), _row(2), _row(3), _row(4, status="deleting"), _row(5, status="done", vid="5")])
    store2 = FakeMilvus({"4": [0.1] * VECTOR_DIMENSION, "999": [0.2] * VECTOR_DIMENSION})
    assert await vectorize_pending(repo2, embedder, store2, commit, batch_size=2) == 2
    assert [(r.id, r.vectorize_status) for r in repo2.rows] == [(1, "failed"), (2, "done"), (3, "done"), (4, "deleting"), (5, "done")]
    assert not dual_write_is_consistent({"failed": 1, "done": 3, "deleting": 1}, len(store2.vectors))
    assert await reconcile_missing_vectors(repo2, store2, commit, batch_size=2) == 3
    assert [(r.id, r.vectorize_status) for r in repo2.rows] == [(1, "failed"), (2, "done"), (3, "done"), (5, "pending")] and set(store2.vectors) == {"2", "3"}


async def test_knowledge_admin_conflict_detection_overview_and_conversation_mining(tmp_path: Path):
    (tmp_path / "policies").mkdir()
    (tmp_path / "policies" / "guide.md").write_text("# 政策\n\n正常文本", encoding="utf-8")
    async with _kb_sessions() as sessions:
        empty_search = SimpleNamespace(retrieve=lambda q, **kw: asyncio.sleep(0, SimpleNamespace(matches=[])))
        class ConflictModel:
            def with_structured_output(self, schema, **kw): return self
            async def ainvoke(self, messages):
                return {"verdict": "conflict", "existing_id": json.loads(messages[-1].content.split("\n", 1)[1])["existing"][0]["id"], "reason": "包邮门槛矛盾"}
        stored: dict[str, list[float]] = {}
        store = SimpleNamespace(ensure_collection=lambda **_: None, upsert=lambda ids, vecs, txts, meta: stored.update(zip(ids, vecs, strict=True)), delete=lambda ids: [stored.pop(i, None) for i in ids], count_entities=lambda: len(stored), collection_name="knowledge_hybrid")
        service = KnowledgeAdminService(sessions, SimpleNamespace(embed=lambda texts: [[0.1] * VECTOR_DIMENSION for _ in texts]), store, empty_search, documents_root=tmp_path, vectorize_batch_size=16, consistency_checker=KnowledgeConsistencyChecker(empty_search, ConflictModel(), method="json_mode"))
        created = await service.create_manual(ManualKnowledgeRequest(category="运费", questions="猫砂多少包邮", answer="满 99 元包邮。"))
        assert created.vectorize_status == "done" and str(created.id) in stored

        async with sessions() as s, s.begin():
            s.add(KnowledgeChunk(category="洗护", questions="猫窝可以机洗吗", answer="可以冷水轻柔机洗。", content_type="faq", source_kind="manual", vectorize_status="pending"))
        with pytest.raises(KnowledgeConflictError):
            await service.assert_consistent("猫窝能机洗吗", "严禁机洗，只能干洗。")
        ingested = await service.ingest_markdown(MarkdownKnowledgeRequest(markdown="# 充电说明\n\n## 猫砂盆续航时间\n\n续航为 15 天。\n\n## 猫砂盆续航多久\n\n续航只有 3 天。", content_type="faq", vectorize_after=False))
        assert (ingested.inserted, ingested.skipped_conflicts) == (1, 1) and (await service.overview()).materials == 1

        async with sessions() as s, s.begin():
            convs, msgs = ConversationRepository(s), MessageRepository(s)
            await convs.create(str(uuid4()))
            active = await convs.create(str(uuid4()))
            await msgs.add_user(active.id, "在吗")
            await msgs.add_assistant(active.id, "您好")
            c1, c2, empty = [await convs.create(str(uuid4())) for _ in range(3)]
            for c in (c1, c2, empty):
                c.status = "已结束"
                await msgs.add_user(c.id, "配送费多少？")
                await msgs.add_assistant(c.id, "配送费用会在订单结算页展示。")
            s.add(KnowledgeChunk(category="配送", questions="已有问题", answer="已有答案", content_type="faq", source_kind="manual", vectorize_status="pending"))

        async with sessions() as s, s.begin():
            repo = KnowledgeMiningRepository(s)
            transcripts = await repo.load_unstaged_transcripts(limit=10)
            assert (await repo.stats())["unprocessed_conversations"] == 3 and {t.conversation_id for t in transcripts} == {c1.id, c2.id, empty.id}
            extractor = ConversationKnowledgeExtractor(FakeStructuredModel(result={"items": [
                {"source_conversation_id": c1.id, "question": "邮费在哪里看？", "answer": "配送费用会在订单结算页展示。"},
                {"source_conversation_id": c2.id, "question": " 邮费在哪里看？ ", "answer": "配送费用会在订单结算页展示。"},
            ]}), method="json_mode")
            await repo.add_extracted("batch-1", await extractor.extract(transcripts))
            await repo.add_empty_sources("batch-1", [empty.id])
            await repo.add_extracted("batch-2", [KnowledgeCandidate(999, " 已有问题 ", "已有答案")])
            assert await repo.deduplicate_and_promote() == (1, 2)
            staged = list(await s.scalars(select(QAExtractionStaging).where(QAExtractionStaging.batch_no == "batch-1").order_by(QAExtractionStaging.id)))
            promoted = list(await s.scalars(select(KnowledgeChunk).where(KnowledgeChunk.section_path == conversation_source_ref(c1.id))))
            assert [r.status for r in staged] == ["kept", "discarded", "discarded"] and staged[-1].source_ref == conversation_source_ref(empty.id)
            assert len(promoted) == 1 and promoted[0].content_type == "conversation" and promoted[0].vectorize_status == "pending" and await repo.load_unstaged_transcripts(limit=20) == []
            (await s.get(Conversation, active.id)).status = "已结束"
            await s.flush()
            assert [t.conversation_id for t in await repo.load_unstaged_transcripts(limit=20)] == [active.id]
