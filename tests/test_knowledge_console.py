import json
from pathlib import Path
from types import SimpleNamespace
import pytest
from app.api.pages import KNOWLEDGE_PAGE_PATH
from app.database.models import KnowledgeChunk
from app.knowledge.chunking import KnowledgeDraft
from app.knowledge.confidence import kept_entries_sha256
from app.knowledge.consistency import KnowledgeConsistencyChecker
from app.main import create_app
from app.repositories.knowledge import KnowledgeRepository
from app.repositories.knowledge_mining import KnowledgeCandidate, KnowledgeMiningRepository, Transcript
from app.schemas import KnowledgeMaterial, KnowledgeMiningResult, KnowledgeMiningStats, KnowledgeOverview, KnowledgeSyncResult, ManualKnowledgeRequest, MarkdownKnowledgeIngestResult, MarkdownKnowledgePreviewItem, MarkdownKnowledgePreviewResult
import app.services.knowledge_admin as knowledge_admin_module
from app.services.knowledge_admin import KnowledgeAdminService, KnowledgeMaterialNotFound, dual_write_is_consistent
from tests.fakes import AsyncCtx, FakeCombinedModel, NeverCalledSessionFactory, async_val, local_admin_client, no_admin_settings

SHIPPING_CONFLICT = {"verdict": "conflict", "existing_id": 1002, "reason": "文档规定满 99 元包邮、未满收 10 元"}


def _row(*, status: str = "pending") -> SimpleNamespace:
    return SimpleNamespace(id=9, category="配送服务", questions="邮费在哪里看？", answer="提交订单前可在结算页查看实际运费。", section_path="配送服务 / 配送费用", content_type="manual", is_key_clause=False, vector_id="9" if status == "done" else None, vectorize_status=status, source_kind="manual", source_path=None)


class FakeKnowledgeAdmin:
    def __init__(self) -> None:
        self.created = self.list_status = self.updated = self.deleted = None

    list_materials = staticmethod(lambda: [KnowledgeMaterial(path="policies/refund.md", name="refund.md", content_type="policy", size=128)])
    overview = staticmethod(lambda: async_val(KnowledgeOverview(materials=1, mysql_total=3, pending_total=1, done_total=2, milvus_total=2, milvus_collection="knowledge_hybrid", dual_write_consistent=True)))
    mining_stats = staticmethod(lambda: async_val(KnowledgeMiningStats(unprocessed_conversations=2, extracted=3, kept=2, discarded=1, batches=1)))
    sync_materials = staticmethod(lambda: async_val(KnowledgeSyncResult(replaced=8, ingested=10, vectorized=10)))
    vectorize_pending = staticmethod(lambda: async_val(2))

    def preview(self, path: str):
        assert path == "policies/refund.md"
        return [KnowledgeDraft(category="售后政策", questions="退货条件", answer="符合条件的商品可以申请退货。", section_path="售后政策 / 退货条件", content_type="policy")]

    async def preview_markdown(self, req):
        return MarkdownKnowledgePreviewResult(items=[MarkdownKnowledgePreviewItem(category="发票", questions="开票时效", answer="三个工作日内开具。", section_path="发票 / 开票时效", content_type=req.content_type, is_key_clause=True, is_table_block=False, duplicate=False)], total=1, key_clause_count=1, table_block_count=0, duplicate_count=0, ingestible_count=1)

    async def ingest_markdown(self, req):
        return MarkdownKnowledgeIngestResult(inserted=1, skipped_duplicates=0, vectorized=int(req.vectorize_after))

    async def mine_conversations(self, *, vectorize_after: bool):
        return KnowledgeMiningResult(conversations=2, extracted=3, kept=2, discarded=1, vectorized=2 if vectorize_after else 0)

    async def list_chunks(self, *, status: str | None, page: int, page_size: int):
        self.list_status = (status, page, page_size)
        return [_row()], {"pending": 1, "done": 2}

    async def create_manual(self, req):
        self.created = req
        return _row()

    async def update_chunk(self, chunk_id, req):
        self.updated = (chunk_id, req)
        return _row(status="done")

    async def delete_chunk(self, chunk_id):
        self.deleted = chunk_id

    async def search(self, query: str, **kw):
        assert (query, kw["strategy"], kw["limit"]) == ("邮费是多少", "hybrid_rerank", 5)
        return SimpleNamespace(matches=(SimpleNamespace(chunk=_row(status="done"), score=0.91),), strategy=SimpleNamespace(value="hybrid_rerank"), confident=True, query_plan=SimpleNamespace(normalized_query="运费是多少", synonyms=("邮费",)))


def test_knowledge_console_page_and_complete_api_workflow() -> None:
    service = FakeKnowledgeAdmin()
    app = create_app(settings=no_admin_settings(), model=FakeCombinedModel(), session_factory=NeverCalledSessionFactory(), knowledge_admin_service=service)
    md_body = {"markdown": "# 发票\n\n## 开票时效\n\n三个工作日内开具。", "content_type": "policy"}

    with local_admin_client(app) as client:
        page, kb_css, kb_js = client.get("/kb"), client.get("/static/kb.css"), client.get("/static/kb.js")
        assert page.status_code == kb_css.status_code == kb_js.status_code == 200 and page.headers["cache-control"] == "no-store" and page.content == KNOWLEDGE_PAGE_PATH.read_bytes()
        assert all(t not in page.text for t in ("<style>", "<script>", "01 · 建库材料", "pending 待补", 'style="', "onclick="))
        assert all(t in page.text for t in ("/static/kb.css", "/static/operations-base.js", "/static/kb.js", "知识库管理", "官方文档同步", "章节切块预览", "知识条目管理", "检索效果在线测试", "新增问答条目", "历史对话知识提取", "编辑", "删除"))
        assert all(t in kb_js.text for t in ("adminHeaders", "官方文档", "审核入库"))

        assert client.get("/v1/knowledge/materials").json()[0]["path"] == "policies/refund.md"
        assert client.post("/v1/knowledge/preview", json={"path": "policies/refund.md"}).json()[0]["questions"] == "退货条件"
        assert client.get("/v1/knowledge/overview").json()["dual_write_consistent"] is True
        assert client.post("/v1/knowledge/preview-markdown", json=md_body).json()["ingestible_count"] == 1
        assert client.post("/v1/knowledge/ingest-markdown", json=md_body).json()["vectorized"] == 1
        assert client.get("/v1/knowledge/mining/stats").json()["unprocessed_conversations"] == 2
        assert client.post("/v1/knowledge/mining/run", json={"confirm_external_model_usage": True, "vectorize_after": True}).json()["kept"] == 2
        created = client.post("/v1/knowledge/chunks", json={"category": "配送服务", "questions": "邮费在哪里看？", "answer": "提交订单前可在结算页查看实际运费。"})
        assert created.status_code == 201 and created.json()["vectorize_status"] == "pending" and service.created.questions == "邮费在哪里看？"
        updated = client.put("/v1/knowledge/chunks/9", json={"category": "配送服务", "questions": "最新邮费在哪里看？", "answer": "请以结算页最新费用为准。"})
        assert updated.json()["vectorize_status"] == "done" and service.updated[0] == 9 and service.updated[1].questions == "最新邮费在哪里看？"
        assert client.delete("/v1/knowledge/chunks/9").json() == {"deleted": 9} and service.deleted == 9
        assert client.post("/v1/knowledge/sync-materials", json={}).json() == {"replaced": 8, "ingested": 10, "vectorized": 10, "rechecked": 0, "flagged": [], "recheck_unavailable": False}
        chunks = client.get("/v1/knowledge/chunks?status=pending&page=1&page_size=25").json()
        assert (chunks["items"][0]["id"], chunks["total"], chunks["total_pages"], chunks["all_total"], chunks["pending_total"], chunks["done_total"]) == (9, 1, 1, 3, 1, 2) and service.list_status == ("pending", 1, 25)
        assert client.post("/v1/knowledge/vectorize-pending", json={}).json() == {"vectorized": 2}
        searched = client.post("/v1/knowledge/search", json={"query": "邮费是多少"}).json()
        assert (searched["matches"][0]["vectorize_status"], searched["matches"][0]["score"], searched["normalized_query"]) == ("done", 0.91, "运费是多少")


async def test_material_preview_dual_write_duplicate_and_calibration_hash(monkeypatch, tmp_path: Path) -> None:
    policies = tmp_path / "policies"
    policies.mkdir()
    material = policies / "refund.md"
    material.write_text("# 售后政策\n\n## 退货条件\n\n符合条件的商品可以申请退货。", encoding="utf-8")
    svc = KnowledgeAdminService(AsyncCtx, None, None, None, documents_root=tmp_path, vectorize_batch_size=16)
    mats, prev = svc.list_materials(), svc.preview("policies/refund.md")
    assert [m.path for m in mats] == ["policies/refund.md"] and mats[0].character_count == len(material.read_text(encoding="utf-8"))
    assert (prev[0].category, prev[0].questions) == ("售后政策", "退货条件")
    with pytest.raises(KnowledgeMaterialNotFound):
        svc.preview("../outside.md")
    assert (dual_write_is_consistent({"pending": 0, "done": 3}, 3), dual_write_is_consistent({"pending": 1, "done": 3}, 3), dual_write_is_consistent({"pending": 0, "done": 3}, None)) == (True, False, None)

    monkeypatch.setattr(knowledge_admin_module, "KnowledgeRepository", lambda s: SimpleNamespace(list_identities=lambda *, exclude_id=None: async_val({("邮费是多少", "请以结算页为准。")}), add_drafts=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("duplicate"))))
    with pytest.raises(knowledge_admin_module.KnowledgeDuplicateError):
        await svc.create_manual(ManualKnowledgeRequest(category="配送服务", questions="邮费是多少", answer="请以结算页为准。"))

    calibrated = [SimpleNamespace(id=514, source_kind="manual", questions="猫窝能机洗吗", answer="可以，冷水轻柔模式。")]
    kept = list(calibrated)
    monkeypatch.setattr(knowledge_admin_module, "KnowledgeRepository", lambda s: SimpleNamespace(count_chunks_by_status=lambda: async_val({"done": 98}), list_kept_entries=lambda: async_val(kept)))
    cal = tmp_path / "calibration.json"
    cal.write_text(json.dumps({"kept_entries_sha256": kept_entries_sha256(calibrated)}), encoding="utf-8")
    ov_svc = KnowledgeAdminService(AsyncCtx, None, SimpleNamespace(count_entities=lambda: 98, collection_name="test"), None, documents_root=tmp_path, vectorize_batch_size=16, calibration_path=cal)
    assert (await ov_svc.overview()).calibration_entries_changed is False
    kept.append(SimpleNamespace(id=1013, source_kind="manual", questions="邮费在哪里看", answer="结算页显示。"))
    assert (await ov_svc.overview()).calibration_entries_changed is True
    cal.write_text(json.dumps({"threshold": 0.2}), encoding="utf-8")
    assert (await ov_svc.overview()).calibration_entries_changed is None


async def test_material_sync_scope_never_replaces_manual_or_conversation_knowledge(mysql_session) -> None:
    rows = [KnowledgeChunk(category="同步保护测试", questions=f"来源 {k}", answer="仅用于验证同步范围。", content_type="conversation" if k == "conversation" else "faq", source_kind=k, vectorize_status="done") for k in ("markdown", "faq_table", "manual", "conversation")]
    mysql_session.add_all(rows)
    await mysql_session.flush()
    replaceable_ids = {r.id for r in await KnowledgeRepository(mysql_session).list_replaceable_imports()}
    assert {rows[0].id, rows[1].id} <= replaceable_ids and not ({rows[2].id, rows[3].id} & replaceable_ids)


class _ScriptedConsistencyModel:
    def __init__(self, decisions: dict[str, object]) -> None:
        self.decisions, self.payloads = decisions, []

    def with_structured_output(self, schema, **kwargs):
        return self

    async def ainvoke(self, messages):
        payload = json.loads(messages[-1].content.split("\n", 1)[1])
        self.payloads.append(payload)
        decision = self.decisions[payload["candidate"]["question"]]
        if isinstance(decision, Exception):
            raise decision
        return decision


def _checked_service(tmp_path: Path, decisions: dict[str, object], session_factory=AsyncCtx):
    chunk = SimpleNamespace(id=1002, source_kind="markdown", section_path="商品与购物 FAQ / 运费怎么算", questions="运费怎么算", answer="单笔订单满 99 元包邮,未满收取 10 元运费。")
    search = SimpleNamespace(retrieve=lambda q, **kw: async_val(SimpleNamespace(matches=[SimpleNamespace(chunk=chunk, score=0.8)])))
    model = _ScriptedConsistencyModel(decisions)
    return KnowledgeAdminService(session_factory, None, None, None, documents_root=tmp_path, vectorize_batch_size=16, consistency_checker=KnowledgeConsistencyChecker(search, model, method="json_schema"), conversation_extractor=SimpleNamespace(extract=None)), model


@pytest.mark.parametrize("decision,status,code", [(SHIPPING_CONFLICT, 409, "knowledge_conflict"), (ConnectionError("test-only provider outage"), 503, "knowledge_check_unavailable")])
def test_manual_entry_contradicting_document_is_refused(monkeypatch, tmp_path: Path, decision, status: int, code: str) -> None:
    monkeypatch.setattr(knowledge_admin_module, "KnowledgeRepository", lambda s: SimpleNamespace(list_identities=lambda *, exclude_id=None: async_val(set()), add_drafts=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("refused"))))
    service, model = _checked_service(tmp_path, {"邮费是多少": decision})
    with local_admin_client(create_app(settings=no_admin_settings(), model=FakeCombinedModel(), session_factory=NeverCalledSessionFactory(), knowledge_admin_service=service)) as client:
        resp = client.post("/v1/knowledge/chunks", json={"category": "配送服务", "questions": "邮费是多少", "answer": "没有固定的邮费金额，以结算页为准。"})
    assert resp.status_code == status and resp.json()["detail"]["code"] == code and model.payloads[0]["existing"][0]["source"] == "document"
    if status == 409:
        assert "#1002" in resp.json()["detail"]["message"] and "运费怎么算" in resp.json()["detail"]["message"]


async def test_mined_and_rebuilt_consistency_checks(monkeypatch, tmp_path: Path) -> None:
    staged: list[object] = []

    class _RecSession(AsyncCtx):
        def add_all(self, rows):
            staged.extend(rows)

    mined = [KnowledgeCandidate(7, "邮费是多少", "没有固定的邮费金额。"), KnowledgeCandidate(7, "猫窝能机洗吗", "可以，冷水轻柔模式。")]
    new_v = {"verdict": "new", "existing_id": None, "reason": "文档未涉及"}
    monkeypatch.setattr(KnowledgeMiningRepository, "load_unstaged_transcripts", lambda self, *, limit: async_val([Transcript(7, ())]))
    monkeypatch.setattr(KnowledgeMiningRepository, "deduplicate_and_promote", lambda self: async_val((sum(r.status == "extracted" for r in staged), 0)))
    monkeypatch.setattr(KnowledgeMiningRepository, "add_empty_sources", lambda self, batch_no, ids: async_val(None))

    svc, _ = _checked_service(tmp_path, {"邮费是多少": SHIPPING_CONFLICT, "猫窝能机洗吗": new_v}, session_factory=_RecSession)
    svc._conversation_extractor = SimpleNamespace(extract=lambda rows: async_val(mined))
    res = await svc.mine_conversations(vectorize_after=False)
    assert (res.kept, res.discarded) == (1, 1) and [(r.question, r.status) for r in staged] == [("邮费是多少", "discarded"), ("猫窝能机洗吗", "extracted")]
    assert "#1002" in staged[0].discard_reason and staged[1].discard_reason is None

    staged.clear()
    svc2, _ = _checked_service(tmp_path, {"邮费是多少": ConnectionError("outage"), "猫窝能机洗吗": new_v}, session_factory=_RecSession)
    svc2._conversation_extractor = SimpleNamespace(extract=lambda rows: async_val(mined))
    with pytest.raises(knowledge_admin_module.KnowledgeCheckUnavailable):
        await svc2.mine_conversations(vectorize_after=False)
    assert staged == []

    kept = [SimpleNamespace(id=111, questions="邮费是多少", answer="没有固定的邮费金额。"), SimpleNamespace(id=514, questions="猫窝能机洗吗", answer="可以，冷水轻柔模式。")]
    deleted: list[int] = []
    repo = SimpleNamespace(list_replaceable_imports=lambda: async_val([]), mark_pending=lambda rows: async_val(None), delete_ids=lambda ids: (deleted.extend(ids), async_val(None))[1], list_identities=lambda *, exclude_id=None: async_val(set()), list_kept_entries=lambda: async_val(kept))
    monkeypatch.setattr(knowledge_admin_module, "KnowledgeRepository", lambda s: repo)
    monkeypatch.setattr(knowledge_admin_module, "vectorize_pending", lambda *a, **kw: async_val(0))
    for decision in (SHIPPING_CONFLICT, ConnectionError("outage")):
        rb, _ = _checked_service(tmp_path, {"邮费是多少": decision, "猫窝能机洗吗": new_v}, session_factory=AsyncCtx)
        rb._vector_store = SimpleNamespace(delete=lambda ids: None)
        out = await rb.sync_materials()
        assert out.rechecked == 2 and deleted == []
        assert (out.recheck_unavailable and out.flagged == []) if isinstance(decision, Exception) else (not out.recheck_unavailable and [(f.chunk_id, f.verdict) for f in out.flagged] == [(111, "conflict")] and "#1002" in out.flagged[0].message)
