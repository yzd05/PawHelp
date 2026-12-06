import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import json
import math
from pathlib import Path
from threading import Barrier, Lock
import threading
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
from pydantic import ValidationError
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import Settings
from app.database.models import KnowledgeChunk
from app.evaluation.dashboard import calibration_report
from app.knowledge.confidence import EvidenceGate, calibrate, evidence_signals, scoring_fingerprint
from app.knowledge.embedding import VECTOR_DIMENSION, BgeM3Embedder
from app.knowledge.model_backends import ApiBgeM3Embedder, ApiBgeReranker, RetrievalApiError, _ApiClient, build_embedder, build_reranker
from app.knowledge.pipeline import KnowledgeEvidencePipeline, QuestionSplitter
from app.knowledge.query_understanding import IdentityQueryUnderstanding, QueryPlan, QueryUnderstandingService
from app.knowledge.reranking import BgeReranker
from app.knowledge.search import HybridKnowledgeSearch, RetrievalStrategy, build_filter_expression
from app.prompts import render_evidence_sufficiency_messages, render_query_understanding_messages
from tests.fakes import FakeStructuredModel, fake_settings

ROOT = Path(__file__).resolve().parents[1]
LOCAL_FINGERPRINT = "2be21510ae25e855ec5c38a1c8a9e70962a3bfb5fa414b9c06864fdf5c4fa71b"


@asynccontextmanager
async def _chunk_sessions():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            await conn.execute(text("CREATE TABLE knowledge_chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, category VARCHAR(255), questions TEXT, answer TEXT, section_path VARCHAR(512), content_type VARCHAR(32), source_kind VARCHAR(24) DEFAULT 'manual', source_path VARCHAR(512), is_key_clause INTEGER DEFAULT 0, prev_chunk_id INTEGER, next_chunk_id INTEGER, vector_id VARCHAR(64), vectorize_status VARCHAR(24) DEFAULT 'pending', created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)"))
        yield async_sessionmaker(engine, expire_on_commit=False)
    finally:
        await engine.dispose()


def _api_client(handler, **kwargs) -> _ApiClient:
    return _ApiClient("https://api.example/v1", "test-key", timeout=5, transport=httpx.MockTransport(handler), sleep=lambda _: None, **kwargs)


def _example_settings(**overrides) -> Settings:
    return Settings(_env_file=ROOT / ".env.example", **overrides)


async def test_hybrid_search_filter_expansion_threshold_and_query_understanding():
    assert build_filter_expression(["手机", 'a"b'], ["faq"]) == 'category in ["手机","a\\"b"] and content_type in ["faq"]'
    with pytest.raises(ValueError, match="no vectorized knowledge chunks"):
        build_filter_expression([], [], [])

    async with _chunk_sessions() as sessions:
        async with sessions() as s, s.begin():
            row = KnowledgeChunk(category="积分与优惠券细则", questions="配送费用如何计算？", answer="结算页展示实际运费。", content_type="policy", vectorize_status="done")
            s.add(row)
            await s.flush()
            row.vector_id, row_id = str(row.id), row.id

        class RankedStore:
            def __init__(self): self.query, self.filter_expression = "", ""
            def search_hybrid(self, vector, query, **kw):
                self.query, self.filter_expression = query, kw["filter_expression"]
                return [("999999999", 0.99), (str(row_id), 0.88)]

        def mk_reranker(score: float):
            return SimpleNamespace(rerank=lambda q, cs, *, limit: [SimpleNamespace(chunk=c, score=score) for c in cs[:limit]])

        embedder = SimpleNamespace(embed=lambda texts: [[0.0] * VECTOR_DIMENSION for _ in texts])
        planner = SimpleNamespace(understand=lambda q: asyncio.sleep(0, QueryPlan(normalized_query="配送费用如何计算", synonyms=["邮费", "运费"])))
        store = RankedStore()

        res = await HybridKnowledgeSearch(sessions, embedder, store, mk_reranker(0.87), planner, confidence_threshold=0.5).retrieve("邮费咋算", strategy=RetrievalStrategy.HYBRID_RERANK)
        assert [m.chunk.id for m in res.matches] == [row_id] and res.matches[0].score == 0.87 and res.confident and store.query == "配送费用如何计算 邮费 运费"
        low = await HybridKnowledgeSearch(sessions, embedder, store, mk_reranker(0.1), planner, confidence_threshold=0.5).retrieve("不存在")
        assert low.matches and not low.confident

        qu = QueryUnderstandingService(FakeStructuredModel(result={"normalized_query": "每天签到能获得多少积分", "categories": ["会员等级与积分规则"], "content_types": ["faq"]}), method="json_mode")
        wide = await HybridKnowledgeSearch(sessions, embedder, store, mk_reranker(0.87), qu, confidence_threshold=0.5).retrieve("每天签到能获得多少积分")
        assert store.filter_expression == "" and [m.chunk.id for m in wide.matches] == [row_id]

    qu_model = FakeStructuredModel(result={"normalized_query": "X100 手机支持什么充电器？", "synonyms": ["充电头", " 充电头 ", "电源适配器"], "categories": ["手机", "手机"], "content_types": ["faq"]})
    plan = await QueryUnderstandingService(qu_model, method="json_mode").understand("X100 用啥充电头")
    assert plan.synonyms == ["充电头", "电源适配器"] and qu_model.structured_kwargs == {"method": "json_mode"}
    fallback = await QueryUnderstandingService(FakeStructuredModel(error=RuntimeError("down")), method="json_mode").understand("  邮费咋算  ")
    assert fallback.normalized_query == "邮费咋算" and fallback.synonyms == []
    assert "JSON" in " ".join(str(m.content) for m in render_query_understanding_messages("邮费"))
    assert "JSON" in " ".join(str(m.content) for m in render_evidence_sufficiency_messages("{}"))


async def test_question_splitter_retrieve_many_and_pipeline_dedup():
    calls: list[str] = []
    class CountingModel:
        def with_structured_output(self, schema, *, method): return self
        async def ainvoke(self, messages):
            calls.append(str(messages[-1].content))
            return {"queries": ["拆封猫砂还能退吗？", "人工客服入口在哪里？"]}
    splitter = QuestionSplitter(CountingModel(), method="json_mode")
    for single in ("加热垫和猫爬架怎么保修", "退货与换货区别", "你好，怎么退货", "猫窝和猫抓板是什么材质？"):
        assert await splitter.split(single) == [single]
    compound = "拆封猫砂还能退吗，哪里找人工客服？"
    assert calls == [] and await splitter.split(compound) == ["拆封猫砂还能退吗？", "人工客服入口在哪里？"] and calls == [compound]

    chunks = [KnowledgeChunk(id=i, category="售后", questions=f"问题 {i}", answer=f"答案 {i}", section_path=f"章节 {i}", content_type="faq", vector_id=str(i), vectorize_status="done") for i in range(1, 31)]
    class DummySession:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def scalars(self, _stmt): return chunks
    embed_batches, rerank_batches = [], []
    embedder = SimpleNamespace(embed=lambda texts: (embed_batches.append(list(texts)), [[0.1] * VECTOR_DIMENSION for _ in texts])[1])
    reranker = SimpleNamespace(rerank=lambda q, rows, *, limit: (rerank_batches.append([r.id for r in rows]), [SimpleNamespace(chunk=r, score=0.9 - i * 0.01) for i, r in enumerate(rows[:limit])])[1])
    store = SimpleNamespace(search_hybrid=lambda v, q, **kw: [(str(i), 0.9) for i in ((10, 1, 2, 11, 12) if "人工" in q else range(1, 31))])
    search = HybridKnowledgeSearch(DummySession, embedder, store, reranker, IdentityQueryUnderstanding(), rerank_limit=10, rerank_input_limit=20)
    assert len((await search.retrieve("普通单句问题", limit=5)).matches) == 5 and len(rerank_batches[-1]) == 20
    embed_batches.clear()
    rerank_batches.clear()
    pipeline = KnowledgeEvidencePipeline(
        search,
        SimpleNamespace(check=lambda ev, **_: SimpleNamespace(accepted=True, calibrated=True, signals={}, threshold=0.174, reason="ok")),
        SimpleNamespace(check=AsyncMock(return_value=SimpleNamespace(useful=True, reason="ok", check_failed=False))),
        splitter, top_k=5,
    )
    merged = await pipeline.retrieve(compound)
    assert len(embed_batches) == 1 and len(embed_batches[0]) == 3 and len(rerank_batches) == 1
    assert len(rerank_batches[0]) == len(set(rerank_batches[0])) <= 20 and 10 in [m.chunk.id for m in merged.result.matches]


async def test_milvus_single_thread_affinity_and_local_model_serialization():
    thread_ids: list[int] = []
    search = HybridKnowledgeSearch(None, None, SimpleNamespace(search_bm25=lambda q, **kw: (thread_ids.append(threading.get_ident()), time.sleep(0.03), [])[2]))
    await asyncio.gather(search._recall(RetrievalStrategy.BM25, None, "邮费", ""), search._recall(RetrievalStrategy.BM25, None, "运费", ""))
    assert len(thread_ids) == 2 and len(set(thread_ids)) == 1

    class SharedProbe:
        def __init__(self): self.lock, self.active, self.peak, self.calls = Lock(), 0, 0, 0
        def _run(self):
            with self.lock:
                self.active, self.calls, self.peak = self.active + 1, self.calls + 1, max(self.peak, self.active + 1)
            try:
                time.sleep(0.03)
            finally:
                with self.lock:
                    self.active -= 1
        def compute_score(self, pairs, **kw):
            self._run()
            return [0.9] * len(pairs)
        def encode(self, texts, **kw):
            self._run()
            return {"dense_vecs": SimpleNamespace(tolist=lambda: [[0.0] * VECTOR_DIMENSION for _ in texts])}

    for kind in ("embed", "rerank"):
        probe, ready, adapter = SharedProbe(), Barrier(3), (BgeM3Embedder("test") if kind == "embed" else BgeReranker("test"))
        adapter._model = probe
        def _worker():
            ready.wait(timeout=2)
            if kind == "embed":
                assert len(adapter.embed(["能退吗"])[0]) == VECTOR_DIMENSION
            else:
                res = adapter.rerank("能退吗", [KnowledgeChunk(id=1, questions="退货", answer="七天", category="售后")], limit=1)
                assert res[0].chunk.id == 1 and res[0].score == 0.9
        with ThreadPoolExecutor(max_workers=3) as pool:
            for fut in [pool.submit(_worker) for _ in range(3)]:
                fut.result(timeout=5)
        assert probe.calls == 3 and probe.peak == 1


def test_retrieval_api_embedder_reranker_retry_and_backend_selection():
    seen: list[list[str]] = []
    def embed_ok(req: httpx.Request) -> httpx.Response:
        assert req.url.path == "/v1/embeddings" and req.headers["Authorization"] == "Bearer test-key"
        batch = json.loads(req.content)["input"]
        seen.append(batch)
        return httpx.Response(200, json={"data": list(reversed([{"index": i, "embedding": [3.0, 4.0] + [0.0] * (VECTOR_DIMENSION - 2)} for i in range(len(batch))]))})

    vecs = ApiBgeM3Embedder("BAAI/bge-m3", _api_client(embed_ok), batch_size=2).embed(["a", "b", "c"])
    assert seen == [["a", "b"], ["c"]] and len(vecs) == 3 and vecs[0][:2] == pytest.approx([0.6, 0.8]) and math.isclose(sum(v * v for v in vecs[2]), 1.0)
    with pytest.raises(RetrievalApiError):
        ApiBgeM3Embedder("BAAI/bge-m3", _api_client(lambda _: httpx.Response(200, json={"data": [{"index": 0, "embedding": [1.0, 0.0]}]}))).embed(["a"])

    chunks = [SimpleNamespace(id=i, category="售后", section_path=f"s{i}", questions=f"q{i}", answer=f"a{i}") for i in (1, 2, 3)]
    rr = ApiBgeReranker("BAAI/bge-reranker-v2-m3", _api_client(lambda r: httpx.Response(200, json={"results": [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.2}, {"index": 1, "relevance_score": 0.5}]}) if len(json.loads(r.content)["documents"]) == 3 else httpx.Response(400)))
    assert [(i.chunk.id, i.score) for i in rr.rerank("问题", [*chunks, chunks[0]], limit=2)] == [(3, 0.9), (2, 0.5)]
    assert ApiBgeReranker("m", _api_client(lambda _: httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.0}]})), scores_are_logits=True).rerank("q", [chunks[0]], limit=1)[0].score == pytest.approx(0.5)
    with pytest.raises(RetrievalApiError):
        ApiBgeReranker("m", _api_client(lambda _: httpx.Response(200, json={"results": []}))).rerank("q", [chunks[0]], limit=1)

    calls = {"n": 0}
    assert _api_client(lambda _: (calls.__setitem__("n", calls["n"] + 1), httpx.Response(429) if calls["n"] < 3 else httpx.Response(200, json={"ok": True}))[1]).post("/x", {}) == {"ok": True} and calls["n"] == 3
    calls["n"] = 0
    with pytest.raises(RetrievalApiError):
        _api_client(lambda _: (calls.__setitem__("n", calls["n"] + 1), httpx.Response(401))[1]).post("/x", {})
    assert calls["n"] == 1
    assert isinstance(build_embedder(_example_settings()), BgeM3Embedder) and isinstance(build_reranker(_example_settings()), BgeReranker)
    hosted = _example_settings(retrieval_backend="api", retrieval_api_key="k")
    assert isinstance(build_embedder(hosted), ApiBgeM3Embedder) and isinstance(build_reranker(hosted), ApiBgeReranker)
    with pytest.raises(ValidationError):
        _example_settings(retrieval_backend="api")


def test_evidence_gate_v2_formula_calibration_fingerprint_and_caching(tmp_path, monkeypatch):
    assert evidence_signals([{"answer": "a", "score": 0.8}, {"answer": "b", "score": 0.5}])["score"] == pytest.approx(0.6 * 0.8 + 0.25 * (1.3 / 3.0) + 0.15 * 0.3)
    rows = [{"case_id": f"c{i}", "sufficient": bool(i % 2), "evidence": [{"answer": "事实", "score": 0.95 if i % 2 else 0.05}]} for i in range(80)]
    corpus, cal_path = tmp_path / "knowledge", tmp_path / "calibration.json"
    corpus.mkdir()
    settings = fake_settings(evidence_calibration_path=str(cal_path), reranker_model="reranker")
    with pytest.raises(ValueError, match="重叠"):
        calibrate(rows[:40], reranker_model="reranker", scoring_hash="h", dataset_hash="d", validation_rows=rows[30:45])
    cal_path.write_text(json.dumps(calibrate(rows, reranker_model="reranker", scoring_hash=scoring_fingerprint(corpus, settings), dataset_hash="labels")), encoding="utf-8")
    gate = EvidenceGate(settings, corpus)
    assert gate.check(rows[1]["evidence"], legacy_confident=False).accepted and not gate.check(rows[0]["evidence"], legacy_confident=True).accepted
    for key, val in (("reranker_model", "changed"), ("rerank_limit", settings.rerank_limit + 1), ("embedding_model", "changed"), ("rerank_top_k", settings.rerank_top_k + 1)):
        assert not EvidenceGate(settings.model_copy(update={key: val}), corpus).check([], legacy_confident=False).calibrated
    for cm in ("deepseek-chat", "gpt-4o", "qwen-max"):
        assert EvidenceGate(settings.model_copy(update={"openai_model": cm}), corpus).check([], legacy_confident=False).calibrated
    (corpus / "policy.md").write_text("new rule", encoding="utf-8")
    assert not EvidenceGate(settings, corpus).check([], legacy_confident=False).calibrated

    for model_name, method in (("deepseek-chat", "json_mode"), ("gpt-4o", "json_schema"), ("qwen-max", "function_calling")):
        dec = EvidenceGate(fake_settings(openai_model=model_name, structured_output_method=method, evidence_calibration_path=str(ROOT / "config" / "evidence-calibration.json")), ROOT / "knowledge").check([{"answer": "满 99 元包邮", "score": 0.6}], legacy_confident=False)
        assert dec.calibrated and dec.threshold == pytest.approx(0.174) and dec.accepted

    reads, real_read = 0, Path.read_text
    cached_gate = EvidenceGate(fake_settings(evidence_calibration_path=str(ROOT / "config" / "evidence-calibration.json")), ROOT / "knowledge")
    def _count_read(self: Path, *a, **kw) -> str:
        nonlocal reads
        reads += 1
        return real_read(self, *a, **kw)
    monkeypatch.setattr(Path, "read_text", _count_read)
    assert all(cached_gate.check(ev, legacy_confident=False).calibrated for ev in ([{"answer": "包邮", "score": 0.6}], [{"answer": "包邮", "score": 0.6}], [])) and reads == 1
    monkeypatch.undo()

    assert scoring_fingerprint(ROOT / "knowledge", _example_settings()) == LOCAL_FINGERPRINT
    hosted = _example_settings(retrieval_backend="api", retrieval_api_key="k")
    other = _example_settings(retrieval_backend="api", retrieval_api_key="k", retrieval_api_base_url="https://other.example/v1")
    assert len({LOCAL_FINGERPRINT, scoring_fingerprint(ROOT / "knowledge", hosted), scoring_fingerprint(ROOT / "knowledge", other)}) == 3
    assert hosted.evidence_calibration_path == "config/evidence-calibration.api.json"
    api_dec = EvidenceGate(hosted, ROOT / "knowledge").check([], legacy_confident=False)
    rep = calibration_report(hosted, ROOT)
    assert api_dec.calibrated and api_dec.threshold == 0.221 and rep["available"] and rep["active"] and rep["validation_passed"] and (rep["training_size"], rep["validation_size"]) == (72, 24)
