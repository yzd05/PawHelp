from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

from fastapi import FastAPI
import httpx
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.database.models import LowConfidenceQuestion, ReviewQueue, TopicClassification
from app.database.session import MYSQL_UTC_INIT_COMMAND, create_async_engine_from_settings
from app.services.orders import OrderData
from app.topics.api import topic_router
from app.topics.data import PaidBudget, corpus_report, digest, exclusive_run, read_jsonl, redact, text_key, write_jsonl
from app.topics.metrics import evaluate, evaluate_sources, labels_from_scores, scan_threshold, sigmoid
from app.topics.pool import TopicPool
from app.topics.reports import acceptance_reports
from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES, terminology_table, validate_labels
from tests.fakes import fake_settings

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_taxonomy_redaction_lock_budget_and_topic_metrics(tmp_path: Path):
    assert len(TOPIC_NAMES) == 17 and TOPIC_NAMES[-1] == "其他" and "退换货：" in terminology_table()
    assert validate_labels(["物流", "退换货"]) == ["退换货", "物流"] and validate_labels(["其他"]) == ["其他"]
    for bad in ([], "退换货", ["不存在类目"], ["物流", "物流"], ["物流", "其他"]):
        with pytest.raises(ValueError):
            validate_labels(bad)

    cleaned = redact("姓名：张三 收货地址：上海市浦东新区世纪大道100号2室；邮箱 foo.bar+1@example.com，身份证 31010119900307123X，电话 +86 13812345678，微信：wx_user_99，订单号: ORD-2026-8899，还有 100234 号订单 以及长数字 123456789012345 不能机洗吗？")
    for tag, secret in (("<姓名>", "张三"), ("<地址>", "世纪大道"), ("<邮箱>", "foo.bar"), ("<证件>", "3101011990"), ("<电话>", "13812345678"), ("<联系方式>", "wx_user_99"), ("订单号: <编号>", "ORD-2026-8899"), ("<编号>订单", "100234"), ("<长编号>", "123456789012345")):
        assert tag in cleaned and secret not in cleaned
    assert "不能机洗吗" in cleaned and text_key("订单号：ABCD1234，不能退吗？！") == text_key("订单号: XY9999 不能退吗")

    lock_path = tmp_path / "jobs" / "classify.lock"
    lock_path.parent.mkdir(parents=True)
    lock_path.write_text("999999999", encoding="utf-8")
    with exclusive_run(lock_path):
        assert int(lock_path.read_text(encoding="utf-8")) == os.getpid()
        with pytest.raises(FileExistsError):
            with exclusive_run(lock_path):
                pass
    assert not lock_path.exists()

    for bad_limit in (101, 0):
        with pytest.raises(ValueError):
            PaidBudget(tmp_path / f"b{bad_limit}.json", limit=bad_limit)
    budget_file = tmp_path / "budget.json"
    budget_file.with_suffix(".lock").write_text("999999999", encoding="utf-8")
    budget = PaidBudget(budget_file, limit=2)
    c1 = budget.reserve("prelabel", {"q": "问题1"})
    budget.finish(c1, status="completed", usage={"input_tokens": 12, "output_tokens": 4})
    assert (c1, budget.reserve("prelabel", {"q": "问题2"})) == ("1", "2")
    with pytest.raises(RuntimeError, match="exhausted"):
        budget.reserve("prelabel", {"q": "超预算"})
    with pytest.raises(ValueError, match="cannot reset/raise"):
        PaidBudget(budget_file, limit=3).reserve("prelabel", {"q": "篡改"})

    rows_path = tmp_path / "corpus.jsonl"
    write_jsonl(rows_path, [{"text": "退货", "labels": ["退换货"]}, {"text": "坏标签", "labels": ["未知"]}])
    rep = corpus_report(read_jsonl(rows_path))
    assert rep["size"] == 2 and rep["label_counts"]["退换货"] == 1 and len(rep["invalid"]) == 1

    assert sigmoid(0.0) == pytest.approx(0.5) and sigmoid(500.0) == pytest.approx(1.0) and sigmoid(-500.0) == pytest.approx(0.0)
    zeros, multi = [0.1] * len(TOPIC_NAMES), [0.1] * len(TOPIC_NAMES)
    multi[0], multi[1], multi[-1] = 0.85, 0.65, 0.99
    assert labels_from_scores(zeros, 0.5) == ["其他"] and labels_from_scores(multi, 0.5) == ["退换货", "物流"]
    for bad_args in (([0.5], 0.5), (zeros, 1.0)):
        with pytest.raises(ValueError):
            labels_from_scores(*bad_args)
    expected, predicted = [["退换货"], ["物流", "运费"], ["其他"]], [["退换货"], ["物流"], ["其他"]]
    summary = evaluate(expected, predicted)
    assert summary["size"] == 3 and summary["exact_match"] == pytest.approx(2 / 3) and summary["errors"] == {"false_positive_labels": 0, "false_negative_labels": 1, "wrong_samples": 1}
    by_src = evaluate_sources(expected, predicted, ["real", "synthetic", "real"])
    assert by_src["real"]["exact_match"] == 1.0 and by_src["synthetic"]["exact_match"] == 0.0
    scanned = scan_threshold(expected, [multi, [0.7 if i in (1, 5) else 0.05 for i in range(len(TOPIC_NAMES))], zeros])
    assert scanned["selection_split"] == "validation_only" and scanned["chosen"]["micro_f1"] == 1.0 and scanned["chosen"]["threshold"] == 0.7


def test_acceptance_reports_projection_tiers_staleness_and_redaction(tmp_path: Path):
    data = tmp_path / "data" / "topic-classifier"
    for d in (data / "reports" / "batches", data / "dataset", data / "model", tmp_path / "config"):
        d.mkdir(parents=True)
    manifest = {"before_augmentation": {s: {"size": 10} for s in ("train", "val", "test")}, "after_augmentation": {s: {"size": 12} for s in ("train", "val", "test")}, "overlaps": {"train_test": {"count": 0}}}
    files = {
        data / "dataset/manifest.json": manifest,
        data / "reports/eval-report.json": {**evaluate([["退换货"], ["物流"]], [["退换货"], ["运费"]]), "model_version": "v1", "threshold": 0.5, "taxonomy_hash": TAXONOMY_HASH, "test_sha256": "h1"},
        data / "model/threshold.json": {"model_version": "v1", "threshold": 0.5, "taxonomy_hash": TAXONOMY_HASH, "labels": list(TOPIC_NAMES), "manifest_hash": digest(manifest), "dataset_hashes": {"test": "h1"}},
        data / "model/threshold-scan.json": {"selection_split": "validation_only", "chosen": {"threshold": 0.5, "micro_f1": 0.8, "macro_f1": 0.7, "fp": 1, "fn": 1}, "trials": [{"threshold": 0.5, "micro_f1": 0.8, "macro_f1": 0.7, "fp": 1, "fn": 1}], "validation_scores": [[0.1] * len(TOPIC_NAMES)]},
        data / "reports/error-samples.json": [{"text": "手机号 13912345678 快递到哪了", "expected": ["物流"], "predicted": ["运费"], "missed": ["物流"], "extra": ["运费"], "scores": {"物流": 0.4}}],
        data / "golden-predictions.report.json": {"size": 5, "exact_match": 1.0, "gate_passed": True, "taxonomy_hash": TAXONOMY_HASH},
        data / "reports/batches/classify-001.json": {"status": "completed", "started_at": "2026-10-13T00:00:00Z", "finished_at": "2026-10-13T00:01:00Z", "model_version": "v1", "pending": 2, "classified": [{"status": "saved"}, {"status": "saved"}], "failed": []},
        tmp_path / "config/topic-acceptance.json": {"strict": {"labels": list(TOPIC_NAMES[:5]), "minimum_f1": 0.85}, "standard": {"labels": list(TOPIC_NAMES[5:16]), "minimum_f1": 0.75}, "observe": {"labels": [TOPIC_NAMES[16]], "minimum_f1": None}},
    }
    for path, payload in files.items():
        path.write_text(json.dumps(payload), encoding="utf-8")
    proj = acceptance_reports(tmp_path)
    assert proj["evaluation"]["present"] and not proj["evaluation"]["stale"] and not proj["errors"]["stale"]
    assert "<电话>" in proj["errors"]["data"][0]["text"] and "13912345678" not in proj["errors"]["data"][0]["text"]
    assert "validation_scores" not in proj["threshold"]["data"] and proj["threshold"]["validation_size"] == 1 and proj["acceptance_policy"]["present"]
    assert proj["batch"] == {"present": True, "status": "completed", "started_at": "2026-10-13T00:00:00Z", "finished_at": "2026-10-13T00:01:00Z", "model_version": "v1", "pending": 2, "saved": 2, "failed": 0, "path": "reports/batches/classify-001.json"}


async def test_topic_pool_and_router_auth_service_url_and_redaction(monkeypatch, tmp_path: Path):
    (tmp_path / "app" / "static").mkdir(parents=True)
    (tmp_path / "app" / "static" / "topics.html").write_text("<html>topics</html>", encoding="utf-8")
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            for ddl in (
                "CREATE TABLE review_queue (id INTEGER PRIMARY KEY, normalized_question VARCHAR(512), ai_suggested_answer TEXT, occurrence_count INTEGER, review_status VARCHAR(16), approved_answer TEXT, published_chunk_id INTEGER, publication_error TEXT, created_at DATETIME DEFAULT CURRENT_TIMESTAMP, updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
                "CREATE TABLE low_confidence_questions (id INTEGER PRIMARY KEY, conversation_id INTEGER, raw_question TEXT, source VARCHAR(32), reason TEXT, retrieved_chunks JSON, matched_review_id INTEGER, event_key VARCHAR(128), created_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
                "CREATE TABLE topic_classifications (id INTEGER PRIMARY KEY, question_id INTEGER UNIQUE, labels JSON, classified_at DATETIME DEFAULT CURRENT_TIMESTAMP)",
            ):
                await conn.execute(text(ddl))
        sessions = async_sessionmaker(engine, expire_on_commit=False)
        now = datetime(2026, 10, 20, 12, 0, 0)
        async with sessions() as s, s.begin():
            s.add_all([
                ReviewQueue(id=3, normalized_question="13800138000 七天无理由退货流程", occurrence_count=4, review_status="待审"),
                LowConfidenceQuestion(id=10, raw_question="手机号 13800138000 退货怎么办理", source="retrieval_low_conf", matched_review_id=3, created_at=now),
                LowConfidenceQuestion(id=11, raw_question="未合并原始追问", source="user_feedback", matched_review_id=None, created_at=now),
                LowConfidenceQuestion(id=12, raw_question="待分类已合并问题", source="self_check", matched_review_id=3, created_at=now),
                TopicClassification(id=1, question_id=10, labels=["退换货"], classified_at=now),
                TopicClassification(id=2, question_id=11, labels=["退换货"], classified_at=now),
            ])
        pool = TopicPool(sessions)
        dist = await pool.distribution()
        assert [r["id"] for r in await pool.questions(pending=True)] == [12] and (dist["total"], dist["unclassified"], dist["pending_merged"], dist["unique_gaps_total"]) == (2, 1, 1, 2)

        requested_urls: list[str] = []
        class FakeClient:
            def __init__(self, **kw): pass
            async def __aenter__(self): return self
            async def __aexit__(self, *a): return False
            async def get(self, url: str):
                requested_urls.append(url)
                return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"status": "ok", "model_version": "bert-topic-v2", "taxonomy_hash": TAXONOMY_HASH})
        monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
        settings, app = SimpleNamespace(admin_token=SecretStr(""), topic_service_url="http://127.0.0.1:19110"), FastAPI()
        app.state.settings = settings
        app.include_router(topic_router(sessions, tmp_path))

        async with AsyncClient(transport=ASGITransport(app=app, client=("192.168.1.25", 4321)), base_url="http://localhost:8000") as remote:
            assert (await remote.get("/topics")).status_code == 200 and (await remote.get("/api/topics/distribution")).status_code == 503
            assert (await remote.get("/api/topics/distribution", headers={"X-PawHelp-Local-Admin": "1"})).status_code == 403
            settings.admin_token = SecretStr("secret-topic-admin")
            for hdrs, code in (({}, 401), ({"X-Admin-Token": "wrong"}, 401), ({"X-PawHelp-Local-Admin": "1", "X-Admin-Token": "wrong"}, 401), ({"X-PawHelp-Local-Admin": "1", "X-Admin-Token": "secret-topic-admin"}, 200)):
                assert (await remote.get("/api/topics/distribution", headers=hdrs)).status_code == code
            ok = await remote.get("/api/topics/distribution", headers={"X-Admin-Token": "secret-topic-admin"})
            svc = await remote.get("/api/acceptance/service", headers={"X-Admin-Token": "secret-topic-admin"})
            assert ok.status_code == 200 and ok.json()["total"] == 2 and ok.json()["taxonomy_hash"] == TAXONOMY_HASH
            assert svc.status_code == 200 and svc.json()["online"] is True and requested_urls == ["http://127.0.0.1:19110/healthz"]

        local_h = {"X-PawHelp-Local-Admin": "1", "Origin": "http://localhost:8000", "Sec-Fetch-Site": "same-origin"}
        async with AsyncClient(transport=ASGITransport(app=app, client=("127.0.0.1", 4321)), base_url="http://localhost:8000") as local:
            assert (await local.get("/api/topics/distribution", headers={**local_h, "X-Admin-Token": "wrong"})).status_code == 401
            settings.admin_token = SecretStr("")
            assert (await local.get("/api/topics/questions?label=不存在", headers=local_h)).status_code == 400
            q_resp = await local.get("/api/topics/questions?label=退换货&review_status=待审&q=13800138000", headers=local_h)
            payload = q_resp.json()
            assert q_resp.status_code == 200 and payload["total"] == 1 and "<电话>" in payload["items"][0]["text"] and "13800138000" not in payload["items"][0]["raw_text"]
    finally:
        await engine.dispose()


async def test_mysql_utc_connect_arg_order_seed_cache_and_alembic_offline_ddl(monkeypatch):
    captured: list[dict[str, object]] = []
    monkeypatch.setattr("app.database.session.create_async_engine", lambda url, **kw: (captured.append(kw), SimpleNamespace())[1])
    create_async_engine_from_settings(fake_settings())
    assert captured[-1]["connect_args"] == {"init_command": MYSQL_UTC_INIT_COMMAND}
    create_async_engine_from_settings(fake_settings(database_url="sqlite+aiosqlite:///:memory:"))
    assert captured[-1]["connect_args"] == {}

    begins = seeds = 0
    class CountingSession:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        def begin(self):
            class _Tx:
                async def __aenter__(self):
                    nonlocal begins
                    begins += 1
                    return self
                async def __aexit__(self, *a): return False
            return _Tx()
    class FakeOrderRepo:
        def __init__(self, _s): pass
        async def seed_demo(self, uid: str) -> bool:
            nonlocal seeds
            seeds += 1
            return True
        async def list_owned(self, uid: str): return [{"order_id": "1001"}]
        async def get_owned(self, uid: str, oid: str): return {"order_id": oid}
        async def get_logistics(self, uid: str, **kw): return {"order_id": "1001", "trace": []}

    monkeypatch.setattr("app.services.orders.OrderRepository", FakeOrderRepo)
    orders = OrderData(CountingSession)
    assert await orders.list_orders("user-a") == [{"order_id": "1001"}] and (seeds, begins) == (1, 2)
    assert await orders.get_order("user-a", "1001") == {"order_id": "1001"}
    assert await OrderData(CountingSession).get_logistics("user-a", order_id="1001") == {"order_id": "1001", "trace": []} and (seeds, begins) == (1, 4)

    env = {k: v for k, v in os.environ.items() if k not in {"OPENAI_API_KEY", "CHAT_BASE_URL", "OPENAI_BASE_URL", "OPENAI_MODEL"}}
    env.update({"PYTHONPATH": str(PROJECT_ROOT), "DATABASE_URL": "mysql+aiomysql://u:p@127.0.0.1:3306/pawhelp"})
    sql = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head", "--sql"], cwd=str(PROJECT_ROOT), env=env, capture_output=True, text=True, timeout=30, check=True).stdout
    for ddl in ("CREATE TABLE tool_audit_logs", "CREATE TABLE review_queue", "ENUM('pending','done','failed','deleting')", "CREATE INDEX idx_qa_staging_source_ref ON qa_extraction_staging (source_ref)", "ADD CONSTRAINT fk_review_published_chunk FOREIGN KEY(published_chunk_id) REFERENCES knowledge_chunks (id) ON DELETE SET NULL", "DROP TABLE faq"):
        assert ddl in sql
