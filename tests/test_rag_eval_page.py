import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import app.api.evaluation as evaluation_module
from app.api.evaluation import RAG_EVAL_REPORT_PATH
from app.api.pages import RAG_EVAL_PAGE_PATH
import app.evaluation.runtime as evaluation_runtime
from app.main import create_app
from tests.fakes import AsyncCtx, FakeChatModel, FakeCombinedModel, local_admin_client, no_admin_settings


class _FaithSession(AsyncCtx):
    def __init__(self, row: SimpleNamespace | None) -> None:
        self.row, self.fail, self.flushed = row, False, 0

    async def __aenter__(self):
        if self.fail:
            raise RuntimeError("database unavailable")
        return self

    async def execute(self, statement: object) -> object:
        rows = [self.row] if self.row else []
        return SimpleNamespace(scalars=lambda: SimpleNamespace(all=lambda: rows), scalar_one_or_none=lambda: self.row)

    async def flush(self) -> None:
        self.flushed += 1


def _faith_row(answer: str = "有争议的答案", reason: str = "引用不足", seen_count: int = 2) -> SimpleNamespace:
    return SimpleNamespace(eval_id="A17", answer=answer, reason=reason, status="未解决", resolution=None, resolved_at=None, seen_count=seen_count)


def _snapshot(answer: str = "有争议的答案", reason: str = "引用不足") -> dict[str, object]:
    return {"case_id": "A17", "strategy": "hybrid_rerank", "faithful": False, "answer": answer, "faithfulness_reason": reason}


def test_rag_eval_page_assets_baseline_and_adaptive_runner(monkeypatch, tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    async def modern_eval(settings, cases_path, output_dir, *, generation_strategies=None, embedder=None, reranker=None, vector_store=None, session_factory=None):
        captured.update(embedder=embedder, reranker=reranker, vector_store=vector_store, session_factory=session_factory)
        return {"strategies": {"hybrid_rerank": {"mrr": 0.95}}, "cases": []}, (Path("a.json"), Path("b.md"))

    monkeypatch.setattr(evaluation_runtime, "run_retrieval_evaluation", modern_eval)
    app = create_app(settings=no_admin_settings(), model=FakeCombinedModel(), session_factory=lambda: _FaithSession(None), runtime_root=tmp_path)
    with local_admin_client(app) as client:
        page, css, base_js, js = client.get("/rag-eval"), client.get("/static/rag-eval.css"), client.get("/static/operations-base.js"), client.get("/static/rag-eval.js")
        assert page.status_code == css.status_code == base_js.status_code == js.status_code == 200 and page.content == RAG_EVAL_PAGE_PATH.read_bytes()
        assert "<style>" not in page.text and "<script>" not in page.text and 'id="refusalCard"' not in page.text
        assert all(t in page.text for t in ("/static/rag-eval.css", "/static/operations-base.js", "/static/rag-eval.js", "RAG 质量评估", "重新运行评估", "检索召回对比", "生成回答质量", "完整数据汇总", "异常样本与人工复核", "逐题证据审计", 'id="fullGeneration" type="checkbox" checked', 'id="issuePagination"', "要点命中率", "要点覆盖率", "事实有据率", 'id="retrievalMetricHelp"', 'id="generationMetricHelp"', 'id="productionBreakdown" hidden', "原始模型分数不变"))
        assert all(t not in page.text and t not in js.text for t in ("（确定性）", "召回材料要点命中（字面）", "（端到端）", "（模型）", "读图："))
        assert all(t in js.text for t in ("adminHeaders", "售后与退换政策", "全部可答题", "当前展示内置基准评测快照", "当前评测题已修改，页面显示的是旧题目的历史分数", "旧口径报告，不含答案语义覆盖度", "知识块回答", "评估步骤报错", "疑似编造回答", "已解决：问题已实际修复", "/v1/rag-eval/faith-cases/"))
        assert all(t not in js.text for t in ("模型调用失败", "台账写入失败", '["口语类 MRR 提升"', '["答案语义覆盖"'))

        assert client.post("/v1/rag-eval/run", json={"confirm_external_model_usage": True, "full_generation": False}).status_code == 200
        assert (captured["embedder"], captured["reranker"], captured["vector_store"], captured["session_factory"]) == (app.state.embedder, app.state.reranker, app.state.vector_store, app.state.session_factory)

        missing = client.get("/v1/rag-eval/report")
        assert missing.status_code == 404 and missing.json() == {"detail": {"code": "rag_eval_report_not_found"}}
        reports_dir = tmp_path / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "retrieval-evaluation.baseline.json").write_text(json.dumps({"dataset": {"total_cases": 500, "answerable_cases": 410, "refusal_cases": 90}, "strategies": {"hybrid_rerank": {"mrr": 0.9}}, "cases": [{"case_id": "A01", "strategy": "hybrid_rerank", "faithful": False, "answer": "基线快照回答", "faithfulness_reason": "测试复核项"}]}, ensure_ascii=False), encoding="utf-8")
        b_resp = client.get("/v1/rag-eval/report")
        assert b_resp.status_code == 200 and b_resp.json()["is_baseline_snapshot"] is True and b_resp.json()["strategies"]["hybrid_rerank"]["mrr"] == 0.9 and "dataset_alignment" in b_resp.json()
        assert "A01" in client.get("/v1/rag-eval/faith-cases").json()["cases"]

        (reports_dir / "retrieval-evaluation.json").write_text(json.dumps({"dataset": {"total_cases": 500}, "strategies": {"hybrid_rerank": {"mrr": 0.92}}, "cases": []}, ensure_ascii=False), encoding="utf-8")
        l_resp = client.get("/v1/rag-eval/report")
        assert l_resp.status_code == 200 and "is_baseline_snapshot" not in l_resp.json() and l_resp.json()["strategies"]["hybrid_rerank"]["mrr"] == 0.92


@pytest.mark.skipif(not RAG_EVAL_REPORT_PATH.exists(), reason="local retrieval report not generated")
def test_local_report_is_served() -> None:
    with local_admin_client(create_app(settings=no_admin_settings(), model=FakeChatModel())) as client:
        report = client.get("/v1/rag-eval/report")
    payload = report.json()
    assert report.status_code == 200 and payload["dataset_alignment"]["status"] in {"current", "stale", "unverified"}
    assert set(payload["strategies"]) == {"dense", "bm25", "hybrid", "hybrid_rerank"}
    assert len(payload["cases"]) == payload["dataset"]["total_cases"] * len(payload["strategies"])
    assert any(isinstance(c.get("answer"), str) and c["answer"] for r in payload["cases"] for c in r.get("citations", []))


@pytest.mark.parametrize("body,expected_status,expected_full", [({}, 422, None), ({"confirm_external_model_usage": True}, 200, True), ({"confirm_external_model_usage": True, "full_generation": True}, 200, True), ({"confirm_external_model_usage": True, "full_generation": False}, 200, False)])
def test_rag_eval_rerun_confirmation_and_generation_modes(body, expected_status: int, expected_full: bool | None) -> None:
    requested: list[bool] = []

    async def fake_runner(full_generation: bool) -> dict[str, object]:
        requested.append(full_generation)
        return {"strategies": {"dense": {"mrr": 1.0}}, "cases": []}

    with local_admin_client(create_app(settings=no_admin_settings(), model=FakeChatModel(), rag_eval_runner=fake_runner)) as client:
        resp = client.post("/v1/rag-eval/run", json=body)
    assert resp.status_code == expected_status
    assert (requested == []) if expected_full is None else (requested == [expected_full] and resp.json()["strategies"]["dense"]["mrr"] == 1.0)


def test_faith_case_human_review_lifecycle_drift_and_outage(monkeypatch) -> None:
    report = {"strategies": {"hybrid_rerank": {"faithfulness": 0.5}}, "cases": [_snapshot(), {"case_id": "A18", "strategy": "hybrid_rerank", "faithful": True}, {"case_id": "A19", "strategy": "dense", "faithful": False}]}
    monkeypatch.setattr(evaluation_module, "_read_rag_eval_report", lambda: report)
    monkeypatch.setattr(evaluation_module, "report_dataset_alignment", lambda p, path: {"status": "current", "changed_cases": 0})
    session, url = _FaithSession(_faith_row()), "/v1/rag-eval/faith-cases/A17/status"
    req = {"status": "无需解决", "resolution": "  模型把有据的提醒误判为编造  ", "expected_seen_count": 2, "expected_status": "未解决", "expected_resolution": None}

    with local_admin_client(create_app(settings=no_admin_settings(), model=FakeChatModel(), session_factory=lambda: session)) as client:
        listing = client.get("/v1/rag-eval/faith-cases")
        assert listing.status_code == 200 and list(listing.json()["cases"]) == ["A17"] and listing.json()["cases"]["A17"]["status"] == "未解决"
        assert client.post(url, json={**req, "resolution": "  "}).status_code == 400 and client.post(url, json={**req, "status": "别的状态"}).status_code == 422
        assert client.post("/v1/rag-eval/faith-cases/A18/status", json=req).status_code == 404
        saved = client.post(url, json=req)
        assert saved.status_code == 200 and saved.json()["status"] == "无需解决" and saved.json()["resolution"] == "模型把有据的提醒误判为编造" and session.flushed == 1
        assert client.get("/v1/rag-eval/faith-cases").json()["cases"]["A17"]["status"] == "无需解决" and client.post(url, json=req).status_code == 409
        reopened = client.post(url, json={**req, "status": "未解决", "resolution": None, "expected_status": "无需解决", "expected_resolution": "模型把有据的提醒误判为编造"})
        assert reopened.status_code == 200 and reopened.json()["resolution"] is None and reopened.json()["resolved_at"] is None
        assert client.post(url, json={**req, "status": "已解决", "resolution": "已修订售后手册对应章节"}).status_code == 200
        served = client.get("/v1/rag-eval/report")
        assert served.status_code == 200 and served.json()["strategies"]["hybrid_rerank"]["faithfulness"] == 0.5 and served.json()["cases"][0]["faithful"] is False

    monkeypatch.setattr(evaluation_module, "_read_rag_eval_report", lambda: {"cases": [_snapshot("新答案", "新理由")]})
    drifted, drift_req = _FaithSession(_faith_row("旧答案", "旧理由", seen_count=1)), {"status": "已解决", "resolution": "已经修复知识库", "expected_seen_count": 1, "expected_status": "未解决"}
    with local_admin_client(create_app(settings=no_admin_settings(), model=FakeChatModel(), session_factory=lambda: drifted)) as client:
        assert client.get("/v1/rag-eval/faith-cases").json()["cases"]["A17"]["available"] is False and client.post(url, json=drift_req).status_code == 409
        drifted.fail = True
        assert client.get("/v1/rag-eval/faith-cases").status_code == 503 and client.post(url, json=drift_req).status_code == 503 and drifted.row.status == "未解决"
