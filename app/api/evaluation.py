import asyncio
from collections.abc import Awaitable, Callable
import inspect
import json
from pathlib import Path
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker
from app.api.auth import authorize, bind_admin_settings
from app.database.models import FaithCase
from app.evaluation.pipeline import EvaluationPipeline
from app.evaluation.runtime import DEFAULT_EVAL_CASES_PATH, report_dataset_alignment
from app.repositories.quality import FaithCaseConflict, FaithCaseNotFound, QualityRepository
from app.schemas import FaithCaseReviewRequest, RagEvalRunRequest

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAG_EVAL_CASES_PATH = PROJECT_ROOT / DEFAULT_EVAL_CASES_PATH
RAG_EVAL_REPORT_DIR = PROJECT_ROOT / "reports"
RAG_EVAL_REPORT_PATH = RAG_EVAL_REPORT_DIR / "retrieval-evaluation.json"
RAG_EVAL_BASELINE_REPORT_PATH = RAG_EVAL_REPORT_DIR / "retrieval-evaluation.baseline.json"
RagEvalRunner = Callable[[bool], Awaitable[dict[str, object]]]
_NO_STORE = {"Cache-Control": "no-store"}

def _no_store(payload: object) -> JSONResponse:
    return JSONResponse(payload, headers=_NO_STORE)

def _read_rag_eval_report(runtime_root: Path | None = None) -> dict[str, object]:
    report_path = runtime_root / "reports" / "retrieval-evaluation.json" if runtime_root else RAG_EVAL_REPORT_PATH
    baseline_path = runtime_root / "reports" / "retrieval-evaluation.baseline.json" if runtime_root else RAG_EVAL_BASELINE_REPORT_PATH
    if report_path.is_file():
        target, is_baseline = report_path, False
    elif baseline_path.is_file():
        target, is_baseline = baseline_path, True
    else:
        raise HTTPException(404, {"code": "rag_eval_report_not_found"})
    try:
        payload = json.loads(target.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("report must be an object")
        return {**payload, "is_baseline_snapshot": True} if is_baseline else payload
    except (OSError, ValueError) as error:
        raise HTTPException(503, {"code": "rag_eval_report_unavailable"}) from error

def _call_read_rag_eval_report(runtime_root: Path | None = None) -> dict[str, object]:
    if runtime_root is None or not inspect.signature(_read_rag_eval_report).parameters:
        return _read_rag_eval_report()
    return _read_rag_eval_report(runtime_root)

def _load_aligned_rag_eval_report(runtime_root: Path | None = None) -> dict[str, object]:
    payload = dict(_call_read_rag_eval_report(runtime_root))
    cases_path = runtime_root / DEFAULT_EVAL_CASES_PATH if runtime_root and (runtime_root / DEFAULT_EVAL_CASES_PATH).is_file() else RAG_EVAL_CASES_PATH
    try:
        payload["dataset_alignment"] = report_dataset_alignment(payload, cases_path)
    except (OSError, ValueError):
        payload["dataset_alignment"] = {"status": "unverified", "changed_cases": 0}
    return payload

def _flagged_faith_rows(report: dict[str, object]) -> dict[str, dict[str, object]]:
    if not isinstance(cases := report.get("cases"), list):
        return {}
    return {
        str(r["case_id"]): r for r in cases
        if isinstance(r, dict) and r.get("strategy") == "hybrid_rerank" and r.get("faithful") is False and isinstance(r.get("case_id"), str)
    }

def _faith_review_state(row: FaithCase | None, snapshot: dict[str, object]) -> dict[str, object]:
    if row is None:
        return {"available": False, "message": "这道题没有保存人工复核记录"}
    if row.answer != str(snapshot.get("answer") or "") or row.reason != str(snapshot.get("faithfulness_reason") or ""):
        return {"available": False, "message": "记录与当前报告不一致，请刷新后复核"}
    return {
        "available": True, "status": row.status, "resolution": row.resolution,
        "seen_count": row.seen_count, "resolved_at": row.resolved_at.isoformat() if row.resolved_at else None,
    }

def evaluation_router(
    active_session_factory: async_sessionmaker[AsyncSession], pipeline: EvaluationPipeline,
    rag_eval_lock: asyncio.Lock, active_rag_eval_runner: RagEvalRunner,
    settings: object | None = None, runtime_root: Path | None = None,
) -> APIRouter:
    router = APIRouter(tags=["evaluation"], dependencies=[Depends(bind_admin_settings(settings)), Depends(authorize)])

    @router.get("/v1/rag-eval/report", response_class=JSONResponse)
    async def rag_eval_report() -> JSONResponse:
        return _no_store(await asyncio.to_thread(_load_aligned_rag_eval_report, runtime_root))

    @router.get("/v1/rag-eval/faith-cases", response_class=JSONResponse)
    async def rag_eval_faith_cases() -> JSONResponse:
        flagged = _flagged_faith_rows(await asyncio.to_thread(_call_read_rag_eval_report, runtime_root))
        try:
            async with active_session_factory() as session:
                rows = await QualityRepository(session).list_faith_cases(list(flagged))
        except Exception as error:
            raise HTTPException(503, {"code": "faith_case_ledger_unavailable"}) from error
        by_id = {row.eval_id: row for row in rows}
        return _no_store({"cases": {eid: _faith_review_state(by_id.get(eid), snap) for eid, snap in flagged.items()}})

    @router.post("/v1/rag-eval/faith-cases/{eval_id}/status", response_class=JSONResponse)
    async def review_rag_eval_faith_case(eval_id: str, request: FaithCaseReviewRequest) -> JSONResponse:
        if request.status != "未解决" and not request.resolution:
            raise HTTPException(400, {"code": "review_reason_required"})
        if rag_eval_lock.locked():
            raise HTTPException(409, {"code": "rag_eval_running"})
        async with rag_eval_lock:
            snapshot = _flagged_faith_rows(await asyncio.to_thread(_call_read_rag_eval_report, runtime_root)).get(eval_id)
            if snapshot is None:
                raise HTTPException(404, {"code": "faith_case_not_in_report"})
            try:
                async with active_session_factory() as session, session.begin():
                    row = await QualityRepository(session).review_faith_case(
                        eval_id=eval_id, answer=str(snapshot.get("answer") or ""),
                        judge_reason=str(snapshot.get("faithfulness_reason") or ""),
                        expected_seen_count=request.expected_seen_count, expected_status=request.expected_status,
                        expected_resolution=request.expected_resolution, status=request.status,
                        resolution=request.resolution if request.status != "未解决" else None,
                    )
                    state = _faith_review_state(row, snapshot)
            except FaithCaseNotFound as error:
                raise HTTPException(404, {"code": "faith_case_ledger_missing"}) from error
            except FaithCaseConflict as error:
                raise HTTPException(409, {"code": "faith_case_changed"}) from error
            except Exception as error:
                raise HTTPException(503, {"code": "faith_case_save_failed"}) from error
        return _no_store(state)

    @router.post("/v1/rag-eval/run", response_class=JSONResponse)
    async def rerun_rag_eval(request: RagEvalRunRequest) -> JSONResponse:
        if rag_eval_lock.locked():
            raise HTTPException(409, {"code": "rag_eval_already_running"})
        async with rag_eval_lock:
            try:
                payload = await active_rag_eval_runner(request.full_generation)
                if payload.get("dataset"):
                    await pipeline.record(payload)
            except Exception as error:
                raise HTTPException(503, {"code": "rag_eval_failed"}) from error
        return _no_store(payload)

    return router
