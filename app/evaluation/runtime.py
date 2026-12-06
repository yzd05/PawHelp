from collections.abc import Sequence
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any

from langchain_core.messages.utils import count_tokens_approximately
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config import Settings
from app.context import bound_text
from app.database.models import KnowledgeChunk
from app.database.session import create_async_engine_from_settings, create_session_factory
from app.evaluation.corpus import EVALUATION_SOURCES, evaluation_corpus_sha256, validate_evaluation_cases, validate_evaluation_corpus
from app.evaluation.retrieval_quality import CachedQueryPlanner, EvalCase, RetrievalQualityEvaluator, load_cases, write_report
from app.knowledge.confidence import EvidenceGate
from app.knowledge.jev_evidence import build_evidence_checker
from app.knowledge.model_backends import build_embedder, build_reranker
from app.knowledge.pipeline import KnowledgeEvidencePipeline, QuestionSplitter
from app.knowledge.query_understanding import IdentityQueryUnderstanding, QueryUnderstandingService
from app.knowledge.search import HybridKnowledgeSearch, RetrievalStrategy
from app.knowledge.vector_store import MilvusKnowledgeStore
from app.llm import create_chat_model

DEFAULT_EVAL_CASES_PATH = Path("evals/customer_service_500.csv")
DEFAULT_GENERATION_STRATEGIES = (RetrievalStrategy.HYBRID_RERANK,)
_RETRIEVAL_CONFIG_KEYS = ("dense_recall_limit", "bm25_recall_limit", "rerank_limit", "rerank_top_k", "knowledge_rerank_threshold", "embedding_max_length", "reranker_query_max_length", "reranker_passage_max_length", "structured_output_method", "model_max_output_tokens")

def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None

def report_dataset_mismatch_count(report: dict[str, object], cases: Sequence[EvalCase]) -> int:
    current = {c.case_id: c for c in cases}
    saved = {str(r.get("case_id")): r for r in report.get("cases", []) if isinstance(r, dict) and r.get("case_id")}
    return sum(cid not in current or r.get("query") != current[cid].query or r.get("expected_points") != current[cid].expected_points or r.get("expected_answerable") != current[cid].expected_answerable for cid, r in saved.items())

def report_dataset_alignment(report: dict[str, object], cases_path: Path) -> dict[str, object]:
    current_hash, run = hashlib.sha256(cases_path.read_bytes()).hexdigest(), report.get("run")
    saved_hash = run.get("cases_sha256") if isinstance(run, dict) else None
    mismatches = report_dataset_mismatch_count(report, load_cases(cases_path))
    status = ("current" if saved_hash == current_hash else "stale") if saved_hash else ("stale" if mismatches else "unverified")
    if cases_path.resolve() == DEFAULT_EVAL_CASES_PATH.resolve() and isinstance(run, dict):
        saved_corpus_hash = run.get("corpus_sha256")
        status = "stale" if (saved_corpus_hash and saved_corpus_hash != evaluation_corpus_sha256()) else ("unverified" if not saved_corpus_hash and status == "current" else status)
    return {"status": status, "changed_cases": mismatches}

def generation_strategy_names(generate_answers: bool, generation_strategies: Sequence[RetrievalStrategy] | None, strategies: Sequence[RetrievalStrategy]) -> list[str]:
    selected = (generation_strategies if generation_strategies is not None else strategies) if generate_answers else ()
    return [item.value for item in selected if item in strategies]

async def run_retrieval_evaluation(
    settings: Settings, cases_path: Path, output_dir: Path, *, max_cases: int | None = None, sample_per_bucket: int | None = None,
    strategies: Sequence[RetrievalStrategy] | None = None, generate_answers: bool = True, generation_strategies: Sequence[RetrievalStrategy] | None = None,
    model_callbacks: list | None = None, normalize_queries: bool = True, embedder: Any = None, reranker: Any = None,
    vector_store: Any = None, session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> tuple[dict[str, object], tuple[Path, Path]]:
    cases = load_cases(cases_path)
    owned_engine = create_async_engine_from_settings(settings) if session_factory is None else None
    factory = create_session_factory(owned_engine) if owned_engine is not None else session_factory
    benchmark_ids: list[int] | None = None
    try:
        if cases_path.resolve() == DEFAULT_EVAL_CASES_PATH.resolve():
            validate_evaluation_cases(cases)
            async with factory() as session:
                benchmark_ids = validate_evaluation_corpus(list(await session.scalars(select(KnowledgeChunk))))
        model = create_chat_model(settings, max_retries=0) if model_callbacks is not None else create_chat_model(settings)
        if model_callbacks is not None:
            model.callbacks = model_callbacks
        planner = CachedQueryPlanner(QueryUnderstandingService(model, method=settings.structured_output_method)) if normalize_queries else IdentityQueryUnderstanding()
        search = HybridKnowledgeSearch(
            factory, embedder or build_embedder(settings), vector_store or MilvusKnowledgeStore.from_settings(settings),
            reranker or build_reranker(settings), planner, confidence_threshold=settings.knowledge_rerank_threshold,
            dense_limit=settings.dense_recall_limit, bm25_limit=settings.bm25_recall_limit, rerank_limit=settings.rerank_limit,
        )
        pipeline = KnowledgeEvidencePipeline(
            search, EvidenceGate(settings, Path(__file__).resolve().parents[2] / "knowledge"), build_evidence_checker(settings, model),
            QuestionSplitter(model, method=settings.structured_output_method), top_k=settings.rerank_top_k,
            bound_text=lambda text: bound_text(text, settings.evidence_chunk_max_tokens, lambda msgs: int(count_tokens_approximately(msgs, chars_per_token=settings.context_chars_per_token))),
        ) if generate_answers else None
        evaluator = RetrievalQualityEvaluator(
            search=search, model=model, session_factory=factory, structured_output_method=settings.structured_output_method,
            judge_model=settings.openai_model, top_k=settings.rerank_top_k, metric_k=settings.rerank_top_k,
            evaluation_source_paths=tuple(EVALUATION_SOURCES) if benchmark_ids is not None else None, evidence_pipeline=pipeline,
        )
        cases_sha256 = hashlib.sha256(cases_path.read_bytes()).hexdigest()
        if sample_per_bucket is not None:
            counts, sampled = {}, []
            for case in cases:
                if counts.get(case.query_type, 0) < sample_per_bucket:
                    sampled.append(case)
                    counts[case.query_type] = counts.get(case.query_type, 0) + 1
            cases = sampled
        cases = cases[:max_cases] if max_cases is not None else cases
        active = strategies or tuple(RetrievalStrategy)
        report = await evaluator.run(cases, strategies=active, generate_answers=generate_answers, generation_strategies=generation_strategies)
        if benchmark_ids is not None:
            chunk_count = len(benchmark_ids)
        else:
            async with factory() as session:
                chunk_count = int(await session.scalar(select(func.count(KnowledgeChunk.id)).where(KnowledgeChunk.vectorize_status == "done")) or 0)
        case_rows, use_jev = [r for r in report.get("cases", []) if isinstance(r, dict)], settings.evidence_judge != "llm"
        report["run"] = {
            "cases_file": cases_path.name, "cases_sha256": cases_sha256, "knowledge_chunks": chunk_count,
            "corpus_sha256": evaluation_corpus_sha256() if benchmark_ids is not None else None,
            "corpus_sources": list(EVALUATION_SOURCES) if benchmark_ids is not None else None,
            "embedding_model": settings.embedding_model, "reranker_model": settings.reranker_model, "judge_model": settings.openai_model if generate_answers else None,
            "generation_strategies": generation_strategy_names(generate_answers, generation_strategies, active),
            "generated_at": datetime.now(timezone.utc).isoformat(), "generation_enabled": generate_answers, "normalize_queries": normalize_queries,
            "evidence_gate": {
                "formula_version": 2, "purpose": "relevance_prefilter", "complete_check": generate_answers, "top_k": settings.rerank_top_k,
                "chunk_max_tokens": settings.evidence_chunk_max_tokens, "calibration_sha256": _file_sha256(Path(settings.evidence_calibration_path)),
                "judge": settings.evidence_judge, "jev_model": settings.jev_model if use_jev else None, "jev_calibration_sha256": _file_sha256(Path(settings.jev_calibration_path)) if use_jev else None,
            },
            "retrieval_configuration": {k: getattr(settings, k) for k in _RETRIEVAL_CONFIG_KEYS},
            **{f"{k}_failed": sum(r.get(f"{k}_status") == "failed" for r in case_rows) for k in ("generation", "coverage", "faithfulness")},
            "ledger_failed": sum(bool(r.get("ledger_error")) for r in case_rows),
        }
        return report, write_report(report, output_dir)
    finally:
        if owned_engine is not None:
            await owned_engine.dispose()
