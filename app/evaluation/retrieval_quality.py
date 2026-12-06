from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
import csv
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.chat import text_from_chunk
from app.database.models import KnowledgeChunk
from app.knowledge.evidence import EvidenceSufficiencyChecker
from app.knowledge.pipeline import KnowledgeEvidencePipeline
from app.knowledge.query_understanding import QueryPlan
from app.knowledge.search import HybridKnowledgeSearch, RetrievalResult, RetrievalStrategy
from app.repositories.quality import QualityRepository

REFUSAL = "抱歉，当前知识库没有足够证据回答这个问题，我不会猜测。"
_CSV_FIELDS = {"id": "id", "bucket": "桶(bucket)", "query": "问题(query)", "section": "期望章节(expect_section)", "points": "标准要点(expect_points)", "refuse": "应拒答(should_refuse)"}
_CSV_DIFFICULTY = {"A_policy": "easy", "B_model": "medium", "C_colloquial": "medium", "D_absent": "hard", "E_multi": "hard", "F_identifier": "medium"}

class EvalCase(BaseModel):
    case_id: str
    query: str
    query_type: str
    difficulty: str
    relevant_chunk_ids: list[int] = Field(default_factory=list)
    relevant_questions: list[str] = Field(default_factory=list)
    relevant_sections: list[str] = Field(default_factory=list)
    relevant_section_groups: list[list[str]] = Field(default_factory=list)
    expected_points: list[str] = Field(default_factory=list)
    reference_answer: str
    expected_answerable: bool
    categories: list[str] = Field(default_factory=list)
    content_types: list[str] = Field(default_factory=list)

class FaithfulnessDecision(BaseModel):
    faithful: bool
    score: float = Field(ge=0, le=1)
    reason: str

class CoverageDecision(BaseModel):
    covered_count: int = Field(ge=0)

@dataclass(frozen=True)
class CaseResult:
    case_id: str
    query: str
    query_type: str
    difficulty: str
    strategy: str
    relevant_chunk_ids: list[int]
    retrieved_chunk_ids: list[int]
    recall_at_k: float
    reciprocal_rank: float
    answer: str
    refused: bool | None
    faithfulness: float | None
    faithful: bool | None
    faithfulness_reason: str
    citations: list[dict[str, object]]
    expected_answerable: bool = True
    expected_points: tuple[str, ...] = ()
    evidence_coverage: float = 0.0
    answer_completeness: float | None = None
    relevant_chunk_groups: tuple[tuple[int, ...], ...] = ()
    answer_coverage: float | None = None
    generation_status: str = "completed"
    generation_error: str = ""
    coverage_status: str = "not_run"
    faithfulness_status: str = "not_run"
    ledger_error: str = ""
    evidence_confidence: dict | None = None

@dataclass(frozen=True)
class ResolvedGroundTruth:
    chunk_ids: list[int]
    groups: tuple[tuple[int, ...], ...] = ()

def recall_at_k(retrieved_ids: Sequence[int], relevant_ids: Sequence[int], *, k: int) -> float:
    relevant = set(relevant_ids)
    return (1.0 if not retrieved_ids else 0.0) if not relevant else len(relevant.intersection(retrieved_ids[:k])) / len(relevant)

def reciprocal_rank(retrieved_ids: Sequence[int], relevant_ids: Sequence[int], *, k: int | None = None) -> float:
    relevant, window = set(relevant_ids), (retrieved_ids[:k] if k is not None else retrieved_ids)
    return next((1.0 / rank for rank, cid in enumerate(window, 1) if cid in relevant), 0.0)

def group_retrieval_scores(retrieved_ids: Sequence[int], groups: Sequence[Sequence[int]], *, k: int) -> tuple[float, float]:
    if not groups:
        return 0.0, 0.0
    ranks = [next((rank for rank, cid in enumerate(retrieved_ids[:k], 1) if cid in group), 0) for group in groups]
    return sum(0 < r <= k for r in ranks) / len(ranks), sum(1.0 / r for r in ranks if 0 < r <= k) / len(ranks)

def load_cases(path: Path) -> list[EvalCase]:
    if path.suffix.lower() != ".csv":
        cases: list[EvalCase] = []
        for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    cases.append(EvalCase.model_validate_json(line))
                except Exception as error:
                    raise ValueError(f"invalid evaluation case at line {line_no}") from error
        return cases
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if (missing := set(_CSV_FIELDS.values()).difference(reader.fieldnames or ())):
            raise ValueError(f"evaluation CSV is missing columns: {sorted(missing)}")
        cases = []
        for line_no, row in enumerate(reader, 2):
            try:
                bucket, refuse = (row[_CSV_FIELDS["bucket"]] or "").strip(), (row[_CSV_FIELDS["refuse"]] or "").strip() == "是"
                points = [p.strip() for p in re.split(r"\s*[|+]\s*", row[_CSV_FIELDS["points"]] or "") if p.strip()]
                groups = [a for req in re.split(r"\s*\+\s*", row[_CSV_FIELDS["section"]] or "") if (a := [p.strip() for p in re.split(r"\s*[|/]\s*", req) if p.strip()])]
                cases.append(EvalCase(case_id=(row[_CSV_FIELDS["id"]] or "").strip(), query=(row[_CSV_FIELDS["query"]] or "").strip(), query_type=bucket, difficulty=_CSV_DIFFICULTY.get(bucket, "medium"), relevant_sections=[s for g in groups for s in g], relevant_section_groups=groups, expected_points=points, reference_answer=REFUSAL if refuse else "；".join(points), expected_answerable=not refuse))
            except Exception as error:
                raise ValueError(f"invalid evaluation CSV row at line {line_no}") from error
        return cases

def _json_messages(system: str, payload: dict[str, object]) -> list[BaseMessage]:
    return [SystemMessage(content=system), HumanMessage(content=json.dumps(payload, ensure_ascii=False))]

class CachedQueryPlanner:
    def __init__(self, delegate) -> None:
        self._delegate, self._cache, self._locks = delegate, {}, {}

    async def understand(self, query: str) -> QueryPlan:
        if query not in self._cache:
            async with self._locks.setdefault(query, asyncio.Lock()):
                if query not in self._cache:
                    self._cache[query] = await self._delegate.understand(query)
        return self._cache[query]

class RetrievalQualityEvaluator:
    def __init__(self, *, search: HybridKnowledgeSearch, model: Any, session_factory: async_sessionmaker[AsyncSession], structured_output_method: str, judge_model: str, top_k: int = 10, metric_k: int = 5, concurrency: int = 5, call_timeout_seconds: float = 45.0, retry_delay_seconds: float = 2.0, evidence_checker: EvidenceSufficiencyChecker | None = None, evaluation_source_paths: Sequence[str] | None = None, evidence_pipeline: KnowledgeEvidencePipeline | None = None) -> None:
        self._search, self._model, self._session_factory, self._structured_output_method, self._judge_model, self._evidence_pipeline = search, model, session_factory, structured_output_method, judge_model, evidence_pipeline
        self._top_k, self._metric_k, self._concurrency, self._call_timeout_seconds, self._retry_delay_seconds = top_k, max(1, metric_k), max(1, concurrency), call_timeout_seconds, retry_delay_seconds
        self._evaluation_source_paths = tuple(evaluation_source_paths) if evaluation_source_paths is not None else None
        self._evidence_checker = evidence_checker or EvidenceSufficiencyChecker(model, method=structured_output_method)

    async def run(self, cases: Sequence[EvalCase], *, strategies: Sequence[RetrievalStrategy] = tuple(RetrievalStrategy), generate_answers: bool = True, generation_strategies: Sequence[RetrievalStrategy] | None = None) -> dict[str, object]:
        resolved, corpus_ids = await self._resolve_ground_truth(cases)
        sem, opts = asyncio.Semaphore(self._concurrency), ({"allowed_chunk_ids": corpus_ids} if corpus_ids is not None else {})

        async def prepare(case: EvalCase, strategy: RetrievalStrategy):
            gen = generate_answers and (case.expected_answerable or strategy is RetrievalStrategy.HYBRID_RERANK) and (generation_strategies is None or strategy in generation_strategies)
            async with sem:
                if self._evidence_pipeline is not None and strategy is RetrievalStrategy.HYBRID_RERANK and gen:
                    ret = await self._evidence_pipeline.retrieve(case.query, categories=case.categories, content_types=case.content_types, **opts)
                    return case, resolved[case.case_id], ret.result, gen, ret.confidence
                result = await self._search.retrieve(case.query, strategy=strategy, limit=self._top_k, categories=case.categories, content_types=case.content_types, **opts)
            return case, resolved[case.case_id], result, gen, None

        async def score(job) -> CaseResult:
            async with sem:
                return await self._score_case(job[0], job[1], job[2], generate_answer=job[3], evidence_confidence=job[4])

        jobs = await asyncio.gather(*(prepare(c, s) for c in cases for s in strategies))
        results = list(await asyncio.gather(*(score(j) for j in jobs)))
        attempted = [r for r in results if r.expected_answerable and r.generation_status != "not_run"]
        if generate_answers and attempted and all(r.generation_status == "failed" for r in attempted):
            raise RuntimeError("全部答案生成调用失败；保留上一份评估报告")
        return build_report(results)

    async def _resolve_ground_truth(self, cases: Sequence[EvalCase]) -> tuple[dict[str, ResolvedGroundTruth], list[int] | None]:
        resolved: dict[str, ResolvedGroundTruth] = {}
        async with self._session_factory() as session:
            query = select(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "done")
            if self._evaluation_source_paths is not None:
                query = query.where(KnowledgeChunk.source_kind == "markdown", KnowledgeChunk.source_path.in_(self._evaluation_source_paths))
            chunks = list(await session.scalars(query))
            corpus_ids = sorted(r.id for r in chunks) if self._evaluation_source_paths is not None else None
            if corpus_ids == []:
                raise ValueError("评测知识库没有已向量化的指定 Markdown 知识块；请先重建并向量化知识库")
            for case in cases:
                ids = set(case.relevant_chunk_ids) | ({r.id for r in chunks if r.questions in case.relevant_questions} if case.relevant_questions else set())
                if case.relevant_section_groups:
                    matched = matching_evidence_groups(case, chunks) if self._evaluation_source_paths is not None else [[r for r in chunks if any(_section_matches(a, r) for a in aliases)] for aliases in case.relevant_section_groups]
                    groups = tuple(tuple(sorted({r.id for r in g})) for g in matched)
                    ids.update(cid for g in groups for cid in g)
                else:
                    groups = ()
                    ids.update(r.id for s in case.relevant_sections for r in chunks if _section_matches(s, r))
                if self._evaluation_source_paths is not None and case.expected_answerable and any(not g for g in groups):
                    raise ValueError(f"评测题 {case.case_id} 的期望章节在本次评测知识库中没有对应知识块")
                resolved[case.case_id] = ResolvedGroundTruth(sorted(ids), groups)
        return resolved, corpus_ids

    async def _score_case(self, case: EvalCase, ground_truth: ResolvedGroundTruth, result: RetrievalResult, *, generate_answer: bool, evidence_confidence: dict | None = None) -> CaseResult:
        eval_k = min(self._metric_k, self._top_k)
        top = result.matches[:eval_k]
        retrieved_ids = [m.chunk.id for m in top]
        citations = self._evidence_pipeline.evidence(top) if evidence_confidence is not None else [{"n": i, "chunk_id": m.chunk.id, "section_path": m.chunk.section_path, "question": m.chunk.questions, "answer": m.chunk.answer, "score": m.score} for i, m in enumerate(top, 1)]
        evidence_coverage = point_coverage("\n".join(str(c["answer"]) for c in citations), case.expected_points)
        answer, gen_status, errors, is_hr = "", "not_run", [], result.strategy is RetrievalStrategy.HYBRID_RERANK
        if generate_answer:
            checked = await self._evidence_checker.check(case.query, citations) if (evidence_confidence is None and not case.expected_answerable and is_hr and result.matches and result.confident) else None
            if (evidence_confidence and evidence_confidence.get("check_failed")) or (checked and checked.check_failed):
                gen_status, errors = "failed", ["EvidenceCheckUnavailable"]
            elif not result.matches or (is_hr and not result.confident) or (checked and not checked.useful):
                answer, gen_status = REFUSAL, "completed"
            else:
                generated, err = await self._try_model_call(lambda: self._generate(case.query, citations))
                answer, gen_status = (generated, "completed") if generated is not None else ("", "failed")
                if err:
                    errors.append(err)
        refused = answer.strip() == REFUSAL if gen_status == "completed" else None
        answer_coverage, cov_status, decision, faith_status, ledger_error = None, "not_run", None, "not_run", ""
        if gen_status == "completed" and case.expected_answerable:
            if refused or not case.expected_points:
                answer_coverage, cov_status = (0.0 if refused else 1.0), "completed"
            else:
                covered, err = await self._try_model_call(lambda: self._judge_coverage(case.query, answer, case.expected_points))
                answer_coverage, cov_status = (min(covered.covered_count, len(case.expected_points)) / len(case.expected_points), "completed") if covered is not None else (None, "failed")
                if err:
                    errors.append(f"coverage: {err}")
            if is_hr:
                if refused:
                    decision = FaithfulnessDecision(faithful=True, score=1.0, reason="答案为明确拒答，没有添加证据外事实")
                else:
                    decision, err = await self._try_model_call(lambda: self._judge(case.query, answer, citations))
                    if err:
                        errors.append(f"faithfulness: {err}")
                faith_status = "completed" if decision is not None else "failed"
                if decision is not None and not decision.faithful:
                    try:
                        async with self._session_factory() as session, session.begin():
                            await QualityRepository(session).upsert_faith_case(eval_id=case.case_id, bucket=case.query_type, query=case.query, strategy=result.strategy.value, answer=answer, reason=decision.reason, citations=citations, judge_model=self._judge_model)
                    except Exception as error:
                        ledger_error = type(error).__name__
        rel_ids = ground_truth.chunk_ids
        recall, rank = group_retrieval_scores(retrieved_ids, ground_truth.groups, k=eval_k) if ground_truth.groups else (recall_at_k(retrieved_ids, rel_ids, k=eval_k), reciprocal_rank(retrieved_ids, rel_ids, k=eval_k))
        completeness = (point_coverage(answer, case.expected_points) if case.expected_answerable else float(refused)) if gen_status == "completed" else None
        return CaseResult(case.case_id, case.query, case.query_type, case.difficulty, result.strategy.value, rel_ids, retrieved_ids, recall, rank, answer, refused, decision.score if decision else None, decision.faithful if decision else None, decision.reason if decision else "", citations, case.expected_answerable, tuple(case.expected_points), evidence_coverage, completeness, ground_truth.groups, answer_coverage, gen_status, "; ".join(errors), cov_status, faith_status, ledger_error, evidence_confidence)

    async def _try_model_call(self, factory: Callable[[], Awaitable[Any]]) -> tuple[Any, str]:
        for attempt in range(2):
            try:
                return await asyncio.wait_for(factory(), timeout=self._call_timeout_seconds), ""
            except Exception as error:
                if attempt:
                    return None, type(error).__name__
                await asyncio.sleep(self._retry_delay_seconds)

    async def _invoke_structured(self, schema: type[BaseModel], messages: list[BaseMessage]):
        return schema.model_validate(await self._model.with_structured_output(schema, method=self._structured_output_method).ainvoke(messages))

    async def _judge_coverage(self, query: str, answer: str, expected_points: Sequence[str]) -> CoverageDecision:
        return await self._invoke_structured(CoverageDecision, coverage_messages(query, answer, expected_points))

    async def _generate(self, query: str, citations: Sequence[dict[str, object]]) -> str:
        messages = _json_messages("仅根据证据回答客服问题。每个事实都必须带对应 [n] 引用；证据不足时只输出固定拒答。禁止承诺到账、退款、赔付或送达时间。", {"query": query, "evidence": list(citations), "refusal": REFUSAL})
        return "".join([t async for chunk in self._model.astream(messages) if (t := text_from_chunk(chunk))]).strip() or REFUSAL

    async def _judge(self, query: str, answer: str, citations: Sequence[dict[str, object]]) -> FaithfulnessDecision:
        return await self._invoke_structured(FaithfulnessDecision, faithfulness_messages(query, answer, citations))

def _normalize_match_text(value: str) -> str:
    return re.sub(r"[^\w]+", "", value, flags=re.UNICODE).casefold()

def _section_matches(section: str, row: KnowledgeChunk) -> bool:
    expected = _normalize_match_text(section)
    return bool(expected) and any(expected in _normalize_match_text(c) for c in (row.questions, row.section_path or "") if c)

def matching_section_rows(alias: str, rows: Sequence[Any]) -> list[Any]:
    label = _normalize_match_text(alias)
    return [r for r in rows if _normalize_match_text(r.questions) == label] or [r for r in rows if label in _normalize_match_text(r.questions)]

def matching_evidence_groups(case: EvalCase, rows: Sequence[Any]) -> list[list[Any]]:
    pts = [_normalize_match_text(p) for p in case.expected_points]
    return [[r for r in rows if id(r) in {id(x) for a in aliases for x in matching_section_rows(a, rows)} and any(p in _normalize_match_text(r.answer) for p in pts)] for aliases in case.relevant_section_groups]

def point_coverage(text: str, points: Sequence[str]) -> float:
    norm = _normalize_match_text(text)
    return sum(_normalize_match_text(p) in norm for p in points) / len(points) if points else 1.0

def faithfulness_messages(query: str, answer: str, citations: Sequence[dict[str, object]]) -> list[BaseMessage]:
    return _json_messages("只返回一个 JSON 对象，字段必须且只能是：faithful（布尔值）、score（0 到 1 的数字）、reason（字符串）。faithful 仅在回答中的全部事实都被给定证据支持时为 true。遗漏不是编造；新增政策、数值、时间、状态或承诺是编造。", {"query": query, "answer": answer, "evidence": list(citations)})

def coverage_messages(query: str, answer: str, expected_points: Sequence[str]) -> list[BaseMessage]:
    return _json_messages("只返回 JSON 对象，字段 covered_count 为非负整数。数出客服答案正确覆盖了多少项标准要点；遗漏、答错或编造的要点不计。不得因为关键词相似就把事实不符的要点计入。", {"query": query, "answer": answer, "expected_points": list(expected_points)})

def _mean_available(values: Sequence[float | None]) -> float | None:
    scored = [v for v in values if v is not None]
    return sum(scored) / len(scored) if scored else None

def _summary(rows: Sequence[CaseResult]) -> dict[str, float | int | None]:
    ans, ref, judged = [r for r in rows if r.expected_answerable], [r for r in rows if not r.expected_answerable], [r for r in rows if r.faithfulness_status == "completed"]
    ref_scored, ans_scored = [r for r in ref if r.refused is not None], [r for r in ans if r.refused is not None]
    return {
        "cases": len(rows), "recall_at_k": _mean_available([r.recall_at_k for r in ans]) or 0.0, "mrr": _mean_available([r.reciprocal_rank for r in ans]) or 0.0,
        "evidence_coverage": _mean_available([r.evidence_coverage for r in ans]) or 0.0, "answer_completeness": _mean_available([r.answer_completeness for r in ans]),
        "answer_coverage": _mean_available([r.answer_coverage for r in ans]), "faithfulness": _mean_available([r.faithfulness for r in judged]),
        "refusal_accuracy": _mean_available([float(bool(r.refused)) for r in ref_scored]), "false_refusal_rate": _mean_available([float(bool(r.refused)) for r in ans_scored]),
        "generation_completed": sum(r.generation_status == "completed" for r in rows), "generation_failed": sum(r.generation_status == "failed" for r in rows),
        "coverage_scored": sum(r.answer_coverage is not None for r in rows), "coverage_failed": sum(r.coverage_status == "failed" for r in rows),
        "faithfulness_scored": len(judged), "faithfulness_failed": sum(r.faithfulness_status == "failed" for r in rows),
        "refusal_scored": len(ref_scored), "ledger_failed": sum(bool(r.ledger_error) for r in rows),
    }

def build_report(results: Sequence[CaseResult]) -> dict[str, object]:
    by_s, by_q, by_d = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in results:
        by_s[row.strategy].append(row)
        by_q[f"{row.strategy}:{row.query_type}"].append(row)
        by_d[f"{row.strategy}:{row.difficulty}"].append(row)
    return {
        "dataset": {"total_cases": len({r.case_id for r in results}), "answerable_cases": len({r.case_id for r in results if r.expected_answerable}), "refusal_cases": len({r.case_id for r in results if not r.expected_answerable})},
        **{name: {k: _summary(v) for k, v in grp.items()} for name, grp in (("strategies", by_s), ("by_query_type", by_q), ("by_difficulty", by_d))},
        "cases": [asdict(r) for r in results],
    }

def render_markdown(report: dict[str, object]) -> str:
    def fmt(v: object) -> str:
        return "—" if v is None else f"{float(v):.3f}"
    def items(key: str):
        mapping = report.get(key)
        return ((k, v if isinstance(v, dict) else {}) for k, v in (mapping.items() if isinstance(mapping, dict) else ()))
    lines = ["# retrieval 四策略检索与生成质量报告", "", "## 总体", "", "| 策略 | Recall@5 | MRR | 证据覆盖 | 答案语义覆盖 | Faithfulness | 拒答正确率 | 未评上 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    lines.extend(f"| {name} | {' | '.join(fmt(v.get(k)) for k in ('recall_at_k', 'mrr', 'evidence_coverage', 'answer_coverage', 'faithfulness', 'refusal_accuracy'))} | {v.get('generation_failed', 0)} |" for name, v in items("strategies"))
    for heading, key in (("按 Query 类型", "by_query_type"), ("按难度", "by_difficulty")):
        lines.extend(["", f"## {heading}", "", "| 分桶 | Recall@K | MRR | Faithfulness |", "|---|---:|---:|---:|"])
        lines.extend(f"| {name} | {fmt(v.get('recall_at_k'))} | {fmt(v.get('mrr'))} | {fmt(v.get('faithfulness'))} |" for name, v in items(key))
    return "\n".join(lines) + "\n"

def write_report(report: dict[str, object], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path, md_path = output_dir / "retrieval-evaluation.json", output_dir / "retrieval-evaluation.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
