import asyncio
import hashlib
from pathlib import Path
from app.config import get_settings
from app.evaluation.retrieval_quality import load_cases
from app.evaluation.runtime import DEFAULT_EVAL_CASES_PATH
from app.knowledge.confidence import EvidenceGate, calibrate, kept_entries_sha256, scoring_fingerprint
from app.knowledge.pipeline import KnowledgeEvidencePipeline, QuestionSplitter
from app.knowledge.query_understanding import QueryUnderstandingService
from app.llm import create_chat_model
from app.repositories.knowledge import KnowledgeRepository
from scripts._common import async_db, build_hybrid_search, cli, read_json, require, sha256_lf, write_json

KNOWLEDGE_ROOT = Path("knowledge")
SERVED_COLLECTION = "served path: model query rewrite + question split + whole knowledge base, knowledge intent; policy-intent extra queries and content filter are not covered"

async def collect(output: Path, case_ids: set[str] | None) -> None:
    async with async_db() as (settings, factory):
        model = create_chat_model(settings)
        search = build_hybrid_search(factory, settings, QueryUnderstandingService(model, method=settings.structured_output_method))
        pipe = KnowledgeEvidencePipeline(search, EvidenceGate(settings, KNOWLEDGE_ROOT), None, QuestionSplitter(model, method=settings.structured_output_method), top_k=settings.rerank_top_k)
        cases, limit = [c for c in load_cases(DEFAULT_EVAL_CASES_PATH) if case_ids is None or c.case_id in case_ids], asyncio.Semaphore(4)
        async def served(case):
            async with limit:
                _, matches, queries = await pipe.gather(case.query)
            return {"case_id": case.case_id, "question": case.query, "queries": queries, "evidence": pipe.evidence(matches), "expected_points": case.expected_points, "expected_answerable": case.expected_answerable, "sufficient": None}
        rows = await asyncio.gather(*(served(c) for c in cases))
        async with factory() as session:
            kept = await KnowledgeRepository(session).list_kept_entries()
    path = output / "evidence-labels.json"
    write_json(path, {"reranker_model": settings.reranker_model, "scoring_fingerprint": scoring_fingerprint(KNOWLEDGE_ROOT, settings), "dataset_sha256": hashlib.sha256(DEFAULT_EVAL_CASES_PATH.read_bytes()).hexdigest(),
                      "kept_entries_sha256": kept_entries_sha256(kept), "kept_entries_count": len(kept), "collection_mode": SERVED_COLLECTION, "rows": rows})
    print(f"collected {len(rows)} served-path cases -> {path}; sufficient=null until reviewed")

def main() -> None:
    _, args = cli(("--cases-from", {"type": Path, "nargs": "*", "help": "collect only the case IDs in these label files"}), ("--output-dir", {"type": Path, "default": Path("reports/confidence-calibration")}),
                  ("--validation-labels", {"type": Path, "help": "Frozen independent relevance-prefilter labels; never used to select threshold"}), ("--publish", {"type": Path, "default": Path("config/evidence-calibration.json")}),
                  exclusive=(("--collect", {"action": "store_true", "help": "served-path evidence; paid rewrite/split calls, no knowledge writes"}), ("--labels", {"type": Path, "help": "JSON with manually reviewed sufficient true/false labels, not suggested labels"})))
    if args.collect:
        asyncio.run(collect(args.output_dir, {r["case_id"] for p in args.cases_from for r in read_json(p)["rows"]} if args.cases_from else None))
        return
    data = read_json(args.labels)
    rows = [r for r in data["rows"] if type(r.get("sufficient")) is bool]
    require(data.get("label_scope") == "relevance_prefilter", "v2必须使用相关性粗筛标签；不得用完整性标签替代")
    require(data["scoring_fingerprint"] == scoring_fingerprint(KNOWLEDGE_ROOT, get_settings()), "标注时的评分输入（知识文档、检索代码、模型或检索参数）已变，禁止发布阈值")
    vdata = read_json(args.validation_labels) if args.validation_labels else None
    for key in (("label_scope", "reranker_model", "scoring_fingerprint", "dataset_sha256", "collection_mode") if vdata else ()):
        require(vdata.get(key) == data.get(key), f"独立验证版本/标签用途不一致: {key}")
    artifact = calibrate(rows, reranker_model=data["reranker_model"], scoring_hash=data["scoring_fingerprint"], dataset_hash=data["dataset_sha256"], validation_rows=vdata["rows"] if vdata else None)
    artifact.update({k: data.get(k) for k in ("collection_mode", "reviewer", "scope_limit", "kept_entries_sha256", "kept_entries_count")},
                    training_labels_sha256=sha256_lf(args.labels), validation_labels_sha256=sha256_lf(args.validation_labels) if args.validation_labels else None)
    write_json(args.publish, artifact)
    print(f"published {args.publish}; validation={artifact['validation']}")
if __name__ == "__main__":
    main()
