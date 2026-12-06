from collections import Counter
from collections.abc import Sequence
import hashlib
from pathlib import Path

from app.database.models import KnowledgeChunk
from app.evaluation.retrieval_quality import EvalCase, _normalize_match_text, matching_evidence_groups, matching_section_rows
from app.knowledge.chunking import chunk_markdown
from app.repositories.knowledge import knowledge_identity

EVALUATION_SOURCES = {
    path: kind
    for kind, paths in (
        ("manual", ("manuals/after-sales.md", "manuals/app-devices.md", "manuals/camera-guide.md", "manuals/error-codes.md", "manuals/feeder-guide.md", "manuals/fountain-care.md", "manuals/heating-and-cat-tree.md", "manuals/litter-box-care.md")),
        ("policy", ("policies/account-security.md", "policies/invoice-rules.md", "policies/logistics-exceptions.md", "policies/points-coupons.md", "policies/returns.md")),
        ("faq", ("product-faq/accessories.md", "product-faq/models.md", "product-faq/shipping.md")),
    )
    for path in paths
}
KNOWLEDGE_ROOT = Path(__file__).resolve().parents[2] / "knowledge"

def _load_sourced_drafts(knowledge_root: Path) -> list[tuple[str, object]]:
    return [(rel, draft) for rel, kind in EVALUATION_SOURCES.items() for draft in chunk_markdown((knowledge_root / rel).read_text(encoding="utf-8"), content_type=kind)]

def evaluation_corpus_sha256(knowledge_root: Path = KNOWLEDGE_ROOT) -> str:
    digest = hashlib.sha256()
    for rel in EVALUATION_SOURCES:
        digest.update(rel.encode("utf-8") + b"\0" + (knowledge_root / rel).read_bytes() + b"\0")
    return digest.hexdigest()

def validate_evaluation_corpus(rows: Sequence[KnowledgeChunk], *, knowledge_root: Path = KNOWLEDGE_ROOT) -> list[int]:
    expected = Counter((rel, knowledge_identity(d.questions, d.answer)) for rel, d in _load_sourced_drafts(knowledge_root))
    scoped = [r for r in rows if r.source_kind == "markdown" and r.source_path in EVALUATION_SOURCES]
    actual = Counter((r.source_path, knowledge_identity(r.questions, r.answer)) for r in scoped if r.vectorize_status == "done")
    if actual != expected or len(scoped) != sum(expected.values()):
        missing, extra, pending = sum((expected - actual).values()), sum((actual - expected).values()), sum(r.vectorize_status != "done" for r in scoped)
        raise ValueError(f"评测知识库与当前评测 Markdown 不一致：缺失或未更新 {missing} 块，多余或旧版 {extra} 块，待向量化 {pending} 块。请先在知识库工作台同步材料并补齐向量，再运行评测。")
    return sorted(r.id for r in scoped)

def validate_evaluation_cases(cases: Sequence[EvalCase], *, knowledge_root: Path = KNOWLEDGE_ROOT) -> None:
    sourced = _load_sourced_drafts(knowledge_root)
    drafts, problems = [d for _, d in sourced], []
    for case in cases:
        if not case.expected_answerable:
            if case.expected_points or case.relevant_section_groups:
                problems.append(f"{case.case_id}: 拒答题不应有标准答案或章节")
            continue
        groups = matching_evidence_groups(case, drafts)
        if not case.expected_points or not groups or any(not g for g in groups):
            problems.append(f"{case.case_id}: 缺少标准要点或找不到期望章节")
            continue
        for aliases in case.relevant_section_groups:
            for alias in aliases:
                matched_ids = {id(row) for row in matching_section_rows(alias, drafts)}
                sections = {(path, draft.questions) for path, draft in sourced if id(draft) in matched_ids}
                if len(sections) != 1:
                    problems.append(f"{case.case_id}: 章节别名 {alias} 对应 {len(sections)} 个末级章节")
        evidence = _normalize_match_text("\n".join(d.answer for g in groups for d in g))
        problems.extend(f"{case.case_id}: 要点无精确章节证据：{p}" for p in case.expected_points if _normalize_match_text(p) not in evidence)
    if problems:
        raise ValueError("评测集与现行知识文档未对齐：" + "；".join(problems[:8]))
