import argparse
from contextlib import asynccontextmanager
import hashlib
import json
from pathlib import Path
from app.config import get_settings
from app.database.session import create_async_engine_from_settings, create_session_factory

ROOT = Path(__file__).resolve().parents[1]
def require(cond: object, msg: str, exc: type[BaseException] = ValueError) -> None:
    if not cond:
        raise exc(msg)
def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))
def write_json(path: Path, data, *, indent: int = 2, trailing_newline: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + ("\n" if trailing_newline else ""), encoding="utf-8")
def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
def emit_json(payload: dict) -> None:
    print(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
def cli(*specs, exclusive=(), defaults=None):
    p = argparse.ArgumentParser()
    for target, items in ((p, specs), *((p.add_mutually_exclusive_group(required=defaults is None), exclusive) for _ in (0,) if exclusive)):
        for name, *kw in items:
            target.add_argument(name, **(kw[0] if kw else {}))
    if defaults:
        p.set_defaults(**defaults)
    return p, p.parse_args()
@asynccontextmanager
async def async_db(settings=None):
    cfg = settings or get_settings()
    engine = create_async_engine_from_settings(cfg)
    try:
        yield cfg, create_session_factory(engine)
    finally:
        await engine.dispose()
def build_hybrid_search(factory, settings, query_understanding, *, embedder=None, vector_store=None, reranker=None):
    from app.knowledge.model_backends import build_embedder, build_reranker
    from app.knowledge.search import HybridKnowledgeSearch
    from app.knowledge.vector_store import MilvusKnowledgeStore
    return HybridKnowledgeSearch(factory, embedder or build_embedder(settings), vector_store or MilvusKnowledgeStore.from_settings(settings), reranker or build_reranker(settings), query_understanding,
                                 confidence_threshold=settings.knowledge_rerank_threshold, dense_limit=settings.dense_recall_limit, bm25_limit=settings.bm25_recall_limit, rerank_limit=settings.rerank_limit)
async def run_vector_op(op, *, with_commit: bool = False) -> int:
    from app.knowledge.model_backends import build_embedder
    from app.knowledge.vector_store import MilvusKnowledgeStore
    from app.repositories.knowledge import KnowledgeRepository
    async with async_db() as (settings, factory):
        async with factory() as session:
            args = (KnowledgeRepository(session), build_embedder(settings), MilvusKnowledgeStore.from_settings(settings))
            return await op(*(args + ((session.commit,) if with_commit else ())), batch_size=settings.vectorize_batch_size)
