import asyncio
from pathlib import Path
from app.config import Settings, get_settings
from app.database.session import create_async_engine_from_settings, create_session_factory
from app.knowledge.consistency import KnowledgeConsistencyChecker
from app.knowledge.mining import ConversationKnowledgeExtractor
from app.knowledge.model_backends import build_embedder, build_reranker
from app.knowledge.query_understanding import IdentityQueryUnderstanding
from app.knowledge.vector_store import MilvusKnowledgeStore
from app.llm import create_chat_model
from app.schemas import KnowledgeMiningResult
from app.services.knowledge_admin import KnowledgeAdminService
from scripts._common import ROOT, build_hybrid_search, cli

def build_knowledge_admin_service(settings: Settings, session_factory, *, batch_size: int | None = None) -> KnowledgeAdminService:
    model, embedder, store, reranker = create_chat_model(settings), build_embedder(settings), MilvusKnowledgeStore.from_settings(settings), build_reranker(settings)
    search = build_hybrid_search(session_factory, settings, IdentityQueryUnderstanding(), embedder=embedder, vector_store=store, reranker=reranker)
    cal = Path(settings.evidence_calibration_path)
    return KnowledgeAdminService(session_factory, embedder, store, search, documents_root=ROOT / "knowledge", vectorize_batch_size=settings.vectorize_batch_size,
                                 conversation_extractor=ConversationKnowledgeExtractor(model, method=settings.structured_output_method),
                                 conversation_batch_size=batch_size or settings.conversation_mining_batch_size,
                                 calibration_path=cal if cal.is_absolute() else ROOT / cal,
                                 consistency_checker=KnowledgeConsistencyChecker(search, model, method=settings.structured_output_method))

async def run(batch_size: int | None = None, *, vectorize_after: bool = False) -> KnowledgeMiningResult:
    settings = get_settings()
    engine = create_async_engine_from_settings(settings)
    try:
        return await build_knowledge_admin_service(settings, create_session_factory(engine), batch_size=batch_size).mine_conversations(vectorize_after=vectorize_after)
    finally:
        await engine.dispose()

def main() -> None:
    p, args = cli(("--batch-size", {"type": int, "default": None}), ("--vectorize", {"action": "store_true", "help": "Vectorize promoted conversation chunks immediately after mining"}))
    if args.batch_size is not None and args.batch_size <= 0:
        p.error("--batch-size must be positive")
    r = asyncio.run(run(args.batch_size, vectorize_after=args.vectorize))
    print(f"conversations={r.conversations} extracted={r.extracted} kept={r.kept} discarded={r.discarded} vectorized={r.vectorized}")
if __name__ == "__main__":
    main()
