"""Run one knowledge query through the configured retrieval backend, Milvus, and MySQL."""

import argparse
import asyncio
import json

from app.config import get_settings
from app.database.session import create_async_engine_from_settings, create_session_factory
from app.knowledge.model_backends import build_embedder, build_reranker
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.search import HybridKnowledgeSearch, RetrievalStrategy
from app.knowledge.vector_store import MilvusKnowledgeStore
from app.llm import create_chat_model


async def run(query: str, strategy: RetrievalStrategy) -> dict[str, object]:
    settings = get_settings()
    engine = create_async_engine_from_settings(settings)
    factory = create_session_factory(engine)
    search = HybridKnowledgeSearch(
        factory,
        build_embedder(settings),
        MilvusKnowledgeStore.from_settings(settings),
        build_reranker(settings),
        QueryUnderstandingService(
            create_chat_model(settings), method=settings.structured_output_method
        ),
        confidence_threshold=settings.knowledge_rerank_threshold,
        dense_limit=settings.dense_recall_limit,
        bm25_limit=settings.bm25_recall_limit,
        rerank_limit=settings.rerank_limit,
    )
    try:
        result = await search.retrieve(query, strategy=strategy, limit=10)
        return {
            "strategy": result.strategy.value,
            "normalized_query": result.query_plan.normalized_query,
            "confident": result.confident,
            "matches": [
                {
                    "chunk_id": match.chunk.id,
                    "question": match.chunk.questions,
                    "answer": match.chunk.answer,
                    "category": match.chunk.category,
                    "score": match.score,
                }
                for match in result.matches
            ],
        }
    finally:
        await engine.dispose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query")
    parser.add_argument(
        "--strategy",
        choices=[strategy.value for strategy in RetrievalStrategy],
        default=RetrievalStrategy.HYBRID_RERANK.value,
    )
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(run(args.query, RetrievalStrategy(args.strategy))),
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
