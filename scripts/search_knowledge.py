import asyncio
import json
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.search import RetrievalStrategy
from app.llm import create_chat_model
from scripts._common import async_db, build_hybrid_search, cli

async def run(query: str, strategy: RetrievalStrategy) -> dict[str, object]:
    async with async_db() as (settings, factory):
        qu = QueryUnderstandingService(create_chat_model(settings), method=settings.structured_output_method)
        res = await build_hybrid_search(factory, settings, qu).retrieve(query, strategy=strategy, limit=10)
        return {"strategy": res.strategy.value, "normalized_query": res.query_plan.normalized_query, "confident": res.confident,
                "matches": [{"chunk_id": m.chunk.id, "question": m.chunk.questions, "answer": m.chunk.answer, "category": m.chunk.category, "score": m.score} for m in res.matches]}

def main() -> None:
    _, args = cli(("query",), ("--strategy", {"choices": [s.value for s in RetrievalStrategy], "default": RetrievalStrategy.HYBRID_RERANK.value}))
    print(json.dumps(asyncio.run(run(args.query, RetrievalStrategy(args.strategy))), ensure_ascii=False))
if __name__ == "__main__":
    main()
