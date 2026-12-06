import asyncio
from app.knowledge.vectorization import rebuild_collection
from scripts._common import run_vector_op

async def run() -> int:
    return await run_vector_op(rebuild_collection)

def main() -> None:
    print(f"reindexed={asyncio.run(run())} collection=knowledge_hybrid")

if __name__ == "__main__":
    main()
