import asyncio
from app.knowledge.vectorization import vectorize_pending
from scripts._common import run_vector_op

async def run() -> int:
    return await run_vector_op(vectorize_pending, with_commit=True)

def main() -> None:
    print(f"vectorized={asyncio.run(run())} status=done")

if __name__ == "__main__":
    main()
