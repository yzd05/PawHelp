import asyncio
from pathlib import Path
from app.knowledge.ingestion import ingest_curated_knowledge
from scripts._common import async_db, cli

async def run(documents_root: Path) -> int:
    async with async_db() as (_, factory):
        async with factory() as session, session.begin():
            return await ingest_curated_knowledge(session, documents_root)

def main() -> None:
    _, args = cli(("--documents", {"type": Path, "default": Path("knowledge")}))
    print(f"ingested={asyncio.run(run(args.documents))} status=pending")

if __name__ == "__main__":
    main()
