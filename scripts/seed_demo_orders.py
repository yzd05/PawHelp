import asyncio
from uuid import UUID
from sqlalchemy import select
from app.config import Settings
from app.database.models import Conversation
from app.repositories.orders import OrderRepository
from scripts._common import async_db, cli

async def seed(user_id: str | None) -> None:
    async with async_db(Settings()) as (_, factory):
        async with factory() as session:
            users = [user_id] if user_id else list(await session.scalars(select(Conversation.user_id).distinct()))
        initialized = 0
        for owner in users:
            async with factory() as session, session.begin():
                initialized += int(await OrderRepository(session).seed_demo(owner))
        print(f"Checked {len(users)} users; initialized {initialized}; existing records unchanged.")

def main() -> None:
    _, args = cli(("--user-id", {"type": UUID, "help": "Demo user UUID; default: all existing conversation owners"}))
    asyncio.run(seed(str(args.user_id) if args.user_id else None))

if __name__ == "__main__":
    main()
