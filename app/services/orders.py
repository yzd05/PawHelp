from collections import OrderedDict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from weakref import WeakKeyDictionary

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.repositories.orders import OrderRepository

_MAX_CACHED_USERS = 4096
_SEEDED_BY_FACTORY: WeakKeyDictionary[object, OrderedDict[str, None]] = WeakKeyDictionary()


def _seeded_cache(session_factory: object, fallback: OrderedDict[str, None]) -> OrderedDict[str, None]:
    try:
        return _SEEDED_BY_FACTORY.setdefault(session_factory, OrderedDict())
    except TypeError:
        return fallback


class OrderData:
    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory, self._local_seeded = session_factory, OrderedDict()

    @asynccontextmanager
    async def _repository(self, user_id: str) -> AsyncIterator[OrderRepository]:
        cache = _seeded_cache(self._session_factory, self._local_seeded)
        async with self._session_factory() as session:
            if user_id not in cache:
                async with session.begin():
                    await OrderRepository(session).seed_demo(user_id)
                if user_id:
                    cache[user_id] = None
                    cache.move_to_end(user_id)
                    while len(cache) > _MAX_CACHED_USERS:
                        cache.popitem(last=False)
            else:
                cache.move_to_end(user_id)
            async with session.begin():
                yield OrderRepository(session)

    async def list_orders(self, user_id: str) -> list[dict[str, object]]:
        async with self._repository(user_id) as repo:
            rows = await repo.list_owned(user_id)
        if not rows and user_id:
            _seeded_cache(self._session_factory, self._local_seeded).pop(user_id, None)
            async with self._repository(user_id) as repo:
                return await repo.list_owned(user_id)
        return rows

    async def get_order(self, user_id: str, order_id: str) -> dict[str, object]:
        async with self._repository(user_id) as repo:
            return await repo.get_owned(user_id, order_id)

    async def get_logistics(
        self, user_id: str, *, order_id: str | None = None, tracking_no: str | None = None
    ) -> dict[str, object]:
        async with self._repository(user_id) as repo:
            return await repo.get_logistics(user_id, order_id=order_id, tracking_no=tracking_no)
