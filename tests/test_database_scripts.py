from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any
import pytest
from app.schemas import KnowledgeMiningResult
import scripts.init_db as init_db
import scripts.mine_conversations as mine_conversations
import scripts.seed_demo_orders as seed_demo_orders
import scripts.show_context_budget as show_context_budget
from tests.fakes import AsyncCtx, DisposableEngine, FakeChatModel, async_val, fake_settings

ROOT = Path(__file__).resolve().parents[1]


def test_init_db_upgrades_head_and_retired_trap_scripts_are_removed(monkeypatch: Any) -> None:
    calls: list[tuple[object, str]] = []
    monkeypatch.setattr(init_db.command, "upgrade", lambda cfg, rev: calls.append((cfg, rev)))
    init_db.main()
    assert len(calls) == 1 and calls[0][1] == "head" and calls[0][0].config_file_name.endswith("alembic.ini")
    assert not (ROOT / "scripts" / "seed_db.py").exists() and not (ROOT / "scripts" / "seed_retrieval_eval_knowledge.py").exists()


async def test_mine_conversations_builder_and_run_wire_checker_and_dispose_engine(monkeypatch: Any) -> None:
    monkeypatch.setattr(mine_conversations, "create_chat_model", lambda s: FakeChatModel([]))
    monkeypatch.setattr(mine_conversations, "build_embedder", lambda *a, **kw: object())
    monkeypatch.setattr(mine_conversations, "build_reranker", lambda *a, **kw: object())
    monkeypatch.setattr(mine_conversations, "MilvusKnowledgeStore", SimpleNamespace(from_settings=lambda *a, **kw: object()))
    svc = mine_conversations.build_knowledge_admin_service(fake_settings(), lambda: None, batch_size=7)
    assert svc._consistency_checker is not None and svc._conversation_extractor is not None and svc._conversation_batch_size == 7

    engine, calls = DisposableEngine(), []

    def make_admin(s, f, *, batch_size=None):
        return SimpleNamespace(mine_conversations=lambda *, vectorize_after: (
            calls.append((batch_size, vectorize_after)),
            async_val(KnowledgeMiningResult(conversations=3, extracted=2, kept=1, discarded=1, vectorized=int(vectorize_after))),
        )[1])

    monkeypatch.setattr(mine_conversations, "get_settings", fake_settings)
    monkeypatch.setattr(mine_conversations, "create_async_engine_from_settings", lambda s: engine)
    monkeypatch.setattr(mine_conversations, "create_session_factory", lambda e: object())
    monkeypatch.setattr(mine_conversations, "build_knowledge_admin_service", make_admin)
    result = await mine_conversations.run(batch_size=5, vectorize_after=True)
    assert calls == [(5, True)] and engine.dispose_calls == 1
    assert (result.conversations, result.extracted, result.kept, result.discarded, result.vectorized) == (3, 2, 1, 1, 1)


async def test_show_context_budget_and_seed_demo_orders(monkeypatch: Any) -> None:
    engine = DisposableEngine()
    monkeypatch.setattr(show_context_budget, "get_settings", lambda: fake_settings(model_context_window=65536))
    monkeypatch.setattr(show_context_budget, "create_async_engine_from_settings", lambda s: engine)
    monkeypatch.setattr(show_context_budget, "create_session_factory", lambda e: (lambda: None))
    monkeypatch.setattr(show_context_budget, "create_chat_model", lambda s: FakeChatModel([]))
    budget = await show_context_budget.run()
    assert budget["window"] == 65536 and budget["history"] > 0 and engine.dispose_calls == 1
    monkeypatch.setattr(show_context_budget, "WorkflowChatService", lambda **kw: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError, match="boom"):
        await show_context_budget.run()
    assert engine.dispose_calls == 2

    seeded: list[str] = []

    class _Session(AsyncCtx):
        async def scalars(self, stmt: object) -> list[str]:
            return ["u-1", "u-2"]

    @asynccontextmanager
    async def fake_async_db(cfg: object):
        yield object(), _Session

    monkeypatch.setattr(seed_demo_orders, "Settings", fake_settings)
    monkeypatch.setattr(seed_demo_orders, "async_db", fake_async_db)
    monkeypatch.setattr(seed_demo_orders, "OrderRepository", lambda s: SimpleNamespace(seed_demo=lambda owner: (seeded.append(owner), async_val(owner != "u-2"))[1]))
    await seed_demo_orders.seed("u-explicit")
    await seed_demo_orders.seed(None)
    assert seeded == ["u-explicit", "u-1", "u-2"]
