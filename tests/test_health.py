import asyncio
import logging
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from types import SimpleNamespace
import pytest
from fastapi.testclient import TestClient
import app.main as main_module
from app.main import create_app
from tests.fakes import DisposableEngine, FakeCombinedModel, NeverCalledSessionFactory, no_admin_settings


class NeverCalledModel:
    def __init__(self) -> None:
        self.calls = self.structured_bindings = 0

    def with_structured_output(self, schema: object, **kwargs: object):
        self.structured_bindings += 1
        return SimpleNamespace(ainvoke=lambda m: (_ for _ in ()).throw(AssertionError("health must not invoke")))


def _context_file_handlers() -> list[logging.FileHandler]:
    return [h for h in logging.getLogger("app.workflow").handlers if isinstance(h, logging.FileHandler)]


def test_health_engine_ownership_and_lazy_startup(monkeypatch, tmp_path: Path) -> None:
    model, sessions = NeverCalledModel(), NeverCalledSessionFactory("health must not open DB")
    app = create_app(settings=no_admin_settings(), model=model, session_factory=sessions)
    bindings = model.structured_bindings
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"} and _context_file_handlers() == []
        head_resp = client.head("/health")
        assert head_resp.status_code == 200 and head_resp.content == b""
    assert model.structured_bindings == bindings and model.calls == 0 and sessions.calls == 0

    engine = DisposableEngine()
    monkeypatch.setattr(main_module, "create_async_engine_from_settings", lambda s: engine)
    monkeypatch.setattr(main_module, "create_session_factory", lambda e: sessions)
    with TestClient(create_app(settings=no_admin_settings(), model=NeverCalledModel())) as client:
        assert client.get("/health").status_code == 200 and engine.dispose_calls == 0
    assert engine.dispose_calls == 1

    monkeypatch.setattr(main_module, "create_async_engine_from_settings", lambda s: (_ for _ in ()).throw(AssertionError("supplied factory retains ownership")))
    with TestClient(create_app(settings=no_admin_settings(), model=NeverCalledModel(), session_factory=sessions)) as client:
        assert client.get("/health").status_code == 200 and sessions.calls == 0

    built = 0

    def build_app():
        nonlocal built
        built += 1
        return create_app(settings=no_admin_settings(), model=NeverCalledModel(), session_factory=NeverCalledSessionFactory())

    lazy = main_module.LazyASGIApp(build_app)
    assert lazy.is_initialized is False and built == 0
    with TestClient(lazy) as client:
        assert client.get("/health").json() == {"status": "ok"}
    assert lazy.is_initialized is True and built == 1

    code = "import sys, app.main; assert app.main.app.is_initialized is False; sys.exit('sentence_transformers' in sys.modules)"
    clean_env = {k: v for k, v in os.environ.items() if k not in {"CHAT_BASE_URL", "OPENAI_MODEL", "OPENAI_API_KEY", "DATABASE_URL"}}
    clean_env["PYTHONPATH"] = str(Path(__file__).parents[1])
    assert subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=clean_env).returncode == 0


def test_lifespan_cancels_warmup_closes_vector_store_and_manages_runtime_root(monkeypatch, tmp_path: Path) -> None:
    closed, cancelled = [], False

    async def hanging_warmup(embedder, reranker) -> None:
        nonlocal cancelled
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr(main_module, "warm_knowledge_models", hanging_warmup)
    app = create_app(settings=no_admin_settings(), model=NeverCalledModel(), session_factory=NeverCalledSessionFactory(), preload_models=True, runtime_root=tmp_path)
    app.state.vector_store._client = SimpleNamespace(close=lambda: closed.append("closed"))
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "knowledge_models": "loading"}
        logging.getLogger("app.workflow").info("context log probe")
    assert cancelled is True and closed == ["closed"] and app.state.vector_store._client is None
    assert "context log probe" in (tmp_path / "log" / "app.log").read_text(encoding="utf-8")
    assert (tmp_path / ".runtime" / "conversation-checkpoints.sqlite3").exists() and _context_file_handlers() == []


@pytest.mark.parametrize("fails", [False, True])
def test_preloaded_knowledge_models_report_loading_then_outcome(monkeypatch, fails: bool) -> None:
    release, warmed = threading.Event(), []

    def embedder_warm(self) -> None:
        release.wait(5)
        if fails:
            raise RuntimeError("CUDA out of memory")
        warmed.append("embedder")

    monkeypatch.setattr(main_module.BgeM3Embedder, "warm", embedder_warm)
    monkeypatch.setattr(main_module.BgeReranker, "warm", lambda self: warmed.append("reranker"))
    app = create_app(settings=no_admin_settings(), model=NeverCalledModel(), session_factory=NeverCalledSessionFactory(), preload_models=True)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok", "knowledge_models": "loading"}
        release.set()
        for _ in range(100):
            body = client.get("/health").json()
            if body["knowledge_models"] != "loading":
                break
            time.sleep(0.05)
    assert body == {"status": "ok", "knowledge_models": "failed" if fails else "ready"}
    assert warmed == ([] if fails else ["embedder", "reranker"])


def test_create_app_binds_fast_model_and_preserves_explicit_model_fallback(monkeypatch) -> None:
    primary, fast, fast_calls = FakeCombinedModel(), FakeCombinedModel(), [0]
    seen: dict[str, list[object]] = {"planner": [], "extractor": [], "consistency": []}
    rp, re_, rc = main_module.QueryUnderstandingService, main_module.ConversationKnowledgeExtractor, main_module.KnowledgeConsistencyChecker
    monkeypatch.setattr(main_module, "create_chat_model", lambda s, **kw: primary)
    monkeypatch.setattr(main_module, "create_fast_chat_model", lambda s, **kw: (fast_calls.__setitem__(0, fast_calls[0] + 1), fast)[1])
    monkeypatch.setattr(main_module, "QueryUnderstandingService", lambda m, *a, **kw: (seen["planner"].append(m), rp(m, *a, **kw))[1])
    monkeypatch.setattr(main_module, "ConversationKnowledgeExtractor", lambda m, *a, **kw: (seen["extractor"].append(m), re_(m, *a, **kw))[1])
    monkeypatch.setattr(main_module, "KnowledgeConsistencyChecker", lambda s, m, *a, **kw: (seen["consistency"].append(m), rc(s, m, *a, **kw))[1])

    default_app = create_app(settings=no_admin_settings())
    assert fast_calls == [1] and default_app.state.model is primary and default_app.state.fast_model is fast and all(seen[k] == [fast] for k in seen)
    explicit = FakeCombinedModel()
    injected_app = create_app(settings=no_admin_settings(), model=explicit)
    assert fast_calls == [1] and injected_app.state.model is explicit and injected_app.state.fast_model is explicit and all(seen[k][-1] is explicit for k in seen)
