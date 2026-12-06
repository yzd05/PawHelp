from pathlib import Path
import re
from fastapi.testclient import TestClient
from app.main import CHAT_PAGE_PATH, STRICT_CSP, create_app
from tests.fakes import FakeChatModel, no_admin_settings

STATIC_ROOT = Path(__file__).resolve().parents[1] / "app" / "static"


def test_pages_navigation_zero_inline_assets_and_strict_csp() -> None:
    app = create_app(settings=no_admin_settings(), model=FakeChatModel())
    assert app.version == "0.3.0" and CHAT_PAGE_PATH == STATIC_ROOT / "index.html"
    for name in ("index", "kb", "rag-eval", "review", "observability", "topics"):
        html = (STATIC_ROOT / f"{name}.html").read_text(encoding="utf-8")
        assert "<style" not in html and "data-app-navigation" in html and '/static/navigation.js" defer' in html and "/static/navigation.css" in html
        assert all("src=" in ln for ln in html.splitlines() if "<script" in ln)
        if name in {"review", "observability", "topics"}:
            assert 'id="token"' not in html and "管理令牌" not in html

    with TestClient(app) as client:
        home = client.get("/")
        assert home.status_code == 200 and home.headers["content-type"].startswith("text/html") and home.headers["cache-control"] == "no-store" and home.content == CHAT_PAGE_PATH.read_bytes()
        assert re.search(r"\sstyle\s*=", home.text) is None and re.search(r"\son[a-z]+\s*=", home.text, flags=re.IGNORECASE) is None
        assert all(tok in home.text for tok in ('maxlength="2400"', "/static/chat-app.js", "正在整理历史对话", "请选择退款原因"))
        assert all(tok not in home.text for tok in ("数据库按 UTC 保存", "请选择固定原因类目", "正在压缩会话上下文"))
        for name in ("chat-app.js", "chat-markdown.js", "context-status.js", "storage-migration.js", "vendor/marked-18.1.0.umd.js", "vendor/purify-3.4.16.min.js"):
            asset = client.get(f"/static/{name}")
            assert asset.status_code == 200 and "javascript" in asset.headers["content-type"] and asset.content == (STATIC_ROOT / name).read_bytes()
            if name == "chat-app.js":
                assert "本轮未调用工具" not in asset.text and "isComposing" in asset.text
        assert client.get("/static/missing-file.js").status_code == 404

        for path in ("/", "/kb", "/rag-eval", "/review", "/observability", "/topics", "/acceptance", "/static/chat-app.js", "/health"):
            resp = client.get(path)
            assert resp.status_code == 200 and resp.headers["content-security-policy"] == STRICT_CSP
            assert (resp.headers["x-content-type-options"], resp.headers["x-frame-options"], resp.headers["referrer-policy"]) == ("nosniff", "DENY", "same-origin")
            assert "unsafe-inline" not in resp.headers["content-security-policy"] and "unsafe-eval" not in resp.headers["content-security-policy"]
        for doc_path in ("/docs", "/redoc", "/openapi.json"):
            doc = client.get(doc_path)
            assert doc.status_code == 200 and "content-security-policy" not in doc.headers
            assert (doc.headers["x-content-type-options"], doc.headers["x-frame-options"], doc.headers["referrer-policy"]) == ("nosniff", "DENY", "same-origin")
            if doc_path == "/openapi.json":
                assert doc.json()["info"]["version"] == "0.3.0"
