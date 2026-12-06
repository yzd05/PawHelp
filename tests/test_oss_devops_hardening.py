from __future__ import annotations

import json
from pathlib import Path
import sys
import tomllib
from types import SimpleNamespace
from typing import Any
import httpx
from app.api.evaluation import _read_rag_eval_report
from app.config import Settings
from app.evaluation.dashboard import calibration_report
from app.evaluation.runtime import DEFAULT_EVAL_CASES_PATH, report_dataset_alignment
from app.knowledge.confidence import EvidenceGate, scoring_fingerprint
from app.topics.taxonomy import TAXONOMY_HASH, TOPIC_NAMES
from app.workflow.memory import SessionMemory
import scripts.start as start_script
import scripts.topics.classify_pool as classify_pool
import scripts.topics.runtime as topic_runtime
from tests.fakes import AsyncCtx, DisposableEngine, FakeChatModel, async_val

ROOT = Path(__file__).resolve().parents[1]


def test_pyproject_lockfile_and_env_example() -> None:
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = pyproject["project"]
    assert (project["version"], project["readme"], project["license"]) == ("0.3.0", "README.md", "MIT")
    assert project["urls"]["Repository"] == "https://github.com/yzd05/PawHelp" and project["urls"]["Issues"].startswith("https://github.com/yzd05/PawHelp") and project["urls"]["Changelog"].startswith("https://github.com/yzd05/PawHelp")
    assert project["scripts"]["pawhelp-start"] == "scripts.start:main" and "scripts*" in pyproject["tool"]["setuptools"]["packages"]["find"]["include"]
    dep_names = {e.split(">=")[0].split("==")[0].split("[")[0].strip().lower() for e in project["dependencies"]}
    assert {"httpx", "uvicorn"} <= dep_names and not ({"ipykernel", "langchain"} & dep_names)

    torch_sources = pyproject["tool"]["uv"]["sources"]["torch"]
    assert len(torch_sources) == 1 and torch_sources[0]["index"] == "pytorch-cu130" and "win32" in torch_sources[0]["marker"] and "linux" in torch_sources[0]["marker"] and "darwin" not in torch_sources[0]["marker"]
    lock = tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))
    assert [p["version"] for p in lock["package"] if p["name"] == "pawhelp"] == ["0.3.0"]
    wheel_urls = [w["url"] for p in lock["package"] if p["name"] == "torch" for w in p.get("wheels", [])]
    assert any("macosx" in u for u in wheel_urls) and any("cu130" in u for u in wheel_urls)

    assert not (ROOT / ".env.context.example").exists()
    env_text = (ROOT / ".env.example").read_text(encoding="utf-8")
    active = [ln.strip() for ln in env_text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
    keys = [ln.split("=", 1)[0].strip() for ln in active]
    assert len(keys) == len(set(keys)) and {"MODEL_CONTEXT_WINDOW=65536", "MODEL_MAX_OUTPUT_TOKENS=1024"} <= set(active)
    assert not ({"MAX_OUTPUT_TOKENS", "MILVUS_COLLECTION", "KNOWLEDGE_SIMILARITY_THRESHOLD", "CONTEXT_TOKEN_BUDGET"} & set(keys))
    assert all(k in env_text for k in ("FAST_OPENAI_MODEL", "TOPIC_SERVICE_URL", "TOPIC_MODEL_DIR", "MOCK_DELAY_SECONDS", "MAX_USER_INPUT_TOKENS", "CONTEXT_SUMMARY_MAX_TOKENS"))
    loaded = Settings(_env_file=ROOT / ".env.example")
    assert (loaded.model_context_window, loaded.model_max_output_tokens) == (65536, 1024)
    assert SessionMemory(loaded, lambda: None, FakeChatModel([]), "system prompt", "[]").budget.history >= SessionMemory(loaded, lambda: None, FakeChatModel([]), "system prompt", "[]").budget.steady


def test_compliance_security_git_compose_ci_and_docs_contracts() -> None:
    contracts = [
        ("THIRD_PARTY_NOTICES.md", ("Marked 18.1.0", "DOMPurify 3.4.16", "MIT License", "prior to the `v0.1.0` open-source release."), ("provenance check is still open", "Before a public release")),
        ("SECURITY.md", ("https://github.com/yzd05/PawHelp/security/advisories/new",), ("No public repository",)),
        (".gitattributes", ("* text=auto eol=lf", "*.ps1 text eol=crlf", "app/static/vendor/*.js -text"), ()),
        ("compose.yaml", ("--default-time-zone=+00:00", 'profiles: ["full"]', "mysql:3306", "http://milvus:19530", "${CONTAINER_RETRIEVAL_BACKEND:-api}", "http://127.0.0.1:8000/health"), ()),
        ("compose.langfuse.yaml", ("quay.io/minio/minio:RELEASE.", "docker.langfuse.com/langfuse/langfuse:4.", "docker.langfuse.com/langfuse/langfuse-worker:4."), ("cgr.dev/chainguard/minio", "docker.langfuse.com/langfuse/langfuse:4\n", "docker.langfuse.com/langfuse/langfuse-worker:4\n")),
        (".github/workflows/source-checks.yml", ("concurrency:", "cancel-in-progress: true", "image: mysql:8.4", "+00:00", "health-cmd", "uv run --locked alembic upgrade head", "DATABASE_URL:", "TEST_DATABASE_URL:", "uv run --locked pytest"), ()),
        (".github/workflows/keep-alive.yml", ('cron: "*/15 * * * *"', "workflow_dispatch:", "permissions: {}", "--max-time 150", "https://pawhelp-6iv3.onrender.com/health"), ()),
        ("AGENTS.md", ("CONTRIBUTING.md", ".scratch/"), ()),
        ("README.md", ("docker compose up -d --wait", "docker compose --profile full up -d --build --wait", "--bootstrap", "HF_ENDPOINT", "UV_INDEX_URL"), ("scripts.seed_db",)),
        ("docs/operations.md", ("docker compose up -d --wait", "docker compose --profile full up -d --build --wait"), ("scripts.seed_db",)),
    ]
    for rel, required, forbidden in contracts:
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert all(t in text for t in required) and all(t not in text for t in forbidden), rel
    assert ".claude/" in (ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert all((ROOT / rel).is_file() for rel in (".github/PULL_REQUEST_TEMPLATE.md", ".github/ISSUE_TEMPLATE/bug_report.md", ".github/ISSUE_TEMPLATE/feature_request.md"))


def test_start_script_forwards_custom_mcp_ports_and_bootstraps(monkeypatch: Any) -> None:
    import app.config as app_config

    assert start_script.resolve_mcp_port("http://127.0.0.1:18101/mcp", 8101) == 18101 and start_script.resolve_mcp_port("http://127.0.0.1/mcp", 8101) == 8101
    spawned, boot_runs = [], []
    fake_proc = SimpleNamespace(poll=lambda: None, send_signal=lambda s: None, wait=lambda timeout=None: 0)
    monkeypatch.setattr(start_script, "port_open", lambda port: False)
    monkeypatch.setattr(start_script.subprocess, "Popen", lambda cmd, *, cwd, env, stdout, stderr, **kw: (spawned.append((cmd, env)), fake_proc)[1])
    monkeypatch.setattr(start_script.subprocess, "run", lambda cmd, *, cwd=None, check=False, **kw: (boot_runs.append(list(cmd)), SimpleNamespace(returncode=0))[1])
    monkeypatch.setattr(start_script, "_inspect_knowledge_state", lambda s: async_val((False, 0)))
    assert start_script.bootstrap_knowledge(object()) == (True, True) and boot_runs == [[sys.executable, "-m", "scripts.ingest_knowledge"], [sys.executable, "-m", "scripts.vectorize_knowledge"]]
    boot_runs.clear()
    monkeypatch.setattr(start_script, "_inspect_knowledge_state", lambda s: async_val((True, 0)))
    assert start_script.bootstrap_knowledge(object()) == (False, False) and boot_runs == []

    def fake_cfg():
        return SimpleNamespace(mcp_enabled=True, mcp_logistics_url="http://127.0.0.1:18101/mcp", mcp_aftersales_url="http://127.0.0.1:18102/mcp")

    monkeypatch.setattr(start_script, "get_settings", fake_cfg, raising=False)
    monkeypatch.setattr(app_config, "get_settings", fake_cfg)
    monkeypatch.setattr(start_script.Stack, "wait", lambda self, name, ready, timeout: None)
    monkeypatch.setattr(start_script, "get_json", lambda url: {"status": "ok", "knowledge_models": "ready"})
    monkeypatch.setattr(start_script.time, "sleep", lambda s: (_ for _ in ()).throw(KeyboardInterrupt()))
    monkeypatch.setattr(sys, "argv", ["pawhelp-start", "--no-docker", "--no-classifier", "--bootstrap"])
    start_script.main()
    env_by_mod = {cmd[2]: env for cmd, env in spawned if len(cmd) >= 3 and cmd[1] == "-m"}
    assert env_by_mod["mcp_servers.logistics_server"]["MCP_LOGISTICS_PORT"] == "18101" and env_by_mod["mcp_servers.aftersales_server"]["MCP_AFTERSALES_PORT"] == "18102"


async def test_topic_training_paths_and_classify_pool_batching(monkeypatch: Any, tmp_path: Path) -> None:
    spec = json.dumps(json.loads((ROOT / "config" / "topic-training.json").read_text(encoding="utf-8")))
    assert "RTX 4060" not in spec and ".venv/Scripts/python.exe" not in spec
    rel, ext_rel = topic_runtime.repo_relative_path(ROOT / "data" / "topic-classifier" / "dataset-v1"), topic_runtime.repo_relative_path(tmp_path / "external-dataset")
    assert rel == "data/topic-classifier/dataset-v1" and all(c not in rel + ext_rel for c in (":", "\\"))

    monkeypatch.setenv("TOPIC_SERVICE_URL", "http://127.0.0.1:19110/")
    assert classify_pool.resolve_service_url() == "http://127.0.0.1:19110"
    engine, batches, urls = DisposableEngine(), [], []

    class _Session(AsyncCtx):
        async def execute(self, stmt: Any) -> None:
            batches.append(sum(k.startswith("question_id") for k in stmt.compile().params))

    def handler(request: httpx.Request) -> httpx.Response:
        urls.append(str(request.url))
        if request.url.path == "/healthz":
            return httpx.Response(200, json={"status": "ok", "model_version": "m-test", "taxonomy_hash": TAXONOMY_HASH})
        scores = {lb: (0.9 if lb == TOPIC_NAMES[0] else 0.02) for lb in TOPIC_NAMES}
        return httpx.Response(200, json={"items": [{"labels": [TOPIC_NAMES[0]], "scores": scores, "model_version": "m-test", "taxonomy_hash": TAXONOMY_HASH} for _ in json.loads(request.content)["texts"]]})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(classify_pool, "get_settings", SimpleNamespace)
    monkeypatch.setattr(classify_pool, "create_async_engine_from_settings", lambda s: engine)
    monkeypatch.setattr(classify_pool, "create_session_factory", lambda e: _Session)
    monkeypatch.setattr(classify_pool, "TopicPool", lambda sessions: SimpleNamespace(sessions=sessions, questions=lambda *, pending, limit: async_val([{"id": i, "normalized_question": f"订单退款问题 {i}"} for i in range(1, 6)])))
    monkeypatch.setattr(classify_pool.httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), timeout=10))
    await classify_pool.classify(tmp_path, force=True, min_batch=1, limit=10, batch_size=3)
    assert urls == ["http://127.0.0.1:19110/healthz", "http://127.0.0.1:19110/classify", "http://127.0.0.1:19110/classify"] and batches == [3, 2] and engine.dispose_calls == 1
    reports = list(tmp_path.glob("classify-*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text(encoding="utf-8"))
    assert report["status"] == "complete" and report["service_url"] == "http://127.0.0.1:19110" and len(report["classified"]) == 5 and all(r["status"] == "saved" for r in report["classified"])


def test_adrs_baseline_snapshots_readme_and_scoring_fingerprint_intact() -> None:
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name in ("0001-mysql-authority-and-milvus-derived-index.md", "0002-deterministic-graph-and-two-stage-interrupts.md", "0003-calibrated-evidence-gate-and-jev-routing.md", "0004-immutable-three-layer-session-memory.md"):
        adr = ROOT / "docs" / "adr" / name
        assert adr.is_file() and 65 <= len(adr.read_text(encoding="utf-8").splitlines()) <= 95 and f"docs/adr/{name}" in readme
    assert {"!reports/confidence-calibration/", "!reports/confidence-calibration/relevance-train-served-20261020.json", "!reports/confidence-calibration/relevance-validation-served-20261020.json", "!reports/retrieval-evaluation.baseline.json"} <= set((ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())

    cal = json.loads((ROOT / "config" / "evidence-calibration.json").read_text(encoding="utf-8"))
    expected_fp, settings = "2be21510ae25e855ec5c38a1c8a9e70962a3bfb5fa414b9c06864fdf5c4fa71b", Settings(_env_file=ROOT / ".env.example")
    assert cal["scoring_fingerprint"] == expected_fp == scoring_fingerprint(ROOT / "knowledge", settings)
    decision = EvidenceGate(settings, ROOT / "knowledge").check([], legacy_confident=False)
    assert decision.calibrated is True and decision.threshold == 0.174
    allowed_fps = {cal["scoring_fingerprint"], cal.get("legacy_scoring_fingerprint")}
    for rel in ("reports/confidence-calibration/relevance-train-served-20261020.json", "reports/confidence-calibration/relevance-validation-served-20261020.json"):
        snap = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert snap["scoring_fingerprint"] in allowed_fps and isinstance(snap.get("rows"), list) and snap["rows"]

    baseline_path = ROOT / "reports" / "retrieval-evaluation.baseline.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    assert baseline_path.is_file() and 150_000 <= baseline_path.stat().st_size <= 460_000 and baseline["is_baseline_snapshot"] is True and len(baseline["cases"]) == 2000
    assert baseline["dataset"] == {"total_cases": 500, "answerable_cases": 410, "refusal_cases": 90} and report_dataset_alignment(baseline, ROOT / DEFAULT_EVAL_CASES_PATH) == {"status": "current", "changed_cases": 0}
    for img in ("logo.svg", "hero-showcase.webp", "flywheel-showcase.webp", "interrupt-flow.png", "chat.png", "kb.png", "rag-eval.png", "review.png"):
        p = ROOT / "docs" / "images" / img
        assert p.is_file() and p.stat().st_size > (1_000 if img.endswith(".svg") else 10_000) and (not img.endswith((".svg", ".webp")) or f"docs/images/{img}" in readme)

    assert "[![Release: v0.3.0](https://img.shields.io/badge/release-v0.3.0-blue.svg)](CHANGELOG.md)" in readme and "English Overview" in readme and "docs/images/interrupt-flow.png" in readme
    assert "Hold-out Only" in (ROOT / "evals" / "README.md").read_text(encoding="utf-8") and all(j not in readme for j in ("外骨骼", "2PC", "毒丸", "墓碑"))
    assert [ln for ln in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8").splitlines() if ln.startswith("## ")] == ["## 0.3.0 — 2026-12-06", "## 0.2.2 — 2026-12-06", "## 0.2.1 — 2026-12-02", "## 0.2.0 — 2026-12-01", "## 0.1.0 — 2026-11-17"]
    cal_rep = calibration_report(settings, ROOT)
    assert (cal_rep["available"], cal_rep["active"], cal_rep["active_threshold"], cal_rep["validation_passed"], cal_rep["training_size"], cal_rep["validation_size"]) == (True, True, 0.174, True, 72, 24)
    assert _read_rag_eval_report(ROOT)["dataset"]["total_cases"] == 500
