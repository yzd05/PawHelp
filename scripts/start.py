import asyncio
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit
import urllib.request
from scripts._common import ROOT, async_db, cli, require

LOGS, CONTAINERS = ROOT / ".runtime" / "logs", ("mysql", "etcd", "minio", "milvus")
CLASSIFIER_MODEL = ROOT / "data" / "topic-classifier" / "model"
OPENER, WINDOWS = urllib.request.build_opener(urllib.request.ProxyHandler({})), os.name == "nt"

def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False
def resolve_mcp_port(url: str, default_port: int) -> int:
    p = urlsplit(url)
    return p.port if p.port is not None else (443 if p.scheme == "https" else default_port)
def mcp_specs(settings) -> tuple[tuple[str, int, str], ...]:
    return (("logistics", resolve_mcp_port(settings.mcp_logistics_url, 8101), "MCP_LOGISTICS_PORT"), ("aftersales", resolve_mcp_port(settings.mcp_aftersales_url, 8102), "MCP_AFTERSALES_PORT"))
def run_py(*args: str) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)
def uvicorn_cmd(target: str, port: int | str, host: str = "127.0.0.1") -> list[str]:
    return ["-m", "uvicorn", target, "--host", host, "--port", str(port)]
def get_json(url: str) -> dict | None:
    try:
        with OPENER.open(url, timeout=2) as r:
            return json.loads(r.read())
    except (OSError, ValueError):
        return None
def stop_processes(items, *, terminate: bool = False, announce: bool = False) -> None:
    sig = signal.CTRL_BREAK_EVENT if WINDOWS else signal.SIGINT
    for _, proc in reversed(items):
        if proc.poll() is None:
            proc.terminate() if terminate else proc.send_signal(sig)
    for name, proc in reversed(items):
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        if announce:
            print(f"  {name}: 已停止")
def watch_processes(items, stop_check=None) -> tuple[str, int] | None:
    while not (stop_check and stop_check()):
        for name, proc in items:
            if proc.poll() is not None:
                return name, proc.returncode
        time.sleep(1)
    return None

class Stack:
    def __init__(self) -> None:
        self.processes: list[tuple[str, subprocess.Popen, Path]] = []
        self.env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    def start(self, name: str, port: int, args: list[str], *, extra_env: dict[str, str] | None = None):
        if port_open(port):
            print(f"  {name}: 端口 {port} 已有服务在运行，沿用它")
            return None
        LOGS.mkdir(parents=True, exist_ok=True)
        log, flags = LOGS / f"{name}.log", ({"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True})
        with log.open("wb") as handle:
            proc = subprocess.Popen([sys.executable, *args], cwd=ROOT, env={**self.env, **(extra_env or {})}, stdout=handle, stderr=subprocess.STDOUT, **flags)
        self.processes.append((name, proc, log))
        print(f"  {name}: 启动中（日志 {log.relative_to(ROOT)}）")
        return proc
    def wait(self, name: str, ready, timeout: float) -> None:
        proc, deadline = next((p for n, p, _ in self.processes if n == name), None), time.monotonic() + timeout
        while not ready():
            if proc is not None and proc.poll() is not None:
                self.fail(name)
            require(time.monotonic() <= deadline, f"{name} 在 {timeout:.0f}s 内未就绪，见 .runtime/logs/{name}.log", SystemExit)
            time.sleep(0.5)
    def fail(self, name: str) -> None:
        log = next(path for n, _, path in self.processes if n == name)
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-15:]) if log.exists() else ""
        raise SystemExit(f"\n{name} 意外退出，日志末尾：\n{tail}")
    def stop(self) -> None:
        stop_processes([(n, p) for n, p, _ in self.processes], announce=True)

async def _inspect_knowledge_state(settings) -> tuple[bool, int]:
    from app.repositories.knowledge import KnowledgeRepository
    async with async_db(settings) as (_, factory):
        async with factory() as session:
            repo = KnowledgeRepository(session)
            return await repo.has_curated_knowledge(), (await repo.count_chunks_by_status()).get("pending", 0)

def bootstrap_knowledge(settings=None) -> tuple[bool, bool]:
    if settings is None:
        from app.config import get_settings
        settings = get_settings()
    has_curated, pending = asyncio.run(_inspect_knowledge_state(settings))
    if has_curated and pending <= 0:
        print("知识库初始化：已有已向量化知识，跳过重复导入")
        return False, False
    if not has_curated:
        print("知识库初始化：导入 Markdown 知识文档（scripts.ingest_knowledge）")
        run_py("-m", "scripts.ingest_knowledge")
    print(f"知识库初始化：{'向量化待入库知识块（scripts.vectorize_knowledge）' if not has_curated else f'检测到 {pending} 条待向量化记录，继续执行 scripts.vectorize_knowledge'}")
    run_py("-m", "scripts.vectorize_knowledge")
    return not has_curated, True

def main() -> None:
    _, args = cli(("--bootstrap", {"action": "store_true", "help": "首次启动时自动导入知识文档并完成 Milvus 向量化"}), ("--no-docker", {"action": "store_true", "help": "不启动容器，使用已在运行的 MySQL/Milvus"}),
                  ("--no-mcp", {"action": "store_true", "help": "不启动物流/售后 MCP 服务"}), ("--no-classifier", {"action": "store_true", "help": "不启动主题分类器（8110）"}))
    sys.stdout.reconfigure(line_buffering=True)
    for sig in ("SIGBREAK", "SIGTERM"):
        if hasattr(signal, sig):
            signal.signal(getattr(signal, sig), signal.default_int_handler)
    began = time.monotonic()
    if not args.no_docker:
        require(subprocess.run(["docker", "info"], capture_output=True).returncode == 0, "Docker 未运行：请先启动 Docker Desktop，或加 --no-docker 使用已有服务。", SystemExit)
        print("容器：docker compose up（等待健康检查）")
        subprocess.run(["docker", "compose", "up", "-d", "--wait", *CONTAINERS], cwd=ROOT, check=True)
    print("数据库迁移：alembic upgrade head")
    run_py("-m", "alembic", "upgrade", "head")
    from app.config import get_settings
    settings, stack = get_settings(), Stack()
    if args.bootstrap:
        bootstrap_knowledge(settings)
    try:
        print("服务：")
        mcp_list = list(mcp_specs(settings)) if not args.no_mcp and settings.mcp_enabled else []
        for name, port, env_key in mcp_list:
            stack.start(name, port, ["-m", f"mcp_servers.{name}_server"], extra_env={env_key: str(port)})
        classifier = not args.no_classifier and (CLASSIFIER_MODEL / "model.safetensors").exists()
        if classifier:
            stack.start("classifier", 8110, uvicorn_cmd("scripts.topics.serve:app", 8110))
        elif not args.no_classifier:
            print(f"  classifier: 跳过，未找到模型 {CLASSIFIER_MODEL.relative_to(ROOT)}")
        stack.start("app", 8000, uvicorn_cmd("app.main:app", 8000))
        url = "http://127.0.0.1:8000/health"
        for name, check, timeout in [(n, (lambda port=p: port_open(port)), 60) for n, p, _ in mcp_list] + ([("classifier", lambda: (get_json("http://127.0.0.1:8110/healthz") or {}).get("status") == "ok", 120)] if classifier else []) + [("app", lambda: get_json(url) is not None, 120)]:
            stack.wait(name, check, timeout)
        print(f"页面可用（{time.monotonic() - began:.0f}s）：http://127.0.0.1:8000/  后台 http://127.0.0.1:8000/admin\n加载检索模型（BGE-M3 + 重排）……")
        stack.wait("app", lambda: (get_json(url) or {}).get("knowledge_models", "ready") != "loading", 600)
        if (get_json(url) or {}).get("knowledge_models", "ready") == "failed":
            print("检索模型预热失败，首次提问时会再尝试加载；原因见 .runtime/logs/app.log", file=sys.stderr)
        print(f"全部就绪（{time.monotonic() - began:.0f}s）。按 Ctrl+C 停止本脚本启动的服务；容器继续运行。")
        if exited := watch_processes([(n, p) for n, p, _ in stack.processes]):
            stack.fail(exited[0])
    except KeyboardInterrupt:
        print("\n正在停止……")
    finally:
        stack.stop()
if __name__ == "__main__":
    main()
