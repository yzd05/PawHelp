from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

VERIFY_RUNTIME_ROOT = ROOT / ".runtime" / "verify"
EVIDENCE_ROOT = ROOT / ".scratch" / "verification"
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WINDOWS = os.name == "nt"


def port_open(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return True
    except OSError:
        return False


def http_json(url: str, timeout: float = 5.0) -> dict | None:
    try:
        with OPENER.open(url, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if WINDOWS:
        res = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
            capture_output=True,
            text=True,
        )
        return f'"{pid}"' in res.stdout
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def kill_pid_tree(pid: int) -> None:
    if not pid_alive(pid):
        return
    if WINDOWS:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        return
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(20):
            if not pid_alive(pid):
                return
            time.sleep(0.2)
        os.kill(pid, signal.SIGKILL)
    except OSError:
        pass


def ensure_docker_ready() -> None:
    if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
        return
    if WINDOWS:
        candidates = [
            Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "DockerDesktop" / "Docker Desktop.exe",
            Path(r"C:\Program Files\Docker\Docker\Docker Desktop.exe"),
        ]
        for exe in candidates:
            if exe.is_file():
                subprocess.Popen([str(exe)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                break
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        if subprocess.run(["docker", "info"], capture_output=True).returncode == 0:
            return
        time.sleep(2)
    raise SystemExit("Docker daemon did not become ready within 120s")


def hf_offline_env() -> dict[str, str]:
    if "HF_HUB_OFFLINE" in os.environ:
        return {}
    hub_dir = Path.home() / ".cache" / "huggingface" / "hub"
    cached = (
        (hub_dir / "models--BAAI--bge-m3").is_dir()
        and (hub_dir / "models--BAAI--bge-reranker-v2-m3").is_dir()
    )
    if cached:
        return {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    return {}


def state_path_for(run_id: str) -> Path:
    return VERIFY_RUNTIME_ROOT / run_id / "state.json"


def rewrite_db_url_port(raw_url: str, new_port: int) -> str:
    parts = urllib.parse.urlsplit(raw_url)
    host = parts.hostname or "127.0.0.1"
    userinfo = ""
    if parts.username is not None:
        userinfo = urllib.parse.quote(parts.username, safe="")
        if parts.password is not None:
            userinfo += ":" + urllib.parse.quote(parts.password, safe="")
        userinfo += "@"
    netloc = f"{userinfo}{host}:{new_port}"
    return urllib.parse.urlunsplit((parts.scheme, netloc, parts.path, parts.query, parts.fragment))


def resolve_mysql_env(no_docker: bool) -> tuple[dict[str, str], int | None]:
    from app.config import get_settings

    get_settings.cache_clear()
    raw_url = get_settings().database_url.get_secret_value()
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        return {}, parsed.port
    configured_port = parsed.port or 3306
    if port_open(configured_port):
        return {}, configured_port
    fallback_port = 13307
    if not port_open(fallback_port) and not no_docker:
        env = {**os.environ, "MYSQL_PORT": str(fallback_port)}
        subprocess.run(["docker", "compose", "up", "-d", "--wait", "mysql"], cwd=ROOT, env=env, check=True)
    if port_open(fallback_port):
        rewritten = rewrite_db_url_port(raw_url, fallback_port)
        os.environ["DATABASE_URL"] = rewritten
        get_settings.cache_clear()
        return {"DATABASE_URL": rewritten, "MYSQL_PORT": str(fallback_port)}, fallback_port
    return {}, configured_port


def apply_saved_db_env(run_id: str) -> None:
    state_file = state_path_for(run_id)
    if not state_file.is_file():
        return
    state = json.loads(state_file.read_text(encoding="utf-8"))
    saved_port = state.get("mysql_port")
    if not saved_port:
        return
    from app.config import get_settings

    get_settings.cache_clear()
    raw_url = get_settings().database_url.get_secret_value()
    parsed = urllib.parse.urlsplit(raw_url)
    if parsed.hostname in {"127.0.0.1", "localhost"} and parsed.port != int(saved_port):
        os.environ["DATABASE_URL"] = rewrite_db_url_port(raw_url, int(saved_port))
        get_settings.cache_clear()


def cmd_launch(args: argparse.Namespace) -> None:
    run_dir = VERIFY_RUNTIME_ROOT / args.run_id
    state_file = state_path_for(args.run_id)
    if state_file.exists():
        raise SystemExit(f"Run {args.run_id} already has active state at {state_file}; run cleanup first")
    for label, port in (
        ("app", args.port),
        ("logistics_mcp", args.logistics_port),
        ("aftersales_mcp", args.aftersales_port),
    ):
        if port_open(port):
            raise SystemExit(f"Port {port} ({label}) is already in use; refusing to double-drive an existing process")

    if not args.no_docker:
        ensure_docker_ready()
        subprocess.run(
            ["docker", "compose", "up", "-d", "--wait", "mysql", "etcd", "minio", "milvus"],
            cwd=ROOT,
            check=True,
        )

    db_env, mysql_port = resolve_mysql_env(args.no_docker)
    cmd_env = {**os.environ, **db_env}
    subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=ROOT, env=cmd_env, check=True)
    from app.config import get_settings
    from scripts.start import bootstrap_knowledge

    bootstrap_knowledge(get_settings())

    run_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir = EVIDENCE_ROOT / args.run_id
    evidence_dir.mkdir(parents=True, exist_ok=True)

    base_env = {
        **os.environ,
        **db_env,
        **hf_offline_env(),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "MCP_LOGISTICS_PORT": str(args.logistics_port),
        "MCP_AFTERSALES_PORT": str(args.aftersales_port),
        "MCP_LOGISTICS_URL": f"http://127.0.0.1:{args.logistics_port}/mcp",
        "MCP_AFTERSALES_URL": f"http://127.0.0.1:{args.aftersales_port}/mcp",
        "CHAT_RATE_LIMIT_PER_MINUTE": "0",
        "CHAT_RATE_LIMIT_PER_DAY": "0",
        "CHAT_GLOBAL_DAILY_LIMIT": "0",
    }
    if args.public_demo_readonly:
        base_env["PUBLIC_DEMO_READONLY"] = "true"
        base_env["LANGFUSE_ENABLED"] = "false"
    if args.admin_token:
        base_env["ADMIN_TOKEN"] = args.admin_token

    spawn_flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}
    spawned: dict[str, int] = {}
    handles = []
    try:
        specs = (
            ("logistics", [sys.executable, "-m", "mcp_servers.logistics_server"]),
            ("aftersales", [sys.executable, "-m", "mcp_servers.aftersales_server"]),
            (
                "app",
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "app.main:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.port),
                ],
            ),
        )
        for name, cmd in specs:
            log_file = (run_dir / f"{name}.log").open("wb")
            handles.append(log_file)
            proc = subprocess.Popen(cmd, cwd=ROOT, env=base_env, stdout=log_file, stderr=subprocess.STDOUT, **spawn_flags)
            spawned[name] = proc.pid

        state = {
            "run_id": args.run_id,
            "base_url": f"http://127.0.0.1:{args.port}",
            "port": args.port,
            "logistics_port": args.logistics_port,
            "aftersales_port": args.aftersales_port,
            "mysql_port": mysql_port,
            "pids": spawned,
            "public_demo_readonly": bool(args.public_demo_readonly),
            "admin_token_configured": bool(args.admin_token),
            "evidence_dir": str(evidence_dir),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        state_file.write_text(json.dumps(state, indent=2), encoding="utf-8")

        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            for name, pid in spawned.items():
                if not pid_alive(pid):
                    tail = (run_dir / f"{name}.log").read_text(encoding="utf-8", errors="replace")[-1500:]
                    raise RuntimeError(f"Service {name} (pid={pid}) exited early:\n{tail}")
            if port_open(args.logistics_port) and port_open(args.aftersales_port):
                health = http_json(f"http://127.0.0.1:{args.port}/health")
                if health and health.get("status") == "ok" and health.get("knowledge_models") == "ready":
                    print(json.dumps({"status": "ready", **state, "health": health}, ensure_ascii=False), flush=True)
                    if args.hold:
                        while state_file.exists() and all(pid_alive(pid) for pid in spawned.values()):
                            time.sleep(1.0)
                    return
                if health and health.get("knowledge_models") == "failed":
                    tail = (run_dir / "app.log").read_text(encoding="utf-8", errors="replace")[-2500:]
                    (evidence_dir / "launch-failure.log").write_text(tail, encoding="utf-8")
                    raise RuntimeError(f"Knowledge models failed to warm up:\n{tail}")
            time.sleep(1.0)
        raise TimeoutError("Timed out waiting for PawHelp stack and knowledge models to become ready")
    except Exception:
        for pid in spawned.values():
            kill_pid_tree(pid)
        if run_dir.exists():
            shutil.rmtree(run_dir, ignore_errors=True)
        raise
    finally:
        for h in handles:
            h.close()


async def _db_counts() -> dict[str, int]:
    from sqlalchemy import func, select
    from app.config import get_settings
    from app.database.models import KnowledgeChunk
    from app.database.session import create_async_engine_from_settings, create_session_factory

    engine = create_async_engine_from_settings(get_settings())
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            done_chunks = await session.scalar(
                select(func.count()).select_from(KnowledgeChunk).where(KnowledgeChunk.vectorize_status == "done")
            )
            return {"ready_knowledge_chunks": int(done_chunks or 0)}
    finally:
        await engine.dispose()


def cmd_doctor(args: argparse.Namespace) -> None:
    apply_saved_db_env(args.run_id)
    state_file = state_path_for(args.run_id)
    if not state_file.is_file():
        raise SystemExit(f"No verification state found for run_id={args.run_id}")
    state = json.loads(state_file.read_text(encoding="utf-8"))
    base_url = state["base_url"]
    deadline = time.monotonic() + max(0, int(args.wait_seconds))
    health = http_json(f"{base_url}/health")
    while time.monotonic() < deadline and (not health or health.get("knowledge_models") == "loading"):
        time.sleep(1.0)
        health = http_json(f"{base_url}/health")
    pids = state["pids"]
    alive = {name: pid_alive(int(pid)) for name, pid in pids.items()}
    openapi = http_json(f"{base_url}/openapi.json")
    mcp_ports_ok = port_open(int(state["logistics_port"])) and port_open(int(state["aftersales_port"]))
    db_info = asyncio.run(_db_counts())
    browser_check = subprocess.run(
        ["node", str(Path(__file__).with_name("browser_ctl.cjs")), "check-bin"],
        capture_output=True,
        text=True,
    )
    browser_bin = json.loads(browser_check.stdout).get("browser") if browser_check.returncode == 0 else None
    report = {
        "run_id": args.run_id,
        "base_url": base_url,
        "pids_alive": alive,
        "mcp_ports_open": mcp_ports_ok,
        "health": health,
        "app_title": (openapi or {}).get("info", {}).get("title"),
        "app_version": (openapi or {}).get("info", {}).get("version"),
        **db_info,
        "browser_binary": browser_bin,
    }
    healthy = (
        all(alive.values())
        and mcp_ports_ok
        and bool(health)
        and health.get("status") == "ok"
        and health.get("knowledge_models") == "ready"
        and report["app_title"] == "PawHelp"
        and report["ready_knowledge_chunks"] >= 90
        and bool(browser_bin)
    )
    report["healthy"] = healthy
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not healthy:
        raise SystemExit(1)


async def _collect_user_db_proof(user_id: str) -> dict:
    from sqlalchemy import select
    from app.config import get_settings
    from app.database.models import Conversation, Message, Order, RefundRequest, Ticket
    from app.database.session import create_async_engine_from_settings, create_session_factory

    engine = create_async_engine_from_settings(get_settings())
    factory = create_session_factory(engine)
    try:
        async with factory() as session:
            orders = list(
                await session.scalars(select(Order).where(Order.user_id == user_id).order_by(Order.order_id))
            )
            convs = list(
                await session.scalars(select(Conversation).where(Conversation.user_id == user_id).order_by(Conversation.id))
            )
            conv_ids = [c.id for c in convs]
            msgs = (
                list(
                    await session.scalars(
                        select(Message).where(Message.conversation_id.in_(conv_ids)).order_by(Message.id)
                    )
                )
                if conv_ids
                else []
            )
            tickets = (
                list(
                    await session.scalars(
                        select(Ticket)
                        .where(Ticket.conversation_id.in_(conv_ids))
                        .order_by(Ticket.created_at, Ticket.ticket_no)
                    )
                )
                if conv_ids
                else []
            )
            refunds = list(
                await session.scalars(
                    select(RefundRequest)
                    .where(RefundRequest.order_user_id == user_id)
                    .order_by(RefundRequest.created_at, RefundRequest.request_no)
                )
            )
            return {
                "user_id": user_id,
                "orders": [
                    {"order_id": o.order_id, "product": o.product, "status": o.status}
                    for o in orders
                ],
                "conversations": [
                    {"id": c.id, "title": c.title, "status": c.status}
                    for c in convs
                ],
                "messages": [
                    {
                        "id": m.id,
                        "conversation_id": m.conversation_id,
                        "role": m.role,
                        "content_preview": (m.content or "")[:120],
                        "feedback": m.feedback,
                        "suggested_actions": m.suggested_actions,
                        "related_order_id": m.related_order_id,
                        "sources_count": len(m.source_refs or []),
                        "tool_names": [t.get("name") for t in (m.tool_trace or []) if isinstance(t, dict)],
                    }
                    for m in msgs
                ],
                "tickets": [
                    {"ticket_no": t.ticket_no, "ticket_type": t.ticket_type, "status": t.status, "description": t.description}
                    for t in tickets
                ],
                "refund_requests": [
                    {"request_no": r.request_no, "order_id": r.order_id, "reason": r.reason, "status": r.status}
                    for r in refunds
                ],
            }
    finally:
        await engine.dispose()


def cmd_db_proof(args: argparse.Namespace) -> None:
    apply_saved_db_env(args.run_id)
    proof = asyncio.run(_collect_user_db_proof(args.user_id))
    text = json.dumps(proof, ensure_ascii=False, indent=2)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)


async def _purge_user(user_id: str) -> dict[str, int]:
    from sqlalchemy import delete, select
    from app.config import get_settings
    from app.database.models import (
        Conversation,
        ConversationSummary,
        LowConfidenceQuestion,
        Message,
        Order,
        RefundRequest,
        RequestObservation,
        Shipment,
        ShipmentEvent,
        Ticket,
        ToolAuditLog,
        TopicClassification,
    )
    from app.database.session import create_async_engine_from_settings, create_session_factory

    user_ids = [u.strip() for u in user_id.split(",") if u.strip()]
    if not user_ids:
        return {"purged_conversations": 0, "purged_shipments": 0}
    engine = create_async_engine_from_settings(get_settings())
    factory = create_session_factory(engine)
    try:
        async with factory() as session, session.begin():
            conv_ids = list(await session.scalars(select(Conversation.id).where(Conversation.user_id.in_(user_ids))))
            tracking_nos = list(await session.scalars(select(Shipment.tracking_no).where(Shipment.user_id.in_(user_ids))))
            if tracking_nos:
                await session.execute(delete(ShipmentEvent).where(ShipmentEvent.tracking_no.in_(tracking_nos)))
            await session.execute(delete(Shipment).where(Shipment.user_id.in_(user_ids)))
            await session.execute(delete(RefundRequest).where(RefundRequest.order_user_id.in_(user_ids)))
            if conv_ids:
                await session.execute(delete(RefundRequest).where(RefundRequest.conversation_id.in_(conv_ids)))
            await session.execute(delete(Order).where(Order.user_id.in_(user_ids)))
            if conv_ids:
                lcq_ids = list(
                    await session.scalars(
                        select(LowConfidenceQuestion.id).where(LowConfidenceQuestion.conversation_id.in_(conv_ids))
                    )
                )
                if lcq_ids:
                    await session.execute(delete(TopicClassification).where(TopicClassification.question_id.in_(lcq_ids)))
                await session.execute(delete(RequestObservation).where(RequestObservation.conversation_id.in_(conv_ids)))
                await session.execute(delete(ToolAuditLog).where(ToolAuditLog.conversation_id.in_(conv_ids)))
                await session.execute(delete(LowConfidenceQuestion).where(LowConfidenceQuestion.conversation_id.in_(conv_ids)))
                await session.execute(delete(Ticket).where(Ticket.conversation_id.in_(conv_ids)))
                await session.execute(delete(ConversationSummary).where(ConversationSummary.conversation_id.in_(conv_ids)))
                await session.execute(delete(Message).where(Message.conversation_id.in_(conv_ids)))
                await session.execute(delete(Conversation).where(Conversation.id.in_(conv_ids)))
            return {"purged_users": len(user_ids), "purged_conversations": len(conv_ids), "purged_shipments": len(tracking_nos)}
    finally:
        await engine.dispose()


def cmd_cleanup(args: argparse.Namespace) -> None:
    apply_saved_db_env(args.run_id)
    run_dir = VERIFY_RUNTIME_ROOT / args.run_id
    state_file = state_path_for(args.run_id)
    killed: list[str] = []
    if state_file.is_file():
        state = json.loads(state_file.read_text(encoding="utf-8"))
        for name, pid in state.get("pids", {}).items():
            kill_pid_tree(int(pid))
            killed.append(f"{name}:{pid}")
    if run_dir.is_dir():
        for bfile in run_dir.glob("browser-*.json"):
            try:
                binfo = json.loads(bfile.read_text(encoding="utf-8"))
                kill_pid_tree(int(binfo.get("pid", 0)))
                killed.append(f"browser-{binfo.get('profile', 'default')}:{binfo.get('pid')}")
                udir = binfo.get("userDataDir")
                if udir and Path(udir).exists():
                    shutil.rmtree(udir, ignore_errors=True)
            except Exception:
                pass
    purged = asyncio.run(_purge_user(args.purge_user_id)) if args.purge_user_id else {}
    if run_dir.exists():
        shutil.rmtree(run_dir, ignore_errors=True)
    evidence_dir = EVIDENCE_ROOT / args.run_id
    print(
        json.dumps(
            {
                "cleaned_run_id": args.run_id,
                "killed": killed,
                **purged,
                "evidence_preserved": evidence_dir.is_dir(),
                "evidence_dir": str(evidence_dir),
            },
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(prog="control_pawhelp")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_launch = sub.add_parser("launch")
    p_launch.add_argument("--run-id", required=True)
    p_launch.add_argument("--port", type=int, default=18000)
    p_launch.add_argument("--logistics-port", type=int, default=18101)
    p_launch.add_argument("--aftersales-port", type=int, default=18102)
    p_launch.add_argument("--no-docker", action="store_true")
    p_launch.add_argument("--public-demo-readonly", action="store_true")
    p_launch.add_argument("--admin-token", default="pawhelp-verify-admin")
    p_launch.add_argument("--hold", action="store_true")
    p_launch.set_defaults(func=cmd_launch)

    p_doc = sub.add_parser("doctor")
    p_doc.add_argument("--run-id", required=True)
    p_doc.add_argument("--wait-seconds", type=int, default=0)
    p_doc.set_defaults(func=cmd_doctor)

    p_proof = sub.add_parser("db-proof")
    p_proof.add_argument("--run-id", required=True)
    p_proof.add_argument("--user-id", required=True)
    p_proof.add_argument("--out", default="")
    p_proof.set_defaults(func=cmd_db_proof)

    p_clean = sub.add_parser("cleanup")
    p_clean.add_argument("--run-id", required=True)
    p_clean.add_argument("--purge-user-id", default="")
    p_clean.set_defaults(func=cmd_cleanup)

    parsed = parser.parse_args()
    parsed.func(parsed)


if __name__ == "__main__":
    main()
