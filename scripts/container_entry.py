"""Container entrypoint: migrate, bootstrap knowledge once, then run MCP servers and the app.

All configuration comes from environment variables (platform secrets), never from a baked .env.
Logs go to stdout so the hosting platform shows them. If any child exits, the container exits
so the platform restarts it instead of serving a half-working stack.
"""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def _run(args: list[str]) -> None:
    subprocess.run([sys.executable, *args], cwd=ROOT, check=True)


def main() -> None:
    port = os.environ.get("PORT", "7860")
    print("[entry] alembic upgrade head", flush=True)
    _run(["-m", "alembic", "upgrade", "head"])

    from app.config import get_settings
    from scripts.start import bootstrap_knowledge, resolve_mcp_port

    settings = get_settings()
    if os.environ.get("BOOTSTRAP_KNOWLEDGE", "1") == "1":
        bootstrap_knowledge(settings)

    children: list[tuple[str, subprocess.Popen]] = []
    if settings.mcp_enabled:
        for name, url, default_port, env_key in (
            ("logistics", settings.mcp_logistics_url, 8101, "MCP_LOGISTICS_PORT"),
            ("aftersales", settings.mcp_aftersales_url, 8102, "MCP_AFTERSALES_PORT"),
        ):
            mcp_port = resolve_mcp_port(url, default_port)
            env = {**os.environ, env_key: str(mcp_port)}
            print(f"[entry] start MCP {name} on 127.0.0.1:{mcp_port}", flush=True)
            children.append((name, subprocess.Popen(
                [sys.executable, "-m", f"mcp_servers.{name}_server"], cwd=ROOT, env=env,
            )))

    print(f"[entry] start app on 0.0.0.0:{port}", flush=True)
    children.append(("app", subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", port],
        cwd=ROOT,
    )))

    stopping = False

    def _stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    exit_code = 0
    try:
        while not stopping:
            for name, process in children:
                if process.poll() is not None:
                    print(f"[entry] {name} exited with {process.returncode}; stopping container", flush=True)
                    exit_code = process.returncode or 1
                    stopping = True
                    break
            time.sleep(1)
    finally:
        for _, process in reversed(children):
            if process.poll() is None:
                process.terminate()
        for _, process in reversed(children):
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
