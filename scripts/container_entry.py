import os
import signal
import subprocess
import sys
from scripts._common import ROOT
from scripts.start import bootstrap_knowledge, mcp_specs, run_py, stop_processes, uvicorn_cmd, watch_processes

def main() -> None:
    port = os.environ.get("PORT", "7860")
    print("[entry] alembic upgrade head", flush=True)
    run_py("-m", "alembic", "upgrade", "head")
    from app.config import get_settings
    settings = get_settings()
    if os.environ.get("BOOTSTRAP_KNOWLEDGE", "1") == "1":
        bootstrap_knowledge(settings)
    children = [(n, subprocess.Popen([sys.executable, "-m", f"mcp_servers.{n}_server"], cwd=ROOT, env={**os.environ, k: str(p)}))
                for n, p, k in (mcp_specs(settings) if settings.mcp_enabled else ())
                if print(f"[entry] start MCP {n} on 127.0.0.1:{p}", flush=True) is None]
    print(f"[entry] start app on 0.0.0.0:{port}", flush=True)
    children.append(("app", subprocess.Popen([sys.executable, *uvicorn_cmd("app.main:app", port, "0.0.0.0")], cwd=ROOT)))
    stopping, exit_code = [False], 0
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopping.__setitem__(0, True))
    try:
        if exited := watch_processes(children, lambda: stopping[0]):
            print(f"[entry] {exited[0]} exited with {exited[1]}; stopping container", flush=True)
            exit_code = exited[1] or 1
    finally:
        stop_processes(children, terminate=True)
    sys.exit(exit_code)

if __name__ == "__main__":
    main()
