from __future__ import annotations

import asyncio
import base64
from contextvars import ContextVar
import hashlib
import hmac
import importlib.util
import json
import logging
from pathlib import Path
from time import monotonic
from typing import Any

import httpx
from langchain_core.tools import BaseTool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.types import CallToolResult, TextContent

from app.repositories.orders import OrderNotFound
from app.tools.business import ToolRuntime, build_business_tools
from app.tools.executor import TransientToolError
from app.tools.registry import ToolRegistry, ToolSpec

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
_SERVERS = ("logistics", "aftersales")
_active_runtime: ContextVar[ToolRuntime | None] = ContextVar("pawhelp_mcp_runtime", default=None)
_SCENARIO_NOT_FOUND = '{"code":"order_not_found","error":"没有找到您的这笔订单或运单"}'

def _resolve(raw: str | Path) -> Path:
    return path if (path := Path(raw)).is_absolute() else ROOT / path

def _stamp(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return (stat.st_mtime_ns, stat.st_size)

def _transport_failure(error: BaseException) -> bool:
    if isinstance(error, BaseExceptionGroup):
        return bool(error.exceptions) and all(_transport_failure(item) for item in error.exceptions)
    return isinstance(error, (httpx.TransportError, ConnectionError, TimeoutError))

def _bind_mcp_runtime(raw_tool: BaseTool, runtime: ToolRuntime) -> BaseTool:
    async def invoke_bound(**kwargs: Any) -> Any:
        token = _active_runtime.set(runtime)
        try:
            return await raw_tool.ainvoke(kwargs)
        finally:
            _active_runtime.reset(token)
    return StructuredTool(
        name=raw_tool.name, description=raw_tool.description, args_schema=raw_tool.args_schema, coroutine=invoke_bound, response_format="content"
    )

class ToolCatalog:
    def __init__(
        self, settings: Any, *, builder: Any = build_business_tools,
        discovery_ttl_seconds: float = 30.0, failure_backoff_seconds: float = 10.0, max_backoff_seconds: float = 60.0,
    ) -> None:
        self.settings, self.builder = settings, builder
        self.discovery_ttl_seconds, self.failure_backoff_seconds = max(0.0, discovery_ttl_seconds), max(0.0, failure_backoff_seconds)
        self.max_backoff_seconds = max(self.failure_backoff_seconds, max_backoff_seconds)
        self.plugins: dict[Path, tuple[tuple[int, int], Any]] = {}
        self._policy_cache: tuple[tuple[int, int] | None, dict[str, str]] = (None, {})
        self._mcp_cache: dict[str, tuple[float, list[BaseTool]]] = {}
        self._mcp_backoff: dict[str, tuple[float, int]] = {}
        self._client: MultiServerMCPClient | None = None
    def invalidate(self) -> None:
        self._mcp_cache.clear()
        self._mcp_backoff.clear()
    def _load_plugins_sync(self) -> list[Any]:
        if not (plugin_dir := _resolve(self.settings.tool_plugins_path)).is_dir():
            return []
        modules: list[Any] = []
        for path in sorted(plugin_dir.glob("*.py")):
            if path.name.startswith("_"):
                continue
            try:
                stamp = _stamp(path)
                if (cached := self.plugins.get(path)) is None or cached[0] != stamp:
                    spec = importlib.util.spec_from_file_location("pawhelp_plugin_" + path.stem, path)
                    if spec is None or spec.loader is None:
                        raise ValueError(f"cannot load plugin spec for {path.name}")
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    self.plugins[path] = (stamp, module)
                modules.append(self.plugins[path][1])
            except Exception:
                logger.exception("local tool plugin rejected path=%s", path.name)
        return modules
    def _load_policy_sync(self) -> dict[str, str]:
        policy_path = _resolve(self.settings.tool_policy_path)
        try:
            if self._policy_cache[0] == (stamp := _stamp(policy_path)):
                return self._policy_cache[1]
            if not isinstance(parsed := json.loads(policy_path.read_text(encoding="utf-8")), dict):
                raise ValueError("policy must be object")
            self._policy_cache = (stamp, policy := {str(k): str(v) for k, v in parsed.items()})
            return policy
        except (ValueError, OSError):
            logger.exception("tool policy unavailable; MCP tools denied")
            self._policy_cache = (None, {})
            return {}
    def _mcp_client(self) -> MultiServerMCPClient:
        if self._client is not None:
            return self._client
        async def inject_scenario(request: Any, handler: Any) -> Any:
            if (runtime := _active_runtime.get()) is None or runtime.order_data is None:
                raise TransientToolError("MCP scenario runtime is unavailable")
            args, orders = request.args, runtime.order_data
            try:
                scenario = (
                    await orders.get_logistics(runtime.user_id, tracking_no=args.get("tracking_no"), order_id=args.get("order_id"))
                    if request.server_name == "logistics"
                    else await orders.get_order(runtime.user_id, str(args.get("order_id", "")))
                )
                if not scenario.get("is_demo", False):
                    raise ValueError("MCP demo servers cannot process real purchases")
            except OrderNotFound:
                return CallToolResult(content=[TextContent(type="text", text=_SCENARIO_NOT_FOUND)])
            payload = base64.urlsafe_b64encode(json.dumps(scenario, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).decode("ascii")
            signature = hmac.new(self.settings.mcp_demo_secret.get_secret_value().encode("utf-8"), payload.encode("ascii"), hashlib.sha256).hexdigest()
            try:
                return await handler(request.override(headers={"x-pawhelp-scenario": payload, "x-pawhelp-signature": signature}))
            except Exception as exc:
                if _transport_failure(exc):
                    raise TransientToolError() from exc
                raise
        servers = {s: {"url": getattr(self.settings, f"mcp_{s}_url"), "transport": "streamable_http"} for s in _SERVERS}
        self._client = MultiServerMCPClient(servers, tool_interceptors=[inject_scenario])
        return self._client
    async def _discover_server(self, server: str) -> list[BaseTool]:
        now = monotonic()
        if (cached := self._mcp_cache.get(server)) is not None and now < cached[0]:
            return cached[1]
        if (backoff := self._mcp_backoff.get(server)) is not None and now < backoff[0]:
            return []
        try:
            async with asyncio.timeout(self.settings.mcp_discovery_timeout_seconds):
                tools = list(await self._mcp_client().get_tools(server_name=server))
        except Exception:
            failures = (backoff[1] if backoff is not None else 0) + 1
            delay = min(self.max_backoff_seconds, self.failure_backoff_seconds * (2 ** (failures - 1))) if self.failure_backoff_seconds > 0 else 0.0
            self._mcp_backoff[server] = (monotonic() + delay, failures)
            self._mcp_cache.pop(server, None)
            logger.warning("MCP discovery unavailable server=%s failures=%s backoff=%.1fs; other tools remain usable", server, failures, delay, exc_info=True)
            return []
        self._mcp_backoff.pop(server, None)
        if self.discovery_ttl_seconds > 0:
            self._mcp_cache[server] = (monotonic() + self.discovery_ttl_seconds, tools)
        else:
            self._mcp_cache.pop(server, None)
        return tools
    async def snapshot(self, runtime: ToolRuntime) -> ToolRegistry:
        registry = ToolRegistry(runtime=runtime)
        for tool in self.builder(runtime):
            if tool.name not in {"query_logistics", "query_faq"}:
                registry.register(tool)
        plugin_modules, policy = await asyncio.to_thread(
            lambda: (self._load_plugins_sync(), self._load_policy_sync() if self.settings.mcp_enabled else {})
        )
        for module in plugin_modules:
            try:
                module.register(runtime, registry)
            except Exception:
                logger.exception("local tool plugin registration rejected module=%s", getattr(module, "__name__", "unknown"))
        if not self.settings.mcp_enabled:
            return registry
        discovered = await asyncio.gather(*(self._discover_server(server) for server in _SERVERS))
        candidates = [
            ToolSpec(_bind_mcp_runtime(raw_tool, runtime), "mcp", server, policy.get(f"mcp:{server}:{raw_tool.name}", "deny"))
            for server, tools in zip(_SERVERS, discovered) for raw_tool in tools
        ]
        for spec in sorted(candidates, key=lambda c: c.permission == "deny"):
            try:
                registry.register(spec)
            except Exception:
                logger.warning("MCP tool rejected server=%s name=%s", spec.server, spec.tool.name, exc_info=True)
        logger.debug("tool_catalog conversation=%s tools=%s", runtime.conversation_id, [(n, registry.spec(n).source, registry.spec(n).server, registry.spec(n).permission) for n in sorted(registry.names)])
        return registry
