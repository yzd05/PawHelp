from collections.abc import Callable
import hmac
from ipaddress import ip_address
from typing import Annotated, Any
from urllib.parse import urlsplit
from fastapi import Header, HTTPException, Request, Response
from fastapi.routing import APIRoute

_PROXY_HEADERS = ("forwarded", "x-forwarded-for", "x-forwarded-host", "x-forwarded-proto")
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_ERR_NO_TOKEN = "未配置 ADMIN_TOKEN，后台接口未开放"
_ERR_BAD_TOKEN = "管理令牌无效"

def error_route_class(
    handlers: tuple[tuple[type[Exception], int, Any], ...], *, fallback_detail: Any = None
) -> type[APIRoute]:
    class _MappedRoute(APIRoute):
        def get_route_handler(self):
            handler = super().get_route_handler()
            async def wrapped(request: Request) -> Response:
                try:
                    return await handler(request)
                except HTTPException:
                    raise
                except Exception as err:
                    for exc_type, status, detail in handlers:
                        if isinstance(err, exc_type):
                            raise HTTPException(status, detail(err) if callable(detail) else detail) from err
                    if fallback_detail is not None:
                        raise HTTPException(503, fallback_detail) from err
                    raise
            return wrapped
    return _MappedRoute

def local_page_request(request: Request) -> bool:
    try:
        if request.client is None or not ip_address(request.client.host).is_loopback:
            return False
        if any(name in request.headers for name in _PROXY_HEADERS):
            return False
        host = urlsplit("//" + request.headers.get("host", ""))
        if host.hostname not in _LOCAL_HOSTS or host.username or host.password or host.path:
            return False
        port = host.port or (443 if request.url.scheme == "https" else 80)
        if (origin := request.headers.get("origin")) is not None:
            p = urlsplit(origin)
            if p.username or p.password or p.path or p.query or p.fragment:
                return False
            if (p.scheme, p.hostname, p.port or (443 if p.scheme == "https" else 80)) != (request.url.scheme, host.hostname, port):
                return False
        return request.headers.get("sec-fetch-site", "none") in {"same-origin", "none"}
    except ValueError:
        return False

_local_page_request = local_page_request

def bind_admin_settings(settings: object | None) -> Callable[[Request], None]:
    def _bind(request: Request) -> None:
        if settings is not None:
            request.state.admin_settings = settings
    return _bind

def _admin_settings(request: Request) -> object | None:
    s = getattr(request.state, "admin_settings", None)
    return s if s is not None else getattr(request.app.state, "settings", None)

def _expected_admin_token(request: Request) -> str:
    secret = getattr(_admin_settings(request), "admin_token", None)
    if secret is None:
        return ""
    return str(secret.get_secret_value()) if hasattr(secret, "get_secret_value") else str(secret)

def _public_demo_readonly(request: Request) -> bool:
    return bool(getattr(_admin_settings(request), "public_demo_readonly", False))

def _is_local_admin(request: Request) -> bool:
    return request.headers.get("x-pawhelp-local-admin") == "1"

def has_admin_credentials(request: Request, x_admin_token: str | None = None) -> bool:
    return bool(x_admin_token) or _is_local_admin(request)

def authorize_private_read(request: Request, x_admin_token: Annotated[str | None, Header()] = None) -> None:
    if not _public_demo_readonly(request) or x_admin_token is not None:
        authorize(request, x_admin_token)
        return
    if _is_local_admin(request) and local_page_request(request):
        return
    raise HTTPException(403, "公开演示环境已隐藏访客提问明细，请点击左下角「设置访问凭证」输入管理员密钥后查看")

def authorize(request: Request, x_admin_token: Annotated[str | None, Header()] = None) -> None:
    expected = _expected_admin_token(request)
    if x_admin_token is not None:
        if not expected:
            raise HTTPException(503, _ERR_NO_TOKEN)
        if not x_admin_token or not hmac.compare_digest(x_admin_token.encode("utf-8"), expected.encode("utf-8")):
            raise HTTPException(401, _ERR_BAD_TOKEN)
        return
    if _public_demo_readonly(request):
        if (_is_local_admin(request) and local_page_request(request)) or request.method in {"GET", "HEAD"}:
            return
        raise HTTPException(403, "公开演示环境已开启只读保护，暂不支持修改数据或重新运行评测")
    if _is_local_admin(request):
        if not local_page_request(request):
            raise HTTPException(403, "后台免令牌仅支持本机同源访问，请使用 localhost 或 127.0.0.1 打开页面")
        return
    raise HTTPException(503, _ERR_NO_TOKEN) if not expected else HTTPException(401, _ERR_BAD_TOKEN)
