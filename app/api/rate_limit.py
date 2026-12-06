from collections import OrderedDict, deque
from collections.abc import Callable
from ipaddress import ip_address
import time
from fastapi import HTTPException, Request

_MINUTE_SECONDS, _DAY_SECONDS, _MAX_TRACKED_IPS = 60.0, 86_400.0, 4096

def _parse_ip(raw: str) -> str | None:
    if not (cleaned := raw.strip()):
        return None
    try:
        return str(ip_address(cleaned))
    except ValueError:
        return None

def extract_client_ip(request: Request, *, trust_proxy_headers: bool = False) -> str:
    if trust_proxy_headers:
        for candidate in reversed(request.headers.get("x-forwarded-for", "").split(",")):
            if (parsed := _parse_ip(candidate)) is not None:
                return parsed
        if (real_ip := _parse_ip(request.headers.get("x-real-ip", ""))) is not None:
            return real_ip
    return str(request.client.host) if request.client and request.client.host else "unknown"

class ChatRateLimiter:
    def __init__(
        self, *, per_minute: int = 0, per_day: int = 0, global_daily_limit: int = 0,
        trust_proxy_headers: bool = False, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.per_minute, self.per_day, self.global_daily_limit = max(0, int(per_minute)), max(0, int(per_day)), max(0, int(global_daily_limit))
        self.trust_proxy_headers, self._clock = bool(trust_proxy_headers), clock
        self._by_ip: OrderedDict[str, tuple[deque[float], deque[float]]] = OrderedDict()
        self._global_day: deque[float] = deque()

    @property
    def enabled(self) -> bool:
        return bool(self.per_minute > 0 or self.per_day > 0 or self.global_daily_limit > 0)

    @staticmethod
    def _prune(window: deque[float], cutoff: float) -> None:
        while window and window[0] <= cutoff:
            window.popleft()

    def check_and_consume(self, request: Request) -> None:
        if not self.enabled:
            return
        now = self._clock()
        self._prune(self._global_day, now - _DAY_SECONDS)
        ip = extract_client_ip(request, trust_proxy_headers=self.trust_proxy_headers)
        if ip not in self._by_ip:
            self._by_ip[ip] = (deque(), deque())
            while len(self._by_ip) > _MAX_TRACKED_IPS:
                self._by_ip.popitem(last=False)
        else:
            self._by_ip.move_to_end(ip)
        minute_q, day_q = self._by_ip[ip]
        self._prune(minute_q, now - _MINUTE_SECONDS)
        self._prune(day_q, now - _DAY_SECONDS)
        for window, limit, span, code, message in (
            (minute_q, self.per_minute, _MINUTE_SECONDS, "rate_limit_exceeded", "您的提问频率稍快，请稍候片刻再试，或先浏览检索评测与知识库看板。"),
            (day_q, self.per_day, _DAY_SECONDS, "daily_ip_limit_exceeded", "您今日的公开对话体验次数已达上限，仍可自由查阅检索评测与知识库看板。"),
            (self._global_day, self.global_daily_limit, _DAY_SECONDS, "global_daily_budget_exceeded", "今日全站公开对话体验额度已用完，欢迎直接浏览检索评测与知识运营后台。"),
        ):
            if limit > 0 and len(window) >= limit:
                retry_after = max(1, int(span - (now - window[0])) + 1) if window else 1
                raise HTTPException(429, {"code": code, "message": message}, headers={"Retry-After": str(retry_after)})
        for q in (minute_q, day_q, self._global_day):
            q.append(now)
